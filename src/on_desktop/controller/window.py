"""Page/window, background task tracking, and OS launcher helpers."""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
from collections.abc import Awaitable, Callable
from enum import StrEnum
from pathlib import Path
from typing import Any

import flet as ft
from flet.controls.page import TaskFuture

from ..config import DesktopConfig

logger = logging.getLogger(__name__)


def _open_target(target: str) -> None:
    """Open a local path or URL with the platform's default handler."""
    if os.name == "nt":
        os.startfile(target)  # type: ignore[attr-defined] - Windows only
        return
    command = ["open" if sys.platform == "darwin" else "xdg-open", target]
    subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _open_directory(path: Path) -> None:
    """Open ``path`` in the platform's file manager."""
    _open_target(str(path))


def configure_window(page: ft.Page, config: DesktopConfig) -> None:
    """Apply initial desktop window size, minimum bounds, and macOS chrome.

    Does not enable close interception: ``prevent_close`` is armed only after
    ``window.on_event`` is installed (see ``DesktopController._configure_page``), so a
    close click during a slow or failed startup is never swallowed.
    """
    window = page.window
    window.width = config.window_width
    window.height = config.window_height
    window.min_width = 960
    window.min_height = 640
    if sys.platform == "darwin":
        # Native macOS unified chrome: traffic lights sit directly inside
        # the sidebar/topbar drag band with no separate OS titlebar strip.
        window.title_bar_hidden = True
        window.title_bar_buttons_hidden = False


class _WindowPhase(StrEnum):
    RUNNING = "running"
    CLOSING = "closing"


class _WindowLifetime:
    """One-way window lifetime plus single-execution shutdown ownership."""

    def __init__(self) -> None:
        self._phase = _WindowPhase.RUNNING
        self._shutdown_started = False

    @property
    def phase(self) -> _WindowPhase:
        return self._phase

    @property
    def closing(self) -> bool:
        return self._phase is _WindowPhase.CLOSING

    def begin_closing(self) -> bool:
        """RUNNING -> CLOSING; returns False when already closing."""
        if self._phase is _WindowPhase.CLOSING:
            return False
        self._phase = _WindowPhase.CLOSING
        return True

    def set_closing(self, value: bool) -> None:
        """Compatibility hook for tests that flip ``_closing`` directly."""
        self._phase = _WindowPhase.CLOSING if value else _WindowPhase.RUNNING

    def begin_shutdown(self) -> bool:
        """Return True only for the first shutdown caller."""
        if self._shutdown_started:
            return False
        self._shutdown_started = True
        return True


class _TaskTracker:
    """Tracks background page tasks, reports uncaught errors, and cancels on exit."""

    def __init__(
        self,
        page: ft.Page,
        *,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self._page = page
        self._on_error = on_error
        self._tasks: set[Any] = set()

    def spawn(
        self,
        handler: Callable[..., Awaitable[Any]],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Schedule an async task via ``page.run_task`` and track its lifetime."""

        async def _guarded() -> Any:
            try:
                return await handler(*args, **kwargs)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - isolate background task failures
                logger.exception("Unhandled desktop task error in %s", handler)
                if self._on_error is not None:
                    self._on_error(exc)
                return None

        task = self._page.run_task(_guarded)
        if task is not None and hasattr(task, "add_done_callback"):
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        return task

    def cancel_all(self) -> None:
        """Cancel every still-running tracked task (used during shutdown)."""
        for task in list(self._tasks):
            if hasattr(task, "done") and not task.done():
                task.cancel()
        self._tasks.clear()


class _ActivityTicker:
    """Owns the single polling task that refreshes elapsed/task timers."""

    def __init__(
        self,
        page: ft.Page,
        *,
        should_run: Callable[[], bool],
        tick: Callable[[], Awaitable[None]],
    ) -> None:
        self._page = page
        self._should_run = should_run
        self._tick = tick
        self._task: TaskFuture | None = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def sync(self) -> None:
        """Start when there is live activity, stop when there is none."""
        if self._should_run():
            self._start()
        else:
            self.stop()

    def _start(self) -> None:
        if self.running:
            return
        self._task = self._page.run_task(self._run)

    def stop(self) -> None:
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()

    async def _run(self) -> None:
        while self._should_run():
            await asyncio.sleep(1)
            if not self._should_run():
                return
            await self._tick()
