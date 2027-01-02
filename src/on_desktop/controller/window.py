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


_DEFAULT_MIN_WIDTH = 960
_DEFAULT_MIN_HEIGHT = 640
# Cap initial window dimensions to a comfortable share of the primary work area
# so high-DPI laptops and previously saved oversized configs never launch
# full-height or push the title bar / bottom edge off-screen.
_MAX_WORK_AREA_RATIO = 0.85


def _work_area_size() -> tuple[int, int] | None:
    """Return the primary display's usable work area in logical pixels, if known."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        class _POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        class _RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long),
                ("top", ctypes.c_long),
                ("right", ctypes.c_long),
                ("bottom", ctypes.c_long),
            ]

        user32 = ctypes.windll.user32
        set_ctx = getattr(user32, "SetThreadDpiAwarenessContext", None)
        old_ctx = None
        if set_ctx is not None:
            set_ctx.argtypes = [ctypes.c_void_p]
            set_ctx.restype = ctypes.c_void_p
            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 == -4
            old_ctx = set_ctx(ctypes.c_void_p(-4))
        try:
            rect = _RECT()
            # SPI_GETWORKAREA == 0x0030
            if not user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
                return None
            dpi_x = 96
            dpi_y = 96
            if old_ctx is not None:
                got_monitor_dpi = False
                try:
                    shcore = ctypes.windll.shcore
                    monitor_from_point = user32.MonitorFromPoint
                    monitor_from_point.argtypes = [_POINT, ctypes.c_uint]
                    monitor_from_point.restype = ctypes.c_void_p
                    # MONITOR_DEFAULTTOPRIMARY == 1
                    hmon = monitor_from_point(_POINT(0, 0), 1)
                    if hmon:
                        get_dpi_for_monitor = shcore.GetDpiForMonitor
                        get_dpi_for_monitor.argtypes = [
                            ctypes.c_void_p,
                            ctypes.c_uint,
                            ctypes.POINTER(ctypes.c_uint),
                            ctypes.POINTER(ctypes.c_uint),
                        ]
                        get_dpi_for_monitor.restype = ctypes.c_long
                        x_val = ctypes.c_uint(96)
                        y_val = ctypes.c_uint(96)
                        # MDT_EFFECTIVE_DPI == 0
                        if (
                            get_dpi_for_monitor(
                                hmon, 0, ctypes.byref(x_val), ctypes.byref(y_val)
                            )
                            == 0
                            and x_val.value > 0
                            and y_val.value > 0
                        ):
                            dpi_x, dpi_y = int(x_val.value), int(y_val.value)
                            got_monitor_dpi = True
                except Exception:  # noqa: BLE001 - fall back to system DPI
                    pass
                if not got_monitor_dpi:
                    get_dpi = getattr(user32, "GetDpiForSystem", None)
                    if get_dpi is not None:
                        reported = int(get_dpi())
                        if reported > 0:
                            dpi_x = dpi_y = reported
        finally:
            if old_ctx is not None and set_ctx is not None:
                set_ctx(old_ctx)

        width = int((rect.right - rect.left) * 96 / dpi_x)
        height = int((rect.bottom - rect.top) * 96 / dpi_y)
        if width > 0 and height > 0:
            return width, height
    except Exception:  # noqa: BLE001 - best-effort OS geometry lookup
        return None
    return None


def _resolve_window_bounds(
    config: DesktopConfig,
    work_area: tuple[int, int] | None,
) -> tuple[int, int, int, int]:
    """Return ``(width, height, min_width, min_height)`` fitted to ``work_area``."""
    width = config.window_width
    height = config.window_height
    min_width = _DEFAULT_MIN_WIDTH
    min_height = _DEFAULT_MIN_HEIGHT
    if work_area is not None:
        work_w, work_h = work_area
        if work_w > 0 and work_h > 0:
            min_width = min(min_width, work_w)
            min_height = min(min_height, work_h)
            max_w = min(work_w, max(min_width, int(work_w * _MAX_WORK_AREA_RATIO)))
            max_h = min(work_h, max(min_height, int(work_h * _MAX_WORK_AREA_RATIO)))
            width = min(width, max_w)
            height = min(height, max_h)
    return width, height, min_width, min_height


def configure_window(page: ft.Page, config: DesktopConfig) -> None:
    """Apply initial desktop window size, minimum bounds, and macOS chrome.

    Does not enable close interception: ``prevent_close`` is armed only after
    ``window.on_event`` is installed (see ``DesktopController._configure_page``), so a
    close click during a slow or failed startup is never swallowed.
    """
    window = page.window
    width, height, min_width, min_height = _resolve_window_bounds(config, _work_area_size())
    window.width = width
    window.height = height
    window.min_width = min_width
    window.min_height = min_height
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
