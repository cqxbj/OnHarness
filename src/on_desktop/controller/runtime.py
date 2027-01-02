"""Shared runtime context injected into composed desktop controllers."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import flet as ft

from on_core import Engine

from ..config import DesktopConfig
from ..state.stores import DesktopStores
from ..state.ui_state import ToastMessage
from ..ui.theme import Palette, normalize_font_size, resolve_palette
from .session_registry import SessionEntry, SessionRegistry
from .window import _TaskTracker, _WindowLifetime

TOAST_DURATION_SECONDS = 4.0


class ControllerRuntime:
    """Explicit shared dependencies owned by one desktop window."""

    def __init__(
        self,
        *,
        page: ft.Page,
        engine: Engine,
        stores: DesktopStores,
        registry: SessionRegistry,
        lifetime: _WindowLifetime,
        desktop_path: Path,
        persist: bool,
        startup_warnings: list[str],
    ) -> None:
        self.page = page
        self.engine = engine
        self.stores = stores
        self.registry = registry
        self.lifetime = lifetime
        self.desktop_path = desktop_path
        self.persist = persist
        self.startup_warnings = startup_warnings
        self._toast_seq = 0
        self._active_change_listeners: list[Callable[[], None]] = []
        self.tasks = _TaskTracker(
            page,
            on_error=lambda exc: self.show_toast(
                f"{type(exc).__name__}: {exc}", error=True
            ),
        )

    @property
    def closing(self) -> bool:
        return self.lifetime.closing

    @property
    def desktop_config(self) -> DesktopConfig:
        return self.stores.theme.desktop

    @property
    def active_id(self) -> str:
        return self.registry.active_id

    def set_active_id(self, session_id: str) -> None:
        previous = self.registry.active_id
        self.registry.set_active_id(session_id)
        if previous != session_id:
            self.notify_active_change()

    def add_active_change_listener(self, fn: Callable[[], None]) -> None:
        self._active_change_listeners.append(fn)

    def notify_active_change(self) -> None:
        for listener in list(self._active_change_listeners):
            listener()

    @property
    def active(self) -> SessionEntry:
        return self.registry.entries[self.registry.active_id]

    def active_entry(self) -> SessionEntry | None:
        return self.registry.active

    def active_workspace(self) -> Path | None:
        entry = self.registry.active
        if entry is None:
            return None
        return Path(entry.session.snapshot().workspace)

    @property
    def configured(self) -> bool:
        entry = self.registry.active
        if entry is not None:
            return bool(entry.session.status().model_configured)
        return bool(self.engine.status().model_configured)

    def palette(self) -> Palette:
        return resolve_palette(font_size=normalize_font_size(self.desktop_config.font_size))

    def run_task(
        self,
        handler: Callable[..., Awaitable[Any]],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        return self.tasks.spawn(handler, *args, **kwargs)

    def show_toast(self, text: str, *, error: bool = False) -> None:
        """Surface a transient app-level notification (auto-dismissed)."""
        if self.closing or not text.strip():
            return
        self._toast_seq += 1
        toast_id = self._toast_seq
        self.stores.shell.update(toast=ToastMessage(id=toast_id, text=text.strip(), error=error))

        async def _auto_clear() -> None:
            await asyncio.sleep(TOAST_DURATION_SECONDS)
            if not self.closing:
                self.dismiss_toast(toast_id)

        self.run_task(_auto_clear)

    def dismiss_toast(self, toast_id: int | None = None) -> None:
        current = self.stores.shell.toast
        if current is None:
            return
        if toast_id is not None and current.id != toast_id:
            return
        self.stores.shell.update(toast=None)
