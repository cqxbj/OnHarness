"""Flet 1.2 Context providers and typed hooks for domain-scoped UI subscriptions.

Every context holds a **stable reference** for the lifetime of the window:
- ``ControllerCtx`` holds the plain (non-Observable) ``DesktopController`` so
  components can invoke actions without subscribing to any state changes.
- Each ``*Ctx`` holds one independent ``ft.Observable`` store slice so
  ``ft.use_context`` automatically subscribes only the calling component to
  that slice — penetrating ``@ft.memo`` boundaries while leaving the root
  ``App`` and sibling panes untouched.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar

import flet as ft

from ..state.stores import (
    AutocompleteStore,
    ComposerStore,
    ConversationStore,
    SettingsStore,
    ShellStore,
    ThemeStore,
    TranscriptStore,
    WorkspaceStore,
)
from .theme import Palette, normalize_font_size, resolve_palette

if TYPE_CHECKING:
    from ..controller.desktop_controller import DesktopController

__all__ = [
    "AppContexts",
    "AutocompleteCtx",
    "ComposerCtx",
    "ControllerCtx",
    "ConversationCtx",
    "SettingsCtx",
    "ShellCtx",
    "ThemeCtx",
    "TranscriptCtx",
    "WorkspaceCtx",
    "use_autocomplete",
    "use_composer",
    "use_controller",
    "use_conversation",
    "use_optional_controller",
    "use_palette",
    "use_settings",
    "use_shell",
    "use_theme",
    "use_transcript",
    "use_workspace",
]

ResultT = TypeVar("ResultT")

ControllerCtx: ft.ContextProvider[DesktopController | None] = ft.create_context(None)
ShellCtx: ft.ContextProvider[ShellStore | None] = ft.create_context(None)
ThemeCtx: ft.ContextProvider[ThemeStore | None] = ft.create_context(None)
WorkspaceCtx: ft.ContextProvider[WorkspaceStore | None] = ft.create_context(None)
ConversationCtx: ft.ContextProvider[ConversationStore | None] = ft.create_context(None)
TranscriptCtx: ft.ContextProvider[TranscriptStore | None] = ft.create_context(None)
ComposerCtx: ft.ContextProvider[ComposerStore | None] = ft.create_context(None)
AutocompleteCtx: ft.ContextProvider[AutocompleteStore | None] = ft.create_context(None)
SettingsCtx: ft.ContextProvider[SettingsStore | None] = ft.create_context(None)


def AppContexts(
    controller: DesktopController,
    render_body: Callable[[], ResultT],
) -> ResultT:
    """Bind the stable controller and all domain Observable slices for descendants."""
    stores = controller.stores
    return ControllerCtx(
        controller,
        lambda: ShellCtx(
            stores.shell,
            lambda: ThemeCtx(
                stores.theme,
                lambda: WorkspaceCtx(
                    stores.workspace,
                    lambda: ConversationCtx(
                        stores.conversation,
                        lambda: TranscriptCtx(
                            stores.transcript,
                            lambda: ComposerCtx(
                                stores.composer,
                                lambda: AutocompleteCtx(
                                    stores.autocomplete,
                                    lambda: SettingsCtx(stores.settings, render_body),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


def _require(value: ResultT | None, name: str) -> ResultT:
    if value is None:
        raise RuntimeError(f"{name} is only available inside AppContexts")
    return value


def use_optional_controller() -> DesktopController | None:
    """Return the bound controller, or ``None`` when rendered standalone in tests."""
    return ft.use_context(ControllerCtx)


def use_controller() -> DesktopController:
    return _require(ft.use_context(ControllerCtx), "DesktopController")


def use_shell() -> ShellStore:
    return _require(ft.use_context(ShellCtx), "ShellStore")


def use_theme() -> ThemeStore:
    return _require(ft.use_context(ThemeCtx), "ThemeStore")


def use_palette() -> Palette:
    """Subscribe to ``ThemeStore`` and return the memoized resolved ``Palette``."""
    theme = use_theme()
    return ft.use_memo(
        lambda: resolve_palette(font_size=normalize_font_size(theme.desktop.font_size)),
        [theme.desktop.font_size],
    )


def use_workspace() -> WorkspaceStore:
    return _require(ft.use_context(WorkspaceCtx), "WorkspaceStore")


def use_conversation() -> ConversationStore:
    return _require(ft.use_context(ConversationCtx), "ConversationStore")


def use_transcript() -> TranscriptStore:
    return _require(ft.use_context(TranscriptCtx), "TranscriptStore")


def use_composer() -> ComposerStore:
    return _require(ft.use_context(ComposerCtx), "ComposerStore")


def use_autocomplete() -> AutocompleteStore:
    return _require(ft.use_context(AutocompleteCtx), "AutocompleteStore")


def use_settings() -> SettingsStore:
    return _require(ft.use_context(SettingsCtx), "SettingsStore")
