"""Immutable desktop state snapshot (passive, Flet-free)."""

from __future__ import annotations

from dataclasses import dataclass

from on_core import contracts

from ..config import DesktopConfig
from .transcript import Transcript
from .ui_state import (
    ComposerViewState,
    ConversationViewState,
    SettingsViewState,
    ShellState,
    WorkspaceViewState,
)

__all__ = ["DesktopState"]


@dataclass(frozen=True, slots=True)
class DesktopState:
    """Immutable snapshot of state owned by the desktop controller."""

    shell: ShellState
    workspace: WorkspaceViewState
    conversation: ConversationViewState
    composer: ComposerViewState
    settings: SettingsViewState
    transcript: Transcript
    desktop: DesktopConfig
    core: contracts.RuntimeOutput
    composer_seed: tuple[int, str] = (0, "")
