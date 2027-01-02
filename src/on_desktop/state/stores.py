"""Domain-scoped Flet Observable state stores for the desktop frontend.

This is the single reactive bridge in ``state/``: pure value types and reducers
stay Flet-free in ``ui_state.py`` and ``transcript.py``, while each slice here
is an independent ``ft.Observable`` so components subscribe only to the slice
they actually render (for example, 50 ms transcript streaming never re-renders
the root ``App``, sidebar, top bar, or composer).

All collection fields use ``tuple`` or immutable dataclasses rather than plain
``list``/``dict`` so Flet's ``Observable.__setattr__`` passes them through in
O(1) without recursive ``ObservableList``/``ObservableDict`` wrapping.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import flet as ft
from flet.components.utils import value_equal

from on_core import contracts

from ..config import DesktopConfig
from .desktop_state import DesktopState
from .transcript import Transcript
from .ui_state import (
    ActivitySnapshot,
    ComposerViewState,
    ConversationViewState,
    MemoryRow,
    Page,
    ProjectItem,
    SessionTab,
    SettingsPanel,
    SettingsViewState,
    ShellState,
    Suggestions,
    ToastMessage,
    WorkspaceViewState,
)

__all__ = [
    "AutocompleteStore",
    "ComposerStore",
    "ConversationStore",
    "DesktopStores",
    "SettingsStore",
    "ShellStore",
    "ThemeStore",
    "TranscriptStore",
    "WorkspaceStore",
]


class _ObservableSlice(ft.Observable):
    """Base for domain slices supporting atomic multi-field updates.

    Setting individual fields still works via ``ft.Observable.__setattr__``;
    calling :meth:`update` applies all changed fields before emitting a single
    ``notify()`` so both synchronous listeners and Flet components observe a
    consistent state transition without duplicate notifications.
    """

    def _invalidate_snapshot(self) -> None:
        object.__setattr__(self, "_cached_snapshot", None)

    def _notify(self, field: str | None) -> None:
        self._invalidate_snapshot()
        super()._notify(field)

    def update(self, **changes: Any) -> bool:
        """Apply ``changes`` in place and notify once if any field changed."""
        if not changes:
            return False
        changed = False
        for name, value in changes.items():
            if not hasattr(self, name):
                raise AttributeError(f"{type(self).__name__} has no field {name!r}")
            current = object.__getattribute__(self, name)
            if not value_equal(current, value):
                object.__setattr__(self, name, value)
                changed = True
        if changed:
            self.notify()
        return changed


@dataclass
class ShellStore(_ObservableSlice):
    """Window chrome, navigation page, and app-level toast state."""

    page: Page = Page.CHAT
    settings_panel: SettingsPanel | str = ""
    sidebar_open: bool = False
    window_fullscreen: bool = False
    toast: ToastMessage | None = None

    def snapshot(self) -> ShellState:
        cached = getattr(self, "_cached_snapshot", None)
        if cached is not None:
            return cached
        snap = ShellState(
            page=self.page,
            settings_panel=self.settings_panel,
            sidebar_open=self.sidebar_open,
            window_fullscreen=self.window_fullscreen,
            toast=self.toast,
        )
        object.__setattr__(self, "_cached_snapshot", snap)
        return snap


@dataclass
class ThemeStore(_ObservableSlice):
    """Desktop preferences and core runtime preferences.

    Exposed as an ``Observable`` via Flet Context so font-size / theme updates
    reach ``@ft.memo`` descendants directly.
    """

    desktop: DesktopConfig = field(default_factory=DesktopConfig)
    core: contracts.RuntimeOutput = field(
        default_factory=lambda: contracts.RuntimeOutput(
            default_connection="", compact_at_percent=80
        )
    )

    def set_desktop(self, desktop: DesktopConfig) -> bool:
        return self.update(desktop=desktop)


@dataclass
class WorkspaceStore(_ObservableSlice):
    """Sidebar projection of tracked projects and open sessions."""

    projects: tuple[ProjectItem, ...] = ()
    sessions: tuple[SessionTab, ...] = ()
    sessions_busy: bool = False

    def snapshot(self) -> WorkspaceViewState:
        cached = getattr(self, "_cached_snapshot", None)
        if cached is not None:
            return cached
        snap = WorkspaceViewState(
            projects=self.projects,
            sessions=self.sessions,
            sessions_busy=self.sessions_busy,
        )
        object.__setattr__(self, "_cached_snapshot", snap)
        return snap


@dataclass
class ConversationStore(_ObservableSlice):
    """Metadata, live activity, and overlays for the active conversation."""

    active_session_id: str = ""
    busy: bool = False
    is_draft: bool = False
    title: str = "New conversation"
    workspace_name: str = ""
    workspace_path: str = ""
    workspace_missing: bool = False
    activity: ActivitySnapshot = field(default_factory=ActivitySnapshot)
    usage: contracts.ContextUsageOutput | None = None
    checklist: tuple[contracts.ChecklistItemOutput, ...] = ()
    tasks: tuple[contracts.TaskOutput, ...] = ()
    tasks_now: int = 0
    pending_inputs: tuple[str, ...] = ()
    checklist_expanded: bool = False
    tasks_expanded: bool = False

    def snapshot(self) -> ConversationViewState:
        cached = getattr(self, "_cached_snapshot", None)
        if cached is not None:
            return cached
        snap = ConversationViewState(
            active_session_id=self.active_session_id,
            busy=self.busy,
            is_draft=self.is_draft,
            title=self.title,
            workspace_name=self.workspace_name,
            workspace_path=self.workspace_path,
            workspace_missing=self.workspace_missing,
            activity=self.activity,
            usage=self.usage,
            checklist=self.checklist,
            tasks=self.tasks,
            tasks_now=self.tasks_now,
            pending_inputs=self.pending_inputs,
            checklist_expanded=self.checklist_expanded,
            tasks_expanded=self.tasks_expanded,
        )
        object.__setattr__(self, "_cached_snapshot", snap)
        return snap


@dataclass
class TranscriptStore(_ObservableSlice):
    """Hot 50 ms streaming transcript slice subscribed to only by TranscriptView."""

    session_id: str = ""
    transcript: Transcript = field(default_factory=lambda: Transcript([]))

    def set_transcript(self, transcript: Transcript, *, session_id: str | None = None) -> bool:
        changed = False
        if session_id is not None and session_id != self.session_id:
            object.__setattr__(self, "session_id", session_id)
            changed = True
        if self.transcript is not transcript:
            object.__setattr__(self, "transcript", transcript)
            changed = True
        if changed:
            self.notify()
        return changed


@dataclass
class ComposerStore(_ObservableSlice):
    """Composer settings and seed state (isolated from autocomplete & streaming)."""

    configured: bool = False
    connection_name: str = ""
    model_name: str = ""
    context_window: int = 300_000
    agent_names: tuple[str, ...] = ()
    agent_name: str = ""
    effort: str = ""
    web_search_enabled: bool = False
    suggestions_open: bool = False
    seed_nonce: int = 0
    seed_text: str = ""

    @property
    def seed(self) -> tuple[int, str]:
        return (self.seed_nonce, self.seed_text)

    def snapshot(self) -> ComposerViewState:
        cached = getattr(self, "_cached_snapshot", None)
        if cached is not None:
            return cached
        snap = ComposerViewState(
            configured=self.configured,
            connection_name=self.connection_name,
            model_name=self.model_name,
            context_window=self.context_window,
            agent_names=self.agent_names,
            agent_name=self.agent_name,
            effort=self.effort,
            web_search_enabled=self.web_search_enabled,
            suggestions_open=self.suggestions_open,
        )
        object.__setattr__(self, "_cached_snapshot", snap)
        return snap


@dataclass
class AutocompleteStore(_ObservableSlice):
    """Composer autocomplete overlay state (isolated from ComposerInput for IME)."""

    suggestions: Suggestions | None = None
    highlight: int = 0
    composer_text: str = ""


@dataclass
class SettingsStore(_ObservableSlice):
    """Settings page projections (lazily refreshed when Settings opens or mutates)."""

    connections: tuple[contracts.ConnectionOutput, ...] = ()
    skills: tuple[contracts.SkillOutput, ...] = ()
    memories: tuple[MemoryRow, ...] = ()
    memory_projects: tuple[str, ...] = ()
    user_skills_path: str = ""
    config_dir: str = ""
    capabilities: contracts.SettingsCapabilitiesOutput | None = None
    mcp_servers: tuple[contracts.McpServerOutput, ...] = ()
    mcp_config_path: str = ""
    permissions: contracts.PermissionsOutput | None = None
    sandbox: contracts.SandboxStatusOutput | None = None
    sandbox_installing: bool = False
    sandbox_install_message: str = ""

    def snapshot(self) -> SettingsViewState:
        cached = getattr(self, "_cached_snapshot", None)
        if cached is not None:
            return cached
        snap = SettingsViewState(
            connections=self.connections,
            skills=self.skills,
            memories=self.memories,
            memory_projects=self.memory_projects,
            user_skills_path=self.user_skills_path,
            config_dir=self.config_dir,
            capabilities=self.capabilities,
            mcp_servers=self.mcp_servers,
            mcp_config_path=self.mcp_config_path,
            permissions=self.permissions,
            sandbox=self.sandbox,
            sandbox_installing=self.sandbox_installing,
            sandbox_install_message=self.sandbox_install_message,
        )
        object.__setattr__(self, "_cached_snapshot", snap)
        return snap


class DesktopStores:
    """Container owning all domain Observable slices for one desktop window."""

    __slots__ = (
        "autocomplete",
        "composer",
        "conversation",
        "settings",
        "shell",
        "theme",
        "transcript",
        "workspace",
    )

    def __init__(
        self,
        *,
        desktop: DesktopConfig,
        core: contracts.RuntimeOutput,
    ) -> None:
        self.shell = ShellStore(sidebar_open=desktop.sidebar_open)
        self.theme = ThemeStore(desktop=desktop, core=core)
        self.workspace = WorkspaceStore()
        self.conversation = ConversationStore()
        self.transcript = TranscriptStore()
        self.composer = ComposerStore()
        self.autocomplete = AutocompleteStore()
        self.settings = SettingsStore()

    @property
    def slices(self) -> tuple[_ObservableSlice, ...]:
        return (
            self.shell,
            self.theme,
            self.workspace,
            self.conversation,
            self.transcript,
            self.composer,
            self.autocomplete,
            self.settings,
        )

    def snapshot(self) -> DesktopState:
        """Assemble an immutable DesktopState snapshot from the current slices."""
        return DesktopState(
            shell=self.shell.snapshot(),
            workspace=self.workspace.snapshot(),
            conversation=self.conversation.snapshot(),
            composer=self.composer.snapshot(),
            settings=self.settings.snapshot(),
            transcript=self.transcript.transcript,
            desktop=self.theme.desktop,
            core=self.theme.core,
            composer_seed=self.composer.seed,
        )

    def subscribe(self, fn: Callable[[Any, str | None], None]) -> Callable[[], None]:
        """Subscribe ``fn`` across all domain slices and return one disposer."""
        disposers = tuple(store.subscribe(fn) for store in self.slices)

        def dispose() -> None:
            for release in disposers:
                release()

        return dispose
