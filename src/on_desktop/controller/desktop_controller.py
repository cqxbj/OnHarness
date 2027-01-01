"""Desktop controller composition root: lifecycle, window, and state publishing.

The controller owns the immutable :class:`DesktopState` snapshot and is itself a
Flet ``Observable``; passing the controller to ``App`` lets Flet auto-subscribe
the root component and schedule re-renders on :meth:`notify`. Feature
responsibilities are split across cohesive controller mixins in this package.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import flet as ft

from on_core import Engine, contracts

from ..config import DesktopConfig
from ..formatting import (
    format_workspace,
)
from ..restore import RestoredSessionOutput
from ..state.desktop_state import DesktopState
from ..state.transcript import (
    Transcript,
)
from ..state.ui_state import (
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
    WorkspaceViewState,
)
from ..ui.theme import (
    Palette,
    build_flet_theme,
    normalize_font_size,
    resolve_palette,
)
from .composer_controller import ComposerControllerMixin
from .dialog_controller import DialogControllerMixin
from .session_controller import SessionControllerMixin
from .session_registry import SessionRegistry
from .settings_controller import SettingsControllerMixin
from .window import (
    _ActivityTicker,
    _WindowLifetime,
    configure_window,
)
from .workspace_controller import WorkspaceControllerMixin

logger = logging.getLogger(__name__)


class DesktopController(
    SessionControllerMixin,
    WorkspaceControllerMixin,
    SettingsControllerMixin,
    DialogControllerMixin,
    ComposerControllerMixin,
    ft.Observable,
):
    """Root desktop controller composing feature mixins over one observable state."""

    def __init__(
        self,
        page: ft.Page,
        engine: Engine,
        desktop_config: DesktopConfig,
        desktop_path: Path,
        *,
        restored: Sequence[RestoredSessionOutput] = (),
        startup_warnings: Sequence[str] = (),
        persist: bool = True,
    ) -> None:
        """Seed from restored entries; mount() shows the welcome screen until a project opens."""
        self.page = page
        self.engine = engine
        self._registry = SessionRegistry()
        self._active_waiters: list[asyncio.Future[None]] = []
        self._next_created_seq = 1
        for seq, item in enumerate(reversed(restored), start=1):
            # Restored items arrive newest-created first; assign higher seq to newer ones.
            self._next_created_seq = seq + 1
            self._register_entry(
                item.session,
                transcript=item.transcript,
                title=item.title,
                last_active_at=item.last_active_at,
                persisted=True,
                created_seq=seq,
            )
        self.desktop_config = desktop_config
        self.desktop_path = desktop_path
        self.composer_input: ft.TextField | None = None
        self._persist = bool(persist)
        self._startup_warnings: list[str] = [warning for warning in startup_warnings if warning]

        # Window/application lifecycle: closing is one-way once shutdown starts.
        self._lifetime = _WindowLifetime()
        self._page: Page = Page.CHAT
        self._settings_panel: SettingsPanel | str = ""
        self._sidebar_open = False
        self._fullscreen = False
        self._sandbox_installing = False
        self._sandbox_install_message = ""
        self._activity_ticker = _ActivityTicker(
            self.page,
            should_run=lambda: (
                not self._closing and (self._any_entry_busy() or self._any_entry_has_tasks())
            ),
            tick=self._tick_activity,
        )
        self._picker: ft.FilePicker | None = None
        # Serialize window-level modal dialogs (confirm_tool / ask_user) so
        # concurrent sessions cannot stack modals and pop the wrong dialog.
        # Session-bound dialogs only show for the active session; switching is
        # blocked while any modal dialog is open.
        self._modal_lock = asyncio.Lock()
        self._open_modal_count = 0
        self._memory_cache_dirty = True
        self._cached_memories: tuple[MemoryRow, ...] = ()
        self._cached_memory_projects: tuple[str, ...] = ()
        self._unsubscribe_engine = self.engine.subscribe(self._on_engine_change)

        self._suggestions: Suggestions | None = None
        self._suggestions_open = False
        self._composer_text = ""
        self._dropdown: ft.Control | None = None
        self._highlight = 0

        self._state = DesktopState(
            shell=ShellState(),
            workspace=WorkspaceViewState(),
            conversation=ConversationViewState(),
            composer=ComposerViewState(),
            settings=SettingsViewState(),
            transcript=Transcript([]),
            desktop=desktop_config,
            core=self.core_config,
        )
        self._refresh()

    @property
    def core_config(self) -> contracts.RuntimeOutput:
        return self.engine.config

    @property
    def state(self) -> DesktopState:
        """Current immutable snapshot; Flet observes controller notifications."""
        return self._state

    def _publish_state(self, state: DesktopState) -> None:
        self._state = state
        self.notify()

    def _update_state_slice(self, field: str, changes: dict[str, Any]) -> None:
        if not changes:
            return
        current = self._state
        existing = getattr(current, field)
        updated = replace(existing, **changes)
        if updated == existing:
            return
        self._publish_state(replace(current, **{field: updated}))

    def update_shell(self, **changes: Any) -> None:
        self._update_state_slice("shell", changes)

    def update_workspace(self, **changes: Any) -> None:
        self._update_state_slice("workspace", changes)

    def update_conversation(self, **changes: Any) -> None:
        self._update_state_slice("conversation", changes)

    def update_composer(self, **changes: Any) -> None:
        self._update_state_slice("composer", changes)

    def update_settings(self, **changes: Any) -> None:
        self._update_state_slice("settings", changes)

    def set_transcript(self, transcript: Transcript) -> None:
        if self._state.transcript is transcript:
            return
        self._publish_state(replace(self._state, transcript=transcript))

    def set_preferences(
        self,
        *,
        desktop: DesktopConfig | None = None,
        core: contracts.RuntimeOutput | None = None,
    ) -> None:
        changes: dict[str, Any] = {}
        if desktop is not None and desktop != self._state.desktop:
            changes["desktop"] = desktop
        if core is not None and core != self._state.core:
            changes["core"] = core
        if changes:
            self._publish_state(replace(self._state, **changes))

    def set_composer_seed(self, seed: tuple[int, str]) -> None:
        if seed == self._state.composer_seed:
            return
        self._publish_state(replace(self._state, composer_seed=seed))

    @property
    def _closing(self) -> bool:
        """Whether window shutdown has started."""
        return self._lifetime.closing

    @_closing.setter
    def _closing(self, value: bool) -> None:
        self._lifetime.set_closing(value)

    def _palette(self) -> Palette:
        return resolve_palette(
            font_size=normalize_font_size(self.desktop_config.font_size),
        )

    def _snapshot(self) -> DesktopState:
        entry = self._entries.get(self._active_id)
        view = entry.session.snapshot() if entry is not None else None
        workspace = Path(view.workspace) if view is not None else None
        active_ws_key = view.workspace if view is not None else ""
        tabs: list[SessionTab] = []
        sessions_by_key: dict[str, list[SessionTab]] = {}
        for item in self._entries.values():
            # Uncommitted blank drafts live in the main area only and do not
            # appear in the sidebar until the user sends a message. Entries
            # being removed also disappear immediately.
            if item.draft or item.closing:
                continue
            item_view = item.session.snapshot()
            item_workspace = Path(item_view.workspace)
            item_key = item_view.workspace
            item_status = item.session.status()
            tab = SessionTab(
                id=item.session.session_id,
                title=item.title or "New conversation",
                workspace_name=item_workspace.name or str(item_workspace),
                workspace_path=format_workspace(item_workspace),
                active=item is entry,
                busy=item.busy,
                unseen=item.unseen,
                last_active_at=item.last_active_at,
                workspace_missing=not item_status.workspace_available,
            )
            tabs.append(tab)
            sessions_by_key.setdefault(item_key, []).append(tab)
        projects: list[ProjectItem] = []
        project_entries: list[tuple[str, bool]] = [
            (project.path, project.exists) for project in self.engine.projects()
        ]
        known_project_keys = {key for key, _exists in project_entries}
        # Keep live conversations visible even when their project could not be
        # registered in the store (for example a corrupt project manifest).
        for key in sessions_by_key:
            if key not in known_project_keys:
                project_entries.append((key, Path(key).is_dir()))
                known_project_keys.add(key)
        for key, exists in project_entries:
            ws_path = Path(key)
            proj_tabs = tuple(
                sorted(
                    sessions_by_key.get(key, ()),
                    key=lambda tab: (-self._entries[tab.id].created_seq, tab.id),
                )
            )
            projects.append(
                ProjectItem(
                    name=ws_path.name or key,
                    path=format_workspace(ws_path),
                    raw_path=key,
                    active=(
                        any(t.active for t in proj_tabs)
                        or (bool(active_ws_key) and key == active_ws_key)
                    ),
                    exists=exists,
                    sessions=proj_tabs,
                )
            )
        perms = self.engine.permissions()
        perms = replace(perms, path=format_workspace(perms.path))
        memories, memory_projects = self._memories_snapshot(active_ws_key, projects)
        connections = self.engine.connections()
        shell = ShellState(
            page=self._page,
            settings_panel=self._settings_panel,
            sidebar_open=self._sidebar_open,
            window_fullscreen=self._fullscreen,
        )
        workspace_state = WorkspaceViewState(
            projects=tuple(projects),
            sessions=tuple(tabs),
            sessions_busy=self._any_entry_busy(),
        )
        settings_state = SettingsViewState(
            connections=connections,
            skills=self.engine.skills(workspace),
            memories=memories,
            memory_projects=memory_projects,
            user_skills_path=format_workspace(self.engine.skills_dir),
            config_dir=format_workspace(self.engine.config_dir),
            capabilities=self.engine.settings_capabilities(),
            mcp_servers=self.engine.mcp_servers(),
            mcp_config_path=format_workspace(self.engine.mcp_config_path),
            permissions=perms,
            sandbox=self.engine.status().sandbox,
            sandbox_installing=self._sandbox_installing,
            sandbox_install_message=self._sandbox_install_message,
        )
        if entry is None or view is None or workspace is None:
            default_conn = next(
                (item for item in connections if item.is_default),
                connections[0] if connections else None,
            )
            conversation = ConversationViewState(
                is_draft=bool(projects),
                title="OnHarness" if not projects else "New conversation",
            )
            composer = ComposerViewState(
                configured=self.configured,
                connection_name=default_conn.name if default_conn is not None else "",
                model_name=default_conn.default_model if default_conn is not None else "",
                context_window=(
                    default_conn.default_context_window if default_conn is not None else 300_000
                ),
                suggestions_open=self._suggestions_open,
            )
            transcript = Transcript([])
        else:
            active_status = entry.session.status()
            conversation = ConversationViewState(
                active_session_id=self._active_id,
                busy=entry.busy,
                is_draft=entry.draft,
                title=entry.title or "New conversation",
                workspace_name=workspace.name or str(workspace),
                workspace_path=format_workspace(workspace),
                workspace_missing=not active_status.workspace_available,
                activity=self._activity_snapshot(entry),
                # Hide usage until the conversation starts: before the first
                # message there is no real usage, only the system-prompt estimate.
                usage=(entry.session.context_usage() if entry.title is not None else None),
                checklist=view.checklist,
                tasks=view.tasks,
                tasks_now=int(time.time()),
                pending_inputs=active_status.pending_inputs,
            )
            composer = ComposerViewState(
                configured=self.configured,
                connection_name=view.connection_name,
                model_name=view.model,
                context_window=entry.session.context_usage().context_window,
                agent_names=view.agent_names,
                agent_name=view.agent_name,
                effort=view.reasoning_effort,
                web_search_enabled=view.web_search_enabled,
                suggestions_open=self._suggestions_open,
            )
            transcript = entry.transcript
        return DesktopState(
            shell=shell,
            workspace=workspace_state,
            conversation=conversation,
            composer=composer,
            settings=settings_state,
            transcript=transcript,
            desktop=self.desktop_config,
            core=self.core_config,
            composer_seed=self.state.composer_seed,
        )

    def after_bind(self) -> None:
        """First-render follow-up: focus composer and auto-install Windows MXC."""
        sb = self.engine.status().sandbox
        if not sb.enabled and sb.installable and not self._sandbox_installing:
            self.page.run_task(self.install_sandbox)
        if self.configured and self._active_id in self._entries:
            self.page.run_task(self._focus_composer)

    def _push_live_progress(self, **changes: object) -> None:
        """Publish chat activity/usage only while the chat page is visible."""
        if self._page == Page.CHAT:
            self.update_conversation(**changes)

    def _refresh(self) -> None:
        if self.engine.status().state == contracts.EngineState.TERMINATED:
            return
        self._publish_state(self._snapshot())

    async def mount(self) -> None:
        """Configure the page; bind and start loaded sessions, or open one."""
        self._configure_page()
        # Page-level key events drive the autocomplete highlight (Arrow Up/Down).
        self.page.on_keyboard_event = self._on_keyboard
        # Deliver window props with an imperative-mode page patch, exactly
        # like the old page.add() flow did. Once page.render() switches the
        # session into components mode, window patches no longer reach the
        # client, so this must happen before render.
        self.page.update()
        await self._center_window()

        self._startup_warnings.extend(await self.engine.start(include_sandbox_warning=False))

        for session_id, entry in list(self._entries.items()):
            try:
                await self._start_session(entry)
            except Exception as exc:  # noqa: BLE001 - keep other sessions usable
                self._startup_warnings.append(
                    f"Could not restore session {session_id}: {type(exc).__name__}: {exc}"
                )
                self._entries.pop(session_id, None)
                await self._close_quietly(entry.session)

        # Stay project-less on every launch: restored conversations remain in
        # the sidebar, and no default project or draft session is created until
        # the user picks one.
        self._picker = ft.FilePicker()
        self.page.services.append(self._picker)
        self._refresh()

    def _configure_page(self) -> None:
        self.page.title = "OnHarness"
        self._apply_theme_properties()
        self.page.padding = 0
        self.page.spacing = 0
        configure_window(self.page, self.desktop_config)
        self.page.window.on_event = self._on_window_event
        # Arm close interception only now that the handler owns shutdown.
        self.page.window.prevent_close = True

    async def _center_window(self) -> None:
        center = getattr(self.page.window, "center", None)
        if not callable(center):
            return
        try:
            coro = center()
            if inspect.isawaitable(coro):
                await asyncio.wait_for(coro, timeout=1.0)
        except Exception:  # noqa: BLE001 - best-effort window positioning
            pass

    def _apply_theme_properties(self) -> None:
        palette = self._palette()
        self.page.theme_mode = ft.ThemeMode.LIGHT
        self.page.theme = build_flet_theme(palette)
        self.page.bgcolor = palette.sidebar
        if self.page.window is not None:
            self.page.window.bgcolor = palette.sidebar

    def open_settings(self, *, panel: str = "") -> None:
        if self._closing:
            return
        self._page = Page.SETTINGS
        if self._suggestions is not None:
            self._suggestions = None
            self._render_dropdown()
        self._settings_panel = panel
        self._invalidate_memory_cache()
        self._refresh()

    def close_page(self) -> None:
        if self._page == Page.CHAT:
            return
        self._page = Page.CHAT
        self._settings_panel = ""
        self._refresh()
        if not self.configured or self._active_id not in self._entries:
            return
        self.page.run_task(self._focus_composer)

    def toggle_sidebar(self) -> None:
        """Collapse or expand the navigation sidebar."""
        if self._closing:
            return
        self._sidebar_open = not self._sidebar_open
        self.update_shell(sidebar_open=self._sidebar_open)
        if self._suggestions is not None and self._suggestions.items:
            self._render_dropdown()

    def _begin_shutdown(self) -> None:
        """Enter CLOSING once and schedule the single shutdown task."""
        if not self._lifetime.begin_closing():
            return
        self.page.run_task(self._shutdown)

    def quit(self) -> None:
        self._begin_shutdown()

    async def shutdown(self) -> None:
        """Close sessions, save stable state, release the engine, and destroy the window."""
        await self._shutdown()

    def _on_window_event(self, event: ft.WindowEvent) -> None:
        if event.type == ft.WindowEventType.ENTER_FULL_SCREEN:
            self._fullscreen = True
            self.update_shell(window_fullscreen=True)
            return
        if event.type == ft.WindowEventType.LEAVE_FULL_SCREEN:
            self._fullscreen = False
            self.update_shell(window_fullscreen=False)
            return
        if event.type != ft.WindowEventType.CLOSE:
            return
        self._begin_shutdown()

    async def _shutdown(self) -> None:
        if not self._lifetime.begin_shutdown():
            return
        self._activity_ticker.stop()
        try:
            for entry in list(self._entries.values()):
                await self._cancel_task(entry)
            # Every turn's finally already saved its entry; save once more so
            # a cancellation that raced the save still leaves stable state.
            for entry in list(self._entries.values()):
                self._save_entry(entry)
        finally:
            # Always release engine sessions, provider clients, and MCP
            # transports even if cancellation/save failed.
            try:
                await self.engine.shutdown()
            except BaseException:  # noqa: BLE001 - best-effort cleanup
                pass
            try:
                await self.page.window.destroy()
            except BaseException:  # noqa: BLE001 - the client may be gone
                pass
