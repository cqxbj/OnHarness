"""Desktop controller composition root: lifecycle, window, and sub-controllers.

``DesktopController`` is a plain coordinator (not an ``ft.Observable`` and not
a Mixin hierarchy). It owns :class:`DesktopStores` (domain-scoped Flet
Observable slices) and composes five strongly typed feature controllers:

- ``sessions`` — session lifecycle, events, streaming, activity, per-session settings
- ``workspace`` — project/workspace lifecycle and tab navigation
- ``settings`` — preferences, settings mutations, and lazy engine projections
- ``dialogs`` — unified modal dialogs and serialization
- ``composer`` — composer input, declarative autocomplete, shortcuts, submission
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import flet as ft
from flet.controls.page import KeyboardEvent

from on_core import Engine, Session, contracts, events

from ..config import MIN_WINDOW_SIZE, DesktopConfig
from ..restore import RestoredSessionOutput
from ..state.desktop_state import DesktopState
from ..state.stores import DesktopStores
from ..state.transcript import Transcript
from ..state.ui_state import (
    ActivitySnapshot,
    MemoryRow,
    Page,
    ProjectItem,
    SettingsPanel,
    Suggestions,
)
from ..ui.theme import build_flet_theme
from .composer_controller import ComposerController
from .dialog_controller import DialogController
from .runtime import ControllerRuntime
from .session_controller import SessionController
from .session_registry import SessionEntry, SessionRegistry
from .settings_controller import SettingsController
from .window import _WindowLifetime, configure_window
from .workspace_controller import WorkspaceController

logger = logging.getLogger(__name__)

_RESIZE_DEBOUNCE_SECONDS = 0.5


class DesktopController:
    """Root desktop controller composing domain stores and feature controllers."""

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
        self.page = page
        self.engine = engine
        self.desktop_path = desktop_path

        self.stores = DesktopStores(desktop=desktop_config, core=engine.config)
        self._registry = SessionRegistry()
        self._lifetime = _WindowLifetime()
        self._runtime = ControllerRuntime(
            page=page,
            engine=engine,
            stores=self.stores,
            registry=self._registry,
            lifetime=self._lifetime,
            desktop_path=desktop_path,
            persist=bool(persist),
            startup_warnings=[warning for warning in startup_warnings if warning],
        )

        # Compose strongly typed feature controllers.
        self.sessions = SessionController(self._runtime)
        self.workspace = WorkspaceController(self._runtime, self.sessions)
        self.settings = SettingsController(
            self._runtime,
            apply_theme_properties=self._apply_theme_properties,
            sync_composer=self.sessions.sync_composer,
        )
        self.dialogs = DialogController(
            self._runtime,
            self.sessions,
            self.workspace,
            open_settings=self.open_settings,
            sync_settings=self.settings.sync_for_current_page,
        )
        self.composer = ComposerController(
            self._runtime,
            self.sessions,
            self.workspace,
            self.dialogs,
            open_settings=self.open_settings,
            close_page=self.close_page,
            toggle_sidebar=self.toggle_sidebar,
        )

        self.sessions.bind_collaborators(
            on_confirm=self.dialogs.confirm_tool,
            on_ask_user=self.dialogs.ask_user,
            on_local_command=self.composer.handle_local_command,
            on_focus_composer=self.composer.focus_composer,
            on_sync_workspace=self.workspace.sync_workspace,
        )
        self.workspace.bind_collaborators(
            is_modal_open=self.dialogs.modal_dialog_open,
            pick_workspace=self.dialogs.pick_workspace,
            close_page=self.close_page,
            clear_suggestions=self.composer.clear_suggestions,
            seed_composer=self.composer.seed_composer,
            focus_composer=self.composer.focus_composer,
        )

        for seq, item in enumerate(reversed(restored), start=1):
            self.sessions.register_entry(
                item.session,
                transcript=item.transcript,
                title=item.title,
                last_active_at=item.last_active_at,
                persisted=True,
                created_seq=seq,
            )

        self._unsubscribe_engine: Callable[[], None] | None = self.engine.subscribe(
            self.settings.on_engine_change
        )
        self._resize_save_task: Any = None

        self._sync_initial_state()

    def _sync_initial_state(self) -> None:
        self.workspace.sync_workspace()
        self.sessions.sync_active_chat()
        self.settings.sync_essential()

    # ── State & observation facade ────────────────────────────────────────

    @property
    def core_config(self) -> contracts.RuntimeOutput:
        return self.engine.config

    @property
    def desktop_config(self) -> DesktopConfig:
        return self.stores.theme.desktop

    @desktop_config.setter
    def desktop_config(self, value: DesktopConfig) -> None:
        self.stores.theme.set_desktop(value)

    @property
    def state(self) -> DesktopState:
        """Current immutable snapshot assembled from the domain Observable slices."""
        return self.stores.snapshot()

    def subscribe(self, fn: Callable[[Any, str | None], None]) -> Callable[[], None]:
        """Subscribe a listener across all domain Observable slices."""
        return self.stores.subscribe(fn)

    def update_shell(self, **changes: Any) -> None:
        self.stores.shell.update(**changes)

    def update_workspace(self, **changes: Any) -> None:
        self.stores.workspace.update(**changes)

    def update_conversation(self, **changes: Any) -> None:
        self.stores.conversation.update(**changes)

    def update_composer(self, **changes: Any) -> None:
        self.stores.composer.update(**changes)

    def update_settings(self, **changes: Any) -> None:
        self.stores.settings.update(**changes)

    def set_transcript(self, transcript: Transcript) -> None:
        self.stores.transcript.set_transcript(transcript)

    def set_preferences(
        self,
        *,
        desktop: DesktopConfig | None = None,
        core: contracts.RuntimeOutput | None = None,
    ) -> None:
        changes: dict[str, Any] = {}
        if desktop is not None:
            changes["desktop"] = desktop
        if core is not None:
            changes["core"] = core
        if changes:
            self.stores.theme.update(**changes)

    def set_composer_seed(self, seed: tuple[int, str]) -> None:
        self.stores.composer.update(seed_nonce=seed[0], seed_text=seed[1])

    def show_toast(self, text: str, *, error: bool = False) -> None:
        self._runtime.show_toast(text, error=error)

    def dismiss_toast(self, toast_id: int | None = None) -> None:
        self._runtime.dismiss_toast(toast_id)

    def run_task(
        self,
        handler: Callable[..., Awaitable[Any]],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Schedule a tracked background coroutine bound to this window's lifetime."""
        return self._runtime.run_task(handler, *args, **kwargs)

    # ── Active session & composer properties ──────────────────────────────

    @property
    def active(self) -> SessionEntry:
        return self._runtime.active

    @property
    def session(self) -> Session:
        return self._runtime.active.session

    @property
    def configured(self) -> bool:
        return self._runtime.configured

    @property
    def composer_input(self) -> ft.TextField | None:
        return self.composer.input_field

    @composer_input.setter
    def composer_input(self, value: ft.TextField | None) -> None:
        self.composer.bind_input(value)

    # ── Window & app lifecycle ────────────────────────────────────────────

    async def mount(self) -> None:
        """Configure the page, start engine if needed, and bind restored sessions."""
        self._configure_page()
        self.page.on_keyboard_event = self.composer.on_keyboard
        # Deliver initial window props before page.render() enters components mode.
        self.page.update()
        await self._center_window()

        if self.engine.status().state != contracts.EngineState.RUNNING:
            self._runtime.startup_warnings.extend(
                await self.engine.start(include_sandbox_warning=False)
            )

        for session_id, entry in list(self._registry.entries.items()):
            try:
                await self.sessions.start_session(entry)
            except Exception as exc:  # noqa: BLE001 - keep other sessions usable
                self._runtime.startup_warnings.append(
                    f"Could not restore session {session_id}: {type(exc).__name__}: {exc}"
                )
                self._registry.entries.pop(session_id, None)
                await self.sessions.close_quietly(entry.session)

        self.dialogs.attach_file_picker()
        self.workspace.sync_workspace()
        self.sessions.sync_active_chat()
        self.settings.sync_all()

    def after_bind(self) -> None:
        """First-render follow-up: focus composer and auto-install Windows MXC."""
        sb = self.engine.status().sandbox
        if not sb.enabled and sb.installable and not self.stores.settings.sandbox_installing:
            self._runtime.run_task(self.settings.install_sandbox)
        if self.configured and self._runtime.active_entry() is not None:
            self._runtime.run_task(self.composer.focus_composer)

    def _configure_page(self) -> None:
        self.page.title = "OnHarness"
        self._apply_theme_properties()
        self.page.padding = 0
        self.page.spacing = 0
        configure_window(self.page, self.desktop_config)
        self.page.window.on_event = self._on_window_event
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
        palette = self._runtime.palette()
        self.page.theme_mode = ft.ThemeMode.LIGHT
        self.page.theme = build_flet_theme(palette)
        self.page.bgcolor = palette.sidebar
        if self.page.window is not None and sys.platform != "win32":
            # On Windows, Flet's window_manager plugin applies window.bgcolor via
            # DWM composition attributes that paint over the native title bar and
            # hide the title text and min/max/close buttons until hovered
            # (leanflutter/window_manager#576). page.bgcolor already covers the
            # Flutter surface.
            self.page.window.bgcolor = palette.sidebar

    def open_settings(self, *, panel: SettingsPanel | str = "") -> None:
        if self._closing:
            return
        self.composer.clear_suggestions()
        self.stores.shell.update(page=Page.SETTINGS, settings_panel=panel)
        self.stores.conversation.update(checklist_expanded=False, tasks_expanded=False)
        self.settings.sync_all(force_memories=True)

    def close_page(self) -> None:
        if self.stores.shell.page == Page.CHAT:
            return
        self.stores.shell.update(page=Page.CHAT, settings_panel="")
        self.workspace.sync_workspace()
        self.sessions.sync_active_chat()
        self.settings.sync_essential()
        if not self.configured or self._runtime.active_entry() is None:
            return
        self._runtime.run_task(self.composer.focus_composer)

    def toggle_sidebar(self) -> None:
        """Collapse or expand the navigation sidebar and persist the preference."""
        if self._closing:
            return
        next_open = not self.stores.shell.sidebar_open
        self.stores.shell.update(sidebar_open=next_open)
        self.settings.save_sidebar_open(next_open)

    def _schedule_window_size_save(self) -> None:
        if (
            self._closing
            or not self._runtime.persist
            or self.stores.shell.window_fullscreen
            or bool(getattr(self.page.window, "maximized", False))
            or bool(getattr(self.page.window, "minimized", False))
        ):
            return
        raw_w = getattr(self.page.window, "width", None) or getattr(self.page, "width", None)
        raw_h = getattr(self.page.window, "height", None) or getattr(self.page, "height", None)
        if not isinstance(raw_w, (int, float)) or not isinstance(raw_h, (int, float)):
            return
        width, height = int(raw_w), int(raw_h)
        if width < MIN_WINDOW_SIZE or height < MIN_WINDOW_SIZE:
            return
        if self._resize_save_task is not None and hasattr(self._resize_save_task, "done"):
            if not self._resize_save_task.done():
                self._resize_save_task.cancel()

        async def _debounced_save() -> None:
            await asyncio.sleep(_RESIZE_DEBOUNCE_SECONDS)
            if (
                not self._closing
                and not self.stores.shell.window_fullscreen
                and not bool(getattr(self.page.window, "maximized", False))
                and not bool(getattr(self.page.window, "minimized", False))
            ):
                self.settings.save_window_size(width, height)

        self._resize_save_task = self._runtime.run_task(_debounced_save)

    def _begin_shutdown(self) -> None:
        if not self._lifetime.begin_closing():
            return
        self.dialogs.notify_active_change()
        self.page.run_task(self._shutdown)

    def quit(self) -> None:
        self._begin_shutdown()

    async def shutdown(self) -> None:
        await self._shutdown()

    def _on_window_event(self, event: ft.WindowEvent) -> None:
        if event.type == ft.WindowEventType.ENTER_FULL_SCREEN:
            self.stores.shell.update(window_fullscreen=True)
            return
        if event.type == ft.WindowEventType.LEAVE_FULL_SCREEN:
            self.stores.shell.update(window_fullscreen=False)
            return
        if event.type == ft.WindowEventType.RESIZED:
            self._schedule_window_size_save()
            return
        if event.type != ft.WindowEventType.CLOSE:
            return
        self._begin_shutdown()

    async def _shutdown(self) -> None:
        if not self._lifetime.begin_shutdown():
            return
        self._lifetime.begin_closing()
        self.sessions.stop_ticker()
        if self._unsubscribe_engine is not None:
            try:
                self._unsubscribe_engine()
            except Exception:  # noqa: BLE001 - best-effort unsubscribe
                pass
            self._unsubscribe_engine = None
        self.dialogs.notify_active_change()
        self._runtime.tasks.cancel_all()
        self.sessions.close_all_streams()
        try:
            for entry in list(self._registry.entries.values()):
                await self.sessions.cancel_task(entry)
            for entry in list(self._registry.entries.values()):
                self.sessions.save_entry(entry)
        finally:
            try:
                await asyncio.wait_for(self.engine.shutdown(), timeout=5.0)
            except BaseException:  # noqa: BLE001 - best-effort cleanup
                pass
            try:
                self.page.window.prevent_close = False
            except BaseException:  # noqa: BLE001 - the window may already be gone
                pass
            try:
                await asyncio.wait_for(self.page.window.destroy(), timeout=3.0)
            except BaseException:  # noqa: BLE001 - the client may be gone
                pass

    # ── Public feature facade (delegates to composed controllers) ─────────

    async def new_chat(self, workspace: str | Path | None = None) -> None:
        await self.workspace.new_chat(workspace)

    def switch_session(self, session_id: str) -> None:
        self.workspace.switch_session(session_id)

    def open_project_folder(self, path: str | Path) -> None:
        self.workspace.open_project_folder(path)

    async def remove_project(self, path: str | Path) -> None:
        await self.workspace.remove_project(path)

    def delete_active_session(self) -> None:
        self.workspace.delete_active_session()

    def request_close_session(self, session_id: str) -> None:
        self.workspace.request_close_session(session_id)

    def submit_current(self) -> None:
        self.composer.submit_current()

    async def send_current(self) -> None:
        await self.composer.send_current()

    def fill_composer(self, prompt: str) -> None:
        self.composer.fill_composer(prompt)

    def on_composer_change(self, text: str) -> None:
        self.composer.on_composer_change(text)

    def pick_suggestion(self, value: str) -> None:
        self.composer.pick_suggestion(value)

    async def compact_current(self) -> None:
        await self.sessions.compact_current()

    def set_agent(self, name: str) -> None:
        self.sessions.set_agent(name)

    def set_reasoning_effort(self, effort: str) -> None:
        self.sessions.set_reasoning_effort(effort)

    def set_web_search(self, enabled: bool) -> None:
        self.sessions.set_web_search(enabled)

    def set_session_connection(
        self,
        name: str,
        *,
        model: str | None = None,
        context_window: int | None = None,
    ) -> None:
        self.sessions.set_session_connection(name, model=model, context_window=context_window)

    def cancel_current(self) -> None:
        self.sessions.cancel_current()

    def toggle_checklist(self) -> None:
        self.sessions.toggle_checklist()

    def close_checklist(self) -> None:
        self.sessions.close_checklist()

    def toggle_tasks(self) -> None:
        self.sessions.toggle_tasks()

    def close_tasks(self) -> None:
        self.sessions.close_tasks()

    def request_open_link(self, url: str) -> None:
        self.dialogs.request_open_link(url)

    def request_remove_project(self, path: str | Path) -> None:
        self.dialogs.request_remove_project(path)

    async def pick_workspace(self) -> None:
        await self.dialogs.pick_workspace()

    async def create_workspace(self, parent: str | Path, name: str) -> Path:
        return await self.dialogs.create_workspace(parent, name)

    def open_new_project_dialog(self) -> None:
        self.dialogs.open_new_project_dialog()

    def open_model_picker(self) -> None:
        self.dialogs.open_model_picker()

    def open_default_model_picker(self, connection_name: str) -> None:
        self.dialogs.open_default_model_picker(connection_name)

    async def confirm_tool(
        self,
        entry: SessionEntry,
        name: str,
        args: dict[str, object],
    ) -> str:
        return await self.dialogs.confirm_tool(entry, name, args)

    async def ask_user(
        self,
        entry: SessionEntry,
        request: contracts.AskUserRequest,
    ) -> contracts.AskUserResponse:
        return await self.dialogs.ask_user(entry, request)

    def save_appearance(self, desktop: DesktopConfig) -> None:
        self.settings.save_appearance(desktop)

    def save_chat_options(self, desktop: DesktopConfig) -> None:
        self.settings.save_chat_options(desktop)

    def save_context(self, changes: Mapping[str, object]) -> None:
        self.settings.save_context(changes)

    def save_memory(
        self,
        memory: contracts.MemoryInput | contracts.MemoryUpdateInput | Mapping[str, object],
        memory_id: str | None = None,
    ) -> tuple[str, bool]:
        return self.settings.save_memory(memory, memory_id=memory_id)

    def delete_memory(self, memory_id: str) -> tuple[str, bool]:
        return self.settings.delete_memory(memory_id)

    def refresh_memories(self) -> tuple[str, bool]:
        return self.settings.refresh_memories()

    def save_connection(
        self,
        connection: contracts.ConnectionInput | Mapping[str, object],
        existing_name: str | None = None,
        set_default: bool = False,
    ) -> tuple[str, bool]:
        return self.settings.save_connection(
            connection,
            existing_name=existing_name,
            set_default=set_default,
        )

    async def list_connection_models(
        self,
        connection_name: str,
        force: bool = False,
    ) -> tuple[contracts.ModelOptionOutput, ...]:
        return await self.settings.list_connection_models(connection_name, force=force)

    def delete_connection(self, connection_name: str) -> tuple[str, bool]:
        return self.settings.delete_connection(connection_name)

    def set_default_connection(self, connection_name: str) -> tuple[str, bool]:
        return self.settings.set_default_connection(connection_name)

    def open_config_folder(self) -> None:
        self.settings.open_config_folder()

    def open_skills_folder(self) -> None:
        self.settings.open_skills_folder()

    def refresh_skills(self) -> tuple[str, bool]:
        return self.settings.refresh_skills()

    async def save_mcp_server(
        self,
        server: contracts.McpServerInput | Mapping[str, object],
        existing_name: str | None = None,
    ) -> tuple[str, bool]:
        return await self.settings.save_mcp_server(server, existing_name=existing_name)

    async def set_mcp_server_enabled(self, server_name: str, enabled: bool) -> tuple[str, bool]:
        return await self.settings.set_mcp_server_enabled(server_name, enabled)

    async def delete_mcp_server(self, server_name: str) -> tuple[str, bool]:
        return await self.settings.delete_mcp_server(server_name)

    async def reload_mcp(self) -> tuple[str, bool]:
        return await self.settings.reload_mcp()

    def save_permissions(
        self,
        shell_rules: contracts.ShellRules | Mapping[str, Sequence[str]],
    ) -> tuple[str, bool]:
        return self.settings.save_permissions(shell_rules)

    def reset_permissions(self) -> tuple[str, bool]:
        return self.settings.reset_permissions()

    def reload_permissions(self) -> tuple[str, bool]:
        return self.settings.reload_permissions()

    def preview_shell_permission(
        self,
        shell_command: str,
        shell_rules: Mapping[str, Sequence[str]] | None = None,
    ) -> contracts.ShellPermissionPreviewOutput:
        return self.settings.preview_shell_permission(shell_command, shell_rules=shell_rules)

    def validate_shell_permission_rule(
        self, action: str, pattern: str
    ) -> contracts.RuleValidationOutput:
        return self.settings.validate_shell_permission_rule(action, pattern)

    async def install_sandbox(
        self,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[str, bool]:
        return await self.settings.install_sandbox(on_progress=on_progress)

    # ── Internal/test compatibility bridges ───────────────────────────────

    @property
    def _closing(self) -> bool:
        return self._lifetime.closing

    @_closing.setter
    def _closing(self, value: bool) -> None:
        self._lifetime.set_closing(value)

    @property
    def _persist(self) -> bool:
        return self._runtime.persist

    @property
    def _startup_warnings(self) -> list[str]:
        return self._runtime.startup_warnings

    @property
    def _entries(self) -> dict[str, SessionEntry]:
        return self._registry.entries

    @property
    def _active_id(self) -> str:
        return self._runtime.active_id

    @_active_id.setter
    def _active_id(self, value: str) -> None:
        self._runtime.set_active_id(value)

    @property
    def _page(self) -> Page:
        return self.stores.shell.page

    @_page.setter
    def _page(self, value: Page) -> None:
        self.stores.shell.update(page=value)

    @property
    def _settings_panel(self) -> SettingsPanel | str:
        return self.stores.shell.settings_panel

    @_settings_panel.setter
    def _settings_panel(self, value: SettingsPanel | str) -> None:
        self.stores.shell.update(settings_panel=value)

    @property
    def _picker(self) -> ft.FilePicker | None:
        return self.dialogs.picker

    @_picker.setter
    def _picker(self, value: ft.FilePicker | None) -> None:
        self.dialogs.picker = value

    @property
    def _suggestions(self) -> Suggestions | None:
        return self.stores.autocomplete.suggestions

    @property
    def _composer_text(self) -> str:
        return self.stores.autocomplete.composer_text

    @property
    def _sandbox_installing(self) -> bool:
        return self.stores.settings.sandbox_installing

    @property
    def _sandbox_install_message(self) -> str:
        return self.stores.settings.sandbox_install_message

    @property
    def _memory_cache_dirty(self) -> bool:
        return self.settings._memory_cache_dirty  # noqa: SLF001

    def _refresh(self) -> None:
        if self.engine.status().state == contracts.EngineState.TERMINATED:
            return
        self.workspace.sync_workspace()
        self.sessions.sync_active_chat()
        self.settings.sync_for_current_page()

    def _snapshot(self) -> DesktopState:
        if self.engine.status().state != contracts.EngineState.TERMINATED:
            self.workspace.sync_workspace()
            self.sessions.sync_active_chat()
            self.settings.sync_all()
        return self.stores.snapshot()

    def _cancel_current(self) -> None:
        self.sessions.cancel_current()

    def _save_entry(self, entry: SessionEntry) -> None:
        self.sessions.save_entry(entry)

    def _activity_snapshot(self, entry: SessionEntry) -> ActivitySnapshot:
        return self.sessions.activity_snapshot(entry)

    def _on_event(self, entry: SessionEntry, event: events.SessionEvent) -> None:
        self.sessions.on_event(entry, event)

    def _on_keyboard(self, event: KeyboardEvent) -> None:
        self.composer.on_keyboard(event)

    def _compute_suggestions(self, text: str) -> Suggestions | None:
        return self.composer.compute_suggestions(text)

    async def _handle_local_command(self, entry: SessionEntry, text: str) -> bool:
        return await self.composer.handle_local_command(entry, text)

    async def _open_session(self, workspace: Path) -> bool:
        return await self.workspace.open_session(workspace)

    async def _close_session(self, session_id: str) -> None:
        await self.workspace.close_session(session_id)

    async def _remove_session_entry(self, session_id: str, entry: SessionEntry) -> None:
        await self.workspace.remove_session_entry(session_id, entry)

    async def _discard_drafts(self, *, keep: str = "") -> None:
        await self.workspace.discard_drafts(keep=keep)

    async def _activate_workspace(self, workspace: Path) -> None:
        await self.workspace.activate_workspace(workspace)

    async def _confirm_workspace_access(self, workspace: Path) -> bool:
        return await self.dialogs.confirm_workspace_access(workspace)

    def _modal_dialog_open(self) -> bool:
        return self.dialogs.modal_dialog_open()

    def _memories_snapshot(
        self,
        active_ws_key: str,
        projects: Sequence[ProjectItem],
    ) -> tuple[tuple[MemoryRow, ...], tuple[str, ...]]:
        return self.settings.memories_snapshot(active_ws_key, projects)

    async def _run_mcp_action(
        self,
        action: Callable[[], Awaitable[tuple[str, ...]]],
        success_text: str,
    ) -> tuple[str, bool]:
        return await self.settings.run_mcp_action(action, success_text)
