"""DesktopHost: the imperative lifecycle owner (the desktop controller).

One page owns several Sessions (one active at a time). The host owns creation,
switching, closing,
config persistence, the approval dialog, the file picker, and window events --
page-level services orthogonal to the render tree, so they stay imperative.

All view refreshes flow through here: ``_push``/``_refresh`` call ``set_ui`` and
``_event``/``_text`` call ``set_transcript`` (via TranscriptStream). The setters
are registered once by ``App`` after the first render; session events from the
core flow through the host into state. Nothing calls ``page.update`` on tree
controls.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from enum import StrEnum
from pathlib import Path
from typing import Any

import flet as ft
from flet.controls.page import KeyboardEvent, TaskFuture

from on_core import (
    Engine,
    Session,
    contracts,
    events,
)

from .config import DesktopConfig, save_desktop_config
from .formatting import (
    format_workspace,
    partial_tool_path,
    title_from_text,
    tool_target,
)
from .restore import RestoredSessionOutput
from .session_registry import SessionEntry, SessionPhase, SessionRegistry
from .state.transcript import (
    StreamKind,
    Transcript,
    TranscriptStream,
    add_note,
    add_tool,
    add_user,
    end_turn,
    set_tool_result,
)
from .state.transcript_codec import encode_transcript
from .state.ui_state import (
    ActivityPhase,
    ActivitySnapshot,
    MemoryRow,
    Page,
    ProjectItem,
    SessionTab,
    SettingsPanel,
    Suggestion,
    SuggestionMode,
    Suggestions,
    UiState,
)
from .ui.dialogs import (
    DialogSlot,
    build_approval_dialog,
    build_ask_user_dialog,
    build_link_confirm_dialog,
    build_new_project_dialog,
    build_remove_project_dialog,
    build_workspace_confirm_dialog,
)
from .ui.dropdown import build_autocomplete_dropdown
from .ui.model_picker import build_model_picker_dialog
from .ui.theme import (
    Palette,
    build_flet_theme,
    normalize_font_size,
    resolve_palette,
)

logger = logging.getLogger(__name__)

_CLEAR_CONVERSATION_COMMAND = "/clear"
_DELETE_SESSION_COMMAND = "/delete-session"
_HOST_COMMANDS = (
    contracts.CommandOutput(
        name="delete-session",
        path="delete-session",
        description="Delete this session and its saved record",
        executable=True,
        children=(),
    ),
)


def _resolve_new_project_dir(parent: str | Path, name: str) -> Path:
    """Validate and resolve a new project folder path without creating it."""
    folder_name = name.strip()
    if not folder_name:
        raise ValueError("Enter a project name.")
    if folder_name in {".", ".."} or "/" in folder_name or "\\" in folder_name:
        raise ValueError("Use a single folder name without path separators.")
    parent_dir = Path(parent).expanduser()
    if not parent_dir.is_dir():
        raise ValueError("Choose an existing parent folder.")
    target = parent_dir / folder_name
    if target.exists():
        raise ValueError(f"'{folder_name}' already exists in this folder.")
    return target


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
    ``window.on_event`` is installed (see ``DesktopHost._configure_page``), so a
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


class DesktopHost:
    """Imperative lifecycle owner; one page owns several conversations."""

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
                not self._closing
                and (self._any_entry_busy() or self._any_entry_has_tasks())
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

        # Setters registered by App once, after the first render.
        self._set_ui: Callable | None = None
        self._set_transcript: Callable | None = None
        self._set_desktop: Callable | None = None
        self._set_core: Callable | None = None
        self._set_seed: Callable | None = None
        self._suggestions: Suggestions | None = None
        self._suggestions_open = False
        self._composer_text = ""
        self._dropdown: ft.Control | None = None
        self._highlight = 0

        # None only before mount(); App renders after mount().
        self.snapshot: UiState | None = None
        if self._entries:
            self.snapshot = self._snapshot()

    @property
    def core_config(self) -> contracts.RuntimeOutput:
        return self.engine.config

    @property
    def _entries(self) -> dict[str, SessionEntry]:
        """Open entries keyed by session id."""
        return self._registry.entries

    @property
    def _active_id(self) -> str:
        return self._registry.active_id

    @_active_id.setter
    def _active_id(self, value: str) -> None:
        previous = self._registry.active_id
        self._registry.set_active_id(value)
        if previous != value:
            self._notify_active_change()

    def _notify_active_change(self) -> None:
        """Wake session-bound modal requests waiting for their turn to show."""
        waiters = self._active_waiters
        if not waiters:
            return
        self._active_waiters = []
        for waiter in waiters:
            if not waiter.done():
                waiter.set_result(None)

    async def _wait_for_active_session(self, entry: SessionEntry) -> bool:
        """Block until ``entry`` is the active session, or it is closing."""
        loop = asyncio.get_running_loop()
        while not self._closing and not entry.closing:
            if entry.session.session_id == self._active_id:
                return True
            waiter: asyncio.Future[None] = loop.create_future()
            self._active_waiters.append(waiter)
            try:
                await waiter
            finally:
                try:
                    self._active_waiters.remove(waiter)
                except ValueError:
                    pass
        return False

    def _new_dialog_slot(self) -> DialogSlot:
        """Create a tracked modal slot; navigation is blocked while it is open."""

        def changed(opened: bool) -> None:
            self._open_modal_count = max(0, self._open_modal_count + (1 if opened else -1))

        return DialogSlot(self.page, on_state_change=changed)

    def _modal_dialog_open(self) -> bool:
        """Whether any page-level modal dialog is currently visible."""
        if self._open_modal_count > 0:
            return True
        # Tool-detail dialogs are mounted by transcript_view directly; inspect
        # Flet's dialog stack defensively so shortcuts cannot switch sessions
        # behind them.
        dialogs = getattr(self.page, "_dialogs", None)
        controls = getattr(dialogs, "controls", ())
        return any(bool(getattr(control, "open", False)) for control in controls)

    @property
    def _closing(self) -> bool:
        """Whether window shutdown has started."""
        return self._lifetime.closing

    @_closing.setter
    def _closing(self, value: bool) -> None:
        self._lifetime.set_closing(value)

    @property
    def active(self) -> SessionEntry:
        return self._entries[self._active_id]

    def _active_entry(self) -> SessionEntry | None:
        """Return the active entry or ``None`` after the active view was cleared."""
        return self._registry.active

    @property
    def session(self) -> Session:
        return self.active.session

    def _register_entry(
        self,
        session: Session,
        *,
        transcript: Transcript | None = None,
        title: str | None = None,
        last_active_at: float | None = None,
        draft: bool = False,
        persisted: bool = False,
        created_seq: int | None = None,
    ) -> SessionEntry:
        if created_seq is None:
            created_seq = self._next_created_seq
            self._next_created_seq += 1
        entry = SessionEntry(
            session=session,
            transcript=transcript if transcript is not None else Transcript([]),
            phase=SessionPhase.DRAFT if draft else SessionPhase.OPEN,
            title=title,
            last_active_at=(last_active_at if last_active_at is not None else time.time()),
            persisted=persisted,
            created_seq=created_seq,
        )
        entry.stream = TranscriptStream(lambda mutator: self._apply_transcript(entry, mutator))
        self._registry.register(entry)
        return entry

    def _apply_transcript(
        self,
        entry: SessionEntry,
        mutator: Callable[[Transcript], Transcript],
    ) -> None:
        entry.transcript = mutator(entry.transcript)
        # Keep background turns updating stored transcript data without pushing
        # high-frequency stream updates into the Settings page. Returning
        # to chat resyncs the active transcript in close_page/switch_session.
        if (
            self._page == Page.CHAT
            and entry.session.session_id == self._active_id
            and self._set_transcript is not None
        ):
            self._set_transcript(lambda _t: entry.transcript)

    # -- persistence -----------------------------------------------------

    def _save_entry(self, entry: SessionEntry) -> None:
        """Persist one idle entry through Engine.

        Untouched blank drafts stay in memory until the user sends a message.
        Storage failures never change a turn's outcome: they add one visible
        note and leave the previous record untouched.
        """
        if not self._persist or entry.draft:
            return
        try:
            self.engine.save_session(
                entry.session.session_id,
                metadata={
                    "title": entry.title,
                    "last_active_at": float(entry.last_active_at),
                    "transcript": encode_transcript(entry.transcript),
                },
            )
        except Exception as exc:  # noqa: BLE001 - keep the turn alive
            self._mark_save_failure(entry, exc)
        else:
            entry.persisted = True
            entry.save_warning_shown = False

    def _mark_save_failure(
        self,
        entry: SessionEntry,
        exc: Exception,
    ) -> None:
        if entry.save_warning_shown:
            return
        entry.save_warning_shown = True
        self._event(
            entry,
            add_note,
            f"Could not save session: {type(exc).__name__}: {exc}",
        )

    async def _cancel_task(self, entry: SessionEntry) -> None:
        """Stop queued work and wait briefly for core session idle."""
        try:
            entry.session.stop_current_turn(discard_pending=True)
            await asyncio.wait_for(entry.session.wait_until_idle(), timeout=2.0)
        except (Exception, asyncio.TimeoutError):  # noqa: BLE001 - shutdown continues
            return

    async def _close_quietly(self, session: Session) -> None:
        """Close a session during cleanup without letting errors mask callers."""
        try:
            await session.close()
        except Exception:  # noqa: BLE001 - best-effort cleanup
            pass

    async def _close_entry_quietly(self, entry: SessionEntry) -> None:
        """Close an entry's session and finish its CLOSING -> CLOSED transition."""
        await self._close_quietly(entry.session)
        entry.mark_closed()

    def _note_active_failure(self, label: str, exc: Exception) -> None:
        """Surface a background failure on the active tab, if one exists."""
        if self._active_id in self._entries:
            self._event(
                self.active,
                add_note,
                f"{label}: {type(exc).__name__}: {exc}",
            )

    @property
    def configured(self) -> bool:
        """Whether the active session (or default connection) can run turns."""
        if self._active_id in self._entries:
            return bool(self.active.session.status().model_configured)
        return bool(self.engine.status().model_configured)

    def _palette(self) -> Palette:
        return resolve_palette(
            font_size=normalize_font_size(self.desktop_config.font_size),
        )

    def _save_active_workspace(
        self,
        workspace: str | None,
        *,
        entry: SessionEntry | None = None,
    ) -> bool:
        """Persist only the last focused workspace tab in ``desktop.json``.

        Project registry ownership lives in the core per-project store.
        Mutates ``self.desktop_config`` only after the atomic write succeeds.
        """
        updated = replace(self.desktop_config, workspace=workspace)
        try:
            save_desktop_config(self.desktop_path, updated)
        except OSError as exc:
            logger.warning("Could not save desktop config %s: %s", self.desktop_path, exc)
            target_entry = entry if entry is not None else self._entries.get(self._active_id)
            if target_entry is not None and not target_entry.closing:
                self._event(
                    target_entry,
                    add_note,
                    f"Could not save desktop settings: {exc}",
                )
            return False
        self.desktop_config = updated
        if self._set_desktop is not None:
            self._set_desktop(self.desktop_config)
        return True

    def _snapshot(self) -> UiState:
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
        for project in self.engine.projects():
            key = project.path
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
                    exists=project.exists,
                    sessions=proj_tabs,
                )
            )
        perms = self.engine.permissions()
        perms = replace(perms, path=format_workspace(perms.path))
        memories, memory_projects = self._memories_snapshot(active_ws_key, projects)
        connections = self.engine.connections()
        shared: dict[str, Any] = {
            "page": self._page,
            "settings_panel": self._settings_panel,
            "sidebar_open": self._sidebar_open,
            "window_fullscreen": self._fullscreen,
            "configured": self.configured,
            "viewport_width": float(getattr(self.page, "width", 0) or 0),
            "viewport_height": float(getattr(self.page, "height", 0) or 0),
            "connections": connections,
            "projects": tuple(projects),
            "sessions": tuple(tabs),
            "memories": memories,
            "memory_projects": memory_projects,
            "skills": self.engine.skills(workspace),
            "user_skills_path": format_workspace(self.engine.skills_dir),
            "config_dir": format_workspace(self.engine.config_dir),
            "sessions_busy": self._any_entry_busy(),
            "capabilities": self.engine.settings_capabilities(),
            "mcp_servers": self.engine.mcp_servers(),
            "mcp_config_path": format_workspace(self.engine.mcp_config_path),
            "permissions": perms,
            "sandbox": self.engine.status().sandbox,
            "sandbox_installing": self._sandbox_installing,
            "sandbox_install_message": self._sandbox_install_message,
        }
        if entry is None or view is None or workspace is None:
            default_conn = next(
                (item for item in connections if item.is_default),
                connections[0] if connections else None,
            )
            return UiState(
                **shared,
                busy=False,
                active_session_id="",
                is_draft=bool(projects),
                suggestions_open=False,
                workspace_name="",
                workspace_path="",
                connection_name=default_conn.name if default_conn is not None else "",
                model_name=default_conn.default_model if default_conn is not None else "",
                context_window=(
                    default_conn.default_context_window if default_conn is not None else 300_000
                ),
                title="OnHarness" if not projects else "New conversation",
            )
        active_status = entry.session.status()
        return UiState(
            **shared,
            busy=entry.busy,
            active_session_id=self._active_id,
            is_draft=entry.draft,
            suggestions_open=self._suggestions_open,
            workspace_name=workspace.name or str(workspace),
            workspace_path=format_workspace(workspace),
            workspace_missing=not active_status.workspace_available,
            connection_name=view.connection_name,
            model_name=view.model,
            context_window=entry.session.context_usage().context_window,
            agent_names=view.agent_names,
            agent_name=view.agent_name,
            effort=view.reasoning_effort,
            web_search_enabled=view.web_search_enabled,
            checklist=view.checklist,
            tasks=view.tasks,
            tasks_now=int(time.time()),
            pending_inputs=active_status.pending_inputs,
            # Hide usage until the conversation starts: before the first message
            # there is no real usage, only the system-prompt estimate, which would
            # otherwise show a token count before the user has said anything.
            usage=(entry.session.context_usage() if entry.title is not None else None),
            activity=self._activity_snapshot(entry),
            title=entry.title or "New conversation",
        )

    def _on_engine_change(self, domain: str) -> None:
        if domain == contracts.SettingsDomain.MEMORIES:
            self._invalidate_memory_cache()

    def _invalidate_memory_cache(self) -> None:
        self._memory_cache_dirty = True

    def _memories_snapshot(
        self,
        active_ws_key: str,
        projects: Sequence[ProjectItem],
    ) -> tuple[tuple[MemoryRow, ...], tuple[str, ...]]:
        """Project memories when needed; reuse cache during hot chat refreshes."""
        if self._memory_cache_dirty or self._page == Page.SETTINGS:
            memories = self._memory_rows()
            memory_projects = tuple(
                dict.fromkeys(
                    path
                    for path in (
                        active_ws_key,
                        *(project.raw_path for project in projects),
                        *(row.project for row in memories),
                    )
                    if path
                )
            )
            self._cached_memories = memories
            self._cached_memory_projects = memory_projects
            self._memory_cache_dirty = False
        return self._cached_memories, self._cached_memory_projects

    def _memory_workspaces(self) -> tuple[str, ...]:
        """Known project roots scanned for ``<workspace>/.on-harness/memories``."""
        seen: dict[str, None] = {}
        for project in self.engine.projects():
            if project.path:
                seen[project.path] = None
        for item in self._entries.values():
            ws = item.session.snapshot().workspace
            if ws:
                seen[ws] = None
        return tuple(seen)

    def _memory_rows(self) -> tuple[MemoryRow, ...]:
        """Project Engine memories with frontend-owned source session titles."""
        titles: dict[str, str] = {}
        for item in self._entries.values():
            titles[item.session.session_id] = item.title or "New conversation"
        rows: list[MemoryRow] = []
        for entry in self.engine.memories(workspaces=self._memory_workspaces()):
            source_id = entry.source_session_id
            rows.append(
                MemoryRow(
                    id=entry.id,
                    content=entry.content,
                    scope=entry.scope,
                    project=entry.project,
                    kind=entry.kind,
                    tags=entry.tags,
                    pinned=entry.pinned,
                    source=entry.source,
                    source_session_id=source_id,
                    created_at=entry.created_at,
                    updated_at=entry.updated_at,
                    source_session_title=titles.get(source_id, "") if source_id else "",
                )
            )
        return tuple(rows)

    # -- wiring ----------------------------------------------------------

    def bind_ui(
        self,
        *,
        set_ui: Callable,
        set_transcript: Callable,
        set_desktop: Callable,
        set_core: Callable,
        set_seed: Callable,
    ) -> None:
        self._set_ui = set_ui
        self._set_transcript = set_transcript
        self._set_desktop = set_desktop
        self._set_core = set_core
        self._set_seed = set_seed
        if self._active_id in self._entries:
            self._set_transcript(lambda _t: self.active.transcript)

    def after_bind(self) -> None:
        """First-render follow-up: focus composer and auto-install Windows MXC."""
        sb = self.engine.status().sandbox
        if not sb.enabled and sb.installable and not self._sandbox_installing:
            self.page.run_task(self.install_sandbox)
        if self.configured and self._active_id in self._entries:
            self.page.run_task(self._focus_composer)

    def _push(self, **changes: object) -> None:
        if self._set_ui is not None:
            self._set_ui(lambda s: replace(s, **changes))

    def _push_live_progress(self, **changes: object) -> None:
        """Push chat activity/usage only while the chat page is visible."""
        if self._page == Page.CHAT:
            self._push(**changes)

    def _refresh(self) -> None:
        if self._set_ui is not None:
            self._set_ui(lambda _s: self._snapshot())

    def _activity_snapshot(self, entry: SessionEntry) -> ActivitySnapshot:
        if entry.activity_started is None:
            return ActivitySnapshot(
                elapsed_seconds=entry.activity_last_seconds,
                tool_calls=entry.activity_tool_calls,
                model_calls=entry.activity_model_calls,
            )
        elapsed = max(0, int(time.monotonic() - entry.activity_started))
        work_seconds = (
            entry.work_finished_seconds if entry.work_finished_seconds is not None else elapsed
        )
        running = tuple(entry.activity_running_tools.values())
        return ActivitySnapshot(
            active=True,
            elapsed_seconds=elapsed,
            phase=entry.activity_phase,
            phase_detail=entry.activity_phase_detail,
            waiting=entry.activity_waiting,
            tool_calls=entry.activity_tool_calls,
            model_calls=entry.activity_model_calls,
            work_seconds=work_seconds,
            stream_tool=entry.activity_stream_tool,
            stream_path=entry.activity_stream_path,
            stream_chars=entry.activity_stream_chars,
            running_tools=tuple(name for name, _ in running),
            running_detail=running[-1][1] if len(running) == 1 else "",
        )

    def _update_activity(
        self,
        entry: SessionEntry,
        *,
        phase: ActivityPhase | None = None,
        phase_detail: str | None = None,
        waiting: bool | None = None,
    ) -> None:
        if entry.activity_started is None:
            return
        if phase is not None:
            entry.activity_phase = phase
            if phase_detail is None:
                entry.activity_phase_detail = ""
        if phase_detail is not None:
            entry.activity_phase_detail = phase_detail
        if waiting is not None:
            entry.activity_waiting = waiting
        self._push_activity_for(entry)

    def _push_activity_for(self, entry: SessionEntry) -> None:
        """Push live activity for the active conversation."""
        if entry.session.session_id == self._active_id:
            self._push_live_progress(activity=self._activity_snapshot(entry))

    def _text(self, entry: SessionEntry, kind: StreamKind, delta: str) -> None:
        if entry.activity_started is not None:
            phase_changed = False
            if kind == StreamKind.ANSWER and delta.strip():
                # Freeze the process timer as soon as answer prose starts
                # streaming; if a tool call follows, _on_tool resumes it.
                if entry.work_finished_seconds is None:
                    entry.work_finished_seconds = max(
                        0, int(time.monotonic() - entry.activity_started)
                    )
                    phase_changed = True
                if (
                    not entry.activity_waiting
                    and entry.activity_phase != ActivityPhase.RESPONDING
                ):
                    entry.activity_phase = ActivityPhase.RESPONDING
                    entry.activity_phase_detail = ""
                    phase_changed = True
            elif kind == StreamKind.THINKING and delta:
                if entry.work_finished_seconds is not None:
                    entry.work_finished_seconds = None
                    phase_changed = True
                if (
                    not entry.activity_waiting
                    and entry.activity_phase != ActivityPhase.THINKING
                ):
                    entry.activity_phase = ActivityPhase.THINKING
                    entry.activity_phase_detail = ""
                    phase_changed = True
            if phase_changed:
                self._push_activity_for(entry)
        stream = entry.stream
        if stream is not None:
            stream.emit_text(kind, delta)

    def _event(self, entry: SessionEntry, fn: Callable[..., Transcript], *args: object) -> None:
        stream = entry.stream
        if stream is not None:
            stream.emit_event(fn, *args)

    async def _start_session(self, entry: SessionEntry) -> None:
        await entry.session.start(
            on_event=lambda event: self._on_event(entry, event),
            on_confirm=lambda request: self.confirm_tool(
                entry,
                request.tool_name,
                request.args,
            ),
            on_ask_user=lambda request: self.ask_user(entry, request),
            on_local_command=lambda text: self._handle_local_command(entry, text),
        )

    def _on_event(self, entry: SessionEntry, event: events.SessionEvent) -> None:
        """Route one typed session event to the per-kind UI handlers."""
        match event:
            case events.TextDeltaSessionEvent(text=text):
                self._text(entry, StreamKind.ANSWER, text)
            case events.ThinkingDeltaSessionEvent(text=text):
                self._text(entry, StreamKind.THINKING, text)
            case events.ToolCallSessionEvent(name=name, args=args, tool_call_id=call_id):
                self._on_tool(entry, name, args, call_id, event.correlation_id)
            case events.ToolStreamSessionEvent(name=name, arguments=arguments):
                self._on_tool_stream(entry, name, arguments)
            case events.ToolResultSessionEvent(
                name=name,
                result=result,
                tool_call_id=call_id,
                is_error=is_error,
            ):
                self._on_tool_result(
                    entry,
                    name,
                    result,
                    call_id,
                    event.correlation_id,
                    is_error=is_error,
                )
            case events.NoticeSessionEvent(text=text):
                self._event(entry, add_note, text)
            case events.UsageUpdatedSessionEvent(usage=usage):
                self._on_usage(entry, usage)
            case events.ChecklistUpdatedSessionEvent(checklist=checklist):
                self._on_checklist(entry, checklist)
            case events.TasksUpdatedSessionEvent(tasks=tasks):
                self._on_tasks(entry, tasks)
            case events.TurnStartedSessionEvent(user_messages=messages):
                self._on_turn_started(entry, messages)
            case events.TurnFinishedSessionEvent(cancelled=cancelled, error=error):
                self._on_turn_finished(entry, cancelled, error)

    def _on_checklist(
        self,
        entry: SessionEntry,
        checklist: tuple[contracts.ChecklistItemOutput, ...],
    ) -> None:
        if entry.session.session_id != self._active_id:
            return
        self._push_live_progress(checklist=checklist)

    def _on_tasks(
        self,
        entry: SessionEntry,
        tasks: tuple[contracts.TaskOutput, ...],
    ) -> None:
        self._sync_activity_ticker()
        if entry.session.session_id != self._active_id:
            return
        self._push_live_progress(tasks=tasks, tasks_now=int(time.time()))

    def _on_usage(
        self,
        entry: SessionEntry,
        usage: contracts.ContextUsageOutput,
    ) -> None:
        if entry.activity_started is not None:
            entry.activity_model_calls += 1
        if entry.session.session_id == self._active_id:
            self._push_live_progress(
                usage=usage,
                activity=self._activity_snapshot(entry),
            )

    def _on_tool_stream(self, entry: SessionEntry, name: str, raw_args: str) -> None:
        """Report throttled progress while a tool call's arguments stream."""
        if entry.activity_started is None:
            return
        # Generating a large write body is work; resume the work timer in case
        # a prose preamble had frozen it.
        entry.work_finished_seconds = None
        entry.activity_stream_tool = name
        entry.activity_stream_path = partial_tool_path(raw_args)
        entry.activity_stream_chars = len(raw_args)
        self._push_activity_for(entry)

    def _on_tool(
        self,
        entry: SessionEntry,
        name: str,
        args: dict[str, object],
        tool_call_id: str | None,
        correlation_id: str | None,
    ) -> None:
        self._event(entry, add_tool, name, args, tool_call_id or "", correlation_id)
        if entry.activity_started is not None:
            # Any prior prose was a preamble before a tool call; resume ticking.
            entry.work_finished_seconds = None
            entry.activity_tool_calls += 1
            entry.activity_stream_tool = ""
            entry.activity_stream_path = ""
            entry.activity_stream_chars = 0
            key = correlation_id or tool_call_id or name
            entry.activity_running_tools[key] = (
                name,
                tool_target(name, args),
            )
        self._update_activity(
            entry,
            phase=ActivityPhase.RUNNING_TOOLS,
            waiting=False,
        )

    def _on_tool_result(
        self,
        entry: SessionEntry,
        name: str,
        output: str,
        tool_call_id: str | None,
        correlation_id: str | None,
        *,
        is_error: bool = False,
    ) -> None:
        self._event(
            entry,
            lambda t: set_tool_result(
                t,
                tool_call_id or "",
                name,
                output,
                correlation_id,
                is_error=is_error,
            ),
        )
        # A call that failed argument parsing never reached _on_tool, so clear
        # any streaming state here too.
        entry.activity_stream_tool = ""
        entry.activity_stream_path = ""
        entry.activity_stream_chars = 0
        key = correlation_id or tool_call_id or name
        entry.activity_running_tools.pop(key, None)
        self._update_activity(
            entry,
            phase=ActivityPhase.THINKING,
            waiting=False,
        )
    # -- lifecycle -------------------------------------------------------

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

        self._startup_warnings.extend(
            await self.engine.start(include_sandbox_warning=False)
        )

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
        self.snapshot = self._snapshot()

    def _configure_page(self) -> None:
        self.page.title = "OnHarness"
        self._apply_theme_properties()
        self.page.padding = 0
        self.page.spacing = 0
        self.page.on_resize = self._on_resize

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

    def _on_resize(self, event: ft.PageResizeEvent) -> None:
        """Keep the resolved content width in sync with the window size."""
        self._push(
            viewport_width=event.width,
            viewport_height=event.height,
        )

    # -- actions ---------------------------------------------------------

    def _read_composer_text(self) -> str:
        field = self.composer_input
        if field is None:
            return ""
        return str(field.value or "").strip()

    def _is_local_command_text(self, text: str) -> bool:
        return text in (
            _CLEAR_CONVERSATION_COMMAND,
            _DELETE_SESSION_COMMAND,
        )

    def _on_turn_started(
        self,
        entry: SessionEntry,
        user_messages: tuple[str, ...],
    ) -> None:
        if entry.closing:
            return
        # Sending the first message promotes a blank draft into a real session
        # so it immediately appears in the sidebar and persists at turn end.
        # Project registration belongs to workspace activation / core save.
        entry.promote()
        for text in user_messages:
            self._event(entry, add_user, text)
        if entry.title is None and user_messages:
            entry.title = title_from_text(user_messages[0])
        self._set_busy(entry, True)
        self._refresh()

    def _on_turn_finished(
        self,
        entry: SessionEntry,
        cancelled: bool,
        error: str | None,
    ) -> None:
        if entry.closing:
            entry.busy = False
            return
        elapsed: int | None = None
        if entry.work_finished_seconds is not None:
            elapsed = entry.work_finished_seconds
        elif entry.activity_started is not None:
            elapsed = max(0, int(time.monotonic() - entry.activity_started))
        self._event(entry, end_turn, elapsed)
        note = "Task cancelled" if cancelled else error
        if note is not None:
            self._event(entry, add_note, note)
        self._set_busy(entry, False)
        self._save_entry(entry)
        self._refresh()
        if entry.session.session_id == self._active_id and not self._closing:
            self.page.run_task(self._focus_composer)

    async def _handle_local_command(self, entry: SessionEntry, text: str) -> bool:
        """Handle desktop-local slash commands at their queue boundary."""
        if text == _CLEAR_CONVERSATION_COMMAND:
            if not entry.draft:
                await self._clear_conversation(entry)
            return True
        if text == _DELETE_SESSION_COMMAND:
            if not entry.draft:
                await self._remove_session_entry(entry.session.session_id, entry)
            return True
        return False

    def _submit_entry_text(
        self,
        entry: SessionEntry,
        text: str,
    ) -> asyncio.Future[str | None]:
        """Enqueue input and promote a draft before the async turn starts.

        ``Session.submit()`` schedules the queue drain asynchronously. Promoting
        here closes the window where a just-submitted draft still looked
        discardable to ``switch_session``/``_discard_drafts`` (#44).
        """
        completion = entry.session.submit(text)
        if not self._is_local_command_text(text):
            entry.promote()
        return completion

    def submit_current(self) -> None:
        """Queue the composer text with core; rendering follows core callbacks."""
        if self._closing or self._active_id not in self._entries:
            return
        if self._suggestions is not None and self._suggestions.items:
            self.pick_suggestion(self._suggestions.items[self._highlight].value)
            return
        entry = self.active
        if entry.closing or not entry.session.status().workspace_available:
            return
        text = self._read_composer_text()
        if not text:
            return
        if not self.configured and not self._is_local_command_text(text):
            self.open_settings()
            return
        self._seed_composer("")
        try:
            self._submit_entry_text(entry, text)
        except Exception as exc:  # noqa: BLE001 - surface submit rejection
            self._event(entry, add_note, f"{type(exc).__name__}: {exc}")
        self._refresh()

    async def send_current(self) -> None:
        """Compatibility helper: enqueue composer text and wait until idle."""
        if self._closing or self._active_id not in self._entries:
            return
        if self._suggestions is not None and self._suggestions.items:
            self.pick_suggestion(self._suggestions.items[self._highlight].value)
            return
        if self._page != Page.CHAT:
            self.close_page()
        entry = self.active
        if entry.closing or not entry.session.status().workspace_available:
            return
        text = self._read_composer_text()
        if not text:
            return
        if not self._is_local_command_text(text) and not self.configured:
            self.open_settings()
            return
        self._seed_composer("")
        completion = self._submit_entry_text(entry, text)
        self._refresh()
        try:
            await completion
        except Exception:  # noqa: BLE001 - turn errors are reported via callbacks
            pass

    async def _clear_conversation(self, entry: SessionEntry) -> None:
        """Cancel background tasks, then clear core and desktop conversation state."""
        try:
            await entry.session.cancel_background_tasks()
            entry.session.clear_conversation()
        except Exception as exc:  # noqa: BLE001 - report in the transcript
            self._event(entry, add_note, f"{type(exc).__name__}: {exc}")
            self._refresh()
            return
        # Core already emptied its context, checklist, and spill outputs; session
        # allow rules stay with the session. The transcript, title, usage
        # readout, and run counters here follow so the tab reads as a fresh
        # conversation again.
        entry.title = None
        entry.unseen = False
        entry.last_active_at = time.time()
        entry.activity_last_seconds = None
        entry.activity_tool_calls = 0
        entry.activity_model_calls = 0
        entry.activity_phase = ActivityPhase.THINKING
        entry.activity_phase_detail = ""
        entry.activity_waiting = False
        entry.activity_stream_tool = ""
        entry.activity_stream_path = ""
        entry.activity_stream_chars = 0
        entry.activity_running_tools.clear()
        self._apply_transcript(entry, lambda _t: Transcript([]))
        self._save_entry(entry)
        self._refresh()
        await self._focus_composer()

    async def compact_current(self) -> None:
        if self._closing or self._active_id not in self._entries:
            return
        entry = self.active
        if entry.busy:
            return
        session = entry.session
        self._set_busy(entry, True, phase=ActivityPhase.COMPACTING)
        self._event(entry, add_note, "Compacting context…")
        try:
            # compact emits the result note itself (success / failure /
            # nothing-to-compact) through on_notice, so the UI only displays strings.
            await session.compact()
        except asyncio.CancelledError:
            # History is replaced only after a successful summary, so a
            # cancelled compaction leaves the conversation untouched.
            if not self._closing:
                self._event(entry, add_note, "Compaction cancelled")
            raise
        except Exception as exc:  # noqa: BLE001 - report in the transcript
            if not self._closing:
                self._event(
                    entry,
                    add_note,
                    f"Context compaction failed: {type(exc).__name__}: {exc}",
                )
        finally:
            if not self._closing:
                self._set_busy(entry, False)
                self._save_entry(entry)
                self._refresh()

    async def new_chat(self, workspace: str | Path | None = None) -> None:
        if self._closing or self._modal_dialog_open():
            return
        if workspace is None:
            if not self.engine.projects():
                await self.pick_workspace()
                return
            if self._page != Page.CHAT:
                self.close_page()
            await self._discard_drafts()
            if self._closing:
                return
            self._active_id = ""
            self._suggestions = None
            self._render_dropdown()
            self._seed_composer("")
            if self._set_transcript is not None:
                self._set_transcript(lambda _t: Transcript([]))
            self._refresh()
            return
        if self._page != Page.CHAT:
            self.close_page()
        target = Path(workspace).expanduser()
        if not target.is_dir():
            # Never open a new draft inside a missing directory; view its archive instead.
            matching = self._entries_for_project(self._project_key(target))
            if matching:
                self.switch_session(matching[0][0])
            return
        opened = await self._open_session(target)
        if self._closing:
            return
        if opened:
            try:
                key = self.engine.add_project(target).path
            except (OSError, ValueError) as exc:
                logger.warning("Could not register project %s: %s", target, exc)
                key = str(target.resolve()) if target.exists() else str(target)
            if self.desktop_config.workspace != key:
                self._save_active_workspace(key)
        self._refresh()

    async def _activate_workspace(self, workspace: Path) -> None:
        """Open a fresh draft session in ``workspace`` and remember it."""
        if self._closing:
            return
        if self._page != Page.CHAT:
            self.close_page()
        opened = await self._open_session(workspace)
        if self._closing:
            return
        if opened:
            try:
                key = self.engine.add_project(workspace).path
            except (OSError, ValueError) as exc:
                logger.warning("Could not register project %s: %s", workspace, exc)
                key = str(workspace.resolve()) if workspace.exists() else str(workspace)
            self._save_active_workspace(key)
        self._refresh()

    def open_project_folder(self, path: str | Path) -> None:
        """Reveal a tracked project folder in the OS file manager."""
        target = Path(path).expanduser()
        if target.is_dir():
            _open_directory(target)

    def request_open_link(self, url: str) -> None:
        """Confirm a Markdown link's real target before handing it to the OS."""
        if self._closing:
            return
        target = url.strip()
        if not target:
            return
        slot = self._new_dialog_slot()

        def close_dialog() -> None:
            slot.close()

        def confirm() -> None:
            close_dialog()
            self._open_link(target)

        slot.show(
            build_link_confirm_dialog(
                self._palette(),
                url=target,
                on_cancel=close_dialog,
                on_confirm=confirm,
                on_dismiss=slot.dismissed,
            )
        )

    def _open_link(self, url: str) -> None:
        try:
            _open_target(url)
        except Exception as exc:  # noqa: BLE001 - best-effort OS launcher
            logger.warning("Could not open link %s: %s", url, exc)
            entry = self._entries.get(self._active_id)
            if entry is not None and not entry.closing:
                self._event(entry, add_note, f"Could not open link: {exc}")

    def _project_key(self, path: str | Path) -> str:
        candidate = Path(path).expanduser()
        try:
            return str(candidate.resolve())
        except OSError:
            return str(candidate)

    def _entries_for_project(self, normalized_path: str) -> list[tuple[str, SessionEntry]]:
        return [
            (sid, item)
            for sid, item in self._entries.items()
            if self._project_key(item.workspace) == normalized_path
        ]

    def request_remove_project(self, path: str | Path) -> None:
        """Remove a project from OnHarness (never deletes files on disk).

        Empty projects are removed immediately; projects with saved
        conversations show a confirmation dialog first.
        """
        if self._closing:
            return
        target = self._project_key(path)
        matching = self._entries_for_project(target)
        if any(item.has_live_work() for _, item in matching):
            active = self._active_entry()
            if active is not None:
                self._event(
                    active,
                    add_note,
                    "Stop running conversations or background tasks in this project "
                    "before removing it.",
                )
            return
        committed = [item for _, item in matching if not item.draft and not item.closing]
        if not committed:
            self.page.run_task(self.remove_project, target)
            return

        name = Path(target).name or target
        slot = self._new_dialog_slot()

        def confirm() -> None:
            slot.close()
            self.page.run_task(self.remove_project, target)

        slot.show(
            build_remove_project_dialog(
                self._palette(),
                name=name,
                display_path=format_workspace(target),
                session_count=len(committed),
                on_cancel=lambda: slot.close(),
                on_confirm=confirm,
                on_dismiss=lambda: slot.dismissed(),
            )
        )

    async def remove_project(self, path: str | Path) -> None:
        """Unregister a project and delete its saved conversation records only.

        Removing the project that owns the active conversation clears the active
        view to the project-less new-conversation state instead of opening
        another project. Never touches files inside the project directory on disk.
        """
        if self._closing:
            return
        target = self._project_key(path)
        matching = self._entries_for_project(target)
        if any(item.has_live_work() for _, item in matching):
            return

        remaining = [p.path for p in self.engine.projects() if p.path != target]
        matching_ids = {sid for sid, _ in matching}
        # Claim every entry before awaiting cleanup so a concurrent delete or
        # newly submitted prompt cannot interleave with project removal.
        claimed: list[tuple[str, SessionEntry]] = []
        for sid, item in matching:
            if item.begin_close():
                claimed.append((sid, item))
        if claimed:
            self._notify_active_change()

        if self._active_id in matching_ids:
            # Removing the active project's last view must not jump into another
            # project's draft: land on the project-less new-conversation state.
            self._active_id = ""
            if self._set_transcript is not None:
                self._set_transcript(lambda _t: Transcript([]))
            self._seed_composer("")

        for sid, item in claimed:
            await self._close_entry_quietly(item)
            if self._closing:
                return
            self._registry.detach_closing(sid, item)
        try:
            self.engine.remove_project(target)
        except Exception as exc:  # noqa: BLE001 - report store failure without crashing UI
            self._note_active_failure("Could not remove project", exc)

        saved_ws = self.desktop_config.workspace
        next_saved_ws = (
            remaining[0]
            if remaining
            else None
            if saved_ws is None or self._project_key(saved_ws) == target
            else saved_ws
        )
        self._save_active_workspace(next_saved_ws)
        self._refresh()

    async def _confirm_workspace_access(self, workspace: Path) -> bool:
        """Ask the user to confirm opening ``workspace`` before activating it."""
        async with self._modal_lock:
            if self._closing:
                return False
            loop = asyncio.get_running_loop()
            confirmed: asyncio.Future[bool] = loop.create_future()
            slot = self._new_dialog_slot()

            def finish(allow: bool, *, close: bool) -> None:
                if confirmed.done():
                    return
                if close:
                    slot.close()
                else:
                    slot.dismissed()
                confirmed.set_result(allow)

            try:
                dialog = build_workspace_confirm_dialog(
                    self._palette(),
                    display_path=format_workspace(workspace),
                    on_cancel=lambda: finish(False, close=True),
                    on_confirm=lambda: finish(True, close=True),
                    on_dismiss=lambda: finish(False, close=False),
                )
                slot.show(dialog)
                return await confirmed
            finally:
                slot.close()

    async def pick_workspace(self) -> None:
        if self._closing or self._modal_dialog_open() or self._picker is None:
            return
        active_entry = self._entries.get(self._active_id)
        initial_dir = (
            active_entry.session.snapshot().workspace
            if active_entry is not None
            else str(Path.home())
        )
        try:
            path = await self._picker.get_directory_path(
                dialog_title="Choose a workspace",
                initial_directory=initial_dir,
            )
        except Exception as exc:  # noqa: BLE001 - platform picker failures
            if active_entry is not None:
                self._event(
                    active_entry,
                    add_note,
                    f"Workspace picker failed: {type(exc).__name__}: {exc}",
                )
            return
        if not path:
            return
        workspace = Path(path).expanduser()
        if not workspace.is_dir():
            if active_entry is not None:
                self._event(active_entry, add_note, f"Not a directory: {workspace}")
            return
        if not await self._confirm_workspace_access(workspace):
            return
        await self._activate_workspace(workspace)

    async def create_workspace(self, parent: str | Path, name: str) -> Path:
        """Create a brand-new project directory and open it as the active workspace."""
        target = _resolve_new_project_dir(parent, name)
        target.mkdir(parents=False, exist_ok=False)
        await self._activate_workspace(target)
        return target

    def open_new_project_dialog(self) -> None:
        """Open a modal dialog to create a new project folder and open it."""
        if self._closing:
            return
        active_entry = self._active_entry()
        if active_entry is not None:
            current_ws = Path(active_entry.session.snapshot().workspace).expanduser()
            parent_dir = (
                current_ws.parent
                if current_ws.parent != current_ws and current_ws.parent.is_dir()
                else Path.home()
            )
        else:
            parent_dir = Path.home()
        slot = self._new_dialog_slot()

        async def browse_parent() -> None:
            nonlocal parent_dir
            if self._picker is None:
                return
            try:
                picked = await self._picker.get_directory_path(
                    dialog_title="Choose parent folder",
                    initial_directory=str(parent_dir),
                )
            except Exception as exc:  # noqa: BLE001 - platform picker failures
                set_error(f"Could not open folder picker: {exc}")
                return
            if not picked:
                return
            chosen = Path(picked).expanduser()
            if not chosen.is_dir():
                set_error("Choose an existing parent folder.")
                return
            parent_dir = chosen
            set_location(format_workspace(parent_dir), str(parent_dir))

        def submit(name: str) -> None:
            try:
                target = _resolve_new_project_dir(parent_dir, name)
                target.mkdir(parents=False, exist_ok=False)
            except (ValueError, OSError) as exc:
                set_error(str(exc))
                return
            slot.close()
            self.page.run_task(self._activate_workspace, target)

        dialog, set_location, set_error = build_new_project_dialog(
            self._palette(),
            initial_location=format_workspace(parent_dir),
            initial_tooltip=str(parent_dir),
            can_browse=self._picker is not None,
            on_browse=lambda: self.page.run_task(browse_parent),
            on_submit=submit,
            on_cancel=lambda: slot.close(),
            on_update=self.page.update,
            on_dismiss=lambda: slot.dismissed(),
        )
        slot.show(dialog)

    def _detach_draft(self, entry: SessionEntry) -> bool:
        """Remove a discardable draft from the registry, claiming its closure."""
        return self._registry.discard_draft(entry)

    async def _discard_drafts(self, *, keep: str = "") -> None:
        """Close and drop any unused blank drafts other than ``keep``."""
        if self._closing:
            return
        for sid, item in list(self._entries.items()):
            if sid == keep:
                continue
            if self._closing:
                return
            if not self._detach_draft(item):
                continue
            await self._close_entry_quietly(item)

    async def _open_session(self, workspace: Path) -> bool:
        """Create, bind, start, and activate an in-memory draft in ``workspace``.

        Returns ``True`` when the session opened cleanly, ``False`` on failure
        so callers never register or persist a failed workspace (#78).
        """
        if self._closing:
            return False
        previous_active = self._active_id
        session: Session | None = None
        entry: SessionEntry | None = None
        try:
            session = self.engine.create_session(workspace)
            entry = self._register_entry(session, draft=True)
            self._active_id = session.session_id
            await self._start_session(entry)
            if self._closing:
                return False
            if self._startup_warnings:
                self._event(entry, add_note, "\n".join(self._startup_warnings))
                self._startup_warnings.clear()
            await self._discard_drafts(keep=session.session_id)
            if self._closing:
                return False
            if self._set_transcript is not None:
                self._set_transcript(lambda _t: entry.transcript)
            self._page = Page.CHAT
            self._seed_composer("")
            return True
        except Exception as exc:  # noqa: BLE001 - keep existing sessions usable
            if session is not None:
                self._entries.pop(session.session_id, None)
                await self._close_quietly(session)
            if self._closing:
                return False
            if previous_active in self._entries:
                self._active_id = previous_active
            elif self._entries:
                self._active_id = next(iter(self._entries))
            else:
                self._active_id = ""
            message = f"Could not open session: {type(exc).__name__}: {exc}"
            if self._entries:
                self._event(self.active, add_note, message)
            else:
                self._startup_warnings.append(message)
            return False
        finally:
            if not self._closing and self._active_id in self._entries:
                self._refresh()
                await self._focus_composer()

    def switch_session(self, session_id: str) -> None:
        """Activate an existing conversation; running turns keep going.

        Session switching is blocked while a modal dialog is open so a dialog
        always belongs to the visible session.
        """
        if self._closing or self._modal_dialog_open():
            return
        entry = self._entries.get(session_id)
        if entry is None or entry.closing:
            return
        if session_id == self._active_id:
            # Clicking the highlighted sidebar row from Settings should
            # return to the conversation, not behave as a dead click.
            if self._page != Page.CHAT:
                self.close_page()
            return
        previous = self._entries.get(self._active_id)
        if previous is not None and self._detach_draft(previous):
            self.page.run_task(self._close_entry_quietly, previous)
        entry.unseen = False
        entry.last_active_at = time.time()
        self._active_id = session_id
        self._page = Page.CHAT
        self._suggestions = None
        self._render_dropdown()
        self._seed_composer("")
        if self._set_transcript is not None:
            self._set_transcript(lambda _t: entry.transcript)
        self._refresh()
        self.page.run_task(self._focus_composer)

    def delete_active_session(self) -> None:
        """Delete the active session directly (used by the read-only archive bar)."""
        if self._closing or self._active_id not in self._entries:
            return
        self.request_close_session(self._active_id)

    def request_close_session(self, session_id: str) -> None:
        if self._closing:
            return
        self.page.run_task(self._close_session, session_id)

    async def _close_session(self, session_id: str) -> None:
        entry = self._entries.get(session_id)
        if entry is None:
            return
        await self._remove_session_entry(session_id, entry)

    async def _remove_session_entry(
        self,
        session_id: str,
        entry: SessionEntry,
    ) -> None:
        """Remove one session entry, its record, and keep a clean active draft.

        The closing claim makes concurrent close/delete calls idempotent: only
        the first caller closes and deletes the record (#42).
        """
        if self._closing or not entry.begin_close():
            return
        self._notify_active_change()
        was_active = session_id == self._active_id
        # Always land on a fresh blank draft when deleting the active session
        # instead of jumping unexpectedly into another saved conversation.
        if was_active:
            await self._open_session(entry.workspace)
            if self._closing:
                return
            if self._active_id == session_id:
                # The replacement draft failed; keep the original session alive.
                entry.abort_close()
                return
        try:
            await entry.session.close()
        except Exception as exc:  # noqa: BLE001 - continue removing entry
            if not self._closing:
                self._note_active_failure("Session close failed", exc)
        if self._closing:
            return
        entry.mark_closed()
        self._registry.detach_closing(session_id, entry)
        if self._persist and entry.persisted:
            try:
                self.engine.delete_session(session_id)
            except Exception as exc:  # noqa: BLE001 - record is orphaned
                self._note_active_failure("Could not delete session", exc)
        if was_active:
            if self._active_id in self._entries:
                target = self.active
                if self._set_transcript is not None:
                    self._set_transcript(lambda _t: target.transcript)
                self._seed_composer("")
            elif self._set_transcript is not None:
                self._set_transcript(lambda _t: Transcript([]))
        self._refresh()

    def _save_setting_change(self, entry: SessionEntry) -> None:
        """Persist setting changes at an idle boundary only.

        Runtime settings (effort/web/connection) are not archived and profile
        changes made during a running turn are saved by the turn-finished
        boundary anyway; exporting while busy would fail.
        """
        if not entry.busy:
            self._save_entry(entry)

    def set_agent(self, name: str) -> None:
        if self._closing or self._active_id not in self._entries:
            return
        view = self.session.snapshot()
        if name not in view.agent_names:
            return
        try:
            self.session.switch_agent(name)
        except ValueError:
            self._refresh()
            return
        self._save_setting_change(self.active)
        self._refresh()

    def set_reasoning_effort(self, effort: str) -> None:
        if self._closing or self._active_id not in self._entries:
            return
        try:
            self.session.set_reasoning_effort(effort)
        except ValueError:
            return
        self._save_setting_change(self.active)
        self._refresh()

    def set_web_search(self, enabled: bool) -> None:
        if self._closing or self._active_id not in self._entries:
            return
        try:
            self.session.set_web_search_enabled(bool(enabled))
        except ValueError:
            return
        self._save_setting_change(self.active)
        self._push(web_search_enabled=bool(enabled))

    async def install_sandbox(
        self,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[str, bool]:
        """Download and install Windows MXC (wxc-exec.exe) and refresh status."""
        if self._closing:
            return ("Window is closing", True)
        if self._sandbox_installing:
            return (self._sandbox_install_message or "Downloading MXC…", False)
        self._sandbox_installing = True
        self._sandbox_install_message = "Downloading MXC…"
        self._push(
            sandbox_installing=True,
            sandbox_install_message=self._sandbox_install_message,
        )
        loop = asyncio.get_running_loop()
        last_pct = -1

        def _update_progress(text: str) -> None:
            if self._closing:
                return
            self._sandbox_install_message = text
            self._push(sandbox_install_message=text)
            if on_progress is not None:
                on_progress(text)

        def _report(done: int, total: int) -> None:
            nonlocal last_pct
            if self._closing or total <= 0:
                return
            pct = max(0, min(100, int(done * 100 / total)))
            if pct >= last_pct + 5 or done >= total:
                last_pct = pct
                try:
                    loop.call_soon_threadsafe(_update_progress, f"Downloading MXC… {pct}%")
                except RuntimeError:
                    # Event loop may already be closed if window exited mid-download.
                    pass

        try:
            status = await self.engine.install_shell_sandbox(on_progress=_report)
            if self._closing:
                return ("Window is closing", True)
            if status.enabled:
                self._sandbox_install_message = ""
                return ("MXC installed and ready", False)
            msg = status.reason or "Installed, but MXC is unavailable on this host"
            self._sandbox_install_message = msg
            return (msg, True)
        except Exception as exc:  # noqa: BLE001 - surface network/disk error inline
            if self._closing:
                return ("Window is closing", True)
            msg = f"MXC download failed: {exc}"
            self._sandbox_install_message = msg
            return (msg, True)
        finally:
            self._sandbox_installing = False
            if not self._closing:
                self._refresh()

    def set_session_connection(
        self,
        name: str,
        *,
        model: str | None = None,
        context_window: int | None = None,
    ) -> None:
        """Switch the active conversation's connection, model, and context window."""
        self._set_entry_connection(
            self._entries.get(self._active_id),
            name,
            model=model,
            context_window=context_window,
        )

    def _set_entry_connection(
        self,
        entry: SessionEntry | None,
        name: str,
        *,
        model: str | None = None,
        context_window: int | None = None,
    ) -> None:
        """Apply a connection choice to one captured session entry."""
        if self._closing or entry is None or entry.closing:
            return
        if self._entries.get(entry.id) is not entry:
            return
        try:
            entry.session.set_connection(name, model=model, context_window=context_window)
        except (RuntimeError, ValueError) as exc:
            self._event(
                entry,
                add_note,
                f"Could not switch model: {exc}",
            )
            return
        self._save_setting_change(entry)
        if entry.id == self._active_id:
            self._refresh()

    def open_model_picker(self) -> None:
        """Open the modal model picker dialog for the active conversation."""
        if self._closing or self._active_id not in self._entries:
            return
        connections = self.engine.connections()
        if not connections:
            return
        target_entry = self.active
        snap = self.session.snapshot()
        ctx_window = self.session.context_usage().context_window
        slot = self._new_dialog_slot()

        def open_connections() -> None:
            self.open_settings(panel="connection")

        def apply_selection(
            conn_name: str,
            model_id: str,
            window: int | None,
        ) -> None:
            # Session-only: defaults for new sessions are managed in Settings -> Connections.
            # Apply to the session that opened the picker, never whichever is active later.
            self._set_entry_connection(
                target_entry,
                conn_name,
                model=model_id,
                context_window=window,
            )
            slot.close()

        dialog = build_model_picker_dialog(
            self._palette(),
            page=self.page,
            connections=connections,
            initial_connection=snap.connection_name,
            active_connection=snap.connection_name,
            active_model=snap.model,
            active_context_window=ctx_window,
            context_window_max=self.engine.context_window_max,
            on_list_models=lambda conn, force: self.engine.list_models(conn, force=force),
            on_get_usage=lambda conn, force: self.engine.get_connection_usage(conn, force=force),
            on_open_connections=open_connections,
            on_apply=apply_selection,
            on_close=lambda: slot.close(),
        )
        slot.show(dialog)

    def open_default_model_picker(self, connection_name: str) -> None:
        """Open the model picker in Settings mode to set one connection's default model/window."""
        if self._closing:
            return
        conn = next(
            (item for item in self.engine.connections() if item.name == connection_name),
            None,
        )
        if conn is None:
            return
        slot = self._new_dialog_slot()

        def apply_default(
            conn_name: str,
            model_id: str,
            window: int | None,
        ) -> None:
            # Defaults-only: updates config.json for future sessions; existing ones stay put.
            try:
                self.engine.set_connection_default_model(
                    conn_name,
                    model_id,
                    context_window=window,
                )
            except (RuntimeError, ValueError) as exc:
                self._note_active_failure("Could not save default model", exc)
            self._refresh()
            slot.close()

        dialog = build_model_picker_dialog(
            self._palette(),
            page=self.page,
            connections=(conn,),
            initial_connection=conn.name,
            active_connection=conn.name,
            active_model=conn.default_model,
            active_context_window=conn.default_context_window,
            context_window_max=self.engine.context_window_max,
            on_list_models=lambda name, force: self.engine.list_models(name, force=force),
            on_apply=apply_default,
            on_close=lambda: slot.close(),
            title=f"Default model · {conn.name}",
            confirm_label="Set default",
            show_tabs=False,
        )
        slot.show(dialog)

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
        if self._active_id in self._entries and self._set_transcript is not None:
            target = self.active
            self._set_transcript(lambda _t: target.transcript)
        if not self.configured or self._active_id not in self._entries:
            return
        self.page.run_task(self._focus_composer)

    def fill_composer(self, prompt: str) -> None:
        if self._page != Page.CHAT:
            self.close_page()
        # Remount the input with the prompt as its seed; autofocus focuses it.
        self._seed_composer(prompt)

    def on_composer_change(self, text: str) -> None:
        """Detect a trailing /command or @file token and push autocomplete.

        Reads the live text only; the input stays uncontrolled (value prop is
        the seed), so IME composition is never disturbed. Suggestions render as
        a separate list, not by patching the field.
        """
        if self._page != Page.CHAT:
            return
        self._composer_text = text
        self._suggestions = self._compute_suggestions(text)
        self._highlight = 0
        self._render_dropdown()

    def _compute_suggestions(self, text: str) -> Suggestions | None:
        if not text or text[-1].isspace() or self._active_id not in self._entries:
            return None
        token = text.rsplit(maxsplit=1)[-1]
        if token.startswith("/") and text.strip() == token:
            # Commands complete one path segment at a time. Selecting a group
            # inserts its trailing slash and reopens this menu for its children.
            host_commands = () if self.active.draft else _HOST_COMMANDS
            infos = (*self.session.commands(), *host_commands)
            *parents, query = token[1:].split("/")
            for parent in parents:
                group = next(
                    (info for info in infos if info.name == parent and not info.executable),
                    None,
                )
                if group is None:
                    return None
                infos = group.children
            needle = query.lower()
            items = [
                Suggestion(
                    f"/{info.path}{'' if info.executable else '/'}  ·  {info.description}",
                    str(info.path),
                    bool(info.executable),
                )
                for info in infos
                if needle in info.name.lower() and (info.executable or info.children)
            ]
            return Suggestions(SuggestionMode.COMMAND, token, tuple(items)) if items else None
        if token.startswith("@"):
            items = tuple(Suggestion(path, path) for path in self.session.suggest_files(token[1:]))[
                :8
            ]
            return Suggestions(SuggestionMode.FILE, token, items) if items else None
        return None

    def pick_suggestion(self, value: str) -> None:
        """Complete a leaf, or enter a command group and show its children."""
        if self._closing or self._suggestions is None:
            return
        suggestions = self._suggestions
        item = next((item for item in suggestions.items if item.value == value), None)
        if item is None:
            return
        current = self._composer_text
        token = suggestions.token
        head = current[: len(current) - len(token)] if current.endswith(token) else current
        if suggestions.mode == SuggestionMode.COMMAND:
            completed = f"{head}/{item.value}"
            if not item.executable:
                completed += "/"
        else:
            completed = f"{head}@{item.value} "
        self._suggestions = None
        self._render_dropdown()
        self.fill_composer(completed)
        if suggestions.mode == SuggestionMode.COMMAND and not item.executable:
            self.on_composer_change(completed)

    def toggle_sidebar(self) -> None:
        """Collapse or expand the navigation sidebar."""
        if self._closing:
            return
        self._sidebar_open = not self._sidebar_open
        self._push(sidebar_open=self._sidebar_open)
        if self._suggestions is not None and self._suggestions.items:
            self._render_dropdown()

    def _on_keyboard(self, e: KeyboardEvent) -> None:
        """Global shortcuts plus autocomplete highlight movement."""
        if self._modal_dialog_open():
            return
        command = getattr(e, "meta", False) or getattr(e, "ctrl", False)
        if command and e.key.lower() == "b":
            self.toggle_sidebar()
            return
        if command and e.key.lower() == "n":
            self.page.run_task(self.new_chat)
            return
        if command and e.key.lower() == "o":
            self.page.run_task(self.pick_workspace)
            return
        if command and e.key.isdigit() and e.key != "0":
            ids = [sid for sid, item in self._entries.items() if not item.draft]
            index = int(e.key) - 1
            if 0 <= index < len(ids):
                self.switch_session(ids[index])
            return
        if self._page != Page.CHAT or self._suggestions is None or not self._suggestions.items:
            return
        key = e.key.lower().replace(" ", "")
        count = len(self._suggestions.items)
        if key in ("arrowdown", "down"):
            self._highlight = (self._highlight + 1) % count
        elif key in ("arrowup", "up"):
            self._highlight = (self._highlight - 1) % count
        else:
            return
        self._render_dropdown()

    def _render_dropdown(self) -> None:
        """Show/hide the autocomplete as a page overlay, imperatively.

        The dropdown lives in ``page.overlay``, NOT in the composer's render
        tree, so showing it never re-renders (and thus never remounts or resets)
        the IME-sensitive TextField. Only page-level overlay + update here.
        """
        overlay = self.page.overlay
        if self._dropdown is not None:
            if self._dropdown in overlay:
                overlay.remove(self._dropdown)
            self._dropdown = None
        suggestions = self._suggestions
        open_now = suggestions is not None and bool(suggestions.items)
        if open_now != self._suggestions_open:
            self._suggestions_open = open_now
            self._push(suggestions_open=open_now)
        if open_now and suggestions is not None:
            self._dropdown = build_autocomplete_dropdown(
                self._palette(),
                suggestions=suggestions,
                highlight=self._highlight,
                page_width=float(getattr(self.page, "width", 0) or 0),
                sidebar_open=self._sidebar_open,
                composer_text=self._composer_text,
                on_pick=self.pick_suggestion,
            )
            overlay.append(self._dropdown)
        self.page.update()

    def _seed_composer(self, text: str) -> None:
        if self._set_seed is not None:
            self._set_seed(lambda s: (s[0] + 1, text))
        # A programmatic clear/fill remounts the field, so it never fires
        # on_change — dismiss the autocomplete explicitly here (send, fill,
        # pick all route through this).
        self._composer_text = text
        if self._suggestions is not None:
            self._suggestions = None
            self._render_dropdown()

    # -- approval dialog (page-level overlay, stays imperative) ----------

    async def confirm_tool(
        self,
        entry: SessionEntry,
        name: str,
        args: dict[str, object],
    ) -> str:
        """Ask the active session's user to approve a tool call (deny or allow_once).

        A background session's request waits until that session is activated;
        a dialog is never shown over a different session.
        """
        while True:
            if not await self._wait_for_active_session(entry):
                return contracts.ConfirmDecision.DENY
            async with self._modal_lock:
                if self._closing or entry.closing:
                    return contracts.ConfirmDecision.DENY
                if entry.session.session_id != self._active_id:
                    # Active session changed while waiting for the modal lock.
                    continue
                previous_phase = entry.activity_phase
                previous_detail = entry.activity_phase_detail
                self._update_activity(
                    entry,
                    phase=ActivityPhase.AWAITING_CONFIRM,
                    phase_detail=name,
                    waiting=True,
                )
                palette = self._palette()
                loop = asyncio.get_running_loop()
                decision: asyncio.Future[str] = loop.create_future()
                slot = self._new_dialog_slot()

                def dismiss_dialog() -> None:
                    if decision.done():
                        return
                    # Flet already removed the dismissed dialog from the stack.
                    slot.dismissed()
                    decision.set_result(contracts.ConfirmDecision.DENY)

                def resolve(choice: str) -> None:
                    if decision.done():
                        return
                    decision.set_result(choice)
                    slot.close()

                try:
                    view = entry.session.snapshot()
                    dialog = build_approval_dialog(
                        palette,
                        name=name,
                        args=args,
                        workspace=Path(view.workspace),
                        on_decision=resolve,
                        on_dismiss=dismiss_dialog,
                    )
                    slot.show(dialog)
                    return await decision
                finally:
                    # Stop (or a shutdown) cancels this await. Without closing here
                    # the modal dialog would stay on screen and block the window.
                    slot.close()
                    self._update_activity(
                        entry,
                        phase=previous_phase,
                        phase_detail=previous_detail,
                        waiting=False,
                    )

    async def ask_user(
        self,
        entry: SessionEntry,
        request: contracts.AskUserRequest,
    ) -> contracts.AskUserResponse:
        """Show the active session's ask_user modal and wait for its answer."""
        while True:
            if not await self._wait_for_active_session(entry):
                return contracts.AskUserResponse(
                    answer=request.default_if_no_answer,
                    selected_option=None,
                    timed_out=True,
                )
            async with self._modal_lock:
                if self._closing or entry.closing:
                    return contracts.AskUserResponse(
                        answer=request.default_if_no_answer,
                        selected_option=None,
                        timed_out=True,
                    )
                if entry.session.session_id != self._active_id:
                    continue
                previous_phase = entry.activity_phase
                previous_detail = entry.activity_phase_detail
                self._update_activity(
                    entry,
                    phase=ActivityPhase.AWAITING_ANSWER,
                    waiting=True,
                )
                palette = self._palette()
                loop = asyncio.get_running_loop()
                response: asyncio.Future[contracts.AskUserResponse] = loop.create_future()
                slot = self._new_dialog_slot()

                def finish(result: dict[str, object], *, close: bool) -> None:
                    if response.done():
                        return
                    if close:
                        slot.close()
                    else:
                        # Flet already removed the dismissed dialog from the stack.
                        slot.dismissed()
                    selected = result.get("selected_option")
                    response.set_result(
                        contracts.AskUserResponse(
                            answer=str(result.get("answer") or ""),
                            selected_option=str(selected) if isinstance(selected, str) else None,
                            timed_out=result.get("timed_out") is True,
                        )
                    )

                def resolve(result: dict[str, object]) -> None:
                    finish(result, close=True)

                def dismiss_dialog(result: dict[str, object]) -> None:
                    finish(result, close=False)

                try:
                    options = [
                        {"label": option.label, "detail": option.detail}
                        for option in request.options
                    ]
                    dialog = build_ask_user_dialog(
                        palette,
                        question=request.question,
                        options=options,
                        allow_free_text=request.allow_free_text,
                        default_if_no_answer=request.default_if_no_answer,
                        on_answer=resolve,
                        on_dismiss=dismiss_dialog,
                    )
                    slot.show(dialog)
                    return await response
                finally:
                    # Stop (or shutdown/timeout) cancels this await. Without closing
                    # here the modal would stay on screen and block the window.
                    slot.close()
                    self._update_activity(
                        entry,
                        phase=previous_phase,
                        phase_detail=previous_detail,
                        waiting=False,
                    )

    # -- settings callbacks ---------------------------------------------

    def save_appearance(self, desktop: DesktopConfig) -> None:
        self.save_chat_options(desktop)
        self._apply_theme_properties()
        self.page.update()

    def save_chat_options(self, desktop: DesktopConfig) -> None:
        self.desktop_config = desktop
        save_desktop_config(self.desktop_path, desktop)
        if self._set_desktop is not None:
            self._set_desktop(desktop)

    def _update_core(self, **changes: object) -> None:
        """Persist selected core config fields; Engine pushes them to live sessions."""
        self.engine.update_runtime_config(**changes)  # type: ignore[arg-type]
        if self._set_core is not None:
            self._set_core(self.engine.config)

    def save_context(self, changes: Mapping[str, object]) -> None:
        self._update_core(
            compact_at_percent=changes["compact_at_percent"],
        )
        self._refresh()

    def _run_settings_action(
        self,
        action: Callable[[], object],
        *,
        success: str,
        closed_message: str = "Settings are not available",
        failure_prefix: str = "",
        returns_warnings: bool = False,
    ) -> tuple[str, bool]:
        """Run one synchronous Engine settings mutation and refresh the UI."""
        if self._closing:
            return (closed_message, True)
        try:
            result = action()
        except Exception as exc:  # noqa: BLE001 - surface validation/save errors
            msg = f"{failure_prefix}: {exc}" if failure_prefix else str(exc)
            return (msg, True)
        self._refresh()
        if returns_warnings and isinstance(result, tuple) and result:
            return ("; ".join(str(item) for item in result), True)
        return (success, False)

    def save_memory(
        self,
        memory: contracts.MemoryInput | contracts.MemoryUpdateInput | Mapping[str, object],
        memory_id: str | None = None,
    ) -> tuple[str, bool]:
        """Create or update one long-term memory; returns a status tuple."""
        return self._run_settings_action(
            lambda: self.engine.save_memory(
                memory,
                memory_id=memory_id,
                workspaces=self._memory_workspaces(),
            ),
            success="Saved",
            failure_prefix="Save failed",
        )

    def delete_memory(self, memory_id: str) -> tuple[str, bool]:
        """Delete one long-term memory; returns a status tuple."""
        return self._run_settings_action(
            lambda: self.engine.delete_memory(
                memory_id,
                workspaces=self._memory_workspaces(),
            ),
            success="Deleted",
            failure_prefix="Delete failed",
        )

    def refresh_memories(self) -> tuple[str, bool]:
        """Re-read memory records from disk and refresh the UI snapshot."""
        return self._run_settings_action(
            lambda: self.engine.reload_memories(workspaces=self._memory_workspaces()),
            success="Refreshed",
            failure_prefix="Refresh failed",
            returns_warnings=True,
        )

    def save_connection(
        self,
        connection: contracts.ConnectionInput | Mapping[str, object],
        existing_name: str | None = None,
        set_default: bool = False,
    ) -> tuple[str, bool]:
        """Add or update one saved connection; returns a (message, error) status."""
        return self._run_settings_action(
            lambda: self.engine.save_connection(
                connection,
                existing_name=existing_name,
                set_default=set_default,
            ),
            success="Saved",
            failure_prefix="Save failed",
        )

    async def list_connection_models(
        self,
        connection_name: str,
        force: bool = False,
    ) -> tuple[contracts.ModelOptionOutput, ...]:
        """Fetch compatible model options for one saved connection via on_core."""
        return await self.engine.list_models(connection_name, force=force)

    def delete_connection(self, connection_name: str) -> tuple[str, bool]:
        """Delete one saved connection; returns a (message, error) status."""
        return self._run_settings_action(
            lambda: self.engine.delete_connection(connection_name),
            success="Deleted",
            failure_prefix="Delete failed",
        )

    def set_default_connection(self, connection_name: str) -> tuple[str, bool]:
        """Mark one saved connection as the default; returns a status tuple."""
        return self._run_settings_action(
            lambda: self.engine.set_default_connection(connection_name),
            success="Saved",
            failure_prefix="Update failed",
        )

    def _open_folder(self, folder: Path, *, ignore_errors: bool = False) -> None:
        # The directory may not exist before first use; create it so opening works.
        folder.mkdir(parents=True, exist_ok=True)
        try:
            _open_directory(folder)
        except Exception:  # noqa: BLE001 - best-effort OS launcher
            if not ignore_errors:
                raise

    def open_config_folder(self) -> None:
        """Open the folder holding config.json and desktop.json."""
        if not self.engine.config_dir:
            return
        self._open_folder(Path(self.engine.config_dir))

    def open_skills_folder(self) -> None:
        """Open the user skills folder."""
        if not self.engine.skills_dir:
            return
        self._open_folder(Path(self.engine.skills_dir))

    def refresh_skills(self) -> tuple[str, bool]:
        """Re-scan skill files from disk and refresh the UI snapshot."""
        active_entry = self._entries.get(self._active_id)
        workspace = (
            Path(active_entry.session.snapshot().workspace)
            if active_entry is not None
            else None
        )
        return self._run_settings_action(
            lambda: self.engine.reload_skills(workspace),
            success="Refreshed",
            closed_message="Skills are not available",
            failure_prefix="Refresh failed",
            returns_warnings=True,
        )

    # -- MCP settings callbacks ------------------------------------------

    async def _run_mcp_action(
        self,
        action: Callable[[], Awaitable[tuple[str, ...]]],
        success_text: str,
    ) -> tuple[str, bool]:
        if self._closing:
            return ("MCP is not available", True)
        try:
            warnings = await action()
        except Exception as exc:  # noqa: BLE001 - surface config/save errors
            if self._closing:
                return ("MCP is not available", True)
            return (f"Could not update MCP servers: {exc}", True)
        if self._closing:
            return ("MCP is not available", True)
        self._refresh()
        if warnings:
            return ("; ".join(warnings), True)
        return (success_text, False)

    async def save_mcp_server(
        self,
        server: contracts.McpServerInput | Mapping[str, object],
        existing_name: str | None = None,
    ) -> tuple[str, bool]:
        return await self._run_mcp_action(
            lambda: self.engine.save_mcp_server(server, existing_name=existing_name),
            "Saved and connected",
        )

    async def set_mcp_server_enabled(self, server_name: str, enabled: bool) -> tuple[str, bool]:
        return await self._run_mcp_action(
            lambda: self.engine.set_mcp_server_enabled(server_name, enabled),
            "Saved and connected",
        )

    async def delete_mcp_server(self, server_name: str) -> tuple[str, bool]:
        return await self._run_mcp_action(
            lambda: self.engine.delete_mcp_server(server_name),
            "Saved and connected",
        )

    async def reload_mcp(self) -> tuple[str, bool]:
        return await self._run_mcp_action(self.engine.reload_mcp, "Reloaded")

    # -- permissions settings callbacks ----------------------------------

    def save_permissions(
        self,
        shell_rules: contracts.ShellRules | Mapping[str, Sequence[str]],
    ) -> tuple[str, bool]:
        return self._run_settings_action(
            lambda: self.engine.save_permissions(shell_rules),
            success="Saved",
            closed_message="Permissions are not available",
        )

    def reset_permissions(self) -> tuple[str, bool]:
        return self._run_settings_action(
            self.engine.reset_permissions,
            success="Reset to defaults",
            closed_message="Permissions are not available",
        )

    def reload_permissions(self) -> tuple[str, bool]:
        return self._run_settings_action(
            self.engine.reload_permissions,
            success="Reloaded",
            closed_message="Permissions are not available",
            returns_warnings=True,
        )

    def preview_shell_permission(
        self,
        shell_command: str,
        shell_rules: Mapping[str, Sequence[str]] | None = None,
    ) -> contracts.ShellPermissionPreviewOutput:
        return self.engine.preview_shell_permission(shell_command, shell_rules=shell_rules)

    def validate_shell_permission_rule(
        self, action: str, pattern: str
    ) -> contracts.RuleValidationOutput:
        return self.engine.validate_shell_permission_rule(action, pattern)

    # -- state -----------------------------------------------------------

    def _cancel_current(self) -> None:
        """Stop only the current turn; queued pending inputs stay queued."""
        if self._active_id not in self._entries:
            return
        entry = self.active
        entry.session.stop_current_turn()

    def _set_busy(
        self,
        entry: SessionEntry,
        busy: bool,
        *,
        phase: ActivityPhase = ActivityPhase.THINKING,
    ) -> None:
        entry.busy = busy
        entry.last_active_at = time.time()
        if busy:
            entry.unseen = False
            entry.activity_started = time.monotonic()
            entry.work_finished_seconds = None
            entry.activity_phase = phase
            entry.activity_phase_detail = ""
            entry.activity_waiting = False
            entry.activity_tool_calls = 0
            entry.activity_model_calls = 0
            entry.activity_stream_tool = ""
            entry.activity_stream_path = ""
            entry.activity_stream_chars = 0
            entry.activity_running_tools.clear()
        else:
            if entry.activity_started is not None:
                entry.activity_last_seconds = max(0, int(time.monotonic() - entry.activity_started))
            entry.activity_started = None
            entry.work_finished_seconds = None
            entry.activity_phase_detail = ""
            entry.activity_waiting = False
            entry.activity_stream_tool = ""
            entry.activity_stream_path = ""
            entry.activity_stream_chars = 0
            entry.activity_running_tools.clear()
            # A turn finishing in the background is the signal the row needs.
            if entry.session.session_id != self._active_id:
                entry.unseen = True
        self._sync_activity_ticker()
        self._refresh()

    def _any_entry_busy(self) -> bool:
        return any(item.busy for item in self._entries.values())

    def _any_entry_has_tasks(self) -> bool:
        return any(bool(item.session.snapshot().tasks) for item in self._entries.values())

    def _sync_activity_ticker(self) -> None:
        """Reconcile the activity poller with the current busy/task state."""
        self._activity_ticker.sync()

    async def _tick_activity(self) -> None:
        if self._closing or self._active_id not in self._entries:
            return
        changes: dict[str, object] = {}
        if self.active.busy:
            changes["activity"] = self._activity_snapshot(self.active)
        active_tasks = self.active.session.snapshot().tasks
        if active_tasks:
            changes["tasks"] = active_tasks
            changes["tasks_now"] = int(time.time())
        if changes:
            self._push_live_progress(**changes)

    async def _focus_composer(self) -> None:
        """Best-effort focus; the client may already be gone."""
        if self._closing or self.composer_input is None:
            return
        try:
            await self.composer_input.focus()
        except Exception:  # noqa: BLE001 - focus is best-effort
            pass

    # -- shutdown --------------------------------------------------------

    def _begin_shutdown(self) -> None:
        """Enter CLOSING once and schedule the single shutdown task."""
        if not self._lifetime.begin_closing():
            return
        self.page.run_task(self._shutdown)

    def quit(self) -> None:
        self._begin_shutdown()

    def _on_window_event(self, event: ft.WindowEvent) -> None:
        if event.type == ft.WindowEventType.ENTER_FULL_SCREEN:
            self._fullscreen = True
            self._push(window_fullscreen=True)
            return
        if event.type == ft.WindowEventType.LEAVE_FULL_SCREEN:
            self._fullscreen = False
            self._push(window_fullscreen=False)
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
