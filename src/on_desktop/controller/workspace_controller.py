"""Workspace and conversation-tab navigation controller."""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from on_core import Session, contracts

from ..formatting import format_workspace
from ..state.transcript import add_note
from ..state.ui_state import Page, ProjectItem, SessionTab
from .runtime import ControllerRuntime
from .session_controller import SessionController
from .session_registry import SessionEntry
from .window import _open_directory

logger = logging.getLogger(__name__)


class WorkspaceController:
    """Owns tracked projects, session tabs, and workspace switching."""

    def __init__(
        self,
        runtime: ControllerRuntime,
        sessions: SessionController,
    ) -> None:
        self._rt = runtime
        self._sessions = sessions
        self._is_modal_open: Callable[[], bool] = lambda: False
        self._pick_workspace: Callable[[], Awaitable[None]] | None = None
        self._close_page: Callable[[], None] = lambda: None
        self._clear_suggestions: Callable[[], None] = lambda: None
        self._seed_composer: Callable[[str], None] = lambda _text: None
        self._focus_composer: Callable[[], Awaitable[None]] | None = None

    def bind_collaborators(
        self,
        *,
        is_modal_open: Callable[[], bool],
        pick_workspace: Callable[[], Awaitable[None]],
        close_page: Callable[[], None],
        clear_suggestions: Callable[[], None],
        seed_composer: Callable[[str], None],
        focus_composer: Callable[[], Awaitable[None]],
    ) -> None:
        self._is_modal_open = is_modal_open
        self._pick_workspace = pick_workspace
        self._close_page = close_page
        self._clear_suggestions = clear_suggestions
        self._seed_composer = seed_composer
        self._focus_composer = focus_composer

    def sync_workspace(self) -> None:
        """Project ONLY the workspace slice (projects and sidebar session tabs)."""
        if self._rt.engine.status().state == contracts.EngineState.TERMINATED:
            return
        entries = self._rt.registry.entries
        active_entry = self._rt.active_entry()
        active_ws_key = (
            active_entry.session.snapshot().workspace if active_entry is not None else ""
        )
        tabs: list[SessionTab] = []
        sessions_by_key: dict[str, list[SessionTab]] = {}
        for item in entries.values():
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
                active=item is active_entry,
                busy=item.busy,
                unseen=item.unseen,
                last_active_at=item.last_active_at,
                workspace_missing=not item_status.workspace_available,
            )
            tabs.append(tab)
            sessions_by_key.setdefault(item_key, []).append(tab)
        projects: list[ProjectItem] = []
        project_entries: list[tuple[str, bool]] = [
            (project.path, project.exists) for project in self._rt.engine.projects()
        ]
        known_project_keys = {key for key, _exists in project_entries}
        for key in sessions_by_key:
            if key not in known_project_keys:
                project_entries.append((key, Path(key).is_dir()))
                known_project_keys.add(key)
        for key, exists in project_entries:
            ws_path = Path(key)
            proj_tabs = tuple(
                sorted(
                    sessions_by_key.get(key, ()),
                    key=lambda tab: (-entries[tab.id].created_seq, tab.id),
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
        self._rt.stores.workspace.update(
            projects=tuple(projects),
            sessions=tuple(tabs),
            sessions_busy=self._sessions.any_entry_busy(),
        )

    def ordered_session_ids(self) -> list[str]:
        """Session IDs in the exact top-to-bottom order displayed in the sidebar."""
        ordered: list[str] = []
        for project in self._rt.stores.workspace.projects:
            for tab in project.sessions:
                ordered.append(tab.id)
        if ordered:
            return ordered
        return [
            sid
            for sid, item in sorted(
                self._rt.registry.entries.items(),
                key=lambda pair: (-pair[1].created_seq, pair[0]),
            )
            if not item.draft and not item.closing
        ]

    async def new_chat(self, workspace: str | Path | None = None) -> None:
        if self._rt.closing or self._is_modal_open():
            return
        if workspace is None:
            if not self._rt.engine.projects():
                if self._pick_workspace is not None:
                    await self._pick_workspace()
                return
            if self._rt.stores.shell.page != Page.CHAT:
                self._close_page()
            await self.discard_drafts()
            if self._rt.closing:
                return
            self._rt.set_active_id("")
            self._clear_suggestions()
            self._seed_composer("")
            self.sync_workspace()
            self._sessions.sync_active_chat()
            return
        if self._rt.stores.shell.page != Page.CHAT:
            self._close_page()
        target = Path(workspace).expanduser()
        if not target.is_dir():
            matching = self.entries_for_project(self.project_key(target))
            if matching:
                self.switch_session(matching[0][0])
            return
        opened = await self.open_session(target)
        if self._rt.closing:
            return
        if opened:
            try:
                self._rt.engine.add_project(target)
            except Exception as exc:  # noqa: BLE001 - store errors must not skip refresh
                logger.warning("Could not register project %s: %s", target, exc)
        self.sync_workspace()
        self._sessions.sync_active_chat()

    async def activate_workspace(self, workspace: Path) -> None:
        """Open a fresh draft session in ``workspace``."""
        if self._rt.closing:
            return
        if self._rt.stores.shell.page != Page.CHAT:
            self._close_page()
        opened = await self.open_session(workspace)
        if self._rt.closing:
            return
        if opened:
            try:
                self._rt.engine.add_project(workspace)
            except Exception as exc:  # noqa: BLE001 - store errors must not skip refresh
                logger.warning("Could not register project %s: %s", workspace, exc)
        self.sync_workspace()
        self._sessions.sync_active_chat()

    def open_project_folder(self, path: str | Path) -> None:
        """Reveal a tracked project folder in the OS file manager."""
        target = Path(path).expanduser()
        if target.is_dir():
            _open_directory(target)

    def project_key(self, path: str | Path) -> str:
        candidate = Path(path).expanduser()
        try:
            return str(candidate.resolve())
        except OSError:
            return str(candidate)

    def entries_for_project(self, normalized_path: str) -> list[tuple[str, SessionEntry]]:
        return [
            (sid, item)
            for sid, item in self._rt.registry.entries.items()
            if self.project_key(item.workspace) == normalized_path
        ]

    async def remove_project(self, path: str | Path) -> None:
        """Unregister a project and delete its saved conversation records only."""
        if self._rt.closing:
            return
        target = self.project_key(path)
        matching = self.entries_for_project(target)
        if any(item.has_live_work() for _, item in matching):
            return

        matching_ids = {sid for sid, _ in matching}
        claimed: list[tuple[str, SessionEntry]] = []
        for sid, item in matching:
            if item.begin_close():
                claimed.append((sid, item))
        if claimed:
            self._rt.notify_active_change()

        if self._rt.active_id in matching_ids:
            self._rt.set_active_id("")
            self._seed_composer("")

        for sid, item in claimed:
            await self._sessions.close_entry_quietly(item)
            if self._rt.closing:
                return
            self._rt.registry.detach_closing(sid, item)
        try:
            self._rt.engine.remove_project(target)
        except Exception as exc:  # noqa: BLE001 - report store failure without crashing UI
            self._sessions.note_active_failure("Could not remove project", exc)

        self.sync_workspace()
        self._sessions.sync_active_chat()

    def detach_draft(self, entry: SessionEntry) -> bool:
        """Remove a discardable draft from the registry, claiming its closure."""
        return self._rt.registry.discard_draft(entry)

    async def discard_drafts(self, *, keep: str = "") -> None:
        """Close and drop any unused blank drafts other than ``keep``."""
        if self._rt.closing:
            return
        for sid, item in list(self._rt.registry.entries.items()):
            if sid == keep:
                continue
            if self._rt.closing:
                return
            if not self.detach_draft(item):
                continue
            await self._sessions.close_entry_quietly(item)

    async def open_session(self, workspace: Path) -> bool:
        """Create, bind, start, and activate an in-memory draft in ``workspace``."""
        if self._rt.closing:
            return False
        previous_active = self._rt.active_id
        session: Session | None = None
        entry: SessionEntry | None = None
        try:
            session = self._rt.engine.create_session(workspace)
            entry = self._sessions.register_entry(session, draft=True)
            self._rt.set_active_id(session.session_id)
            await self._sessions.start_session(entry)
            if self._rt.closing:
                return False
            if self._rt.startup_warnings:
                self._sessions.emit_event(entry, add_note, "\n".join(self._rt.startup_warnings))
                self._rt.startup_warnings.clear()
            await self.discard_drafts(keep=session.session_id)
            if self._rt.closing:
                return False
            self._rt.stores.shell.update(page=Page.CHAT, settings_panel="")
            self._seed_composer("")
            return True
        except Exception as exc:  # noqa: BLE001 - keep existing sessions usable
            if session is not None:
                self._rt.registry.entries.pop(session.session_id, None)
                await self._sessions.close_quietly(session)
            if self._rt.closing:
                return False
            entries = self._rt.registry.entries
            if previous_active in entries:
                self._rt.set_active_id(previous_active)
            elif entries:
                self._rt.set_active_id(next(iter(entries)))
            else:
                self._rt.set_active_id("")
            message = f"Could not open session: {type(exc).__name__}: {exc}"
            active = self._rt.active_entry()
            if active is not None:
                self._sessions.emit_event(active, add_note, message)
            else:
                self._rt.startup_warnings.append(message)
                self._rt.show_toast(message, error=True)
            return False
        finally:
            if not self._rt.closing and self._rt.active_entry() is not None:
                self.sync_workspace()
                self._sessions.sync_active_chat()
                if self._focus_composer is not None:
                    await self._focus_composer()

    def switch_session(self, session_id: str) -> None:
        """Activate an existing conversation; running turns keep going."""
        if self._rt.closing or self._is_modal_open():
            return
        entry = self._rt.registry.get(session_id)
        if entry is None or entry.closing:
            return
        if session_id == self._rt.active_id:
            if self._rt.stores.shell.page != Page.CHAT:
                self._close_page()
            return
        previous = self._rt.active_entry()
        if previous is not None and self.detach_draft(previous):
            self._rt.run_task(self._sessions.close_entry_quietly, previous)
        entry.unseen = False
        entry.last_active_at = time.time()
        self._rt.set_active_id(session_id)
        self._rt.stores.shell.update(page=Page.CHAT, settings_panel="")
        self._clear_suggestions()
        self._seed_composer("")
        self.sync_workspace()
        self._sessions.sync_active_chat()
        if self._focus_composer is not None:
            self._rt.run_task(self._focus_composer)

    def delete_active_session(self) -> None:
        """Delete the active session directly (used by the read-only archive bar)."""
        if self._rt.closing or self._rt.active_entry() is None:
            return
        self.request_close_session(self._rt.active_id)

    def request_close_session(self, session_id: str) -> None:
        if self._rt.closing:
            return
        self._rt.run_task(self.close_session, session_id)

    async def close_session(self, session_id: str) -> None:
        entry = self._rt.registry.get(session_id)
        if entry is None:
            return
        await self.remove_session_entry(session_id, entry)

    async def remove_session_entry(self, session_id: str, entry: SessionEntry) -> None:
        """Remove one session entry, its record, and keep a clean active draft."""
        if self._rt.closing or not entry.begin_close():
            return
        self._rt.notify_active_change()
        was_active = session_id == self._rt.active_id
        if was_active:
            await self.open_session(entry.workspace)
            if self._rt.closing:
                return
            if self._rt.active_id == session_id:
                entry.abort_close()
                return
        if entry.stream is not None:
            entry.stream.close()
        try:
            await entry.session.close()
        except Exception as exc:  # noqa: BLE001 - continue removing entry
            if not self._rt.closing:
                self._sessions.note_active_failure("Session close failed", exc)
        if self._rt.closing:
            return
        entry.mark_closed()
        self._rt.registry.detach_closing(session_id, entry)
        if self._rt.persist and entry.persisted:
            try:
                self._rt.engine.delete_session(session_id)
            except Exception as exc:  # noqa: BLE001 - record is orphaned
                self._sessions.note_active_failure("Could not delete session", exc)
        if was_active and self._rt.active_entry() is not None:
            self._seed_composer("")
        self.sync_workspace()
        self._sessions.sync_active_chat()
