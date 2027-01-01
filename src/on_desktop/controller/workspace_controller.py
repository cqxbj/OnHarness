# pyright: reportAttributeAccessIssue=false
"""Workspace and conversation-tab navigation commands."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from on_core import Engine, Session

from ..state.transcript import (
    add_note,
)
from ..state.ui_state import (
    Page,
)
from .session_registry import SessionEntry
from .window import (
    _open_directory,
)

logger = logging.getLogger(__name__)


class WorkspaceControllerMixin:
    """Project/workspace lifecycle and session tab switching."""

    engine: Engine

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
                self.engine.add_project(target)
            except Exception as exc:  # noqa: BLE001 - store errors must not skip refresh
                logger.warning("Could not register project %s: %s", target, exc)
        self._refresh()

    async def _activate_workspace(self, workspace: Path) -> None:
        """Open a fresh draft session in ``workspace``."""
        if self._closing:
            return
        if self._page != Page.CHAT:
            self.close_page()
        opened = await self._open_session(workspace)
        if self._closing:
            return
        if opened:
            try:
                self.engine.add_project(workspace)
            except Exception as exc:  # noqa: BLE001 - store errors must not skip refresh
                logger.warning("Could not register project %s: %s", workspace, exc)
        self._refresh()

    def open_project_folder(self, path: str | Path) -> None:
        """Reveal a tracked project folder in the OS file manager."""
        target = Path(path).expanduser()
        if target.is_dir():
            _open_directory(target)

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

        self._refresh()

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
        if was_active and self._active_id in self._entries:
            self._seed_composer("")
        self._refresh()
