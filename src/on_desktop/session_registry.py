"""Session entry state and registry for the desktop frontend.

The host owns several conversations at once. ``SessionRegistry`` is the single
owner of their open set and active selection, while ``SessionPhase`` and
``SessionEntry`` make the legal lifecycle transitions explicit (draft ->
open, any -> closing -> closed).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from on_core import Session

from .state.transcript import Transcript, TranscriptStream
from .state.ui_state import ActivityPhase

__all__ = ["SessionEntry", "SessionPhase", "SessionRegistry"]


class SessionPhase(StrEnum):
    """Lifecycle phase of one desktop session entry."""

    DRAFT = "draft"
    """Untouched blank conversation; memory-only and hidden from the sidebar."""

    OPEN = "open"
    """Committed conversation; may be idle or running work."""

    CLOSING = "closing"
    """Exclusive close/removal is in progress; turn callbacks stop updating UI."""

    CLOSED = "closed"
    """Resources released and the entry is detached from the registry."""


@dataclass
class SessionEntry:
    """One open conversation and its frontend run state."""

    session: Session
    transcript: Transcript
    phase: SessionPhase = SessionPhase.OPEN
    stream: TranscriptStream | None = None
    title: str | None = None
    busy: bool = False
    unseen: bool = False
    last_active_at: float = 0.0
    created_seq: int = 0
    activity_started: float | None = None
    activity_last_seconds: int | None = None
    work_finished_seconds: int | None = None
    activity_phase: ActivityPhase = ActivityPhase.THINKING
    activity_phase_detail: str = ""
    activity_waiting: bool = False
    activity_agents: set[str] = field(default_factory=set)
    activity_tool_calls: int = 0
    activity_agent_calls: int = 0
    activity_model_calls: int = 0
    # Live work detail: arguments currently streaming out of the model, and
    # tools currently executing (call id -> (tool name, short target)).
    activity_stream_tool: str = ""
    activity_stream_path: str = ""
    activity_stream_chars: int = 0
    activity_running_tools: dict[str, tuple[str, str]] = field(default_factory=dict)
    # Avoid repeating the same storage failure on every save point.
    save_warning_shown: bool = False
    # Persisted tracks whether a record exists on disk.
    persisted: bool = False
    _phase_before_close: SessionPhase | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    @property
    def id(self) -> str:
        """Stable session id used as the registry key."""
        return self.session.session_id

    @property
    def workspace(self) -> Path:
        """Current workspace path reported by the bound session."""
        return Path(self.session.snapshot().workspace)

    @property
    def draft(self) -> bool:
        """Whether this entry is still an untouched draft."""
        return self.phase is SessionPhase.DRAFT

    @draft.setter
    def draft(self, value: bool) -> None:
        if value and self.phase is SessionPhase.OPEN:
            self.phase = SessionPhase.DRAFT
        elif not value and self.phase is SessionPhase.DRAFT:
            self.phase = SessionPhase.OPEN

    @property
    def closing(self) -> bool:
        """Whether this entry is owned by an in-flight close/removal."""
        return self.phase is SessionPhase.CLOSING

    @closing.setter
    def closing(self, value: bool) -> None:
        if value:
            self.begin_close()
        elif self.phase is SessionPhase.CLOSING:
            self.abort_close()

    def has_live_work(self) -> bool:
        """Whether a turn, queued input, or background task is still active.

        A turn can finish while a background shell task or subagent is still
        running, so the host-local ``busy`` mirror alone is not enough for
        removal/discard decisions.
        """
        if self.busy:
            return True
        status = self.session.status()
        if status.busy or status.pending_inputs:
            return True
        return bool(self.session.snapshot().tasks)

    def is_discardable_draft(self) -> bool:
        """An idle draft with no accepted input may be closed and dropped."""
        return self.phase is SessionPhase.DRAFT and not self.has_live_work()

    def promote(self) -> None:
        """DRAFT -> OPEN once the first non-command input is accepted."""
        if self.phase is SessionPhase.DRAFT:
            self.phase = SessionPhase.OPEN

    def begin_close(self) -> bool:
        """Claim exclusive ownership of closing this entry.

        DRAFT/OPEN -> CLOSING. Returns ``False`` when another caller already
        owns the close, making concurrent deletion idempotent.
        """
        if self.phase in (SessionPhase.CLOSING, SessionPhase.CLOSED):
            return False
        self._phase_before_close = self.phase
        self.phase = SessionPhase.CLOSING
        return True

    def abort_close(self) -> None:
        """CLOSING -> previous phase when removal must be abandoned."""
        if self.phase is SessionPhase.CLOSING:
            self.phase = self._phase_before_close or SessionPhase.OPEN
            self._phase_before_close = None

    def mark_closed(self) -> None:
        """CLOSING -> CLOSED after resources have been released."""
        self.phase = SessionPhase.CLOSED
        self._phase_before_close = None


class SessionRegistry:
    """Owns the open session map and active selection for one window."""

    def __init__(self) -> None:
        self._entries: dict[str, SessionEntry] = {}
        self._active_id = ""

    @property
    def entries(self) -> dict[str, SessionEntry]:
        """Open entries keyed by session id (read-only by convention)."""
        return self._entries

    @property
    def active_id(self) -> str:
        return self._active_id

    def set_active_id(self, session_id: str) -> None:
        self._active_id = session_id

    @property
    def active(self) -> SessionEntry | None:
        return self._entries.get(self._active_id)

    def get(self, session_id: str) -> SessionEntry | None:
        return self._entries.get(session_id)

    def register(self, entry: SessionEntry) -> None:
        self._entries[entry.id] = entry

    def discard_draft(self, entry: SessionEntry) -> bool:
        """Claim and detach an idle draft; returns whether this call won."""
        if not entry.is_discardable_draft() or not entry.begin_close():
            return False
        self._entries.pop(entry.id, None)
        if self._active_id == entry.id:
            self._active_id = ""
        return True

    def detach_closing(self, session_id: str, entry: SessionEntry) -> bool:
        """Remove an entry only if ``entry`` still owns its registry slot."""
        if self._entries.get(session_id) is not entry:
            return False
        self._entries.pop(session_id, None)
        if self._active_id == session_id:
            self._active_id = ""
        return True

    def remove(self, session_id: str) -> SessionEntry | None:
        """Remove any entry by id and clear active when it pointed there."""
        entry = self._entries.pop(session_id, None)
        if self._active_id == session_id:
            self._active_id = ""
        return entry

    def clear_active(self) -> None:
        self._active_id = ""
