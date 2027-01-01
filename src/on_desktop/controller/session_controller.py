# pyright: reportAttributeAccessIssue=false
"""Session lifecycle, transcript events, activity, and per-session settings."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable

from on_core import Session, contracts, events

from ..formatting import (
    partial_tool_path,
    title_from_text,
    tool_target,
)
from ..state.transcript import (
    StreamKind,
    Transcript,
    TranscriptStream,
    add_note,
    add_tool,
    add_user,
    end_turn,
    set_tool_result,
)
from ..state.transcript_codec import encode_transcript
from ..state.ui_state import (
    ActivityPhase,
    ActivitySnapshot,
    Page,
)
from .session_registry import SessionEntry, SessionPhase

logger = logging.getLogger(__name__)


class SessionControllerMixin:
    """Session lifecycle, transcript events, and activity state."""

    _next_created_seq: int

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
        if self._page == Page.CHAT and entry.session.session_id == self._active_id:
            self.set_transcript(entry.transcript)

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
                if not entry.activity_waiting and entry.activity_phase != ActivityPhase.RESPONDING:
                    entry.activity_phase = ActivityPhase.RESPONDING
                    entry.activity_phase_detail = ""
                    phase_changed = True
            elif kind == StreamKind.THINKING and delta:
                if entry.work_finished_seconds is not None:
                    entry.work_finished_seconds = None
                    phase_changed = True
                if not entry.activity_waiting and entry.activity_phase != ActivityPhase.THINKING:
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
        self.update_composer(web_search_enabled=bool(enabled))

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
