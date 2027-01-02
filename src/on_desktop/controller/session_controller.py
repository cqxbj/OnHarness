"""Session lifecycle, transcript events, activity, and per-session settings."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from on_core import Session, contracts, events

from ..formatting import (
    format_workspace,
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
from ..state.ui_state import ActivityPhase, ActivitySnapshot, Page
from .runtime import ControllerRuntime
from .session_registry import SessionEntry, SessionPhase
from .window import _ActivityTicker

logger = logging.getLogger(__name__)


class SessionController:
    """Owns session entries, event routing, activity timers, and persistence."""

    def __init__(self, runtime: ControllerRuntime) -> None:
        self._rt = runtime
        self._next_created_seq = 1
        self._on_confirm: (
            Callable[[SessionEntry, str, dict[str, object]], Awaitable[str]] | None
        ) = None
        self._on_ask_user: (
            Callable[
                [SessionEntry, contracts.AskUserRequest],
                Awaitable[contracts.AskUserResponse],
            ]
            | None
        ) = None
        self._on_local_command: Callable[[SessionEntry, str], Awaitable[bool]] | None = None
        self._on_focus_composer: Callable[[], Awaitable[None]] | None = None
        self._on_sync_workspace: Callable[[], None] | None = None
        self._activity_ticker = _ActivityTicker(
            runtime.page,
            should_run=lambda: (
                not runtime.closing and (self.any_entry_busy() or self.any_entry_has_tasks())
            ),
            tick=self.tick_activity,
        )

    def bind_collaborators(
        self,
        *,
        on_confirm: Callable[[SessionEntry, str, dict[str, object]], Awaitable[str]],
        on_ask_user: Callable[
            [SessionEntry, contracts.AskUserRequest],
            Awaitable[contracts.AskUserResponse],
        ],
        on_local_command: Callable[[SessionEntry, str], Awaitable[bool]],
        on_focus_composer: Callable[[], Awaitable[None]],
        on_sync_workspace: Callable[[], None],
    ) -> None:
        self._on_confirm = on_confirm
        self._on_ask_user = on_ask_user
        self._on_local_command = on_local_command
        self._on_focus_composer = on_focus_composer
        self._on_sync_workspace = on_sync_workspace

    def stop_ticker(self) -> None:
        self._activity_ticker.stop()

    def register_entry(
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
        elif created_seq >= self._next_created_seq:
            self._next_created_seq = created_seq + 1
        entry = SessionEntry(
            session=session,
            transcript=transcript if transcript is not None else Transcript([]),
            phase=SessionPhase.DRAFT if draft else SessionPhase.OPEN,
            title=title,
            last_active_at=(last_active_at if last_active_at is not None else time.time()),
            persisted=persisted,
            created_seq=created_seq,
        )
        entry.stream = TranscriptStream(lambda mutator: self.apply_transcript(entry, mutator))
        self._rt.registry.register(entry)
        return entry

    def apply_transcript(
        self,
        entry: SessionEntry,
        mutator: Callable[[Transcript], Transcript],
    ) -> None:
        entry.transcript = mutator(entry.transcript)
        # Keep background turns updating stored transcript data without pushing
        # high-frequency stream updates into the Settings page.
        if (
            self._rt.stores.shell.page == Page.CHAT
            and entry.session.session_id == self._rt.active_id
        ):
            self._rt.stores.transcript.set_transcript(
                entry.transcript,
                session_id=entry.session.session_id,
            )

    def save_entry(self, entry: SessionEntry) -> None:
        """Persist one idle entry through Engine.

        Untouched blank drafts stay in memory until the user sends a message.
        Storage failures never change a turn's outcome: they add one visible
        note and leave the previous record untouched.
        """
        if not self._rt.persist or entry.draft:
            return
        try:
            self._rt.engine.save_session(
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

    def _mark_save_failure(self, entry: SessionEntry, exc: Exception) -> None:
        if entry.save_warning_shown:
            return
        entry.save_warning_shown = True
        message = f"Could not save session: {type(exc).__name__}: {exc}"
        self.emit_event(entry, add_note, message)
        self._rt.show_toast(message, error=True)

    async def cancel_task(self, entry: SessionEntry) -> None:
        """Stop queued work and wait briefly for core session idle."""
        try:
            entry.session.stop_current_turn(discard_pending=True)
            await asyncio.wait_for(entry.session.wait_until_idle(), timeout=2.0)
        except (Exception, asyncio.TimeoutError):  # noqa: BLE001 - shutdown continues
            return

    async def close_quietly(self, session: Session) -> None:
        """Close a session during cleanup without letting errors mask callers."""
        try:
            await session.close()
        except Exception:  # noqa: BLE001 - best-effort cleanup
            pass

    async def close_entry_quietly(self, entry: SessionEntry) -> None:
        """Cancel stream flusher, close session, and finish CLOSING -> CLOSED."""
        if entry.stream is not None:
            entry.stream.close()
        await self.close_quietly(entry.session)
        entry.mark_closed()

    def close_all_streams(self) -> None:
        for entry in self._rt.registry.entries.values():
            if entry.stream is not None:
                entry.stream.close()

    def note_active_failure(self, label: str, exc: Exception) -> None:
        """Surface a background failure on the active tab or via global toast."""
        message = f"{label}: {type(exc).__name__}: {exc}"
        entry = self._rt.active_entry()
        if entry is not None and not entry.closing:
            self.emit_event(entry, add_note, message)
        else:
            self._rt.show_toast(message, error=True)

    def activity_snapshot(self, entry: SessionEntry) -> ActivitySnapshot:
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

    def update_activity(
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
        self.push_activity_for(entry)

    def push_live_progress(self, **changes: Any) -> None:
        """Publish chat activity/usage only while the chat page is visible."""
        if self._rt.stores.shell.page == Page.CHAT:
            self._rt.stores.conversation.update(**changes)

    def push_activity_for(self, entry: SessionEntry) -> None:
        """Push live activity for the active conversation."""
        if entry.session.session_id == self._rt.active_id:
            self.push_live_progress(activity=self.activity_snapshot(entry))

    def emit_text(self, entry: SessionEntry, kind: StreamKind, delta: str) -> None:
        if entry.activity_started is not None:
            phase_changed = False
            if kind == StreamKind.ANSWER and delta.strip():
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
                self.push_activity_for(entry)
        stream = entry.stream
        if stream is not None:
            stream.emit_text(kind, delta)

    def emit_event(
        self,
        entry: SessionEntry,
        fn: Callable[..., Transcript],
        *args: object,
    ) -> None:
        stream = entry.stream
        if stream is not None:
            stream.emit_event(fn, *args)

    async def start_session(self, entry: SessionEntry) -> None:
        async def _confirm(request: contracts.ConfirmRequest) -> str:
            if self._on_confirm is None:
                return contracts.ConfirmDecision.DENY
            return await self._on_confirm(entry, request.tool_name, request.args)

        async def _ask_user(request: contracts.AskUserRequest) -> contracts.AskUserResponse:
            if self._on_ask_user is None:
                return contracts.AskUserResponse(
                    answer=request.default_if_no_answer,
                    selected_option=None,
                    timed_out=True,
                )
            return await self._on_ask_user(entry, request)

        async def _local_command(text: str) -> bool:
            if self._on_local_command is None:
                return False
            return await self._on_local_command(entry, text)

        await entry.session.start(
            on_event=lambda event: self.on_event(entry, event),
            on_confirm=_confirm,
            on_ask_user=_ask_user,
            on_local_command=_local_command,
        )

    def on_event(self, entry: SessionEntry, event: events.SessionEvent) -> None:
        """Route one typed session event to the per-kind UI handlers."""
        match event:
            case events.TextDeltaSessionEvent(text=text):
                self.emit_text(entry, StreamKind.ANSWER, text)
            case events.ThinkingDeltaSessionEvent(text=text):
                self.emit_text(entry, StreamKind.THINKING, text)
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
                self.emit_event(entry, add_note, text)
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
        if entry.session.session_id != self._rt.active_id:
            return
        changes: dict[str, Any] = {"checklist": checklist}
        if not checklist:
            changes["checklist_expanded"] = False
        self.push_live_progress(**changes)

    def _on_tasks(
        self,
        entry: SessionEntry,
        tasks: tuple[contracts.TaskOutput, ...],
    ) -> None:
        self.sync_activity_ticker()
        if entry.session.session_id != self._rt.active_id:
            return
        changes: dict[str, Any] = {"tasks": tasks, "tasks_now": int(time.time())}
        if not tasks:
            changes["tasks_expanded"] = False
        self.push_live_progress(**changes)

    def _on_usage(
        self,
        entry: SessionEntry,
        usage: contracts.ContextUsageOutput,
    ) -> None:
        if entry.activity_started is not None:
            entry.activity_model_calls += 1
        if entry.session.session_id == self._rt.active_id:
            self.push_live_progress(
                usage=usage,
                activity=self.activity_snapshot(entry),
            )

    def _on_tool_stream(self, entry: SessionEntry, name: str, raw_args: str) -> None:
        """Report throttled progress while a tool call's arguments stream."""
        if entry.activity_started is None:
            return
        entry.work_finished_seconds = None
        entry.activity_stream_tool = name
        entry.activity_stream_path = partial_tool_path(raw_args)
        entry.activity_stream_chars = len(raw_args)
        self.push_activity_for(entry)

    def _on_tool(
        self,
        entry: SessionEntry,
        name: str,
        args: dict[str, object],
        tool_call_id: str | None,
        correlation_id: str | None,
    ) -> None:
        self.emit_event(entry, add_tool, name, args, tool_call_id or "", correlation_id)
        if entry.activity_started is not None:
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
        self.update_activity(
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
        self.emit_event(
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
        entry.activity_stream_tool = ""
        entry.activity_stream_path = ""
        entry.activity_stream_chars = 0
        key = correlation_id or tool_call_id or name
        entry.activity_running_tools.pop(key, None)
        self.update_activity(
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
        entry.promote()
        for text in user_messages:
            self.emit_event(entry, add_user, text)
        if entry.title is None and user_messages:
            entry.title = title_from_text(user_messages[0])
        self._set_busy(entry, True)
        self.sync_active_chat()
        self._notify_workspace_sync()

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
        self.emit_event(entry, end_turn, elapsed)
        note = "Task cancelled" if cancelled else error
        if note is not None:
            self.emit_event(entry, add_note, note)
        self._set_busy(entry, False)
        self.save_entry(entry)
        self.sync_active_chat()
        self._notify_workspace_sync()
        if (
            entry.session.session_id == self._rt.active_id
            and not self._rt.closing
            and self._on_focus_composer is not None
        ):
            self._rt.run_task(self._on_focus_composer)

    async def clear_conversation(self, entry: SessionEntry) -> None:
        """Cancel background tasks, then clear core and desktop conversation state."""
        try:
            await entry.session.cancel_background_tasks()
            entry.session.clear_conversation()
        except Exception as exc:  # noqa: BLE001 - report in the transcript
            self.emit_event(entry, add_note, f"{type(exc).__name__}: {exc}")
            self.sync_active_chat()
            return
        if entry.stream is not None:
            entry.stream.close()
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
        self.apply_transcript(entry, lambda _t: Transcript([]))
        self.save_entry(entry)
        self.sync_active_chat()
        self._notify_workspace_sync()
        if self._on_focus_composer is not None:
            await self._on_focus_composer()

    async def compact_current(self) -> None:
        entry = self._rt.active_entry()
        if self._rt.closing or entry is None or entry.busy:
            return
        session = entry.session
        self._set_busy(entry, True, phase=ActivityPhase.COMPACTING)
        self.emit_event(entry, add_note, "Compacting context…")
        try:
            await session.compact()
        except asyncio.CancelledError:
            if not self._rt.closing:
                self.emit_event(entry, add_note, "Compaction cancelled")
            raise
        except Exception as exc:  # noqa: BLE001 - report in the transcript
            if not self._rt.closing:
                self.emit_event(
                    entry,
                    add_note,
                    f"Context compaction failed: {type(exc).__name__}: {exc}",
                )
        finally:
            if not self._rt.closing:
                self._set_busy(entry, False)
                self.save_entry(entry)
                self.sync_active_chat()
                self._notify_workspace_sync()

    def _save_setting_change(self, entry: SessionEntry) -> None:
        if not entry.busy:
            self.save_entry(entry)

    def set_agent(self, name: str) -> None:
        entry = self._rt.active_entry()
        if self._rt.closing or entry is None:
            return
        view = entry.session.snapshot()
        if name not in view.agent_names:
            return
        try:
            entry.session.switch_agent(name)
        except ValueError:
            self.sync_composer()
            return
        self._save_setting_change(entry)
        self.sync_composer()

    def set_reasoning_effort(self, effort: str) -> None:
        entry = self._rt.active_entry()
        if self._rt.closing or entry is None:
            return
        try:
            entry.session.set_reasoning_effort(effort)
        except ValueError:
            return
        self._save_setting_change(entry)
        self.sync_composer()

    def set_web_search(self, enabled: bool) -> None:
        entry = self._rt.active_entry()
        if self._rt.closing or entry is None:
            return
        try:
            entry.session.set_web_search_enabled(bool(enabled))
        except ValueError:
            return
        self._save_setting_change(entry)
        self._rt.stores.composer.update(web_search_enabled=bool(enabled))

    def set_session_connection(
        self,
        name: str,
        *,
        model: str | None = None,
        context_window: int | None = None,
    ) -> None:
        """Switch the active conversation's connection, model, and context window."""
        self.set_entry_connection(
            self._rt.active_entry(),
            name,
            model=model,
            context_window=context_window,
        )

    def set_entry_connection(
        self,
        entry: SessionEntry | None,
        name: str,
        *,
        model: str | None = None,
        context_window: int | None = None,
    ) -> None:
        """Apply a connection choice to one captured session entry."""
        if self._rt.closing or entry is None or entry.closing:
            return
        if self._rt.registry.get(entry.id) is not entry:
            return
        try:
            entry.session.set_connection(name, model=model, context_window=context_window)
        except (RuntimeError, ValueError) as exc:
            self.emit_event(entry, add_note, f"Could not switch model: {exc}")
            return
        self._save_setting_change(entry)
        if entry.id == self._rt.active_id:
            self.sync_active_chat()

    def cancel_current(self) -> None:
        """Stop only the current turn; queued pending inputs stay queued."""
        entry = self._rt.active_entry()
        if entry is None:
            return
        entry.session.stop_current_turn()

    def toggle_checklist(self) -> None:
        conv = self._rt.stores.conversation
        if not conv.checklist:
            conv.update(checklist_expanded=False)
            return
        conv.update(tasks_expanded=False, checklist_expanded=not conv.checklist_expanded)

    def close_checklist(self) -> None:
        self._rt.stores.conversation.update(checklist_expanded=False)

    def toggle_tasks(self) -> None:
        conv = self._rt.stores.conversation
        if not conv.tasks:
            conv.update(tasks_expanded=False)
            return
        conv.update(checklist_expanded=False, tasks_expanded=not conv.tasks_expanded)

    def close_tasks(self) -> None:
        self._rt.stores.conversation.update(tasks_expanded=False)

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
            if entry.session.session_id != self._rt.active_id:
                entry.unseen = True
        self.sync_activity_ticker()
        self.sync_conversation()
        self._notify_workspace_sync()

    def any_entry_busy(self) -> bool:
        return any(item.busy for item in self._rt.registry.entries.values())

    def any_entry_has_tasks(self) -> bool:
        return any(
            bool(item.session.snapshot().tasks)
            for item in self._rt.registry.entries.values()
        )

    def sync_activity_ticker(self) -> None:
        """Reconcile the activity poller with the current busy/task state."""
        self._activity_ticker.sync()

    async def tick_activity(self) -> None:
        entry = self._rt.active_entry()
        if self._rt.closing or entry is None:
            return
        changes: dict[str, Any] = {}
        if entry.busy:
            changes["activity"] = self.activity_snapshot(entry)
        active_tasks = entry.session.snapshot().tasks
        if active_tasks:
            changes["tasks"] = active_tasks
            changes["tasks_now"] = int(time.time())
        if changes:
            self.push_live_progress(**changes)

    def sync_conversation(self) -> None:
        """Project ONLY the active conversation slice (zero Settings/MCP I/O)."""
        if self._rt.engine.status().state == contracts.EngineState.TERMINATED:
            return
        conv = self._rt.stores.conversation
        entry = self._rt.active_entry()
        if entry is None:
            has_projects = bool(self._rt.stores.workspace.projects or self._rt.engine.projects())
            conv.update(
                active_session_id="",
                busy=False,
                is_draft=has_projects,
                title="OnHarness" if not has_projects else "New conversation",
                workspace_name="",
                workspace_path="",
                workspace_missing=False,
                activity=ActivitySnapshot(),
                usage=None,
                checklist=(),
                tasks=(),
                tasks_now=0,
                pending_inputs=(),
                checklist_expanded=False,
                tasks_expanded=False,
            )
            return
        view = entry.session.snapshot()
        workspace = Path(view.workspace)
        active_status = entry.session.status()
        session_changed = conv.active_session_id != self._rt.active_id
        on_chat = self._rt.stores.shell.page == Page.CHAT
        checklist_expanded = (
            False
            if (session_changed or not on_chat or not view.checklist)
            else conv.checklist_expanded
        )
        tasks_expanded = (
            False
            if (session_changed or not on_chat or not view.tasks)
            else conv.tasks_expanded
        )
        conv.update(
            active_session_id=self._rt.active_id,
            busy=entry.busy,
            is_draft=entry.draft,
            title=entry.title or "New conversation",
            workspace_name=workspace.name or str(workspace),
            workspace_path=format_workspace(workspace),
            workspace_missing=not active_status.workspace_available,
            activity=self.activity_snapshot(entry),
            usage=(entry.session.context_usage() if entry.title is not None else None),
            checklist=view.checklist,
            tasks=view.tasks,
            tasks_now=int(time.time()),
            pending_inputs=active_status.pending_inputs,
            checklist_expanded=checklist_expanded,
            tasks_expanded=tasks_expanded,
        )

    def sync_transcript(self) -> None:
        """Project ONLY the active transcript slice."""
        entry = self._rt.active_entry()
        if entry is None:
            self._rt.stores.transcript.set_transcript(Transcript([]), session_id="")
            return
        self._rt.stores.transcript.set_transcript(
            entry.transcript,
            session_id=entry.session.session_id,
        )

    def sync_composer(self) -> None:
        """Project ONLY the composer slice."""
        if self._rt.engine.status().state == contracts.EngineState.TERMINATED:
            return
        entry = self._rt.active_entry()
        suggestions_open = (
            self._rt.stores.autocomplete.suggestions is not None
            and bool(self._rt.stores.autocomplete.suggestions.items)
        )
        if entry is None:
            connections = self._rt.engine.connections()
            default_conn = next(
                (item for item in connections if item.is_default),
                connections[0] if connections else None,
            )
            self._rt.stores.composer.update(
                configured=self._rt.configured,
                connection_name=default_conn.name if default_conn is not None else "",
                model_name=default_conn.default_model if default_conn is not None else "",
                context_window=(
                    default_conn.default_context_window if default_conn is not None else 300_000
                ),
                agent_names=(),
                agent_name="",
                effort="",
                web_search_enabled=False,
                suggestions_open=suggestions_open,
            )
            return
        view = entry.session.snapshot()
        self._rt.stores.composer.update(
            configured=self._rt.configured,
            connection_name=view.connection_name,
            model_name=view.model,
            context_window=entry.session.context_usage().context_window,
            agent_names=view.agent_names,
            agent_name=view.agent_name,
            effort=view.reasoning_effort,
            web_search_enabled=view.web_search_enabled,
            suggestions_open=suggestions_open,
        )

    def sync_active_chat(self) -> None:
        """Synchronize conversation, transcript, and composer slices."""
        self.sync_conversation()
        self.sync_transcript()
        self.sync_composer()

    def _notify_workspace_sync(self) -> None:
        if self._on_sync_workspace is not None:
            self._on_sync_workspace()
