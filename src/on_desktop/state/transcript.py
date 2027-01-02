"""Transcript state: passive data model, pure reducers, and the stream buffer.

The transcript is passive data (``Transcript``); every session event is a
pure reducer returning a new transcript with copy-on-write identity, so
unchanged turns keep their object identity and ``ft.memo`` skips them. This
module has no Flet dependency -- it is testable as plain state logic.

Turn-loop rules:
  * one assistant block owns each uninterrupted tool loop; intermediate replies fold
    into it as committed segments, tool runs nest inside it in time order;
  * write/edit calls never join a run -- each owns a card so the
    change itself stays readable in the transcript;
  * the final answer keeps its own card;
  * notes split visible blocks but keep pending calls in the current turn.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum

from on_core import contracts

STREAM_INTERVAL_SECONDS = 0.05


class StreamKind(StrEnum):
    THINKING = "thinking"
    ANSWER = "answer"

# Tools that change workspace content get their own card in the transcript so
# the edit itself stays readable; every other tool folds into a run summary.
CONTENT_TOOLS = frozenset({contracts.ToolName.WRITE, contracts.ToolName.EDIT})


# ---------------------------------------------------------------------------
# State model -- passive data only
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, object]
    output: str | None = None  # None = still running
    correlation_id: str | None = None  # Only needed while running; id stays the provider ID.
    is_error: bool = False


@dataclass
class ToolGroup:
    calls: list[ToolCall]


@dataclass
class Segment:
    id: int
    thinking: str = ""
    answer: str = ""
    done: bool = False  # finalized -> render Markdown instead of plain Text


@dataclass
class UserItem:
    id: int
    text: str


@dataclass
class NoteItem:
    id: int
    text: str


@dataclass
class AssistantItem:
    id: int
    body: list[Segment | ToolGroup]  # committed, in time order
    live: Segment | None  # streaming reply, always rendered last
    loop: bool = False  # owns this turn's tool loop
    duration_seconds: int | None = None  # elapsed work seconds for this turn


Item = UserItem | NoteItem | AssistantItem


@dataclass
class Transcript:
    items: list[Item]
    next_id: int = 1
    # Transient turn boundary. Restored transcripts are idle and compare by saved content.
    active_start: int | None = field(default=None, compare=False, repr=False)


# ---------------------------------------------------------------------------
# Reducers -- one pure function per session event. Copy-on-write: untouched
# items keep their identity so ft.memo skips them.
# ---------------------------------------------------------------------------


def _turn_start(t: Transcript) -> int:
    return len(t.items) if t.active_start is None else t.active_start


def add_user(t: Transcript, text: str) -> Transcript:
    return replace(
        t, items=[*t.items, UserItem(t.next_id, text)], next_id=t.next_id + 1, active_start=None
    )


def _finish_reply(items: list[Item]) -> None:
    """Commit the trailing stream before appending a notice or completing the turn."""
    last = items[-1] if items else None
    if isinstance(last, AssistantItem) and last.live is not None:
        live = last.live
        if live.thinking.strip() or live.answer.strip():
            items[-1] = replace(last, body=[*last.body, replace(live, done=True)], live=None)
        elif not last.body:
            items.pop()
        else:
            items[-1] = replace(last, live=None)


def add_note(t: Transcript, text: str) -> Transcript:
    items = list(t.items)
    _finish_reply(items)
    items.append(NoteItem(t.next_id, text))
    return replace(t, items=items, next_id=t.next_id + 1)


def _stream(t: Transcript, kind: StreamKind, delta: str) -> Transcript:
    """Append a thinking/answer delta to the open reply, or open a new one."""
    if not delta:
        return t
    last = t.items[-1] if t.items else None
    if isinstance(last, AssistantItem) and last.live is not None:
        seg = replace(last.live, **{kind: getattr(last.live, kind) + delta})
        return replace(t, items=[*t.items[:-1], replace(last, live=seg)])
    item = AssistantItem(
        t.next_id,
        body=[],
        live=Segment(
            t.next_id + 1,
            thinking=delta if kind == StreamKind.THINKING else "",
            answer=delta if kind == StreamKind.ANSWER else "",
        ),
    )
    return replace(t, items=[*t.items, item], next_id=t.next_id + 2, active_start=_turn_start(t))


def add_thinking(t: Transcript, delta: str) -> Transcript:
    return _stream(t, StreamKind.THINKING, delta)


def add_answer(t: Transcript, delta: str) -> Transcript:
    return _stream(t, StreamKind.ANSWER, delta)


def _fold(items: list[Item], start: int) -> tuple[list[Item], int | None]:
    """Fold a pending standalone reply into this turn's loop block.

    Returns (items, loop_index). The merge is a list move and dropping the
    folded card is items.pop() -- no control reparenting.
    """
    loop_i: int | None = None
    for i in range(len(items) - 1, start - 1, -1):
        item = items[i]
        if isinstance(item, NoteItem):
            break  # Keep later tools on the far side of the notice.
        if isinstance(item, AssistantItem) and item.loop:
            loop_i = i
            break
    last = items[-1] if len(items) > start else None
    if isinstance(last, AssistantItem) and not last.loop:
        segs: list[Segment | ToolGroup] = []
        if last.live and (last.live.thinking.strip() or last.live.answer.strip()):
            segs.append(replace(last.live, done=True))
        if loop_i is None:
            # First tool of the turn: this reply's card becomes the block.
            items[-1] = replace(last, body=[*last.body, *segs], live=None, loop=True)
            loop_i = len(items) - 1
        else:
            loop = items[loop_i]
            assert isinstance(loop, AssistantItem)  # loop blocks are assistant items
            items[loop_i] = replace(loop, body=[*loop.body, *segs])
            items.pop()
    return items, loop_i


def add_tool(
    t: Transcript,
    name: str,
    args: dict[str, object],
    call_id: str,
    correlation_id: str | None = None,
) -> Transcript:
    items = list(t.items)
    next_id = t.next_id
    start = _turn_start(t)
    items, loop_i = _fold(items, start)
    if loop_i is None:
        items.append(AssistantItem(next_id, body=[], live=None, loop=True))
        next_id += 1
        loop_i = len(items) - 1
    loop = items[loop_i]
    assert isinstance(loop, AssistantItem)  # loop blocks are assistant items
    call = ToolCall(call_id, name, args, correlation_id=correlation_id)
    body = list(loop.body)
    last = body[-1] if body else None
    # A content tool is always its own group, and a run never continues past
    # one: write/edit cards stay standalone and in time order.
    standalone = name in CONTENT_TOOLS
    last_standalone = (
        isinstance(last, ToolGroup) and bool(last.calls) and last.calls[-1].name in CONTENT_TOOLS
    )
    if isinstance(last, ToolGroup) and not standalone and not last_standalone:
        body[-1] = replace(last, calls=[*last.calls, call])
    else:
        body.append(ToolGroup([call]))
    items[loop_i] = replace(loop, body=body, live=None)
    return replace(t, items=items, next_id=next_id, active_start=start)


def set_tool_result(
    t: Transcript,
    call_id: str,
    name: str,
    output: str,
    correlation_id: str | None = None,
    *,
    is_error: bool = False,
) -> Transcript:
    items = list(t.items)
    for i in range(_turn_start(t), len(items)):
        item = items[i]
        if not isinstance(item, AssistantItem):
            continue
        for gi, group in enumerate(item.body):
            if not isinstance(group, ToolGroup):
                continue
            for ci, call in enumerate(group.calls):
                if call.output is not None or call.correlation_id != correlation_id:
                    continue
                # Older events match by provider ID, or by tool name if the ID is missing.
                if not correlation_id:
                    if call.id != call_id or (not call_id and call.name != name):
                        continue
                calls = list(group.calls)
                calls[ci] = replace(
                    call,
                    output=output.rstrip(),
                    correlation_id=None,
                    is_error=is_error,
                )
                body = list(item.body)
                body[gi] = replace(group, calls=calls)
                items[i] = replace(item, body=body)
                return replace(t, items=items)
    return t


def end_turn(t: Transcript, duration_seconds: int | None = None) -> Transcript:
    """Finalize the open reply; an empty card is dropped, not hidden."""
    items = list(t.items)
    _finish_reply(items)
    if duration_seconds is not None:
        # Stamp the turn's elapsed work time onto its first assistant item so
        # the collapsed process header keeps its duration after turn end/reload.
        start = _turn_start(t)
        for i in range(start, len(items)):
            item = items[i]
            if isinstance(item, AssistantItem):
                items[i] = replace(item, duration_seconds=max(0, int(duration_seconds)))
                break
    return replace(t, items=items, active_start=None)


# ---------------------------------------------------------------------------
# Throttled bridge -- holds active buffering state across deltas
# ---------------------------------------------------------------------------


class TranscriptStream:
    """Buffers streaming deltas and applies them as one state update per tick.

    Reasoning and answer share one clock: a single flush carries both, so
    neither can starve the other. Structural events flush first so they never
    overtake buffered text.
    """

    def __init__(
        self,
        set_transcript: Callable[[Callable[[Transcript], Transcript]], None],
    ) -> None:
        self._set = set_transcript
        self._pending: list[tuple[StreamKind, str]] = []
        self._flusher: asyncio.Task | None = None

    def emit_text(self, kind: StreamKind, delta: str) -> None:
        if not delta:
            return
        self._pending.append((kind, delta))
        if self._flusher is None:

            async def later() -> None:
                await asyncio.sleep(STREAM_INTERVAL_SECONDS)
                self._flush()

            self._flusher = asyncio.create_task(later())

    def emit_event(self, fn: Callable[..., Transcript], *args: object) -> None:
        if self._flusher is not None:
            self._flusher.cancel()
            self._flusher = None
        self._flush()
        self._set(lambda t: fn(t, *args))

    def close(self) -> None:
        """Cancel any pending flush timer and drop buffered text."""
        if self._flusher is not None:
            self._flusher.cancel()
            self._flusher = None
        self._pending.clear()

    def _flush(self) -> None:
        buf = self._pending
        self._pending = []
        self._flusher = None
        if buf:

            def update(t: Transcript) -> Transcript:
                for kind, delta in buf:
                    t = _stream(t, kind, delta)
                return t

            self._set(update)
