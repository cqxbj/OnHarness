"""Desktop transcript reducers and persistence, independent of Flet."""

from __future__ import annotations

import pytest

from on_desktop.state.transcript import (
    AssistantItem,
    NoteItem,
    Segment,
    ToolGroup,
    Transcript,
    add_answer,
    add_note,
    add_thinking,
    add_tool,
    add_user,
    end_turn,
    set_tool_result,
)
from on_desktop.state.transcript_codec import decode_transcript, encode_transcript


def _saved_outputs(transcript: Transcript) -> list[str | None]:
    restored = decode_transcript(encode_transcript(transcript))
    turn = restored.items[0]
    assert isinstance(turn, AssistantItem)
    group = turn.body[0]
    assert isinstance(group, ToolGroup)
    return [call.output for call in group.calls]


def test_results_without_ids_match_pending_calls_by_name() -> None:
    transcript = add_tool(Transcript(items=[]), "read", {"path": "a.txt"}, "")
    transcript = add_tool(transcript, "grep", {"pattern": "todo"}, "")
    transcript = add_tool(transcript, "read", {"path": "b.txt"}, "")

    # grep finishes first. An empty read result still completes the call.
    transcript = set_tool_result(transcript, "", "grep", "match")
    transcript = set_tool_result(transcript, "", "read", "")
    transcript = set_tool_result(transcript, "", "read", "beta")

    assert _saved_outputs(transcript) == ["", "match", "beta"]


@pytest.mark.parametrize("second_id", ["", "call-b"], ids=["missing-id", "distinct-ids"])
def test_out_of_order_results_respect_call_ids(second_id: str) -> None:
    transcript = add_tool(Transcript(items=[]), "read", {"path": "a.txt"}, "call-a")
    transcript = add_tool(transcript, "read", {"path": "b.txt"}, second_id)
    transcript = set_tool_result(transcript, second_id, "read", "beta")
    transcript = set_tool_result(transcript, "call-a", "read", "alpha")

    assert _saved_outputs(transcript) == ["alpha", "beta"]


def test_reused_id_does_not_overwrite_a_completed_call() -> None:
    transcript = add_tool(Transcript(items=[]), "read", {"path": "a.txt"}, "call-1")
    transcript = set_tool_result(transcript, "call-1", "read", "alpha")
    transcript = add_tool(transcript, "read", {"path": "b.txt"}, "call-1")
    transcript = set_tool_result(transcript, "call-1", "read", "beta")

    assert _saved_outputs(transcript) == ["alpha", "beta"]


def test_note_does_not_hide_running_tools_or_reorder_later_calls() -> None:
    t = add_tool(Transcript([]), "read", {"path": "a"}, "a")
    t = add_note(t, "Project is busy")
    t = add_tool(t, "read", {"path": "b"}, "b")
    t = set_tool_result(t, "b", "read", "beta")
    t = set_tool_result(t, "a", "read", "alpha")
    assert decode_transcript(encode_transcript(t)) == t
    saved = decode_transcript(encode_transcript(end_turn(t, 11)))

    before, note, after = saved.items
    assert isinstance(before, AssistantItem) and before.duration_seconds == 11
    assert isinstance(note, NoteItem) and note.text == "Project is busy"
    assert isinstance(after, AssistantItem) and after.duration_seconds is None
    for item, expected in ((before, "alpha"), (after, "beta")):
        group = item.body[0]
        assert isinstance(group, ToolGroup)
        assert [call.output for call in group.calls] == [expected]


def test_notices_finalize_streamed_text_and_keep_the_first_duration() -> None:
    live = add_answer(add_thinking(Transcript([]), "reason"), "partial")
    t = add_note(live, "Retrying")
    t = add_note(add_answer(t, "  "), "Retrying again")
    t = add_note(add_answer(t, "done"), "Compacted")
    saved = decode_transcript(encode_transcript(end_turn(t, 9)))

    first, retry, again, last, compacted = saved.items
    assert isinstance(first, AssistantItem) and first.duration_seconds == 9
    segment = first.body[0]
    assert isinstance(segment, Segment) and segment.done
    assert (segment.thinking, segment.answer) == ("reason", "partial")
    assert isinstance(last, AssistantItem) and last.duration_seconds is None
    assert isinstance(last.body[0], Segment) and last.body[0].answer == "done"
    assert [n.text for n in (retry, again, compacted) if isinstance(n, NoteItem)] == [
        "Retrying",
        "Retrying again",
        "Compacted",
    ]
    assert isinstance(live.items[0], AssistantItem) and live.items[0].live is not None


def test_task_notice_starts_a_fresh_block_after_a_restored_turn() -> None:
    saved = end_turn(add_answer(Transcript([]), "previous"), 5)
    t = decode_transcript(encode_transcript(saved))
    previous = t.items[0]
    # Background task turns can start with a notice and no new user message.
    t = add_note(t, "Task finished")
    t = add_note(add_thinking(t, "next"), "Compacted")
    finished = end_turn(t, 2)

    assert finished.items[0] is previous
    assert isinstance(previous, AssistantItem) and previous.duration_seconds == 5
    current = finished.items[2]
    assert isinstance(current, AssistantItem) and current.duration_seconds == 2
    assert decode_transcript(encode_transcript(finished)) == finished


def test_mid_turn_note_does_not_orphan_running_tool_call() -> None:
    transcript = add_tool(Transcript(items=[]), "read", {"path": "a.txt"}, "call-1")
    transcript = add_note(transcript, "Retrying after a provider error")
    transcript = set_tool_result(transcript, "call-1", "read", "alpha")

    assert _saved_outputs(transcript) == ["alpha"]


def test_mid_turn_note_finalizes_streaming_reply_and_keeps_duration() -> None:
    transcript = add_user(Transcript(items=[]), "hello")
    transcript = add_answer(transcript, "partial")
    transcript = add_note(transcript, "Compacting context…")
    transcript = add_answer(transcript, "more")
    transcript = end_turn(transcript, 7)

    restored = decode_transcript(encode_transcript(transcript))
    turns = [item for item in restored.items if isinstance(item, AssistantItem)]
    assert len(turns) == 2
    assert all(item.live is None for item in turns)
    assert all(
        isinstance(part, Segment) and part.done
        for item in turns
        for part in item.body
    )
    assert turns[0].duration_seconds == 7
