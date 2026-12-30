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


def test_tool_call_is_error_round_trip_and_legacy_decode() -> None:
    """is_error persists explicitly; older records without the field fall back cleanly."""
    from on_desktop.state.transcript_codec import TranscriptCodecError

    t = add_tool(Transcript([]), "shell", {"command": "false"}, "c1", "k1")
    t = set_tool_result(t, "c1", "shell", "Error: exit 1", "k1", is_error=True)
    t = add_tool(t, "read", {"path": "/a.py"}, "c2", "k2")
    t = set_tool_result(t, "c2", "read", "ok", "k2", is_error=False)
    finished = end_turn(t, 1)

    encoded = encode_transcript(finished)
    restored = decode_transcript(encoded)
    assert restored == finished
    turn = restored.items[0]
    assert isinstance(turn, AssistantItem)
    group = turn.body[0]
    assert isinstance(group, ToolGroup)
    assert [c.is_error for c in group.calls] == [True, False]

    # Legacy saved transcripts lack the "is_error" key; infer it on decode.
    legacy = {
        "version": 1,
        "next_id": 3,
        "items": [
            {
                "kind": "assistant",
                "id": 1,
                "loop": True,
                "body": [
                    {
                        "kind": "tool_group",
                        "calls": [
                            {"id": "c1", "name": "shell", "args": {}, "output": "Error: boom"},
                            {"id": "c2", "name": "read", "args": {}, "output": "fine"},
                        ],
                    }
                ],
            }
        ],
    }
    legacy_restored = decode_transcript(legacy)
    legacy_turn = legacy_restored.items[0]
    assert isinstance(legacy_turn, AssistantItem)
    legacy_group = legacy_turn.body[0]
    assert isinstance(legacy_group, ToolGroup)
    assert [c.is_error for c in legacy_group.calls] == [True, False]

    # Explicit non-boolean is_error is rejected by the strict codec.
    bad = {
        **legacy,
        "items": [
            {
                "kind": "assistant",
                "id": 1,
                "loop": True,
                "body": [
                    {
                        "kind": "tool_group",
                        "calls": [
                            {
                                "id": "c1",
                                "name": "shell",
                                "args": {},
                                "output": "ok",
                                "is_error": "yes",
                            }
                        ],
                    }
                ],
            }
        ],
    }
    with pytest.raises(TranscriptCodecError):
        decode_transcript(bad)


def test_activity_phase_labels_and_headlines_use_enum_state() -> None:
    """Activity headlines/labels derive from ActivityPhase without parsing text."""
    from on_desktop.formatting import activity_headline, activity_phase_label
    from on_desktop.state.ui_state import ActivityPhase, ActivitySnapshot

    confirm = ActivitySnapshot(
        active=True,
        phase=ActivityPhase.AWAITING_CONFIRM,
        phase_detail="shell",
        waiting=True,
    )
    assert activity_headline(confirm) == ("Waiting for approval", "shell")
    assert activity_phase_label(confirm) == "shell requires confirmation"

    ask = ActivitySnapshot(
        active=True,
        phase=ActivityPhase.AWAITING_ANSWER,
        waiting=True,
    )
    assert activity_headline(ask) == ("Waiting for your answer", "")
    assert activity_phase_label(ask) == "Waiting for your answer"

    agents = ActivitySnapshot(active=True, phase=ActivityPhase.RUNNING_AGENTS, agents_running=2)
    assert activity_phase_label(agents) == "2 agents running"
    assert activity_headline(ActivitySnapshot(active=True, phase=ActivityPhase.COMPACTING)) == (
        "Compacting context",
        "",
    )
