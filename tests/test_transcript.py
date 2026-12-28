"""Desktop transcript reducers and persistence, independent of Flet."""

from __future__ import annotations

import pytest

from on_desktop.state.transcript import (
    AssistantItem,
    Segment,
    ToolGroup,
    Transcript,
    add_answer,
    add_note,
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
