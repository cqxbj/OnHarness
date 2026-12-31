"""Checklist checkpoint notice rendering (input layer)."""

from __future__ import annotations

from collections.abc import Sequence

from on_core.contracts import ChecklistStatus

from ..state.checklist import ChecklistItemInternal
from .prompt_framing import render_untrusted_block


def format_checklist_checkpoint(
    items: Sequence[ChecklistItemInternal],
    *,
    tool_calls_since_update: int,
) -> str:
    """Render the mid-turn reminder appended to the latest tool result."""
    completed = sum(1 for item in items if item.status == ChecklistStatus.COMPLETED)
    unfinished = len(items) - completed
    current_index = next(
        (
            index
            for index, item in enumerate(items, start=1)
            if item.status == ChecklistStatus.IN_PROGRESS
        ),
        None,
    )
    pending_index = next(
        (
            index
            for index, item in enumerate(items, start=1)
            if item.status == ChecklistStatus.PENDING
        ),
        None,
    )
    if tool_calls_since_update > 0:
        summary = (
            f"CHECKLIST CHECKPOINT: {tool_calls_since_update} tool call(s) since "
            f"the last checklist update, and {unfinished} item(s) are unfinished."
        )
    else:
        summary = (
            "CHECKLIST CHECKPOINT: the checklist has not been updated recently, "
            f"and {unfinished} item(s) are unfinished."
        )
    progress = f"Progress: {completed}/{len(items)} completed"
    if current_index is None:
        progress += "; no item is in_progress"
    else:
        current = items[current_index - 1]
        progress += f"; in_progress: {current_index}. {current.content}"
    if pending_index is not None:
        pending = items[pending_index - 1]
        progress += f"; next pending: {pending_index}. {pending.content}"
    numbered = [
        f"{index}. [{item.status}] {item.content}"
        for index, item in enumerate(items, start=1)
    ]
    body = "\n".join(
        [
            summary,
            f"{progress}.",
            "Current checklist:",
            *numbered,
            "Update the checklist with a `checklist` call now, passing the full "
            "updated `items` list (mark finished items completed, set the next "
            "item in_progress), in the same reply as your next action if possible.",
        ]
    )
    return render_untrusted_block("harness-notice", body)
