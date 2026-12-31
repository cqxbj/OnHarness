"""checklist tool: replace the session's multi-step checklist."""

from __future__ import annotations

from on_core.contracts import ChecklistStatus

from ....state.checklist import (
    CHECKLIST_MAX_CONTENT_CHARS,
    CHECKLIST_MAX_ITEMS,
    CHECKLIST_TOOL_NAME,
    ChecklistItemInternal,
    parse_checklist_items,
)
from ....state.types import ToolCapability
from .._base import SessionToolView, Tool, ToolMode


def _format_checklist_result(items: tuple[ChecklistItemInternal, ...]) -> str:
    """Render the model-facing tool result after changing the checklist."""
    if not items:
        return "Cleared checklist."
    completed = sum(1 for item in items if item.status == ChecklistStatus.COMPLETED)
    in_progress = sum(1 for item in items if item.status == ChecklistStatus.IN_PROGRESS)
    lines = [
        f"Updated checklist ({completed}/{len(items)} completed, {in_progress} in progress):"
    ]
    lines.extend(
        f"{index}. [{item.status}] {item.content}"
        for index, item in enumerate(items, start=1)
    )
    next_index = next(
        (
            index
            for status in (ChecklistStatus.IN_PROGRESS, ChecklistStatus.PENDING)
            for index, item in enumerate(items, start=1)
            if item.status == status
        ),
        None,
    )
    if next_index is not None:
        item = items[next_index - 1]
        lines.append(f"Next: {next_index}. [{item.status}] {item.content}")
    return "\n".join(lines)


async def checklist(
    items: list[dict[str, object]],
    *,
    view: SessionToolView,
) -> str:
    """Replace the session checklist with ``items`` (empty list clears)."""
    parsed = parse_checklist_items(items)
    view.apply_checklist(parsed)
    return _format_checklist_result(parsed)


CHECKLIST_TOOL = Tool(
    name=CHECKLIST_TOOL_NAME,
    description=(
        "Replace the session checklist to track multi-step work (allowed in "
        "plan mode). Pass the full ordered `items` list (empty clears); keep "
        f"at most one item `in_progress`. Max {CHECKLIST_MAX_ITEMS} items, "
        f"single-line `content` <= {CHECKLIST_MAX_CONTENT_CHARS} chars."
    ),
    parameters={
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "maxItems": CHECKLIST_MAX_ITEMS,
                "description": "Full ordered replacement list (empty clears).",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "content": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": CHECKLIST_MAX_CONTENT_CHARS,
                        },
                        "status": {
                            "type": "string",
                            "enum": [s.value for s in ChecklistStatus],
                        },
                    },
                    "required": ["content", "status"],
                },
            },
        },
        "required": ["items"],
    },
    func=checklist,
    needs_view=True,
    capability=ToolCapability.READ,
    modes=(ToolMode.SERIAL,),
)
