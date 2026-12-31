"""Background task prompt blocks (input layer)."""

from __future__ import annotations

from ..primitives.tasks import TaskResult
from .prompt_framing import render_untrusted_block

_TASK_LABEL_LIMIT = 80


def short_task_label(text: str) -> str:
    """Collapse and bound a task label for prompt and UI notices."""
    single = " ".join(text.split())
    return single if len(single) <= _TASK_LABEL_LIMIT else single[: _TASK_LABEL_LIMIT - 1] + "…"


def format_task_result_prompt(item: TaskResult) -> str:
    """Wrap one background task completion as untrusted harness-delivered data."""
    return render_untrusted_block(
        "task-result",
        item.output.rstrip(),
        attrs={
            "id": item.id,
            "kind": item.kind,
            "status": str(item.status),
            "label": short_task_label(item.label),
        },
    )
