"""Checklist data model, validation, checkpoint, and result helpers (pure stdlib)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from on_core.contracts import ChecklistStatus, ToolName

CHECKLIST_TOOL_NAME = ToolName.CHECKLIST

CHECKLIST_STATUSES: tuple[ChecklistStatus, ...] = tuple(ChecklistStatus)

CHECKLIST_MAX_ITEMS = 50

CHECKLIST_MAX_CONTENT_CHARS = 200

CHECKLIST_CHECKPOINT_CALL_THRESHOLD = 6

CHECKLIST_CHECKPOINT_REPLY_THRESHOLD = 2

CHECKLIST_CHECKPOINT_MAX_NOTICES = 3

CHECKLIST_CHECKPOINT_MAX_CALL_THRESHOLD = 24

CHECKLIST_CHECKPOINT_MAX_REPLY_THRESHOLD = 8


@dataclass(frozen=True, slots=True)
class ChecklistItemInternal:
    """One normalized item in the session's checklist."""

    content: str
    status: ChecklistStatus


@dataclass(frozen=True, slots=True)
class ChecklistCheckpoint:
    """Raw checkpoint decision for the input layer to render."""

    items: tuple[ChecklistItemInternal, ...]
    tool_calls_since_update: int


def _check_fields(
    entry: Mapping[str, object],
    allowed: set[str],
    *,
    label: str,
) -> None:
    unknown = set(entry) - allowed
    if unknown:
        names = ", ".join(sorted(str(key) for key in unknown))
        raise ValueError(f"{label} has unknown fields: {names}")


def _normalize_content(value: object, *, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label}.content must be a non-empty string")
    text = " ".join(value.split())
    if not text:
        raise ValueError(f"{label}.content must be a non-empty string")
    if len(text) > CHECKLIST_MAX_CONTENT_CHARS:
        raise ValueError(
            f"{label}.content must be at most {CHECKLIST_MAX_CONTENT_CHARS} characters"
        )
    return text


def _normalize_status(value: object, *, label: str) -> ChecklistStatus:
    if not isinstance(value, str) or value not in CHECKLIST_STATUSES:
        allowed = ", ".join(CHECKLIST_STATUSES)
        raise ValueError(f"{label}.status must be one of: {allowed}")
    return ChecklistStatus(value)


def parse_checklist_items(raw: object) -> tuple[ChecklistItemInternal, ...]:
    """Validate and normalize a full checklist from tool input or archive data.

    Raises:
        ValueError: If the list shape, limits, statuses, or the single
            ``in_progress`` invariant are violated.
    """
    if not isinstance(raw, list):
        raise ValueError("items must be an array of {content, status} objects")
    if len(raw) > CHECKLIST_MAX_ITEMS:
        raise ValueError(f"items must contain at most {CHECKLIST_MAX_ITEMS} entries")
    items: list[ChecklistItemInternal] = []
    for index, entry in enumerate(raw):
        label = f"items[{index}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{label} must be an object")
        _check_fields(entry, {"content", "status"}, label=label)
        content = _normalize_content(entry.get("content"), label=label)
        status = _normalize_status(entry.get("status"), label=label)
        items.append(ChecklistItemInternal(content, status))
    in_progress = [
        index
        for index, item in enumerate(items, start=1)
        if item.status == ChecklistStatus.IN_PROGRESS
    ]
    if len(in_progress) > 1:
        positions = ", ".join(str(index) for index in in_progress)
        raise ValueError(f"at most one checklist item may be in_progress (items {positions})")
    return tuple(items)


def _tool_call_name(call: Mapping[str, object]) -> str:
    function = call.get("function")
    if isinstance(function, Mapping):
        name = function.get("name")
        if isinstance(name, str):
            return name
    return ""


class ChecklistCheckpointTracker:
    """Per-turn counters that decide when to nudge the model toward ``checklist``.

    Owns only the checkpoint policy state (counters, thresholds, backoff).
    Call :meth:`observe` after each tool round with that round's raw tool
    calls, the current checklist, and ``checklist_updated`` (whether the
    ``checklist`` tool applied an update in this round); it returns a
    reminder when the model has gone too long without updating an unfinished
    list. ``enabled=False`` (plan mode) suppresses reminders while keeping
    the counters current.
    """

    def __init__(self) -> None:
        self._calls_since_update = 0
        self._replies_since_update = 0
        self._notices_sent = 0
        self._call_threshold = CHECKLIST_CHECKPOINT_CALL_THRESHOLD
        self._reply_threshold = CHECKLIST_CHECKPOINT_REPLY_THRESHOLD

    def observe(
        self,
        tool_calls: Sequence[Mapping[str, object]],
        checklist: Sequence[ChecklistItemInternal],
        *,
        checklist_updated: bool,
        enabled: bool = True,
    ) -> ChecklistCheckpoint | None:
        """Record one tool round and return an optional checkpoint decision."""
        if checklist_updated:
            self._calls_since_update = 0
            self._replies_since_update = 0
            self._call_threshold = CHECKLIST_CHECKPOINT_CALL_THRESHOLD
            self._reply_threshold = CHECKLIST_CHECKPOINT_REPLY_THRESHOLD
            return None

        non_checklist_calls = sum(
            1 for call in tool_calls if _tool_call_name(call) != CHECKLIST_TOOL_NAME
        )
        self._calls_since_update += non_checklist_calls
        self._replies_since_update += 1
        has_unfinished = any(item.status != ChecklistStatus.COMPLETED for item in checklist)
        if (
            enabled
            and has_unfinished
            and self._notices_sent < CHECKLIST_CHECKPOINT_MAX_NOTICES
            and (
                self._calls_since_update >= self._call_threshold
                or self._replies_since_update >= self._reply_threshold
            )
        ):
            checkpoint = ChecklistCheckpoint(
                items=tuple(checklist),
                tool_calls_since_update=self._calls_since_update,
            )
            self._calls_since_update = 0
            self._replies_since_update = 0
            self._notices_sent += 1
            self._call_threshold = min(
                self._call_threshold * 2,
                CHECKLIST_CHECKPOINT_MAX_CALL_THRESHOLD,
            )
            self._reply_threshold = min(
                self._reply_threshold * 2,
                CHECKLIST_CHECKPOINT_MAX_REPLY_THRESHOLD,
            )
            return checkpoint
        return None
