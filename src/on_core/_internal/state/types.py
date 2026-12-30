"""Shared leaf data contracts used across layers (pure stdlib + on_core.contracts).

Contains wire-level message TypedDicts and Core-internal enumerations so
``model``, ``actions``, ``input``, ``guards``, and ``loop`` can all depend
downward on ``state`` without cross-layer cycles. Cross-boundary contract enums
live once in ``on_core.contracts`` and are re-exported here where convenient.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, NotRequired, TypedDict

from on_core.contracts import ApprovalMode, PermissionAction

# Internal alias keeping existing callers/tests working with one single enum.
ToolPermission = PermissionAction

# ---------------------------------------------------------------------------
# OpenAI chat-completions wire-level message shapes
# ---------------------------------------------------------------------------


class ToolCallFunction(TypedDict):
    name: str
    arguments: str


class ToolCall(TypedDict):
    id: str | None
    type: str
    function: ToolCallFunction


class SystemMessage(TypedDict):
    role: Literal["system"]
    content: str


class UserMessage(TypedDict):
    role: Literal["user"]
    content: str


class AssistantMessage(TypedDict):
    role: Literal["assistant"]
    content: str | None
    tool_calls: NotRequired[list[ToolCall]]
    reasoning_content: NotRequired[str]


class ToolMessage(TypedDict):
    role: Literal["tool"]
    tool_call_id: str | None
    content: str


ChatMessage = SystemMessage | UserMessage | AssistantMessage | ToolMessage

# ---------------------------------------------------------------------------
# Core-internal enumerations and subagent defaults
# ---------------------------------------------------------------------------


class ToolCapability(StrEnum):
    READ = "read"
    WRITE = "write"
    EXEC = "exec"


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class FinishReason(StrEnum):
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"


class PermissionStage(StrEnum):
    FEATURE_GATE = "feature_gate"
    MODE_DEFAULT = "mode_default"
    MODE_GATE = "mode_gate"
    SANDBOX_GATE = "sandbox_gate"
    WORKSPACE_GATE = "workspace_gate"
    RULE = "rule"


DEFAULT_SUBAGENT_DESCRIPTIONS: dict[str, str] = {
    "explore": "Read-only codebase exploration, search, and analysis.",
}

__all__ = [
    "ApprovalMode",
    "AssistantMessage",
    "ChatMessage",
    "DEFAULT_SUBAGENT_DESCRIPTIONS",
    "FinishReason",
    "MessageRole",
    "PermissionStage",
    "SystemMessage",
    "ToolCall",
    "ToolCallFunction",
    "ToolCapability",
    "ToolMessage",
    "ToolPermission",
    "UserMessage",
]
