"""Pure formatting helpers shared by desktop widgets and tests."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from on_core import contracts

from .state.transcript import CONTENT_TOOLS
from .state.ui_state import ActivityPhase, ActivitySnapshot


def format_sandbox_backend(backend: str) -> str:
    """Return display label for an active shell sandbox backend."""
    raw = backend.strip()
    if not raw:
        return ""
    return "MXC" if raw.lower() == contracts.SandboxBackend.MXC else raw.title()


def preview(text: str, limit: int) -> str:
    """Trim a tool result for the collapsed card."""
    text = text.rstrip()
    if limit <= 0 or len(text) <= limit:
        return text
    hidden = len(text) - limit
    return f"{text[:limit]} … ({len(text)} chars total, {hidden} hidden)"


def format_args(args: dict[str, Any]) -> str:
    """One-line argument summary for a tool card header."""
    parts = []
    for key, value in args.items():
        text = str(value).replace("\n", "\\n")
        if len(text) > 60:
            text = text[:57] + "..."
        parts.append(f'{key}="{text}"')
    return " ".join(parts)


def _short_path(path: str, limit: int = 54) -> str:
    """Keep only the tail of a long path so a header stays one line."""
    if len(path) <= limit:
        return path
    parts = Path(path).parts
    if len(parts) <= 2:
        return f"…{path[-(limit - 1) :]}"
    return f"…/{Path(*parts[-3:])}"


def truncate(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


_LINE_COUNT_CACHE: dict[int, tuple[str, int]] = {}


def _line_count(text: str) -> int:
    if not text:
        return 0
    key = id(text)
    cached = _LINE_COUNT_CACHE.get(key)
    if cached is not None and cached[0] is text:
        return cached[1]
    count = text.count("\n") + (0 if text.endswith("\n") else 1)
    if len(_LINE_COUNT_CACHE) >= 8:
        _LINE_COUNT_CACHE.clear()
    _LINE_COUNT_CACHE[key] = (text, count)
    return count


def tool_summary(name: str, args: dict[str, Any]) -> str:
    """Tool-aware one-line summary for a tool card header."""
    if name == contracts.ToolName.MCP_CALL:
        server = str(args.get("server") or "")
        tool = str(args.get("tool") or "")
        label = f"{server} / {tool}" if server and tool else server or tool
        raw_args = args.get("arguments")
        formatted = format_args(raw_args) if isinstance(raw_args, dict) and raw_args else ""
        return f"{label} · {formatted}" if (label and formatted) else label or format_args(args)
    if name == contracts.ToolName.MCP_LIST:
        parts = [f"{k}={args[k]}" for k in ("server", "tool", "query") if args.get(k)]
        return " · ".join(parts) if parts else "all servers"
    path = args.get("path")
    path_text = _short_path(str(path)) if path else ""
    if name == contracts.ToolName.READ:
        offset = args.get("offset")
        if isinstance(offset, int) and offset > 1:
            return f"{path_text} · from line {offset}"
        return path_text or "."
    if name == contracts.ToolName.WRITE:
        lines = _line_count(str(args.get("content") or ""))
        return f"{path_text} · {lines} line{'s' if lines != 1 else ''}"
    if name == contracts.ToolName.EDIT:
        removed = _line_count(str(args.get("oldString") or ""))
        added = _line_count(str(args.get("newString") or ""))
        return f"{path_text} · −{removed} +{added}"
    if name in (contracts.ToolName.GLOB, contracts.ToolName.GREP):
        pattern = truncate(str(args.get("pattern") or ""), 42)
        return f'"{pattern}" · {path_text}'
    if name == contracts.ToolName.SHELL:
        return truncate(str(args.get("command") or ""), 72)
    if name == contracts.ToolName.SKILL:
        bundled = args.get("file")
        skill_name = str(args.get("name") or "")
        return f"{skill_name} · {bundled}" if bundled else skill_name
    if name == contracts.ToolName.SUBAGENT:
        return truncate(str(args.get("description") or "Delegated task"), 60)
    if name == contracts.ToolName.ASK_USER:
        return truncate(str(args.get("question") or "Question"), 72)
    if name == contracts.ToolName.CHECKLIST:
        raw = args.get("items")
        if isinstance(raw, list):
            total = len(raw)
            if total == 0:
                return "clear list"
            completed = sum(
                1
                for item in raw
                if isinstance(item, dict)
                and item.get("status") == contracts.ChecklistStatus.COMPLETED
            )
            active = next(
                (
                    str(item.get("content") or "")
                    for item in raw
                    if isinstance(item, dict)
                    and item.get("status") == contracts.ChecklistStatus.IN_PROGRESS
                ),
                "",
            )
            label = f"{total} item{'s' if total != 1 else ''} · {completed}/{total} completed"
            return f"{label} · {truncate(active, 36)}" if active else label
        return format_args(args)
    return format_args(args)


def format_elapsed(seconds: int | float | None) -> str:
    """MM:SS clock for a running activity."""
    total = max(0, int(seconds or 0))
    minutes, rest = divmod(total, 60)
    return f"{minutes:02d}:{rest:02d}"


def format_age(timestamp: float, now: float | None = None) -> str:
    """Relative last-activity label for a conversation row."""
    if not timestamp:
        return ""
    delta = max(0, int((time.time() if now is None else now) - timestamp))
    if delta < 45:
        return "now"
    if delta < 3600:
        return f"{delta // 60}m ago"
    if delta < 86_400:
        return f"{delta // 3600}h ago"
    return f"{delta // 86_400}d ago"


def format_local_datetime(timestamp: object) -> str:
    """Exact local date-time label for a Unix timestamp (empty when invalid)."""
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        return ""
    if timestamp <= 0:
        return ""
    try:
        moment = datetime.fromtimestamp(float(timestamp))
    except (OSError, OverflowError, ValueError):
        return ""
    return moment.strftime("%Y-%m-%d %H:%M")


def format_memory_times(
    created_at: object,
    updated_at: object,
    *,
    now: float | None = None,
) -> tuple[str, str]:
    """Return ``(created_label, updated_label)`` for a memory card."""
    created_exact = format_local_datetime(created_at)
    updated_exact = format_local_datetime(updated_at)
    created_label = f"Created {created_exact}" if created_exact else ""
    updated_parts: list[str] = []
    if updated_exact:
        updated_parts.append(f"Updated {updated_exact}")
    if isinstance(updated_at, (int, float)) and not isinstance(updated_at, bool):
        age = format_age(float(updated_at), now)
        if age:
            updated_parts.append(age)
    return created_label, " · ".join(updated_parts)


def compact_tokens(value: int) -> str:
    """Keep status counts short: 1,938 -> 1.9K, 1,000,000 -> 1M."""
    for threshold, suffix in (
        (1_000_000_000, "B"),
        (1_000_000, "M"),
        (1_000, "K"),
    ):
        if value >= threshold:
            scaled = f"{value / threshold:.1f}".rstrip("0").rstrip(".")
            return f"{scaled}{suffix}"
    return f"{value:,}"


def format_context_window(context: int | None) -> str:
    """Format a token context window concisely (e.g. ``1000000`` -> ``1M``)."""
    if context is None or context <= 0:
        return ""
    if context >= 1_000_000:
        millions = context / 1_000_000
        rounded = round(millions)
        if abs(millions - rounded) < 0.08:
            return f"{rounded}M"
        return f"{millions:.1f}M"
    if context >= 1_000:
        return f"{round(context / 1_000)}K"
    return str(context)


def format_tool_args(args: dict[str, Any]) -> str:
    """Readable full arguments for the approval dialog."""
    try:
        return json.dumps(args, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        return repr(args)


# Partial JSON path extraction while a tool call's arguments stream in.
_PARTIAL_PATH_RE = re.compile(r'"path"\s*:\s*"((?:[^"\\]|\\.)*)"')


def partial_tool_path(raw_args: str) -> str:
    """Best-effort short ``path`` from in-flight JSON tool arguments."""
    # Only inspect a bounded prefix: the accumulated arguments string can be
    # megabytes while a large write call streams in.
    match = _PARTIAL_PATH_RE.search(raw_args[:4096])
    if match is None:
        return ""
    raw = match.group(1)
    try:
        value = json.loads(f'"{raw}"')
    except ValueError:
        value = raw
    return _short_path(str(value), 34)


def tool_target(name: str, args: dict[str, Any]) -> str:
    """Short human target for a running tool (path, command, task)."""
    if name == contracts.ToolName.SUBAGENT:
        return truncate(str(args.get("description") or "Delegated task"), 34)
    if name == contracts.ToolName.SHELL:
        return truncate(str(args.get("command") or ""), 34)
    if name in (contracts.ToolName.GLOB, contracts.ToolName.GREP):
        pattern = str(args.get("pattern") or "")
        path = args.get("path")
        path_text = _short_path(str(path), 30) if path else ""
        return truncate(f"{pattern} · {path_text}" if path_text else pattern, 34)
    if name == contracts.ToolName.SKILL:
        return str(args.get("name") or "")
    path = args.get("path")
    return _short_path(str(path), 34) if path else ""


def format_bytes(count: int) -> str:
    """Compact byte size: ``820 B``, ``1.2 KB``, ``3.4 MB``, ``5.0 GB``."""
    size = max(0, int(count))
    if size < 1024:
        return f"{size} B"
    value = float(size)
    units = ("KB", "MB", "GB", "TB")
    for index, unit in enumerate(units):
        value /= 1024.0
        if value < 1024.0 or index == len(units) - 1:
            return f"{value:.1f} {unit}"
    return f"{size} B"


def activity_phase_label(activity: ActivitySnapshot) -> str:
    """Human-readable status text derived from ``activity.phase``."""
    match activity.phase:
        case ActivityPhase.THINKING:
            return "Thinking"
        case ActivityPhase.RESPONDING:
            return "Responding"
        case ActivityPhase.RUNNING_TOOLS:
            return "Running tools"
        case ActivityPhase.RUNNING_AGENTS:
            count = activity.agents_running
            if count:
                return f"{count} agent{'s' if count != 1 else ''} running"
            return "Running agents"
        case ActivityPhase.COMPACTING:
            return "Compacting context"
        case ActivityPhase.AWAITING_CONFIRM:
            return (
                f"{activity.phase_detail} requires confirmation"
                if activity.phase_detail
                else "Waiting for approval"
            )
        case ActivityPhase.AWAITING_ANSWER:
            return "Waiting for your answer"
    return "Working"


def activity_headline(activity: ActivitySnapshot) -> tuple[str, str]:
    """Short ``(label, detail)`` pair for the live work indicator."""
    if activity.waiting:
        if activity.phase == ActivityPhase.AWAITING_ANSWER:
            return "Waiting for your answer", ""
        if activity.phase == ActivityPhase.AWAITING_CONFIRM:
            return "Waiting for approval", activity.phase_detail
        return "Waiting for approval", ""
    if activity.stream_tool:
        tool = activity.stream_tool
        path = activity.stream_path
        if tool == contracts.ToolName.WRITE:
            label = f"Writing {path or 'file'}"
        elif tool == contracts.ToolName.EDIT:
            label = f"Editing {path or 'file'}"
        else:
            label = f"Preparing {tool}" + (f" {path}" if path else "")
        detail = (
            format_bytes(activity.stream_chars)
            if tool in CONTENT_TOOLS and activity.stream_chars
            else ""
        )
        return label, detail
    if len(activity.running_tools) > 1:
        return f"Running {len(activity.running_tools)} tools", ""
    if activity.running_tools:
        return f"Running {activity.running_tools[0]}", activity.running_detail
    return activity_phase_label(activity), ""


TITLE_MAX_CHARS = 52


def title_from_text(text: str) -> str:
    """The one tab-title rule: flattened to a single line, bounded length."""
    return text.replace("\n", " ")[:TITLE_MAX_CHARS]


def format_workspace(workspace: Path | str) -> str:
    """Workspace path with only a genuine home-directory prefix shortened to ``~``."""
    try:
        path = Path(workspace).expanduser()
    except (OSError, RuntimeError, TypeError, ValueError):
        return str(workspace)
    try:
        home = Path.home()
    except (OSError, RuntimeError):
        return str(path)
    try:
        if path == home:
            return "~"
        if path.is_relative_to(home):
            return "~/" + str(path.relative_to(home))
    except (OSError, ValueError):
        pass
    return str(path)
