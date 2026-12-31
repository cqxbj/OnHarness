"""Agent profiles, built-in rosters, and workspace instruction loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..primitives.confined_fs import read_confined_bytes
from ..state.constants import DEFAULT_MAX_STEPS, SUBAGENT_MAX_STEPS
from ..state.types import DEFAULT_SUBAGENT_DESCRIPTIONS, ApprovalMode
from .prompt import (
    AGENTS_FILENAME,
    EXPLORE_SUBAGENT_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
)


@dataclass(frozen=True)
class AgentProfile:
    """One agent: its prompt template, limits, and approval mode.

    ``prompt_template`` is the initial text only; the session composes the
    final prompt (filling in skills) and stores it in ``Messages``. Frozen:
    changing a field means building a new profile, never editing a shared one.
    """

    prompt_template: str
    max_steps: int
    approval: ApprovalMode = ApprovalMode.BUILD
    description: str = ""


def default_agent_profiles(
    prompt_template: str,
    max_steps: int,
) -> dict[str, AgentProfile]:
    """Build the built-in build/plan roster from caller-supplied inputs."""
    return {
        "build": AgentProfile(
            prompt_template=prompt_template,
            max_steps=max_steps,
            approval=ApprovalMode.BUILD,
            description=(
                "Build mode: READ, WRITE, enabled MCP servers, and sandboxed "
                "shell commands run without asking unless a static shell "
                "deny/confirm rule applies. File writes stay inside the workspace."
            ),
        ),
        "plan": AgentProfile(
            prompt_template=prompt_template,
            max_steps=max_steps,
            approval=ApprovalMode.PLAN,
            description=(
                "Read-only mode: only READ tools run freely; WRITE and EXEC "
                "tools (MCP calls and shell) are denied."
            ),
        ),
    }


def default_subagent_profiles(
    prompt_template: str,
    max_steps: int,
) -> dict[str, AgentProfile]:
    """Build the built-in subagent roster from caller-supplied inputs."""
    return {
        name: AgentProfile(
            prompt_template=prompt_template,
            max_steps=max_steps,
            approval=ApprovalMode.PLAN,
            description=description,
        )
        for name, description in DEFAULT_SUBAGENT_DESCRIPTIONS.items()
    }


AGENTS_MAX_CHARS = 32_000
# Enough UTF-8 bytes for AGENTS_MAX_CHARS characters (4 bytes each) plus slack.
AGENTS_MAX_BYTES = 256 * 1024

DEFAULT_AGENT_PROFILES: dict[str, AgentProfile] = default_agent_profiles(
    SYSTEM_PROMPT, DEFAULT_MAX_STEPS
)
DEFAULT_SUBAGENT_PROFILES: dict[str, AgentProfile] = default_subagent_profiles(
    EXPLORE_SUBAGENT_SYSTEM_PROMPT, SUBAGENT_MAX_STEPS
)


def _decode_utf8_prefix(raw: bytes) -> str:
    """Decode UTF-8, tolerating a multi-byte character cut at the bounded tail."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        if exc.reason == "unexpected end of data":
            return raw[: exc.start].decode("utf-8")
        raise


def load_project_instructions(workspace: Path) -> str:
    """Read ``AGENTS.md`` inside the workspace, bounded and failure-safe."""
    root = Path(workspace).expanduser()
    try:
        raw = read_confined_bytes(
            root,
            root / AGENTS_FILENAME,
            max_bytes=AGENTS_MAX_BYTES,
            allow_internal_symlinks=True,
            truncate=True,
        )
        text = _decode_utf8_prefix(raw)
    except (OSError, UnicodeError, ValueError):
        return ""
    text = text.strip()
    if len(text) > AGENTS_MAX_CHARS:
        return (
            text[:AGENTS_MAX_CHARS].rstrip()
            + f"\n\n... (truncated at {AGENTS_MAX_CHARS} characters)"
        )
    return text
