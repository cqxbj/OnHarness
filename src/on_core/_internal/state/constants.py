"""Cross-cutting constants, limits, timeouts, and default bounds.

Leaf module: imports only the standard library so tools, skills, permissions,
and session code can read limits without pulling in config I/O or providers.
"""

from __future__ import annotations

from on_core.contracts import ReasoningEffort

# ---------------------------------------------------------------------------
# Context window & compaction policy
# ---------------------------------------------------------------------------

WINDOW_DEFAULT = 300_000
WINDOW_MAX = 1_000_000

# Soft trigger default and upper bound: leave >=10% free for compaction output.
COMPACT_PERCENT_DEFAULT = 80
COMPACT_PERCENT_MAX = 90

# ---------------------------------------------------------------------------
# Agent & tool defaults
# ---------------------------------------------------------------------------

DEFAULT_MAX_STEPS = 300
SUBAGENT_MAX_STEPS = 100
BACKGROUND_TASK_MAX_RUNNING = 5
PARALLEL_TOOL_MAX = 4
SUBAGENT_TIMEOUT_S = 600
ASK_USER_TIMEOUT_S = 300
WEB_SEARCH_DEFAULT_ENABLED = False

# Shared model-facing output cap (head 70% + tail 30% plus a marker).
MAX_OUTPUT_CHARS = 60_000
READ_DEFAULT_LIMIT = 5_000
TOOL_ERROR_PREFIX = "Error:"


def format_tool_error(message: str) -> str:
    """Ensure a model-facing tool error text carries ``TOOL_ERROR_PREFIX`` once."""
    return message if message.startswith(TOOL_ERROR_PREFIX) else f"{TOOL_ERROR_PREFIX} {message}"


def is_tool_error(text: object) -> bool:
    """Return True when a tool result text represents an error outcome."""
    return isinstance(text, str) and text.lstrip().startswith(TOOL_ERROR_PREFIX)

# Hook handler failures retained by HookDispatcher (oldest dropped first).
HOOK_ERROR_MAX = 50

# Reasoning-effort values accepted by chat() (also exposed on Engine).
EFFORT_DEFAULT = ReasoningEffort.MEDIUM
EFFORT_CHOICES = tuple(ReasoningEffort)

# ---------------------------------------------------------------------------
# Long-term user memories
# ---------------------------------------------------------------------------

MEMORY_CONTENT_MAX_CHARS = 1000
MEMORY_TAGS_MAX = 8
MEMORY_TAG_MAX_CHARS = 32
# One record file is a small JSON object; reject larger files before reading them.
MEMORY_RECORD_MAX_BYTES = 64 * 1024
MEMORY_ENTRIES_MAX = 500
MEMORY_PROMPT_MAX_ITEMS = 10
MEMORY_PROMPT_MAX_CHARS = 6000
MEMORY_SEARCH_MAX_RESULTS = 20
