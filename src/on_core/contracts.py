"""Public data contracts shared by Engine, Session, internal core, and frontends.

Pure stdlib module (zero internal or third-party runtime imports): holds the
canonical cross-boundary ``StrEnum`` values plus frozen dataclasses for read
outputs, write inputs, and interactive request/response payloads. Events are
defined separately in ``on_core.events``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .session import Session

# ---------------------------------------------------------------------------
# Public contract enums (single source of truth shared by core and frontends)
# ---------------------------------------------------------------------------


class EngineState(StrEnum):
    CREATED = "created"
    RUNNING = "running"
    TERMINATED = "terminated"


class SessionState(StrEnum):
    CREATED = "created"
    STARTED = "started"
    CLOSED = "closed"


class ApprovalMode(StrEnum):
    PLAN = "plan"
    BUILD = "build"


class ReasoningEffort(StrEnum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class PermissionAction(StrEnum):
    ALLOW = "allow"
    CONFIRM = "confirm"
    DENY = "deny"


class ConfirmDecision(StrEnum):
    DENY = "deny"
    ALLOW_ONCE = "allow_once"


class SkillScope(StrEnum):
    USER = "user"
    PROJECT = "project"


class MemoryScope(StrEnum):
    USER = "user"
    PROJECT = "project"


class MemoryKind(StrEnum):
    PREFERENCE = "preference"
    FACT = "fact"
    DECISION = "decision"


class MemorySource(StrEnum):
    MANUAL = "manual"
    AGENT = "agent"


class MemoryWriteAction(StrEnum):
    CREATE = "create"
    UPDATE = "update"
    DELETE = "delete"


class McpTransport(StrEnum):
    STDIO = "stdio"
    STREAMABLE_HTTP = "streamable_http"
    SSE = "sse"


class McpServerState(StrEnum):
    CONNECTED = "connected"
    CONNECTING = "connecting"
    DISABLED = "disabled"
    ERROR = "error"


class ChecklistStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class SettingsDomain(StrEnum):
    CONFIG = "config"
    CONNECTIONS = "connections"
    PERMISSIONS = "permissions"
    SKILLS = "skills"
    MEMORIES = "memories"
    MCP = "mcp"


class ToolName(StrEnum):
    READ = "read"
    GLOB = "glob"
    GREP = "grep"
    EDIT = "edit"
    WRITE = "write"
    WEB_SEARCH = "web_search"
    WEB_FETCH = "web_fetch"
    SHELL = "shell"
    MCP_LIST = "mcp_list"
    MCP_CALL = "mcp_call"
    SKILL = "skill"
    MEMORY_SEARCH = "memory_search"
    MEMORY_WRITE = "memory_write"
    ASK_USER = "ask_user"
    CHECKLIST = "checklist"
    SUBAGENT = "subagent"
    MANAGE_TASKS = "manage_tasks"


class ProviderId(StrEnum):
    OPENCODE = "opencode"
    DEEPSEEK = "deepseek"
    OPENAI = "openai"
    CUSTOM = "custom"


class SandboxBackend(StrEnum):
    SEATBELT = "seatbelt"
    BWRAP = "bwrap"
    MXC = "mxc"


# ---------------------------------------------------------------------------
# Engine outputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SandboxStatusOutput:
    """Availability and active backend of the OS-level shell sandbox."""

    enabled: bool
    backend: str = ""
    reason: str = ""
    installable: bool = False


@dataclass(frozen=True, slots=True)
class EngineStatusOutput:
    """Lifecycle and readiness snapshot of one Engine."""

    state: EngineState
    model_configured: bool
    sandbox: SandboxStatusOutput = SandboxStatusOutput(enabled=False)


@dataclass(frozen=True, slots=True)
class RuntimeOutput:
    """Active global runtime configuration."""

    default_connection: str
    compact_at_percent: int


@dataclass(frozen=True, slots=True)
class ProviderPresetOutput:
    """One built-in LLM provider preset for connection setup."""

    provider: str
    provider_label: str
    base_url: str
    model_hint: str


@dataclass(frozen=True, slots=True)
class ConnectionOutput:
    """One saved LLM endpoint connection with its own default model (no secrets)."""

    name: str
    provider: str
    provider_label: str
    base_url: str
    has_api_key: bool
    is_default: bool
    default_model: str = ""
    default_context_window: int = 300_000


@dataclass(frozen=True, slots=True)
class ModelOptionOutput:
    """One model discovered from a connection's ``/models`` endpoint."""

    id: str
    name: str
    context: int | None = None
    featured: bool = False


@dataclass(frozen=True, slots=True)
class QuotaWindowOutput:
    """One rolling quota bucket reported by a provider (e.g. 5h, wk, mo)."""

    label: str
    percent: float
    status: str = "ok"
    resets_at: str = ""


@dataclass(frozen=True, slots=True)
class ConnectionUsageOutput:
    """Provider quota/usage snapshot for one saved connection."""

    windows: tuple[QuotaWindowOutput, ...] = ()


@dataclass(frozen=True, slots=True)
class SettingsCapabilitiesOutput:
    """Read-only availability flags for settings groups."""

    runtime_config: bool
    connections: bool
    permissions: bool
    skills: bool
    mcp_servers: bool
    memories: bool


@dataclass(frozen=True, slots=True)
class ShellRules:
    """Shell command rule lists grouped by action."""

    deny: tuple[str, ...]
    confirm: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PermissionsOutput:
    """Current ``permissions.json`` shell-rule state."""

    path: str
    exists: bool
    is_default: bool
    shell_rules: ShellRules
    default_shell_rules: ShellRules
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PermissionDecisionOutput:
    """One permission evaluation outcome (preview only)."""

    action: PermissionAction
    stage: str
    reason: str
    rule_id: str


@dataclass(frozen=True, slots=True)
class ShellPermissionPreviewOutput:
    """Preview of one shell command across both approval modes."""

    plan: PermissionDecisionOutput
    build: PermissionDecisionOutput


@dataclass(frozen=True, slots=True)
class RuleValidationOutput:
    """Inline validation result for one shell permission rule."""

    valid: bool
    pattern: str
    error: str


@dataclass(frozen=True, slots=True)
class SkillOutput:
    """One discovered user or project skill."""

    name: str
    description: str
    scope: SkillScope


@dataclass(frozen=True, slots=True)
class MemoryOutput:
    """One persisted long-term memory record."""

    id: str
    content: str
    scope: MemoryScope
    project: str
    kind: MemoryKind
    tags: tuple[str, ...]
    pinned: bool
    source: MemorySource
    source_session_id: str
    created_at: float
    updated_at: float


@dataclass(frozen=True, slots=True)
class McpServerOutput:
    """One configured MCP server merged with its live runtime status."""

    name: str
    transport: McpTransport
    command: str
    args: tuple[str, ...]
    env: tuple[tuple[str, str], ...]
    cwd: str | None
    url: str
    headers: tuple[tuple[str, str], ...]
    enabled: bool
    timeout_s: float
    state: McpServerState
    tools: tuple[str, ...]
    error: str


@dataclass(frozen=True, slots=True)
class HookEventOutput:
    """Metadata for one supported app-global hook event."""

    name: str
    description: str
    veto: bool
    fields: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProjectOutput:
    """One tracked project directory managed by Engine."""

    path: str
    name: str
    exists: bool


@dataclass(frozen=True, slots=True)
class RestoredSessionOutput:
    """One persisted session loaded by ``Engine.restore_sessions``."""

    session: Session
    metadata: dict[str, object]


@dataclass(frozen=True, slots=True)
class RestoreSessionsOutput:
    """All sessions restored from disk plus any non-fatal store warnings."""

    sessions: tuple[RestoredSessionOutput, ...] = ()
    warnings: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Session outputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ChecklistItemOutput:
    """One item in the session checklist."""

    content: str
    status: ChecklistStatus


@dataclass(frozen=True, slots=True)
class TaskOutput:
    """One currently running background task owned by a session."""

    id: str
    kind: str
    label: str
    started_at: float


@dataclass(frozen=True, slots=True)
class SessionStatusOutput:
    """Lifecycle and queue snapshot of one Session."""

    state: SessionState
    busy: bool
    pending_inputs: tuple[str, ...]
    settings_editable: bool
    model_configured: bool
    workspace_available: bool = True


@dataclass(frozen=True, slots=True)
class SessionSnapshotOutput:
    """Read-only snapshot of live session settings and state."""

    agent_names: tuple[str, ...]
    agent_name: str
    model: str
    connection_name: str
    reasoning_effort: ReasoningEffort
    workspace: str
    web_search_enabled: bool
    approval_mode: ApprovalMode
    checklist: tuple[ChecklistItemOutput, ...]
    tasks: tuple[TaskOutput, ...] = ()


@dataclass(frozen=True, slots=True)
class CompactionOutput:
    """Structured outcome of one ``Session.compact()`` operation."""

    changed: bool
    summarized_messages: int = 0
    summary: str | None = None
    error: str | None = None
    message: str = ""


@dataclass(frozen=True, slots=True)
class ContextUsageOutput:
    """Token usage and prompt-cache statistics for one session."""

    last_prompt_tokens: int
    last_completion_tokens: int
    total_cached_tokens: int
    cache_hit_ratio: float | None
    context_tokens: int
    context_window: int
    context_ratio: float
    estimated: bool


@dataclass(frozen=True, slots=True)
class CommandOutput:
    """One node in the slash-command tree."""

    name: str
    path: str
    description: str
    executable: bool
    children: tuple[CommandOutput, ...] = ()


# ---------------------------------------------------------------------------
# Public input specs & interactive request/response dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConnectionInput:
    """Input specification for creating or updating one saved LLM endpoint.

    ``None`` means "not supplied": on create the defaults are applied, while
    on edit the stored value is preserved. Passing ``api_key`` as ``""`` or
    ``None`` on edit also preserves the stored key.
    """

    name: str
    provider: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    default_model: str | None = None
    default_context_window: int | None = None


@dataclass(frozen=True, slots=True)
class MemoryInput:
    """Input specification for creating one manual long-term memory."""

    content: str
    scope: MemoryScope | str = MemoryScope.USER
    project: str = ""
    kind: MemoryKind | str = MemoryKind.FACT
    tags: tuple[str, ...] = ()
    pinned: bool = False


@dataclass(frozen=True, slots=True)
class MemoryUpdateInput:
    """Partial update specification for an existing manual memory."""

    content: str | None = None
    kind: MemoryKind | str | None = None
    tags: tuple[str, ...] | None = None
    pinned: bool | None = None


@dataclass(frozen=True, slots=True)
class SkillInput:
    """Input specification for saving one ``SKILL.md`` document."""

    name: str
    description: str
    body: str
    scope: SkillScope | str = SkillScope.USER


@dataclass(frozen=True, slots=True)
class McpServerInput:
    """Input specification for creating or updating one MCP server."""

    name: str
    transport: McpTransport | str
    command: str = ""
    args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    cwd: str | None = None
    url: str = ""
    headers: tuple[tuple[str, str], ...] = ()
    enabled: bool = True
    timeout_s: float = 60.0


@dataclass(frozen=True, slots=True)
class AskUserOption:
    """One structured choice inside an ``AskUserRequest``."""

    label: str
    detail: str = ""


@dataclass(frozen=True, slots=True)
class AskUserRequest:
    """Typed blocking question passed to ``Session.start(on_ask_user=...)``."""

    question: str
    options: tuple[AskUserOption, ...] = ()
    allow_free_text: bool = True
    default_if_no_answer: str = ""


@dataclass(frozen=True, slots=True)
class AskUserResponse:
    """Typed answer returned from ``Session.start(on_ask_user=...)``."""

    answer: str
    selected_option: str | None = None
    timed_out: bool = False


@dataclass(frozen=True, slots=True)
class ConfirmRequest:
    """Typed permission confirmation request passed to ``Session.start(on_confirm=...)``."""

    tool_name: str
    args: dict[str, object]
    reason: str = ""
    stage: str = ""
    rule_id: str = ""
    path_args: tuple[str, ...] = ()
