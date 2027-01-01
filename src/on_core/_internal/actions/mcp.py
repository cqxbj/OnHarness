"""Internal MCP feature: configuration, transport connections, and manager.

The module is organized in strict bottom-up layers:

1. Data models & constants
   Immutable config/status dataclasses and tuneable connection limits.
2. Config validation & parsing
   Normalize plain-mapping specs and on-disk ``mcp.json`` entries into
   validated ``McpServerInternal`` objects, collecting per-server warnings.
3. Config serialization & storage
   Stable JSON round-trip plus atomic, non-destructive persistence through
   ``primitives.persistence`` (unknown keys are preserved).
4. MCP protocol helpers
   Tool schema validation, result-to-text formatting, minimal stdio
   environment construction, disconnect detection, and task cancellation.
5. Per-server transport connection (``_ServerConnection``)
   Owns one MCP SDK transport + session inside a dedicated owner task and
   exposes connect/reconnect/call/close with timeouts and retry.
6. App-level manager (``McpManager``)
   Owns config mutation, lifecycle, status snapshots, and the model-facing
   ``mcp_list`` / ``mcp_call`` operations.

Each layer builds only on layers below it; frontends interact with this
feature through ``Engine`` and ``contracts`` views, never these internals.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, cast

import anyio
import httpx2
from mcp import ClientSession, StdioServerParameters
from mcp import types as mcp_types
from mcp.client.sse import sse_client
from mcp.client.stdio import DEFAULT_INHERITED_ENV_VARS, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared import exceptions as mcp_exceptions

from on_core.contracts import McpServerState, McpTransport

from ..primitives.persistence import ROOT_NOT_OBJECT_ERROR, load_json_mapping, write_json
from ..primitives.shell_env import shell_environment
from ..state.constants import format_tool_error

# ---------------------------------------------------------------------------
# 1. Data models & constants
# ---------------------------------------------------------------------------

MCP_TRANSPORT_CHOICES: tuple[McpTransport, ...] = tuple(McpTransport)
MCP_TIMEOUT_DEFAULT = 60.0
MCP_TIMEOUT_MAX = 600.0
MCP_CONNECT_TIMEOUT_DEFAULT = 15.0
MCP_CONNECT_TIMEOUT_MAX = 120.0

# Connection/listing runtime limits.
_MAX_LIST_PAGES = 20
_CLOSE_GRACE_S = 5.0
_STDERR_TAIL_CHARS = 400
_INLINE_SCHEMA_LIMIT = 10


@dataclass(frozen=True)
class McpServerInternal:
    """Validated configuration for one MCP server."""

    name: str
    transport: McpTransport
    command: str = ""
    args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    cwd: str | None = None
    url: str = ""
    headers: tuple[tuple[str, str], ...] = ()
    enabled: bool = False
    timeout_s: float = MCP_TIMEOUT_DEFAULT
    connect_timeout_s: float = MCP_CONNECT_TIMEOUT_DEFAULT

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("MCP server name must be a non-empty string")
        if self.transport not in MCP_TRANSPORT_CHOICES:
            raise ValueError(f"unknown MCP transport '{self.transport}'")
        if self.transport == McpTransport.STDIO:
            if not self.command.strip():
                raise ValueError(f"stdio MCP server '{self.name}' requires command")
        else:
            if not self.url.strip():
                raise ValueError(f"{self.transport} MCP server '{self.name}' requires url")
        if not (1.0 <= self.timeout_s <= MCP_TIMEOUT_MAX):
            raise ValueError(
                f"timeout_s for '{self.name}' must be between 1 and {int(MCP_TIMEOUT_MAX)}"
            )
        if not (1.0 <= self.connect_timeout_s <= MCP_CONNECT_TIMEOUT_MAX):
            raise ValueError(
                f"connect_timeout_s for '{self.name}' must be between 1 and "
                f"{int(MCP_CONNECT_TIMEOUT_MAX)}"
            )


@dataclass(frozen=True)
class McpToolInfo:
    """Host-visible metadata for one discovered MCP tool."""

    server: str
    tool_name: str
    description: str = ""


@dataclass(frozen=True)
class McpServerStatus:
    """Point-in-time connection status for one configured MCP server."""

    name: str
    transport: McpTransport
    state: McpServerState
    tools: tuple[McpToolInfo, ...] = ()
    error: str = ""


# ---------------------------------------------------------------------------
# 2. Config validation & parsing
# ---------------------------------------------------------------------------


def _positive_number(value: object, upper: float, default: float) -> float:
    """Validate an optional positive timeout, falling back to ``default``."""
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("must be a number")
    num = float(value)
    if not (1.0 <= num <= upper):
        raise ValueError(f"must be between 1 and {int(upper)}")
    return num


def _string_pair(key: object, value: object, label: str) -> tuple[str, str]:
    """Validate one non-empty-string key mapped to a string value."""
    if not isinstance(key, str) or not key.strip() or not isinstance(value, str):
        raise ValueError(f"{label} entries must be non-empty string keys and string values")
    return key, value


def _string_pairs(value: object, label: str) -> tuple[tuple[str, str], ...]:
    """Parse an optional JSON object into validated ``(key, value)`` pairs."""
    if value is None:
        return ()
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    return tuple(_string_pair(key, item, label) for key, item in value.items())


def _parse_server(name: str, raw: object) -> McpServerInternal:
    """Validate one raw ``mcpServers`` entry read from ``mcp.json``."""
    if not isinstance(raw, Mapping):
        raise ValueError("server entry must be a JSON object")

    raw_command = raw.get("command")
    raw_url = raw.get("url")
    command = raw_command.strip() if isinstance(raw_command, str) else ""
    url = raw_url.strip() if isinstance(raw_url, str) else ""
    if raw_command is not None and not isinstance(raw_command, str):
        raise ValueError("command must be a string")
    if raw_url is not None and not isinstance(raw_url, str):
        raise ValueError("url must be a string")

    # Transport may be explicit; otherwise infer stdio from command and
    # default URL-based servers to streamable HTTP.
    raw_transport = raw.get("transport", raw.get("type"))
    if raw_transport is None:
        if command and url:
            raise ValueError("specify either command or url, not both")
        if command:
            transport: McpTransport = McpTransport.STDIO
        elif url:
            transport = McpTransport.STREAMABLE_HTTP
        else:
            raise ValueError("requires command (stdio) or url (http/sse)")
    elif raw_transport in ("http", McpTransport.STREAMABLE_HTTP, "streamable-http"):
        transport = McpTransport.STREAMABLE_HTTP
    elif raw_transport == McpTransport.STDIO:
        transport = McpTransport.STDIO
    elif raw_transport == McpTransport.SSE:
        transport = McpTransport.SSE
    else:
        raise ValueError(f"unsupported transport {raw_transport!r}")

    raw_args = raw.get("args", ())
    if not isinstance(raw_args, list) or not all(isinstance(a, str) for a in raw_args):
        if raw_args != ():
            raise ValueError("args must be a list of strings")
    args = tuple(raw_args) if isinstance(raw_args, list) else ()

    raw_cwd = raw.get("cwd")
    if raw_cwd is not None and not isinstance(raw_cwd, str):
        raise ValueError("cwd must be a string")
    cwd = raw_cwd.strip() if isinstance(raw_cwd, str) and raw_cwd.strip() else None

    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be a boolean")

    return McpServerInternal(
        name=name,
        transport=transport,
        command=command,
        args=args,
        env=_string_pairs(raw.get("env"), "env"),
        cwd=cwd,
        url=url,
        headers=_string_pairs(raw.get("headers"), "headers"),
        enabled=enabled,
        timeout_s=_positive_number(raw.get("timeout"), MCP_TIMEOUT_MAX, MCP_TIMEOUT_DEFAULT),
        connect_timeout_s=_positive_number(
            raw.get("connect_timeout"),
            MCP_CONNECT_TIMEOUT_MAX,
            MCP_CONNECT_TIMEOUT_DEFAULT,
        ),
    )


def _parse_pairs(raw: object, field: str) -> tuple[tuple[str, str], ...]:
    """Accept a mapping or sequence of ``(key, value)`` string pairs."""
    if raw is None or isinstance(raw, Mapping):
        return _string_pairs(raw, field)
    if isinstance(raw, (tuple, list)):
        pairs: list[tuple[str, str]] = []
        for item in raw:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(f"'{field}' entries must be (key, value) pairs")
            pairs.append(_string_pair(item[0], item[1], field))
        return tuple(pairs)
    raise ValueError(f"'{field}' must be a mapping or sequence of pairs")


# Fields accepted by the Settings/UI-facing plain-mapping server spec.
_MCP_SERVER_FIELDS = (
    "name",
    "transport",
    "command",
    "args",
    "env",
    "cwd",
    "url",
    "headers",
    "enabled",
    "timeout_s",
)


def parse_mcp_server_spec(spec: Mapping[str, object]) -> McpServerInternal:
    """Validate a plain-dict server spec from Settings into ``McpServerInternal``.

    Unlike ``_parse_server`` (which reads stored ``mcp.json`` entries and
    supports ``timeout``/``connect_timeout`` and ``type`` aliases), this
    strict UI-facing schema accepts only ``_MCP_SERVER_FIELDS`` and defaults
    ``enabled`` to ``True``.
    """
    if not isinstance(spec, Mapping):
        raise ValueError("MCP server spec must be a mapping")
    unknown = sorted(str(key) for key in spec if key not in _MCP_SERVER_FIELDS)
    if unknown:
        raise ValueError(f"unknown MCP server field(s): {', '.join(unknown)}")

    def string_field(field: str, default: str = "") -> str:
        value = spec.get(field, default)
        if not isinstance(value, str):
            raise ValueError(f"'{field}' must be a string")
        return value.strip()

    raw_transport = string_field("transport", "stdio")
    if raw_transport not in MCP_TRANSPORT_CHOICES:
        raise ValueError(f"unknown MCP transport '{raw_transport}'")
    transport = cast(McpTransport, raw_transport)

    raw_args = spec.get("args", ())
    if not isinstance(raw_args, (tuple, list)) or not all(isinstance(a, str) for a in raw_args):
        raise ValueError("'args' must be a sequence of strings")

    raw_cwd = spec.get("cwd")
    if raw_cwd is not None and not isinstance(raw_cwd, str):
        raise ValueError("'cwd' must be a string")
    cwd = raw_cwd.strip() if raw_cwd else None

    enabled = spec.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("'enabled' must be a boolean")

    raw_timeout = spec.get("timeout_s", MCP_TIMEOUT_DEFAULT)
    if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)):
        raise ValueError("'timeout_s' must be a number")

    # Only transport-relevant fields are kept; the other side stays empty.
    is_stdio = transport == McpTransport.STDIO
    return McpServerInternal(
        name=string_field("name"),
        transport=transport,
        command=string_field("command") if is_stdio else "",
        args=tuple(raw_args) if is_stdio else (),
        env=_parse_pairs(spec.get("env"), "env") if is_stdio else (),
        cwd=(cwd or None) if is_stdio else None,
        url=string_field("url") if not is_stdio else "",
        headers=(_parse_pairs(spec.get("headers"), "headers") if not is_stdio else ()),
        enabled=enabled,
        timeout_s=float(raw_timeout),
    )


def parse_mcp_config_mapping(
    data: Mapping[str, object],
) -> tuple[tuple[McpServerInternal, ...], tuple[str, ...]]:
    """Validate a parsed ``mcp.json`` mapping into configs and warnings.

    Each malformed server entry is skipped independently so one bad entry
    never prevents other configured servers from loading.
    """
    raw_servers = data.get("mcpServers", {})
    if not isinstance(raw_servers, Mapping):
        raise ValueError("mcpServers must be a JSON object")

    configs: list[McpServerInternal] = []
    warnings: list[str] = []
    for raw_name, raw_entry in raw_servers.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            warnings.append("Skipped MCP server with empty name")
            continue
        name = raw_name.strip()
        try:
            configs.append(_parse_server(name, raw_entry))
        except ValueError as exc:
            warnings.append(f"Skipped MCP server '{name}': {exc}")
    return tuple(configs), tuple(warnings)


# ---------------------------------------------------------------------------
# 3. Config serialization & storage
# ---------------------------------------------------------------------------


def _serialize_mcp_server(cfg: McpServerInternal) -> dict[str, object]:
    """Serialize one validated MCP server into its on-disk entry.

    Only transport-relevant fields and non-default timeouts are emitted so
    the persisted file stays close to what users write by hand.
    """
    entry: dict[str, object] = {"transport": cfg.transport}
    if cfg.transport == McpTransport.STDIO:
        entry["command"] = cfg.command
        if cfg.args:
            entry["args"] = list(cfg.args)
        if cfg.cwd:
            entry["cwd"] = cfg.cwd
        if cfg.env:
            entry["env"] = dict(cfg.env)
    else:
        entry["url"] = cfg.url
        if cfg.headers:
            entry["headers"] = dict(cfg.headers)
    entry["enabled"] = cfg.enabled
    if cfg.timeout_s != MCP_TIMEOUT_DEFAULT:
        entry["timeout"] = int(cfg.timeout_s) if cfg.timeout_s.is_integer() else cfg.timeout_s
    if cfg.connect_timeout_s != MCP_CONNECT_TIMEOUT_DEFAULT:
        entry["connect_timeout"] = (
            int(cfg.connect_timeout_s)
            if cfg.connect_timeout_s.is_integer()
            else cfg.connect_timeout_s
        )
    return entry


def serialize_mcp_servers(
    servers: Sequence[McpServerInternal],
) -> dict[str, dict[str, object]]:
    """Serialize configs into the ``mcpServers`` JSON object, rejecting duplicates."""
    seen: set[str] = set()
    serialized: dict[str, dict[str, object]] = {}
    for cfg in servers:
        name = cfg.name.strip()
        if name in seen:
            raise ValueError(f"duplicate MCP server name '{name}'")
        seen.add(name)
        serialized[name] = _serialize_mcp_server(cfg)
    return serialized


def _load_raw_mcp_document(path: Path) -> tuple[dict[str, object], dict[str, object]]:
    """Read ``mcp.json`` before mutating it.

    Returns the full document (to preserve unknown top-level keys) and the raw
    ``mcpServers`` mapping (to preserve unknown per-server fields). Broken or
    non-object files raise ``ValueError`` and are never overwritten.
    """
    data, error = load_json_mapping(path)
    if error is not None:
        if error == ROOT_NOT_OBJECT_ERROR:
            raise ValueError(
                f"Could not save over {path.name}: {ROOT_NOT_OBJECT_ERROR}. "
                "Fix or remove it before saving."
            )
        raise ValueError(
            f"Could not save over {path.name}: existing file cannot be parsed ({error}). "
            "Fix or remove it before saving."
        )
    if data is None:
        return {}, {}
    raw_servers = data.get("mcpServers")
    if raw_servers is None and "mcpServers" not in data:
        servers_map: dict[str, object] = {}
    elif not isinstance(raw_servers, dict):
        raise ValueError(
            f"Could not save over {path.name}: 'mcpServers' must be a JSON object. "
            "Fix or remove it before saving."
        )
    else:
        servers_map = dict(raw_servers)
    return dict(data), servers_map


def _find_raw_server_key(raw_servers: Mapping[str, object], name: str) -> str | None:
    """Locate the raw key in ``mcpServers`` matching ``name`` (exact or trimmed)."""
    if name in raw_servers:
        return name
    for key in raw_servers:
        if isinstance(key, str) and key.strip() == name:
            return key
    return None


def _write_mcp_document(
    path: Path,
    document: dict[str, object],
    raw_servers: Mapping[str, object],
) -> None:
    """Atomically replace ``mcp.json`` while preserving unrelated document keys."""
    document["mcpServers"] = dict(raw_servers)
    write_json(path, document, mode="replace", strict_utf8=True)


def load_mcp_config(
    path: Path,
) -> tuple[tuple[McpServerInternal, ...], tuple[str, ...]]:
    """Read ``mcp.json`` and return ``(valid_configs, warnings)``.

    Missing files return empty configs with no warnings. Malformed server
    entries are skipped individually so other servers keep working; fatal
    file-level problems return no configs plus one warning.
    """
    data, error = load_json_mapping(path)
    if error is not None:
        if error == ROOT_NOT_OBJECT_ERROR:
            return (), (f"Invalid MCP config ({path.name}): {ROOT_NOT_OBJECT_ERROR}",)
        return (), (f"Could not read MCP config ({path.name}): {error}",)
    if data is None:
        return (), ()
    try:
        return parse_mcp_config_mapping(data)
    except ValueError as exc:
        return (), (f"Invalid MCP config ({path.name}): {exc}",)


def save_mcp_config(path: Path, servers: Sequence[McpServerInternal]) -> None:
    """Atomically write ``servers`` to ``mcp.json`` (0600), preserving other keys.

    This is the whole-file replacement entry point; manager mutations use the
    raw-document helpers above so unknown server entries survive one-at-a-time
    changes.
    """
    document, _ = _load_raw_mcp_document(path)
    _write_mcp_document(path, document, serialize_mcp_servers(servers))


# ---------------------------------------------------------------------------
# 4. MCP protocol helpers
# ---------------------------------------------------------------------------


def _normalize_schema(raw: object) -> dict[str, object]:
    """Return a JSON-schema object suitable for model-facing display."""
    if not isinstance(raw, Mapping):
        return {"type": "object", "properties": {}}
    schema: dict[str, object] = dict(raw)
    schema.setdefault("type", "object")
    if schema.get("type") == "object" and not isinstance(schema.get("properties"), Mapping):
        schema["properties"] = {}
    return schema


def _matches_json_type(value: object, expected: str) -> bool:
    """Return whether a decoded JSON value matches one JSON Schema type name."""
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True


def _validate_mcp_arguments(schema: object, arguments: Mapping[str, object]) -> str | None:
    """Lightweight preflight check for required keys and top-level JSON types.

    This gives the model fast, readable feedback before a network/process call;
    the MCP server remains the source of truth for full schema validation.
    """
    if not isinstance(schema, Mapping):
        return None
    # Required keys must be present (extra keys are left to the server).
    required = schema.get("required")
    if isinstance(required, list):
        missing = [key for key in required if isinstance(key, str) and key not in arguments]
        if missing:
            names = ", ".join(missing)
            return f"Error: missing required MCP argument(s): {names}"
    # Check top-level declared types only; nested schemas are not evaluated.
    properties = schema.get("properties")
    if isinstance(properties, Mapping):
        for key, value in arguments.items():
            prop = properties.get(key)
            if not isinstance(prop, Mapping):
                continue
            declared = prop.get("type")
            types = (
                [declared]
                if isinstance(declared, str)
                else [t for t in declared if isinstance(t, str)]
                if isinstance(declared, list)
                else []
            )
            if types and not any(_matches_json_type(value, t) for t in types):
                expected = " | ".join(types)
                return (
                    f"Error: MCP argument '{key}' expected {expected}, got {type(value).__name__}"
                )
    return None


def _format_call_result(result: mcp_types.Result) -> str:
    """Convert an MCP ``CallToolResult`` into flat model-readable text."""
    if not isinstance(result, mcp_types.CallToolResult):
        return f"Error: unexpected MCP response ({type(result).__name__})"

    # Flatten content blocks into text placeholders for non-text payloads.
    parts: list[str] = []
    for block in result.content:
        if isinstance(block, mcp_types.TextContent):
            if block.text:
                parts.append(block.text)
        elif isinstance(block, mcp_types.ImageContent):
            parts.append(f"[image: {block.mime_type}]")
        elif isinstance(block, mcp_types.AudioContent):
            parts.append(f"[audio: {block.mime_type}]")
        elif isinstance(block, mcp_types.EmbeddedResource):
            resource = block.resource
            if isinstance(resource, mcp_types.TextResourceContents):
                parts.append(resource.text)
            else:
                parts.append(f"[resource: {resource.uri}]")
        elif isinstance(block, mcp_types.ResourceLink):
            parts.append(f"[resource: {block.uri}]")
        else:
            parts.append(str(block))

    # Keep structured output only when it adds information beyond the text
    # blocks (some servers repeat the same payload as {"result": text}).
    if result.structured_content is not None:
        structured = json.dumps(result.structured_content, ensure_ascii=False)
        joined = "\n".join(parts).strip()
        if not parts:
            parts.append(structured)
        elif structured != joined and result.structured_content != {"result": joined}:
            parts.append(f"Structured output:\n{structured}")

    text = "\n".join(parts).strip() or "(empty MCP tool result)"
    if result.is_error:
        return format_tool_error(text)
    return text


def _build_stdio_env(
    shell_env: Mapping[str, str],
    configured_env: Sequence[tuple[str, str]] | Mapping[str, str],
    *,
    allowlist: Sequence[str] = DEFAULT_INHERITED_ENV_VARS,
    case_insensitive: bool | None = None,
) -> dict[str, str]:
    """Build a minimal stdio MCP environment from ``shell_env`` + ``configured_env``.

    Only keys in ``allowlist`` (defaulting to the MCP SDK's
    ``DEFAULT_INHERITED_ENV_VARS``) are inherited from ``shell_env``, and
    shell-function values starting with ``()`` are skipped. Explicit
    ``configured_env`` entries are always applied on top.
    """
    fold_case = (sys.platform == "win32") if case_insensitive is None else case_insensitive
    normalize = str.upper if fold_case else str
    allowed = {normalize(key) for key in allowlist}

    # Inherit only allowlisted shell variables, excluding bash functions.
    merged: dict[str, tuple[str, str]] = {}
    for key, value in shell_env.items():
        norm = normalize(key)
        if norm in allowed and not value.startswith("()"):
            merged[norm] = (key, value)

    # Explicit server config always overrides inherited values.
    items = configured_env.items() if isinstance(configured_env, Mapping) else configured_env
    for key, value in items:
        merged[normalize(key)] = (key, value)

    return dict(merged.values())


# Errors that indicate the transport/session died rather than a tool error.
_MCP_DISCONNECT_TYPES: tuple[type[BaseException], ...] = tuple(
    cls
    for name in ("ConnectionClosedError", "SessionNotFoundError")
    if isinstance((cls := getattr(mcp_exceptions, name, None)), type)
)
_DISCONNECT_ERRORS: tuple[type[BaseException], ...] = (
    *_MCP_DISCONNECT_TYPES,
    anyio.ClosedResourceError,
    anyio.BrokenResourceError,
    anyio.EndOfStream,
    ConnectionError,
    httpx2.TransportError,
)
_CONNECTION_CLOSED_CODE = getattr(mcp_types, "CONNECTION_CLOSED", -32000)


def _flatten_exception_group(exc: BaseException) -> list[BaseException]:
    """Flatten nested ``ExceptionGroup`` trees into their leaf exceptions."""
    if isinstance(exc, BaseExceptionGroup):
        leaves: list[BaseException] = []
        for sub in exc.exceptions:
            leaves.extend(_flatten_exception_group(sub))
        return leaves
    return [exc]


def _format_exception_detail(exc: BaseException) -> str:
    """Format an exception (unwrapping task-group wrappers) for the UI."""
    messages: list[str] = []
    for leaf in _flatten_exception_group(exc):
        text = str(leaf).strip()
        detail = f"{type(leaf).__name__}: {text}" if text else type(leaf).__name__
        if detail not in messages:
            messages.append(detail)
    if not messages:
        return type(exc).__name__
    if len(messages) <= 2:
        return "; ".join(messages)
    return f"{messages[0]}; {messages[1]} (+{len(messages) - 2} more)"


def _is_disconnect_error(exc: BaseException) -> bool:
    """Return True when ``exc`` indicates a dead or dropped MCP transport."""
    if isinstance(exc, _DISCONNECT_ERRORS):
        return True
    if isinstance(exc, mcp_exceptions.MCPError):
        err = getattr(exc, "error", None)
        if getattr(err, "code", None) == _CONNECTION_CLOSED_CODE:
            return True
    # ExceptionGroups (e.g. anyio task groups) carry transport errors inside.
    if isinstance(exc, BaseExceptionGroup):
        return any(_is_disconnect_error(sub) for sub in exc.exceptions)
    return False


async def _cancel_task(task: asyncio.Task[None]) -> None:
    """Cancel ``task`` and await teardown, re-raising if caller was cancelled.

    Teardown exceptions are suppressed so closing a broken transport never
    masks the original shutdown path.
    """
    if task.done():
        return
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if not task.cancelled() or (current is not None and current.cancelling() > 0):
            raise
    except Exception:  # noqa: BLE001 - teardown errors must not abort close()
        pass


# ---------------------------------------------------------------------------
# 5. Per-server transport connection
# ---------------------------------------------------------------------------


class _ServerConnection:
    """Own one MCP SDK transport + ``ClientSession`` inside a dedicated task.

    The owner task (``_run``) builds the transport stack, initializes the
    session, discovers tools, then waits for ``_stop``. All public methods
    coordinate through ``_reconnect_lock`` so a dropped transport is replaced
    at most once per caller.
    """

    def __init__(self, config: McpServerInternal) -> None:
        """Create an idle connection wrapper; no transport starts until connect()."""
        self.config = config
        self.state: McpServerState = (
            McpServerState.DISABLED if not config.enabled else McpServerState.CONNECTING
        )
        self.error = ""
        self.discovered: tuple[mcp_types.Tool, ...] = ()
        self._session: ClientSession | None = None
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._reconnect_lock = asyncio.Lock()
        self._owner_task: asyncio.Task[None] | None = None
        self._retired = False

    def _is_alive(self) -> bool:
        """Return True when the session is connected and its owner task runs."""
        return (
            not self._retired
            and self._session is not None
            and self.state == McpServerState.CONNECTED
            and (self._owner_task is None or not self._owner_task.done())
        )

    async def reconnect(self) -> bool:
        """Reconnect once under lock when the underlying transport has dropped."""
        async with self._reconnect_lock:
            if self._is_alive():
                return True
            if self._retired or not self.config.enabled:
                return False
            await self.close()
            self._ready.clear()
            self._stop.clear()
            await self._connect_locked()
            return self._is_alive()

    async def connect(self) -> None:
        """Start the initial connection (serialized with reconnect/close)."""
        async with self._reconnect_lock:
            await self._connect_locked()

    async def _connect_locked(self) -> None:
        """Spawn the owner task and wait for readiness or connect timeout."""
        if self._retired:
            self.state = McpServerState.DISABLED
            return
        if not self.config.enabled:
            self.state = McpServerState.DISABLED
            return
        self.state = McpServerState.CONNECTING
        self.error = ""
        self._owner_task = asyncio.create_task(self._run())
        try:
            await asyncio.wait_for(self._ready.wait(), timeout=self.config.connect_timeout_s)
        except TimeoutError:
            self.state = McpServerState.ERROR
            self.error = f"Timed out connecting after {self.config.connect_timeout_s:g}s"
            await self.close()
        except BaseException:
            await self.close()
            raise

    async def _run(self) -> None:
        """Owner task: open transport, initialize session, discover tools, wait.

        Keeping the SDK context stack inside one long-lived task avoids
        anyio cancel-scope teardown problems across different tasks. The task
        signals readiness through ``_ready`` and stays parked on ``_stop``
        until ``close()`` asks it to unwind.
        """
        errlog: IO[str] | None = None
        try:
            async with AsyncExitStack() as stack:
                # 1) Build the transport appropriate for the configured kind.
                if self.config.transport == McpTransport.STDIO:
                    # Inherit only allowlisted shell env vars, then merge the
                    # server's explicit env; capture stderr for error detail.
                    base_env = _build_stdio_env(await shell_environment(), self.config.env)
                    params = StdioServerParameters(
                        command=self.config.command,
                        args=list(self.config.args),
                        env=base_env,
                        cwd=self.config.cwd,
                    )
                    errlog = stack.enter_context(
                        tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
                    )
                    read, write = await stack.enter_async_context(
                        stdio_client(params, errlog=errlog)
                    )
                elif self.config.transport == McpTransport.STREAMABLE_HTTP:
                    http_client = httpx2.AsyncClient(
                        headers=dict(self.config.headers) or None,
                        timeout=httpx2.Timeout(
                            self.config.timeout_s,
                            connect=self.config.connect_timeout_s,
                            read=max(self.config.timeout_s, 300.0),
                        ),
                        # mcp 2.3+ enforces same-origin redirects itself; keep
                        # client-level auto-redirects off for defense in depth.
                        follow_redirects=False,
                    )
                    await stack.enter_async_context(http_client)
                    read, write = await stack.enter_async_context(
                        streamable_http_client(self.config.url, http_client=http_client)
                    )
                else:
                    read, write = await stack.enter_async_context(
                        sse_client(
                            self.config.url,
                            headers=dict(self.config.headers) or None,
                            timeout=self.config.connect_timeout_s,
                            sse_read_timeout=max(self.config.timeout_s, 300.0),
                        )
                    )

                # 2) Initialize the MCP session and cache its tool catalog.
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()

                discovered: list[mcp_types.Tool] = []
                cursor: str | None = None
                for _ in range(_MAX_LIST_PAGES):
                    page = await session.list_tools(
                        params=(
                            mcp_types.PaginatedRequestParams(cursor=cursor)
                            if cursor is not None
                            else None
                        )
                    )
                    discovered.extend(page.tools)
                    if not page.next_cursor:
                        break
                    cursor = page.next_cursor

                # 3) Publish the live session, then park until close().
                self._session = session
                self.discovered = tuple(sorted(discovered, key=lambda t: t.name))
                self.state = McpServerState.CONNECTED
                self._ready.set()
                await self._stop.wait()
        except asyncio.CancelledError:
            # Unblock _connect_locked() if cancellation arrived before ready.
            if not self._ready.is_set():
                if self.state != McpServerState.ERROR:
                    self.state = McpServerState.ERROR
                    self.error = "Connection cancelled"
                self._ready.set()
            raise
        except Exception as exc:  # noqa: BLE001 - isolate bad server from app
            # Surface the leaf cause plus the tail of stdio stderr (last line).
            detail = _format_exception_detail(exc)
            if errlog is not None and not errlog.closed:
                try:
                    errlog.flush()
                    errlog.seek(0)
                    tail = errlog.read()[-_STDERR_TAIL_CHARS:].strip()
                    if tail:
                        detail = f"{detail} ({tail.splitlines()[-1]})"
                except (OSError, ValueError):
                    pass
            self.state = McpServerState.ERROR
            self.error = detail
            self._ready.set()
        finally:
            self._session = None

    async def _mark_disconnected(self, session: ClientSession, exc: Exception) -> None:
        """Close and mark ``session`` dead unless another caller already reconnected."""
        async with self._reconnect_lock:
            if self._retired or self._session is not session:
                return
            self.state = McpServerState.ERROR
            self.error = _format_exception_detail(exc)
            await self.close()

    async def call_tool(self, tool_name: str, arguments: dict[str, object]) -> str:
        """Invoke a tool, reconnecting once if the transport dropped mid-call."""
        if not self._is_alive() and not await self.reconnect():
            reason = self.error or self.state
            return f"Error: MCP server '{self.config.name}' is not connected ({reason})"
        # Two attempts: first attempt + one retry after a transport drop.
        for attempt in range(2):
            if self._retired:
                break
            session = self._session
            if session is None:
                break
            try:
                result = await asyncio.wait_for(
                    session.call_tool(tool_name, arguments=arguments),
                    timeout=self.config.timeout_s,
                )
            except TimeoutError:
                return (
                    f"Error: MCP tool '{tool_name}' on server '{self.config.name}' "
                    f"timed out after {self.config.timeout_s:g}s"
                )
            except Exception as exc:  # noqa: BLE001 - return error text to model
                dropped = (
                    (self._owner_task is not None and self._owner_task.done())
                    or _is_disconnect_error(exc)
                )
                if dropped:
                    await self._mark_disconnected(session, exc)
                    if attempt == 0 and await self.reconnect():
                        continue
                return (
                    f"Error: MCP server '{self.config.name}' tool '{tool_name}' "
                    f"failed: {_format_exception_detail(exc)}"
                )
            return _format_call_result(result)
        reason = self.error or self.state
        return f"Error: MCP server '{self.config.name}' is not connected ({reason})"

    async def close(self, *, permanent: bool = False) -> None:
        """Stop the owner task and release transport; permanent retires it."""
        if permanent:
            self._retired = True
            self.state = McpServerState.DISABLED
        self._stop.set()
        task = self._owner_task
        self._owner_task = None
        if task is None or task.done():
            self._session = None
            return
        try:
            # Give a live session a short grace period to unwind naturally,
            # then cancel the owner task if it is still stuck.
            if self._ready.is_set():
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=_CLOSE_GRACE_S)
                    return
                except TimeoutError:
                    pass
            await _cancel_task(task)
        except BaseException:
            if not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:  # noqa: BLE001 - best-effort cleanup before re-raise
                    pass
            raise
        finally:
            self._session = None
            if permanent:
                self.state = McpServerState.DISABLED


# ---------------------------------------------------------------------------
# 6. App-level manager
# ---------------------------------------------------------------------------


class McpManager:
    """Manage MCP server connections and serve ``mcp_list`` / ``mcp_call``.

    Responsibilities:
      * Persist validated config mutations to ``mcp.json`` and reload
        connections atomically under ``_lock``.
      * Own connection lifecycle (``start`` / ``reload`` / ``reset`` /
        ``close``) and expose snapshots for Engine/UI callers.
      * Serve model-facing discovery (``list_tools``) and invocation
        (``call_tool``) with preflight validation and error text.
    """

    # -- Initialization & state -------------------------------------------
    def __init__(self, config_path: Path) -> None:
        """Load the initial config snapshot; connections start lazily in start()."""
        self._config_path = config_path
        self._lock = asyncio.Lock()
        self._started = False
        self._closed = False
        self._configs: tuple[McpServerInternal, ...] = ()
        self._warnings: tuple[str, ...] = ()
        self._connections: dict[str, _ServerConnection] = {}

        self._configs, self._warnings = load_mcp_config(self._config_path)

    @property
    def config_path(self) -> Path:
        """Path to ``mcp.json``."""
        return self._config_path

    def _ensure_open(self) -> None:
        """Reject mutations after close() made the manager terminal."""
        if self._closed:
            raise RuntimeError("MCP manager is closed")

    # -- Config CRUD: mutate mcp.json under lock, then reload connections --
    async def save_server_spec(
        self,
        spec: Mapping[str, object],
        *,
        existing_name: str | None = None,
    ) -> tuple[str, ...]:
        """Validate a Settings plain-dict server spec, persist it, and reload."""
        self._ensure_open()
        return await self.save_server(parse_mcp_server_spec(spec), existing_name=existing_name)

    async def save_server(
        self,
        config: McpServerInternal,
        *,
        existing_name: str | None = None,
    ) -> tuple[str, ...]:
        """Persist an added or edited server, then recycle connections.

        ``existing_name`` selects edit mode and allows renaming while keeping
        unknown raw fields of the original entry untouched; omitting it adds
        a new entry and rejects duplicate names.
        """
        async with self._lock:
            self._ensure_open()
            document, raw_servers = _load_raw_mcp_document(self._config_path)
            target_name = config.name.strip()
            serialized = _serialize_mcp_server(config)
            if existing_name is not None:
                old_key = _find_raw_server_key(raw_servers, existing_name)
                if old_key is None:
                    raise ValueError(f"unknown MCP server '{existing_name}'")
                conflict = _find_raw_server_key(raw_servers, target_name)
                if conflict is not None and conflict != old_key:
                    raise ValueError(f"MCP server '{target_name}' already exists")
                # Rebuild the mapping to preserve insertion order with the
                # edited entry replacing its old key in place.
                updated: dict[str, object] = {}
                for key, value in raw_servers.items():
                    if key == old_key:
                        updated[target_name] = serialized
                    else:
                        updated[key] = value
                raw_servers = updated
            else:
                if _find_raw_server_key(raw_servers, target_name) is not None:
                    raise ValueError(f"MCP server '{target_name}' already exists")
                raw_servers[target_name] = serialized

            _write_mcp_document(self._config_path, document, raw_servers)
            return await self._reload_locked()

    async def toggle_server(self, name: str, enabled: bool) -> tuple[str, ...]:
        """Update a server's enabled flag, persist, and reload."""
        async with self._lock:
            self._ensure_open()
            document, raw_servers = _load_raw_mcp_document(self._config_path)
            key = _find_raw_server_key(raw_servers, name)
            if key is None:
                raise ValueError(f"unknown MCP server '{name}'")
            cfg = _parse_server(name, raw_servers[key])
            raw_servers[key] = _serialize_mcp_server(replace(cfg, enabled=enabled))
            _write_mcp_document(self._config_path, document, raw_servers)
            return await self._reload_locked()

    async def delete_server(self, name: str) -> tuple[str, ...]:
        """Remove a server, persist, and reload."""
        async with self._lock:
            self._ensure_open()
            document, raw_servers = _load_raw_mcp_document(self._config_path)
            key = _find_raw_server_key(raw_servers, name)
            if key is None:
                raise ValueError(f"unknown MCP server '{name}'")
            del raw_servers[key]
            _write_mcp_document(self._config_path, document, raw_servers)
            return await self._reload_locked()

    # -- Lifecycle --------------------------------------------------------
    async def start(self) -> tuple[str, ...]:
        """Connect all enabled servers once; returns non-fatal warnings."""
        async with self._lock:
            self._ensure_open()
            if self._started:
                return self._warnings
            self._started = True
            return await self._connect_current()

    async def reload(self) -> tuple[str, ...]:
        """Re-read ``mcp.json``, recycle connections, and reconnect."""
        async with self._lock:
            self._ensure_open()
            return await self._reload_locked()

    async def _reload_locked(self) -> tuple[str, ...]:
        """Close existing connections and rebuild them from disk (lock held)."""
        await self._close_connections()
        self._started = True
        return await self._connect_current()

    async def reset(self) -> None:
        """Roll back a failed start without closing the manager terminally."""
        async with self._lock:
            self._ensure_open()
            await self._close_connections()
            self._started = False

    async def close(self) -> None:
        """Close every active server connection cleanly (idempotent and terminal)."""
        async with self._lock:
            self._closed = True
            await self._close_connections()
            self._started = False

    # -- Read snapshots ---------------------------------------------------
    def configs(self) -> tuple[McpServerInternal, ...]:
        """Current validated server configs (for Settings UI editing)."""
        return self._configs

    def statuses(self) -> tuple[McpServerStatus, ...]:
        """Point-in-time status snapshot for every configured server.

        Before first start (no connections yet), fall back to config entries
        showing disabled/connecting so Settings can render the list.
        """
        if self._connections:
            return tuple(
                McpServerStatus(
                    name=conn.config.name,
                    transport=conn.config.transport,
                    state=conn.state,
                    tools=(
                        tuple(
                            McpToolInfo(
                                server=conn.config.name,
                                tool_name=t.name,
                                description=(t.description or "").strip(),
                            )
                            for t in conn.discovered
                        )
                        if conn.state == McpServerState.CONNECTED
                        else ()
                    ),
                    error=conn.error,
                )
                for conn in self._connections.values()
            )
        return tuple(
            McpServerStatus(
                name=cfg.name,
                transport=cfg.transport,
                state=(
                    McpServerState.DISABLED
                    if not cfg.enabled
                    else McpServerState.CONNECTING
                ),
            )
            for cfg in self._configs
        )

    def warnings(self) -> tuple[str, ...]:
        """Non-fatal config or startup warnings from the latest load/connect."""
        return self._warnings

    # -- Model-facing tools: mcp_list / mcp_call --------------------------
    def list_tools(
        self,
        *,
        server: str | None = None,
        tool: str | None = None,
        query: str | None = None,
    ) -> str:
        """Format discovered MCP tools and input schemas for the model.

        Filters by server/tool/query. Full parameter schemas are inlined only
        when results are focused (explicit filter or a small result set);
        otherwise headers alone are returned with a hint to narrow the query.
        """
        connected = [
            self._connections[name]
            for name in sorted(self._connections)
            if self._connections[name].state == McpServerState.CONNECTED
        ]
        if not connected:
            return "No MCP servers are currently connected."

        if server is not None:
            target = self._connections.get(server)
            if target is None or target.state != McpServerState.CONNECTED:
                available = ", ".join(c.config.name for c in connected)
                return (
                    f"Error: MCP server '{server}' is not connected. Connected servers: {available}"
                )
            connected = [target]

        needle = query.strip().casefold() if query else ""
        matches: list[tuple[str, mcp_types.Tool]] = []
        for conn in connected:
            for item in conn.discovered:
                if tool is not None and item.name != tool:
                    continue
                if needle:
                    haystack = (
                        f"{conn.config.name} {item.name} {item.description or ''}"
                    ).casefold()
                    if needle not in haystack:
                        continue
                matches.append((conn.config.name, item))

        if not matches:
            return "No matching MCP tools found."

        # Inline schemas for focused/small results; large unfiltered listings
        # stay compact to protect the model context window.
        include_schema = (
            server is not None
            or tool is not None
            or bool(needle)
            or len(matches) <= _INLINE_SCHEMA_LIMIT
        )
        blocks: list[str] = []
        for srv_name, item in matches:
            desc = (item.description or "").strip()
            header = f"{srv_name} / {item.name}"
            if desc:
                header = f"{header} — {desc}"
            if include_schema:
                schema = json.dumps(_normalize_schema(item.input_schema), ensure_ascii=False)
                blocks.append(f"{header}\nparameters: {schema}")
            else:
                blocks.append(header)

        if not include_schema:
            blocks.append(
                "\nCall mcp_list with `server`, `tool`, or `query` to inspect full input schemas."
            )
        return "\n\n".join(blocks)

    async def call_tool(
        self,
        server: str,
        tool: str,
        arguments: dict[str, object] | None = None,
    ) -> str:
        """Invoke ``tool`` on connected MCP ``server`` and return text output."""
        conn = self._connections.get(server)
        if conn is None:
            connected = sorted(
                n for n, c in self._connections.items() if c.state == McpServerState.CONNECTED
            )
            hint = f" Connected servers: {', '.join(connected)}" if connected else ""
            return f"Error: unknown MCP server '{server}'.{hint}"
        if not conn._is_alive() and not await conn.reconnect():
            return f"Error: MCP server '{server}' is not connected ({conn.error or conn.state})"
        spec = next((item for item in conn.discovered if item.name == tool), None)
        if spec is None:
            return (
                f"Error: unknown tool '{tool}' on MCP server '{server}'. "
                "Use mcp_list to inspect available tools."
            )
        args = arguments or {}
        # Preflight required keys/types before touching the transport.
        validation_error = _validate_mcp_arguments(spec.input_schema, args)
        if validation_error is not None:
            return validation_error
        return await conn.call_tool(tool, args)

    # -- Internal connection orchestration --------------------------------
    async def _connect_current(self) -> tuple[str, ...]:
        """Reload configs, replace connections, and connect enabled servers.

        Enabled servers connect concurrently; each failure becomes a warning
        on that server's status rather than aborting the whole startup.
        """
        configs, load_warnings = load_mcp_config(self._config_path)
        warnings: list[str] = list(load_warnings)
        self._configs = configs
        connections = {cfg.name: _ServerConnection(cfg) for cfg in configs}
        self._connections = connections

        enabled = [conn for conn in connections.values() if conn.config.enabled]
        if enabled:
            await asyncio.gather(*(conn.connect() for conn in enabled))

        for name in sorted(connections):
            conn = connections[name]
            if conn.state == McpServerState.ERROR and conn.error:
                warnings.append(f"MCP server '{name}': {conn.error}")

        self._warnings = tuple(warnings)
        return self._warnings

    async def _close_connections(self) -> None:
        """Permanently close and drop all current connections (owner keeps lock)."""
        connections = list(self._connections.values())
        self._connections = {}
        if connections:
            await asyncio.gather(*(conn.close(permanent=True) for conn in connections))
