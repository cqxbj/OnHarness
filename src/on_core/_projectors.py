"""Pure internal-to-contract projection helpers for :mod:`on_core.engine`.

Kept at the package root beside ``engine.py`` (outside ``on_core._internal``)
so ``on_core``'s internal DAG dependency invariants stay untouched.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from pathlib import Path

from . import _internal, contracts
from .session import Session

_config = _internal.config
_llm = _internal.llm
_mcp = _internal.mcp
_memory = _internal.memory
_permissions = _internal.permissions
_sandbox = _internal.sandbox
_skills = _internal.skills
_HookEventSpec = _internal.HookEventSpec


def spec_mapping(spec: object, *, omit_none: bool = False) -> Mapping[str, object]:
    """Convert a typed contract input dataclass to a plain field mapping."""
    if isinstance(spec, Mapping):
        return spec
    if is_dataclass(spec) and not isinstance(spec, type):
        payload: dict[str, object] = {}
        for field in fields(spec):
            value = getattr(spec, field.name)
            if omit_none and value is None:
                continue
            payload[field.name] = value
        return payload
    raise TypeError(f"unsupported spec type: {type(spec).__name__}")


def shell_rules_mapping(
    shell_rules: contracts.ShellRules | Mapping[str, Sequence[str]],
) -> Mapping[str, Sequence[str]]:
    """Convert ``ShellRules`` or a rule mapping without losing type precision."""
    if isinstance(shell_rules, contracts.ShellRules):
        return {
            contracts.PermissionAction.DENY: shell_rules.deny,
            contracts.PermissionAction.CONFIRM: shell_rules.confirm,
        }
    if isinstance(shell_rules, Mapping):
        return shell_rules
    raise TypeError(f"unsupported spec type: {type(shell_rules).__name__}")


def sandbox_status_view(sb: _sandbox.SandboxStatus) -> contracts.SandboxStatusOutput:
    """Project internal sandbox probe status to the public contract."""
    return contracts.SandboxStatusOutput(
        enabled=sb.enabled,
        backend=sb.backend,
        reason=sb.reason,
        installable=sb.installable,
    )


def memory_view(entry: _memory.MemoryEntry) -> contracts.MemoryOutput:
    """Project one internal memory record to the public view contract."""
    return contracts.MemoryOutput(
        id=entry.id,
        content=entry.content,
        scope=entry.scope,
        project=entry.project,
        kind=entry.kind,
        tags=entry.tags,
        pinned=entry.pinned,
        source=entry.source,
        source_session_id=entry.source_session_id,
        created_at=entry.created_at,
        updated_at=entry.updated_at,
    )


def provider_preset_view(preset: _config.ProviderPresetInternal) -> contracts.ProviderPresetOutput:
    """Project one internal provider preset to the public view."""
    return contracts.ProviderPresetOutput(
        provider=preset.id,
        provider_label=preset.label,
        base_url=preset.base_url,
        model_hint=preset.model_hint,
    )


def connection_view(
    connection: _config.ConnectionInternal,
    *,
    is_default: bool,
) -> contracts.ConnectionOutput:
    """Project one saved connection to the public view (never exposing the key)."""
    return contracts.ConnectionOutput(
        name=connection.name,
        provider=connection.provider,
        provider_label=_config.PROVIDER_LABELS[connection.provider],
        base_url=connection.base_url,
        has_api_key=bool(connection.api_key),
        is_default=is_default,
        default_model=connection.default_model,
        default_context_window=connection.default_context_window,
    )


def model_option_view(option: _llm.ModelOptionInternal) -> contracts.ModelOptionOutput:
    """Project one discovered model to the public view."""
    return contracts.ModelOptionOutput(
        id=option.id,
        name=option.name,
        context=option.context,
        featured=option.featured,
    )


def quota_window_view(window: _llm.QuotaWindowInternal) -> contracts.QuotaWindowOutput:
    """Project one provider quota window to the public view."""
    return contracts.QuotaWindowOutput(
        label=window.label,
        percent=window.percent,
        status=window.status,
        resets_at=window.resets_at,
    )


def connection_usage_view(usage: _llm.ConnectionUsageInternal) -> contracts.ConnectionUsageOutput:
    """Project provider quota usage to the public view."""
    return contracts.ConnectionUsageOutput(
        windows=tuple(quota_window_view(window) for window in usage.windows)
    )


def shell_rules_view(shell_rules: Mapping[str, Sequence[str]]) -> contracts.ShellRules:
    """Project raw deny/confirm shell rule lists to the public view."""
    return contracts.ShellRules(
        deny=tuple(shell_rules.get(contracts.PermissionAction.DENY, ())),
        confirm=tuple(shell_rules.get(contracts.PermissionAction.CONFIRM, ())),
    )


def permissions_view(
    *,
    path: str,
    exists: bool,
    is_default: bool,
    shell_rules: Mapping[str, Sequence[str]],
    default_shell_rules: Mapping[str, Sequence[str]],
    warnings: Sequence[str],
) -> contracts.PermissionsOutput:
    """Project a permissions store snapshot to the public view."""
    return contracts.PermissionsOutput(
        path=path,
        exists=exists,
        is_default=is_default,
        shell_rules=shell_rules_view(shell_rules),
        default_shell_rules=shell_rules_view(default_shell_rules),
        warnings=tuple(warnings),
    )


def permission_decision_view(
    decision: _permissions.PermissionDecision,
) -> contracts.PermissionDecisionOutput:
    """Project one internal permission decision to the public view."""
    return contracts.PermissionDecisionOutput(
        action=decision.result,
        stage=decision.stage,
        reason=decision.reason,
        rule_id=decision.rule_id,
    )


def shell_preview_view(
    raw: Mapping[str, _permissions.PermissionDecision],
) -> contracts.ShellPermissionPreviewOutput:
    """Project plan/build shell preview decisions to the public view."""
    return contracts.ShellPermissionPreviewOutput(
        plan=permission_decision_view(raw[contracts.ApprovalMode.PLAN]),
        build=permission_decision_view(raw[contracts.ApprovalMode.BUILD]),
    )


def skill_view(info: _skills.SkillInternal) -> contracts.SkillOutput:
    """Project one discovered skill to the public view."""
    return contracts.SkillOutput(name=info.name, description=info.description, scope=info.scope)


def mcp_server_view(
    config: _mcp.McpServerInternal,
    status: _mcp.McpServerStatus | None,
) -> contracts.McpServerOutput:
    """Merge one MCP server's config and live status into the public view."""
    if status is not None:
        state = status.state
        tools = tuple(tool.tool_name for tool in status.tools)
        error = status.error
    else:
        state = (
            contracts.McpServerState.DISABLED
            if not config.enabled
            else contracts.McpServerState.CONNECTING
        )
        tools = ()
        error = ""
    return contracts.McpServerOutput(
        name=config.name,
        transport=config.transport,
        command=config.command,
        args=config.args,
        env=config.env,
        cwd=config.cwd,
        url=config.url,
        headers=config.headers,
        enabled=config.enabled,
        timeout_s=config.timeout_s,
        state=state,
        tools=tools,
        error=error,
    )


def hook_event_view(spec: _HookEventSpec, fields: Sequence[str]) -> contracts.HookEventOutput:
    """Project one supported hook event's metadata to the public view."""
    return contracts.HookEventOutput(
        name=spec.name,
        description=spec.description,
        veto=spec.veto,
        fields=tuple(fields),
    )


def project_view(path: str) -> contracts.ProjectOutput:
    """Project a tracked project directory path to the public view."""
    ws = Path(path)
    return contracts.ProjectOutput(
        path=path,
        name=ws.name or path,
        exists=ws.is_dir(),
    )


def restored_session_view(
    session: Session,
    metadata: dict[str, object],
) -> contracts.RestoredSessionOutput:
    """Pair one live restored Session handle with its stored metadata."""
    return contracts.RestoredSessionOutput(session=session, metadata=metadata)


def restore_result_view(
    sessions: Sequence[contracts.RestoredSessionOutput] = (),
    warnings: Sequence[str] = (),
) -> contracts.RestoreSessionsOutput:
    """Project restored sessions and warnings to the public result view."""
    return contracts.RestoreSessionsOutput(
        sessions=tuple(sessions),
        warnings=tuple(warnings),
    )
