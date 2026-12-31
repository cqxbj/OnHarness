"""Minimal permission model, shell wildcard matcher, and 5-step decision engine.

This is a cooperative guardrail for an educational harness — NOT a shell sandbox.
Shell rules match command text only (bypassable via scripts, quoting, or other
tools) and are meant to catch accidental destructive commands.

Modes (``ApprovalMode``):
- ``plan``: read-only; only ``READ`` tools are allowed (``WRITE`` and ``EXEC``
            tools are denied).
- ``build``: requires an active OS shell sandbox; ``READ``, ``WRITE`` (file
            writes remain restricted to the workspace; ``memory_write`` writes
            only to its fixed project/user memory directories), enabled MCP
            servers (``mcp_call``), and ``shell`` run automatically unless a
            static ``permissions.json`` shell ``deny`` / ``confirm`` rule hits.

Decision pipeline (``decide_permission``):
1. Feature gate   — ``requires_web`` tools denied when ``web_search_enabled`` is off.
2. Read allow     — ``READ`` tools run freely in both modes.
3. Mode gate      — ``plan`` denies all non-``READ`` tools.
4. Sandbox gate   — without an active sandbox, non-``READ`` tools are denied.
5. Workspace gate — file ``WRITE`` tools denied outside the workspace.
6. Rules/default  — shell ``deny``/``confirm`` rules apply; otherwise allow
                    (unknown ``EXEC`` tools fail closed with ``confirm``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from on_core.contracts import ToolName

from ..state.types import ApprovalMode, PermissionStage, ToolCapability, ToolPermission

CONFIG_ACTIONS: tuple[ToolPermission, ...] = (
    ToolPermission.DENY,
    ToolPermission.CONFIRM,
)

# ---------------------------------------------------------------------------
# Rules and decision types
# ---------------------------------------------------------------------------


# Strip odd-length backslash (Bash) or caret (cmd.exe) line continuations while
# leaving escaped pairs (``\\<newline>``, ``^^<newline>``) intact.
_BACKSLASH_CONTINUATION_RE = re.compile(r"(?<!\\)((?:\\\\)*)\\\r?\n")
_CARET_CONTINUATION_RE = re.compile(r"(?<!\^)((?:\^\^)*)\^\r?\n")
# Collapse line breaks (and optional ``#`` comment lines) right after pipeline /
# logical operators, but not after ``;``.
_OP_NEWLINE_RE = re.compile(r"(\|\||&&|\|)(?:[ \t]*(?:#[^\r\n]*)?(?:\r\n?|\n))+")


def _normalize_shell_command(command: str) -> str:
    """Fold shell line continuations and operator newlines before rule matching."""
    # Run operator-newline folding before backslash stripping so a trailing ``\``
    # inside a ``# comment`` after ``|`` does not swallow the next line.
    text = _OP_NEWLINE_RE.sub(r"\1 ", command)
    text = _BACKSLASH_CONTINUATION_RE.sub(r"\1", text)
    text = _CARET_CONTINUATION_RE.sub(r"\1", text)
    return _OP_NEWLINE_RE.sub(r"\1 ", text)


@dataclass(frozen=True, slots=True)
class ShellRule:
    """One compiled shell ``deny`` or ``confirm`` rule."""

    result: ToolPermission
    pattern: str
    compiled: re.Pattern[str]

    def matches(self, command: str) -> bool:
        return self.compiled.search(_normalize_shell_command(command)) is not None


@dataclass(frozen=True, slots=True)
class PermissionDecision:
    """Outcome returned by ``decide_permission``."""

    result: ToolPermission
    reason: str
    rule_id: str
    stage: str


# ---------------------------------------------------------------------------
# Default shell rules (seeded into permissions.json on first run)
# ---------------------------------------------------------------------------


def default_permissions_config() -> dict[str, object]:
    """Return the initial ``permissions.json`` payload seeded for new users."""
    return {
        "shell": {
            "deny": [
                # Destructive disk & root deletes
                "mkfs*",
                "dd * of=/dev/*",
                "diskutil erase*",
                "rm -rf /",
                "rm -fr /",
                "rm -r /",
                "rm -rf ~",
                "rm -rf ~/",
                ":(){ :|:& };:",
            ],
            "confirm": [
                # Unix / shell
                "rm",
                "sudo",
                "doas",
                "chmod -R",
                "chmod --recursive",
                "chown -R",
                "chown --recursive",
                "curl * | sh",
                "curl * | bash",
                "curl * | zsh",
                "wget * | sh",
                "wget * | bash",
                "wget * | zsh",
                # Windows (cmd / PowerShell)
                "rmdir /s",
                "rd /s",
                "del /s",
                "Remove-Item * -Recurse*",
                "diskpart",
                "iwr * | iex",
                "irm * | iex",
                # Dev tools (all OSes)
                "git reset --hard",
                "git push * --force*",
                "git push * -f",
                "git clean * --force",
                "git clean * -f",
                "npm publish",
                "cargo publish",
                "terraform destroy",
                "kubectl delete",
            ],
        }
    }


def default_shell_patterns() -> dict[str, tuple[str, ...]]:
    """Return built-in default shell rule pattern lists."""
    section = default_permissions_config().get("shell")
    if not isinstance(section, Mapping):
        return {action.value: () for action in CONFIG_ACTIONS}
    return {
        action.value: tuple(str(x) for x in section.get(action.value, ()))
        for action in CONFIG_ACTIONS
    }


# ---------------------------------------------------------------------------
# Wildcard phrase matcher (shell commands only)
# ---------------------------------------------------------------------------

_WILDCARD_SEP_OPS = frozenset({"|", "||", "&&", ";"})
_LEFT_PUNCT_BOUNDARY = r"(?<![^\s;|&('\"`])"
_RIGHT_BOUNDARY = r"(?=$|[\s;|&)'\"`])"


_SHORT_FLAG_RE = re.compile(r"^-[A-Za-z]+$")
# Git global options accepted before the subcommand, e.g. ``git -C repo reset``
# or ``git -c key=value push``. A rule's ``git`` token skips these so rules stay
# anchored to the actual subcommand instead of a catch-all ``git *`` prefix.
_GIT_GLOBAL_OPTIONS = (
    r"(?:[ \t]+(?:"
    r"-[Cc](?:[ \t]+\S+|\S+)"
    r"|--(?:git-dir|work-tree|namespace|config-env|super-prefix)(?:=\S+|[ \t]+\S+)"
    r"|--exec-path=\S+"
    r"|--(?:paginate|no-pager|no-replace-objects|bare|literal-pathspecs"
    r"|glob-pathspecs|noglob-pathspecs|icase-pathspecs|no-optional-locks|attr-source=\S+)"
    r"|-[pP]"
    r"))*"
)


def _short_flag_letter(letter: str) -> str:
    """Keep uppercase flag letters strict while lowercase flags stay case-tolerant.

    ``chmod -R`` must not match the unrelated ``-r`` flag in ``chmod -rwx``;
    lowercase rules such as ``rm -rf`` still match uppercased ``RM -RF``.
    """
    if letter.isupper():
        return letter
    return f"[{letter}{letter.upper()}]"


def _escape_wildcard_token(token: str) -> tuple[str, bool, bool]:
    """Convert one wildcard token (``*`` -> ``\\S*``, ``\\*`` -> ``*``, ``\\\\`` -> ``\\``)."""
    if token == "/":
        return r"/(?:/+|\.+|\*|#)?", False, False
    if _SHORT_FLAG_RE.fullmatch(token):
        lookaheads = "".join(
            f"(?=[A-Za-z]*{_short_flag_letter(letter)})"
            for letter in dict.fromkeys(token[1:])
        )
        return rf"(?-i:-(?!-){lookaheads}[A-Za-z]+)", False, False
    out: list[str] = []
    i = 0
    starts_wild = False
    ends_wild = False
    while i < len(token):
        if token[i] == "\\" and i + 1 < len(token) and token[i + 1] in ("\\", "*"):
            out.append(re.escape(token[i + 1]))
            ends_wild = False
            i += 2
        elif token[i] == "*":
            if i == 0:
                starts_wild = True
            out.append(r"\S*")
            ends_wild = True
            i += 1
        else:
            out.append(re.escape(token[i]))
            ends_wild = False
            i += 1
    return "".join(out), starts_wild, ends_wild


def _compile_wildcard_phrase(pattern: str) -> str:
    """Compile a shell wildcard phrase to a case-insensitive regex.

    - Standalone ``*`` matches zero or more arguments on the same line.
    - Inline ``*`` inside a token matches non-whitespace chars (``\\S*``);
      ``\\*`` matches a literal ``*``.
    - Short flags such as ``-f`` or ``-R`` match combined single-dash clusters
      (``-fu``, ``-Rf``) regardless of flag order; uppercase flag letters stay
      case-sensitive.
    - The root target ``/`` also matches shell-equivalent root spellings
      (``//``, ``/.``, ``/*``, ``/#``).
    - A ``git`` token skips git global options (``-C <dir>``, ``-c <k=v>``, …)
      before matching the subcommand.
    - Word/punctuation boundaries prevent partial-word or subpath accidents
      (e.g. ``rm`` ignores ``terraform``; ``rm -rf /`` ignores ``rm -rf /tmp/foo``).
    """
    raw_tokens = pattern.split()
    while raw_tokens and raw_tokens[0] == "*":
        raw_tokens.pop(0)
    while raw_tokens and raw_tokens[-1] == "*":
        raw_tokens.pop()
    if not raw_tokens:
        return ""

    tokens: list[str] = []
    for tok in raw_tokens:
        if tok == "*" and tokens and tokens[-1] == "*":
            continue
        tokens.append(tok)

    parts: list[str] = []
    prev_ends_wild = False
    for idx, tok in enumerate(tokens):
        if tok == "*":
            continue
        escaped, starts_wild, ends_wild = _escape_wildcard_token(tok)
        is_op = tok in _WILDCARD_SEP_OPS

        if idx == 0:
            if not is_op and not starts_wild:
                parts.append(
                    r"(?<!\w)" if (tok[0].isalnum() or tok[0] == "_") else _LEFT_PUNCT_BOUNDARY
                )
        else:
            prev = tokens[idx - 1]
            if prev == "*":
                prev_non_wild = tokens[idx - 2]
                if is_op:
                    if prev_non_wild not in _WILDCARD_SEP_OPS and not prev_ends_wild:
                        parts.append(
                            r"(?!\w)"
                            if (prev_non_wild[-1].isalnum() or prev_non_wild[-1] == "_")
                            else _RIGHT_BOUNDARY
                        )
                    parts.append(r"[^\r\n]*")
                elif prev_non_wild in _WILDCARD_SEP_OPS:
                    parts.append(r"(?:[^\r\n]*[ \t])?[ \t]*(?:\S*/)?")
                else:
                    parts.append(r"(?:[ \t]+[^\r\n]*)?[ \t]+")
            elif is_op:
                parts.append(r"[ \t]*")
            elif prev in _WILDCARD_SEP_OPS:
                parts.append(r"[ \t]*(?:\S*/)?")
            else:
                parts.append(r"[ \t]+")

        parts.append(escaped)
        if tok.lower() == "git" and idx < len(tokens) - 1:
            parts.append(_GIT_GLOBAL_OPTIONS)
        prev_ends_wild = ends_wild

        if idx == len(tokens) - 1 and not is_op and not ends_wild:
            parts.append(_RIGHT_BOUNDARY)

    return "".join(parts)


def validate_shell_pattern(action: str, raw_pattern: object) -> str:
    """Validate and normalize one ``deny`` / ``confirm`` wildcard rule."""
    if action not in {perm.value for perm in CONFIG_ACTIONS}:
        raise ValueError(f"unknown permission action '{action}'")
    if not isinstance(raw_pattern, str) or not raw_pattern.strip():
        raise ValueError(f"{action} rule must be a non-empty string")
    pattern = raw_pattern.strip()
    compiled = _compile_wildcard_phrase(pattern)
    if not compiled:
        raise ValueError(f"invalid {action} rule '{pattern}'")
    try:
        re.compile(compiled, re.IGNORECASE)
    except re.error as exc:
        raise ValueError(f"invalid {action} rule '{pattern}': {exc}") from exc
    return pattern


def compile_shell_rules(
    shell_rules: Mapping[str, Sequence[str]],
    *,
    warnings: list[str] | None = None,
    raw_patterns: dict[str, list[str]] | None = None,
) -> tuple[ShellRule, ...]:
    """Compile a ``{"deny": [...], "confirm": [...]}`` mapping into ``ShellRule`` items."""
    rules: list[ShellRule] = []
    for action in CONFIG_ACTIONS:
        entries = shell_rules.get(action.value)
        if entries is None:
            continue
        if not isinstance(entries, (list, tuple)):
            if warnings is not None:
                warnings.append(f"permissions.json: 'shell.{action.value}' must be a list")
            continue
        for idx, item in enumerate(entries):
            loc = f"shell.{action.value}[{idx}]"
            if not isinstance(item, str) or not item.strip():
                if warnings is not None:
                    warnings.append(f"permissions.json: ignored invalid entry at {loc}")
                continue
            pattern = item.strip()
            regex = _compile_wildcard_phrase(pattern)
            if not regex:
                if warnings is not None:
                    warnings.append(f"permissions.json: ignored empty rule at {loc}")
                continue
            try:
                compiled = re.compile(regex, re.IGNORECASE)
            except re.error as exc:
                if warnings is not None:
                    warnings.append(f"permissions.json: ignored invalid rule at {loc}: {exc}")
                continue
            if raw_patterns is not None:
                raw_patterns.setdefault(action.value, []).append(pattern)
            rules.append(ShellRule(result=action, pattern=pattern, compiled=compiled))
    return tuple(rules)


@lru_cache(maxsize=1)
def default_shell_rules() -> tuple[ShellRule, ...]:
    """Compiled built-in shell rules used when ``permissions.json`` is missing/invalid."""
    section = default_permissions_config().get("shell")
    if not isinstance(section, Mapping):
        return ()
    return compile_shell_rules(section)


# ---------------------------------------------------------------------------
# Path and session-allow helpers
# ---------------------------------------------------------------------------


def _resolve_absolute_path(raw: object) -> Path | None:
    """Resolve one absolute path argument, returning ``None`` when invalid."""
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        return None
    try:
        candidate = Path(raw)
        if not candidate.is_absolute():
            return None
        return candidate.resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def _resolve_workspace_root(workspace: Path, *, resolved: bool) -> Path | None:
    """Resolve the workspace root safely, returning ``None`` on OS/path error."""
    if resolved:
        return workspace
    try:
        return workspace.resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def _tool_file_paths(
    tool,
    args: Mapping[str, object],
) -> tuple[tuple[Path, ...] | None, str | None]:
    """Resolve every declared ``tool.path_args`` entry; return ``(None, bad_arg)`` on failure."""
    resolved: list[Path] = []
    for arg_name in tool.path_args:
        path = _resolve_absolute_path(args.get(arg_name))
        if path is None:
            return None, arg_name
        resolved.append(path)
    return tuple(resolved), None


def _match_shell_rule(
    command: str,
    shell_rules: Sequence[ShellRule],
) -> ShellRule | None:
    """Return the strictest matching shell rule (``deny`` beats ``confirm``)."""
    confirm_hit: ShellRule | None = None
    for rule in shell_rules:
        if not rule.matches(command):
            continue
        if rule.result is ToolPermission.DENY:
            return rule
        if confirm_hit is None:
            confirm_hit = rule
    return confirm_hit


# ---------------------------------------------------------------------------
# 5-step decision engine
# ---------------------------------------------------------------------------


def decide_permission(
    tool,
    args: Mapping[str, object],
    *,
    workspace: Path,
    mode: ApprovalMode,
    shell_rules: Sequence[ShellRule] = (),
    web_search_enabled: bool = True,
    workspace_is_resolved: bool = False,
    sandbox_active: bool = True,
    sandbox_reason: str = "",
) -> PermissionDecision:
    """Evaluate one tool call through the linear permission pipeline."""
    # Step 1: feature gate (web tools require web_search_enabled).
    if tool.requires_web and not web_search_enabled:
        return PermissionDecision(
            ToolPermission.DENY,
            f"tool '{tool.name}' is disabled for this session",
            "feature.web_disabled",
            stage=PermissionStage.FEATURE_GATE,
        )

    # Step 2: read-only tools always run after feature checks.
    if tool.capability is ToolCapability.READ:
        return PermissionDecision(
            ToolPermission.ALLOW,
            "read-only tool",
            "default.read",
            stage=PermissionStage.MODE_DEFAULT,
        )

    # Step 3: plan mode is strictly read-only.
    if mode is ApprovalMode.PLAN:
        return PermissionDecision(
            ToolPermission.DENY,
            f"tool '{tool.name}' is not available in plan mode. Switch to build to make changes.",
            "mode.plan_readonly",
            stage=PermissionStage.MODE_GATE,
        )

    # Step 4: non-READ tools require an active OS shell sandbox (fail-closed).
    if not sandbox_active:
        detail = sandbox_reason or "unavailable on this host"
        return PermissionDecision(
            ToolPermission.DENY,
            (
                f"tool '{tool.name}' is unavailable without an active shell sandbox "
                f"({detail}). Only plan mode is available."
            ),
            "sandbox.required",
            stage=PermissionStage.SANDBOX_GATE,
        )

    # Step 5: file write tools are workspace-only.
    if tool.capability is ToolCapability.WRITE and tool.path_args:
        file_paths, invalid_arg = _tool_file_paths(tool, args)
        if file_paths is None:
            return PermissionDecision(
                ToolPermission.DENY,
                f"target path '{invalid_arg}' is missing or invalid",
                "workspace.invalid_target",
                stage=PermissionStage.WORKSPACE_GATE,
            )
        workspace_root = _resolve_workspace_root(workspace, resolved=workspace_is_resolved)
        if workspace_root is None:
            return PermissionDecision(
                ToolPermission.DENY,
                "workspace path is invalid or unavailable",
                "workspace.invalid_target",
                stage=PermissionStage.WORKSPACE_GATE,
            )
        if not all(path.is_relative_to(workspace_root) for path in file_paths):
            return PermissionDecision(
                ToolPermission.DENY,
                (
                    f"tool '{tool.name}' may only write inside the workspace "
                    f"({workspace_root}). Use shell if you must modify files outside."
                ),
                "workspace.outside",
                stage=PermissionStage.WORKSPACE_GATE,
            )

    # Step 6: shell rules & build defaults.
    if tool.name == ToolName.SHELL:
        raw_cmd = args.get("command")
        if not isinstance(raw_cmd, str) or not raw_cmd.strip():
            return PermissionDecision(
                ToolPermission.DENY,
                "shell command is missing",
                "default.shell_missing_command",
                stage=PermissionStage.MODE_DEFAULT,
            )
        hit = _match_shell_rule(raw_cmd, shell_rules)
        if hit is not None:
            action = hit.result
            return PermissionDecision(
                action,
                f"configured shell rule {action.value}: {hit.pattern}",
                f"shell.{action.value}",
                stage=PermissionStage.RULE,
            )
        return PermissionDecision(
            ToolPermission.ALLOW,
            "allowed in build mode",
            "mode.build_allow",
            stage=PermissionStage.MODE_DEFAULT,
        )

    if tool.capability is ToolCapability.WRITE:
        return PermissionDecision(
            ToolPermission.ALLOW,
            "write tool",
            "default.write",
            stage=PermissionStage.MODE_DEFAULT,
        )

    if tool.name == ToolName.MCP_CALL:
        return PermissionDecision(
            ToolPermission.ALLOW,
            "enabled MCP server",
            "default.mcp_enabled",
            stage=PermissionStage.MODE_DEFAULT,
        )

    return PermissionDecision(
        ToolPermission.CONFIRM,
        "exec tool requires confirmation",
        "default.exec",
        stage=PermissionStage.MODE_DEFAULT,
    )
