"""Approval dialog content: raw arguments plus a side-by-side file diff.

No synthesized preview replaces the model's data: the exact JSON arguments are
shown directly. For write/edit, a two-column diff (current vs after)
makes the actual change readable without prefixes or a unified-diff hunk format.
"""

from __future__ import annotations

import difflib
from collections.abc import Sequence
from pathlib import Path

import flet as ft

from on_core import contracts

from ..formatting import format_tool_args, format_workspace
from ..state.transcript import CONTENT_TOOLS
from .theme import MONO_FONT, Palette, mono_style
from .widgets import tag

_DIALOG_WIDTH = 760
_DIALOG_HEIGHT = 440
_MAX_PREVIEW_BYTES = 1_000_000
_DIFF_ROW_LIMIT = 80
# SequenceMatcher is quadratic on some inputs: keep it to bounded previews.
_DIFF_MAX_LINES = 2_000
_DIFF_MAX_CHARS = 100_000


_APPROVAL_TITLES: dict[str, str] = {
    contracts.ToolName.SHELL: "Run this command?",
    contracts.ToolName.WRITE: "Write this file?",
    contracts.ToolName.EDIT: "Edit this file?",
}


def approval_title(name: str) -> str:
    if name == contracts.ToolName.MCP_CALL:
        return "Allow MCP tool?"
    if name == contracts.ToolName.MEMORY_WRITE:
        return "Change long-term memory?"
    return _APPROVAL_TITLES.get(name, "Allow this action?")


def _icon(name: str) -> ft.IconData:
    if name == contracts.ToolName.MCP_CALL:
        return ft.Icons.HUB_ROUNDED
    if name == contracts.ToolName.MEMORY_WRITE:
        return ft.Icons.PSYCHOLOGY_ALT_OUTLINED
    if name == contracts.ToolName.SHELL:
        return ft.Icons.TERMINAL_ROUNDED
    if name in CONTENT_TOOLS:
        return ft.Icons.EDIT_NOTE_ROUNDED
    return ft.Icons.BUILD_ROUNDED


def _description(name: str, args: dict[str, object]) -> str:
    if name == contracts.ToolName.MCP_CALL:
        server = str(args.get("server") or "unknown")
        tool = str(args.get("tool") or "unknown")
        return f"Calls '{tool}' on external MCP server '{server}'."
    if name == contracts.ToolName.MEMORY_WRITE:
        action = str(args.get("action") or "").strip().lower()
        if action == contracts.MemoryWriteAction.CREATE:
            return "Saves a new long-term memory for future conversations."
        if action == contracts.MemoryWriteAction.UPDATE:
            return "Updates an existing long-term memory."
        if action == contracts.MemoryWriteAction.DELETE:
            return "Deletes a long-term memory permanently."
        return "Changes the user's long-term memories."
    if name == contracts.ToolName.SHELL:
        return "Runs a command in the local shell."
    if name == contracts.ToolName.WRITE:
        return "Writes a file on disk."
    if name == contracts.ToolName.EDIT:
        return "Applies an edit to a file on disk."
    return f"Uses the {name} tool."


def _resolve_workspace(workspace: Path) -> Path | None:
    try:
        return workspace.resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def _resolve(value: object, workspace: Path) -> Path | None:
    try:
        raw = str(value)
        if "\x00" in raw:
            return None
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = workspace / path
        return path.resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def _path_warnings(
    args: dict[str, object],
    workspace: Path,
    path_args: Sequence[str],
) -> list[str]:
    values = [value for key in path_args if (value := args.get(key))]
    if not values:
        return []
    resolved_workspace = _resolve_workspace(workspace)
    warnings: list[str] = []
    for value in values:
        resolved_path = (
            _resolve(value, resolved_workspace)
            if resolved_workspace is not None
            else None
        )
        if resolved_workspace is None or resolved_path is None:
            warning = (
                "Could not verify whether target path is inside the workspace: "
                f"{format_workspace(str(value))}"
            )
        elif not resolved_path.is_relative_to(resolved_workspace):
            warning = (
                f"Targets a path outside the workspace: {format_workspace(resolved_path)}"
            )
        else:
            continue
        if warning not in warnings:
            warnings.append(warning)
    return warnings


def _exists_or_unreadable(path: Path | None) -> bool:
    """Return True when the target exists or cannot be stat'd."""
    if path is None:
        return False
    try:
        return path.exists()
    except OSError:
        return True


def _normalize_newlines(text: str) -> str:
    # Mirrors the edit tool's matching behavior.
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_text(path: Path | None) -> str | None:
    """Read the current file for a diff preview; None when unavailable."""
    if path is None:
        return None
    try:
        if not path.is_file() or path.stat().st_size > _MAX_PREVIEW_BYTES:
            return None
        return _normalize_newlines(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError):
        return None


def _warning(text: str, color: str, palette: Palette) -> ft.Container:
    return ft.Container(
        content=ft.Row(
            [
                ft.Container(width=3, bgcolor=color),
                ft.Container(
                    content=ft.Row(
                        [
                            ft.Icon(ft.Icons.WARNING_AMBER_ROUNDED, size=16, color=color),
                            ft.Text(
                                text,
                                size=palette.fs(11.5),
                                color=palette.text,
                                style=ft.TextStyle(height=1.48),
                                expand=True,
                            ),
                        ],
                        spacing=9,
                        vertical_alignment=ft.CrossAxisAlignment.START,
                    ),
                    padding=ft.Padding.symmetric(horizontal=12, vertical=9),
                    expand=True,
                ),
            ],
            spacing=0,
            vertical_alignment=ft.CrossAxisAlignment.STRETCH,
        ),
        bgcolor=ft.Colors.with_opacity(0.09, color),
        border_radius=ft.BorderRadius.only(top_right=7, bottom_right=7),
        clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
    )


def _label(text: str, palette: Palette) -> ft.Text:
    return ft.Text(
        text.upper(),
        size=palette.fs(10),
        weight=ft.FontWeight.W_600,
        color=palette.text_tertiary,
        style=ft.TextStyle(letter_spacing=0.9),
    )


def _section(label: str, control: ft.Control, palette: Palette) -> ft.Column:
    return ft.Column(
        [_label(label, palette), control],
        spacing=6,
        tight=True,
    )


def _mono(
    text: str,
    palette: Palette,
    *,
    color: str | None = None,
) -> ft.Text:
    return ft.Text(
        text,
        size=palette.fs(11),
        color=color or palette.text_secondary,
        font_family=MONO_FONT,
        style=mono_style(
            palette,
            size=11,
            color=color or palette.text_secondary,
            height=1.48,
        ),
        selectable=True,
    )


def _code_block(text: str, palette: Palette) -> ft.Container:
    # One Text control, not one per line: a large raw JSON payload should not
    # create thousands of controls in the dialog tree.
    return ft.Container(
        content=ft.Text(
            text,
            size=palette.fs(11),
            color=palette.text_secondary,
            font_family=MONO_FONT,
            style=mono_style(palette, size=11, color=palette.text_secondary, height=1.48),
            selectable=True,
        ),
        bgcolor=palette.code_bg,
        border_radius=8,
        padding=ft.Padding.symmetric(horizontal=13, vertical=10),
    )


def _side_cell(
    text: str | None,
    tint: str | None,
    palette: Palette,
    *,
    color: str | None = None,
) -> ft.Container:
    return ft.Container(
        content=ft.Text(
            text if text is not None else "",
            size=palette.fs(11),
            color=color or palette.text_secondary,
            font_family=MONO_FONT,
            style=mono_style(
                palette,
                size=11,
                color=color or palette.text_secondary,
                height=1.42,
            ),
            selectable=True,
        ),
        bgcolor=ft.Colors.with_opacity(0.11, tint) if tint else None,
        border=ft.Border.all(1, tint) if tint else None,
        border_radius=4,
        padding=ft.Padding.symmetric(horizontal=7, vertical=3),
        expand=True,
    )


def _side_row(
    left: str | None,
    right: str | None,
    palette: Palette,
    *,
    left_tint: str | None = None,
    right_tint: str | None = None,
) -> ft.Row:
    return ft.Row(
        [
            _side_cell(
                left,
                left_tint,
                palette,
                color=palette.red if left_tint else None,
            ),
            _side_cell(
                right,
                right_tint,
                palette,
                color=palette.green if right_tint else None,
            ),
        ],
        spacing=6,
        vertical_alignment=ft.CrossAxisAlignment.START,
    )


def _line_count(text: str) -> int:
    if not text:
        return 0
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def _diff_summary(
    palette: Palette,
    *,
    left_label: str,
    right_label: str,
    left_lines: int,
    left_chars: int,
    right_lines: int,
    right_chars: int,
) -> ft.Container:
    body = "\n".join(
        [
            "Diff preview omitted: the change is too large to compare safely.",
            f"{left_label}: {left_lines} lines, {left_chars} characters",
            f"{right_label}: {right_lines} lines, {right_chars} characters",
        ]
    )
    return ft.Container(
        content=ft.Text(
            body,
            size=palette.fs(11.5),
            color=palette.text_secondary,
            style=ft.TextStyle(height=1.5),
        ),
        bgcolor=palette.code_bg,
        border=ft.Border.all(1, palette.border),
        border_radius=8,
        padding=ft.Padding.symmetric(horizontal=13, vertical=10),
    )


def _side_by_side(
    old_text: str,
    new_text: str,
    palette: Palette,
    *,
    left_label: str,
    right_label: str,
) -> ft.Control:
    if len(old_text) > _DIFF_MAX_CHARS or len(new_text) > _DIFF_MAX_CHARS:
        return _diff_summary(
            palette,
            left_label=left_label,
            right_label=right_label,
            left_lines=_line_count(old_text),
            left_chars=len(old_text),
            right_lines=_line_count(new_text),
            right_chars=len(new_text),
        )
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    if len(old_lines) > _DIFF_MAX_LINES or len(new_lines) > _DIFF_MAX_LINES:
        return _diff_summary(
            palette,
            left_label=left_label,
            right_label=right_label,
            left_lines=len(old_lines),
            left_chars=len(old_text),
            right_lines=len(new_lines),
            right_chars=len(new_text),
        )
    rows: list[ft.Control] = []
    hidden = 0

    def add(
        left: str | None,
        right: str | None,
        left_tint: str | None,
        right_tint: str | None,
    ) -> None:
        nonlocal hidden
        if len(rows) >= _DIFF_ROW_LIMIT:
            hidden += 1
            return
        rows.append(
            _side_row(
                left,
                right,
                palette,
                left_tint=left_tint,
                right_tint=right_tint,
            )
        )

    matcher = difflib.SequenceMatcher(None, old_lines, new_lines)
    groups = list(matcher.get_grouped_opcodes(3))
    for index, group in enumerate(groups):
        if index and rows:
            rows.append(ft.Divider(height=6, thickness=1, color=palette.border))
        for op, i1, i2, j1, j2 in group:
            if op == "equal":
                for left, right in zip(old_lines[i1:i2], new_lines[j1:j2]):
                    add(left, right, None, None)
            elif op == "replace":
                for offset in range(max(i2 - i1, j2 - j1)):
                    left = old_lines[i1 + offset] if i1 + offset < i2 else None
                    right = new_lines[j1 + offset] if j1 + offset < j2 else None
                    add(left, right, palette.red, palette.green)
            elif op == "delete":
                for line in old_lines[i1:i2]:
                    add(line, None, palette.red, None)
            elif op == "insert":
                for line in new_lines[j1:j2]:
                    add(None, line, None, palette.green)

    if hidden:
        rows.append(
            ft.Text(
                f"… {hidden} more diff rows",
                size=palette.fs(11),
                color=palette.text_tertiary,
                style=mono_style(palette, size=11, color=palette.text_tertiary),
            )
        )
    header = ft.Container(
        content=ft.Row(
            [
                ft.Container(
                    content=_label(left_label, palette),
                    expand=True,
                ),
                ft.Container(
                    content=_label(right_label, palette),
                    expand=True,
                ),
            ],
            spacing=8,
        ),
        bgcolor=palette.surface_raised,
        border=ft.Border.only(bottom=ft.BorderSide(1, palette.border)),
        padding=ft.Padding.symmetric(horizontal=12, vertical=7),
    )
    body_content: ft.Control = (
        ft.Column(rows, spacing=2, tight=True) if rows else _mono("(no changes)", palette)
    )
    return ft.Container(
        content=ft.Column(
            [
                header,
                ft.Container(
                    content=body_content,
                    padding=ft.Padding.all(10),
                ),
            ],
            spacing=0,
            tight=True,
        ),
        bgcolor=palette.code_bg,
        border_radius=8,
        clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
    )


def _header(palette: Palette, name: str, args: dict[str, object]) -> ft.Container:
    tint = palette.yellow if name == contracts.ToolName.SHELL else palette.accent
    tint_bg = (
        ft.Colors.with_opacity(0.13, tint)
        if name == contracts.ToolName.SHELL
        else palette.accent_soft
    )
    return ft.Container(
        content=ft.Row(
            [
                ft.Container(
                    width=36,
                    height=36,
                    bgcolor=tint_bg,
                    border_radius=8,
                    alignment=ft.Alignment.CENTER,
                    content=ft.Icon(_icon(name), size=18, color=tint),
                ),
                ft.Column(
                    [
                        ft.Text(
                            _description(name, args),
                            size=palette.fs(12.5),
                            weight=ft.FontWeight.W_500,
                            color=palette.text,
                        ),
                        ft.Text(
                            f"{name} tool",
                            size=palette.fs(11),
                            font_family=MONO_FONT,
                            style=mono_style(palette, size=11, color=palette.text_tertiary),
                        ),
                    ],
                    spacing=2,
                    tight=True,
                    expand=True,
                ),
                tag(name, tint, tint_bg, palette=palette),
            ],
            spacing=12,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        bgcolor=palette.surface_raised,
        border_radius=9,
        padding=ft.Padding.all(12),
    )


def _write_diff(
    args: dict[str, object], workspace: Path, palette: Palette
) -> tuple[ft.Control, list[ft.Control]]:
    path = args.get("path")
    target = _resolve(path, workspace) if path else None
    exists = _exists_or_unreadable(target)
    existing = _read_text(target)
    content = str(args.get("content") or "")
    warnings: list[ft.Control] = []
    if exists and existing is None:
        warnings.append(
            _warning(
                "The existing file could not be read; the diff shows an empty current side.",
                palette.yellow,
                palette,
            )
        )
        left_label = "Current (unreadable)"
        left_text = ""
    elif existing is not None:
        left_label = "Current file"
        left_text = existing
    else:
        left_label = "New file"
        left_text = ""
    diff = _side_by_side(
        left_text,
        content,
        palette,
        left_label=left_label,
        right_label="After write",
    )
    return diff, warnings


def _edit_diff(
    args: dict[str, object], workspace: Path, palette: Palette
) -> tuple[ft.Control, list[ft.Control]]:
    old = str(args.get("oldString") or "")
    new = str(args.get("newString") or "")
    if len(old) > _DIFF_MAX_CHARS or len(new) > _DIFF_MAX_CHARS:
        summary = _diff_summary(
            palette,
            left_label="Requested text",
            right_label="Replacement",
            left_lines=_line_count(old),
            left_chars=len(old),
            right_lines=_line_count(new),
            right_chars=len(new),
        )
        return summary, []
    old_norm = _normalize_newlines(old)
    new_norm = _normalize_newlines(new)
    path = args.get("path")
    target = _resolve(path, workspace) if path else None
    file_text = _read_text(target)
    replace_all = bool(args.get("replaceAll"))
    warnings: list[ft.Control] = []
    count = file_text.count(old_norm) if file_text is not None and old_norm else 0
    if path and file_text is None:
        warnings.append(
            _warning(
                "Could not read the target file; the diff shows the requested replacement only.",
                palette.yellow,
                palette,
            )
        )
        left_text, right_text = old_norm, new_norm
        left_label, right_label = "Requested text", "Replacement"
    elif count == 0 or file_text is None:
        warnings.append(
            _warning(
                "The requested text was not found in the current file; "
                "it may have changed since the model read it.",
                palette.yellow,
                palette,
            )
        )
        left_text, right_text = old_norm, new_norm
        left_label, right_label = "Requested text", "Replacement"
    elif count > 1 and not replace_all:
        warnings.append(
            _warning(
                f"The requested text appears {count} times; the edit requires a unique match.",
                palette.yellow,
                palette,
            )
        )
        left_text, right_text = old_norm, new_norm
        left_label, right_label = "Requested text", "Replacement"
    else:
        replacements = count if replace_all else 1
        estimated_chars = len(file_text) + replacements * (
            len(new_norm) - len(old_norm)
        )
        if estimated_chars > _DIFF_MAX_CHARS:
            return (
                _diff_summary(
                    palette,
                    left_label="Current file",
                    right_label="After edit",
                    left_lines=_line_count(file_text),
                    left_chars=len(file_text),
                    right_lines=max(
                        0,
                        _line_count(file_text)
                        + replacements * (new_norm.count("\n") - old_norm.count("\n")),
                    ),
                    right_chars=estimated_chars,
                ),
                warnings,
            )
        left_text = file_text
        right_text = (
            file_text.replace(old_norm, new_norm)
            if replace_all
            else file_text.replace(old_norm, new_norm, 1)
        )
        left_label, right_label = "Current file", "After edit"
    diff = _side_by_side(
        left_text,
        right_text,
        palette,
        left_label=left_label,
        right_label=right_label,
    )
    return diff, warnings


def approval_content(
    palette: Palette,
    name: str,
    args: dict[str, object],
    workspace: Path,
    *,
    path_args: Sequence[str] = (),
) -> ft.Control:
    sections: list[ft.Control] = [_header(palette, name, args)]

    for warning in _path_warnings(args, workspace, path_args):
        sections.append(_warning(warning, palette.yellow, palette))
    if name == contracts.ToolName.MCP_CALL:
        sections.append(
            _warning(
                "Runs on an external MCP server outside the local workspace.",
                palette.yellow,
                palette,
            )
        )
    if name == contracts.ToolName.SHELL:
        sections.append(
            _warning(
                "Runs in the sandboxed shell (writes limited to workspace and "
                "temp dirs; reads and network allowed).",
                palette.yellow,
                palette,
            )
        )
    if name == contracts.ToolName.WRITE:
        diff, warnings = _write_diff(args, workspace, palette)
        sections.extend(warnings)
        sections.append(
            _section("Raw arguments", _code_block(format_tool_args(args), palette), palette)
        )
        sections.append(_section("Diff", diff, palette))
    elif name == contracts.ToolName.EDIT:
        diff, warnings = _edit_diff(args, workspace, palette)
        sections.extend(warnings)
        sections.append(
            _section("Raw arguments", _code_block(format_tool_args(args), palette), palette)
        )
        sections.append(_section("Diff", diff, palette))
    else:
        sections.append(
            _section("Raw arguments", _code_block(format_tool_args(args), palette), palette)
        )

    return ft.Container(
        width=_DIALOG_WIDTH,
        height=_DIALOG_HEIGHT,
        content=ft.Column(
            sections,
            spacing=14,
            tight=True,
            scroll=ft.ScrollMode.AUTO,
        ),
    )
