"""Static and builder-level invariants for Flet controls in the desktop UI."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytest.importorskip("flet")

import flet as ft  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = ROOT / "src" / "on_desktop"


def _control_texts(control: object) -> list[str]:
    texts: list[str] = []
    if isinstance(control, ft.Text) and isinstance(control.value, str):
        texts.append(control.value)
    content = getattr(control, "content", None)
    if content is not None and not isinstance(content, str):
        texts.extend(_control_texts(content))
    controls = getattr(control, "controls", None)
    if isinstance(controls, (list, tuple)):
        for child in controls:
            texts.extend(_control_texts(child))
    return texts


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _is_non_uniform_border(expr: ast.AST) -> bool:
    if "Border.only" in ast.unparse(expr):
        return True
    for node in ast.walk(expr):
        if isinstance(node, ast.Call) and _call_name(node) == "Border" and node.keywords:
            return True
    return False


def test_rounded_controls_never_use_non_uniform_borders() -> None:
    """Flutter asserts when a borderRadius is paired with a non-uniform Border."""
    violations: list[str] = []
    for path in sorted(DESKTOP.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if _call_name(node) not in ("Container", "BoxDecoration"):
                continue
            keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg}
            border = keywords.get("border")
            if border is None or keywords.get("border_radius") is None:
                continue
            if _is_non_uniform_border(border):
                rel = path.relative_to(ROOT)
                violations.append(f"{rel}:{node.lineno}: {ast.unparse(border)}")
    assert violations == []


def test_oversized_diff_skips_sequence_matcher(monkeypatch: pytest.MonkeyPatch) -> None:
    from on_desktop.ui import approval
    from on_desktop.ui.theme import build_palette

    def _fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("SequenceMatcher must not run on oversized diffs")

    monkeypatch.setattr(approval.difflib, "SequenceMatcher", _fail)
    large = "\n".join(f"line {index}" for index in range(approval._MAX_DIFF_LINES + 10))
    control = approval._side_by_side(
        large,
        large,
        build_palette("light"),
        left_label="Old",
        right_label="New",
    )
    assert any("too large" in text for text in _control_texts(control))


def test_approval_content_shows_confirm_metadata(tmp_path: Path) -> None:
    from on_desktop.ui.approval import approval_content
    from on_desktop.ui.theme import build_palette

    control = approval_content(
        build_palette("light"),
        "shell",
        {"command": "git push --force"},
        tmp_path,
        reason="configured shell rule confirm: git push*",
        stage="rule",
        rule_id="shell.confirm",
    )
    texts = _control_texts(control)
    assert any("configured shell rule confirm" in text for text in texts)
    assert any("rule shell.confirm · stage rule" in text for text in texts)


def test_approval_content_handles_unresolvable_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from on_desktop.ui.approval import approval_content
    from on_desktop.ui.theme import build_palette

    def _unresolvable(self: Path, *_args: object, **_kwargs: object) -> Path:
        raise OSError("workspace is unavailable")

    monkeypatch.setattr(Path, "resolve", _unresolvable)
    control = approval_content(
        build_palette("light"),
        "read",
        {"path": "notes.txt"},
        tmp_path,
    )
    assert any(
        "Could not verify the workspace path" in text
        for text in _control_texts(control)
    )


def test_project_dialogs_route_dismiss_to_dismiss_callback() -> None:
    from on_desktop.ui.dialogs import (
        build_new_project_dialog,
        build_remove_project_dialog,
    )
    from on_desktop.ui.theme import build_palette

    palette = build_palette("light")
    remove_calls: list[str] = []
    remove_dialog = build_remove_project_dialog(
        palette,
        name="project",
        display_path="/tmp/project",
        session_count=1,
        on_cancel=lambda: remove_calls.append("cancel"),
        on_confirm=lambda: remove_calls.append("confirm"),
        on_dismiss=lambda: remove_calls.append("dismiss"),
    )
    remove_dialog.on_dismiss(None)
    assert remove_calls == ["dismiss"]

    new_calls: list[str] = []
    new_dialog, _, _ = build_new_project_dialog(
        palette,
        initial_location="/tmp",
        initial_tooltip="/tmp",
        can_browse=False,
        on_browse=lambda: None,
        on_submit=lambda _name: None,
        on_cancel=lambda: new_calls.append("cancel"),
        on_update=lambda: None,
        on_dismiss=lambda: new_calls.append("dismiss"),
    )
    new_dialog.on_dismiss(None)
    assert new_calls == ["dismiss"]


def test_mcp_form_round_trips_multiline_values() -> None:
    from on_desktop.ui.mcp import (
        _format_args,
        _format_mapping,
        _parse_args,
        _parse_mapping,
    )

    assert _parse_args(_format_args(())) == ()
    assert _parse_mapping(_format_mapping(()), "Environment") == ()

    args = ("python", "-c", "import sys\nprint(1)")
    assert _parse_args(_format_args(args)) == args

    env = (("MULTILINE", "line1\nline2"), ("QUOTED", 'a"b\\c'))
    assert _parse_mapping(_format_mapping(env), "Environment") == env

    headers = (("Authorization", "Bearer x"), ("X-Data", "a\nb: c"))
    assert _parse_mapping(_format_mapping(headers), "Header") == headers

    with pytest.raises(ValueError, match="JSON array of strings"):
        _parse_args("-y\n@modelcontextprotocol/server-filesystem")
    with pytest.raises(ValueError, match="Environment"):
        _parse_mapping("API_KEY=value", "Environment")
