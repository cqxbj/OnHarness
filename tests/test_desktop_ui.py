"""Static invariants for Flet controls built by the desktop UI."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = ROOT / "src" / "on_desktop"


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
