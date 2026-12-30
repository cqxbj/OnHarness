"""Public API surface and frontend import-boundary checks."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SKIP_TOP_LEVEL = {"tests", "dist", "build", "on_tui", "demo"}


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            found.append(mod)
            if mod == "on_core":
                found.extend(f"on_core.{alias.name}" for alias in node.names)
    return found


def test_public_exports_are_minimal_and_resolve() -> None:
    import on_core

    assert len(on_core.__all__) == len(set(on_core.__all__))
    assert set(on_core.__all__) == {
        "Engine",
        "Session",
        "contracts",
        "events",
        "__version__",
    }
    for name in on_core.__all__:
        assert hasattr(on_core, name)


def test_on_core_init_never_imports_internal() -> None:
    init_path = SRC / "on_core" / "__init__.py"
    for mod in _imported_modules(init_path):
        assert "_internal" not in mod.split("."), f"on_core/__init__.py imports {mod}"


def test_production_code_never_imports_internal() -> None:
    offenders: list[str] = []
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT)
        if rel.parts[0] in SKIP_TOP_LEVEL or rel.parts[0].startswith("."):
            continue
        if rel.parts[:2] == ("src", "on_core"):
            continue
        if "__pycache__" in rel.parts:
            continue
        imports = _imported_modules(path)
        if any(m == "on_core._internal" or m.startswith("on_core._internal.") for m in imports):
            offenders.append(str(rel))
    assert offenders == []


def test_desktop_imports_only_on_core_root() -> None:
    offenders: list[str] = []
    for path in sorted((SRC / "on_desktop").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                offenders.extend(
                    f"{path.relative_to(ROOT)}: {a.name}"
                    for a in node.names
                    if a.name.startswith("on_core.")
                )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.startswith("on_core."):
                    offenders.append(f"{path.relative_to(ROOT)}: {mod}")
    assert offenders == []


def test_desktop_ui_and_state_import_only_contracts() -> None:
    """UI and state modules may import ``from on_core import contracts`` and nothing else."""
    offenders: list[str] = []
    for subdir in ("on_desktop/ui", "on_desktop/state"):
        for path in sorted((SRC / subdir).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "on_core" or alias.name.startswith("on_core."):
                            offenders.append(f"{path.relative_to(ROOT)}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "on_core":
                        bad = [a.name for a in node.names if a.name != "contracts"]
                        if bad:
                            offenders.append(
                                f"{path.relative_to(ROOT)}: from on_core import {', '.join(bad)}"
                            )
                    elif mod.startswith("on_core."):
                        offenders.append(f"{path.relative_to(ROOT)}: from {mod}")
    assert offenders == []


def test_contracts_is_pure_stdlib() -> None:
    """``on_core.contracts`` must import only stdlib at runtime."""
    contracts_path = SRC / "on_core" / "contracts.py"
    tree = ast.parse(contracts_path.read_text(encoding="utf-8"), filename=str(contracts_path))

    def _is_type_checking_guard(node: ast.If) -> bool:
        return isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"

    offenders: list[str] = []

    def _visit(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If) and _is_type_checking_guard(stmt):
                _visit(stmt.orelse)
                continue
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    top = alias.name.split(".")[0]
                    if top not in sys.stdlib_module_names:
                        offenders.append(f"import {alias.name}")
            elif isinstance(stmt, ast.ImportFrom):
                if stmt.level > 0:
                    offenders.append(f"relative import level={stmt.level} module={stmt.module}")
                else:
                    top = (stmt.module or "").split(".")[0]
                    if top not in sys.stdlib_module_names:
                        offenders.append(f"from {stmt.module}")
            else:
                for child in ast.iter_child_nodes(stmt):
                    if isinstance(child, ast.stmt):
                        _visit([child])

    _visit(tree.body)
    assert offenders == []


def test_permissions_and_skills_stay_decoupled() -> None:
    guards = SRC / "on_core" / "_internal" / "guards"
    for perm_path in sorted(guards.glob("permissions_*.py")):
        for mod in _imported_modules(perm_path):
            assert not ({"session", "session_bridge", "loop"} & set(mod.split("."))), mod

    skills_path = SRC / "on_core" / "_internal" / "state" / "skills.py"
    for mod in _imported_modules(skills_path):
        assert "tools" not in mod.split("."), mod


def test_public_contract_enums_are_single_source_str_enums() -> None:
    """Contract enums are native StrEnums and shared identically across core."""
    import json

    from on_core import contracts
    from on_core._internal.state import constants, memory, skills, types

    assert contracts.ApprovalMode.PLAN == "plan"
    assert str(contracts.ApprovalMode.PLAN) == "plan"
    assert json.dumps({"m": contracts.ApprovalMode.BUILD}) == '{"m": "build"}'
    assert types.ApprovalMode is contracts.ApprovalMode
    assert types.ToolPermission is contracts.PermissionAction
    assert memory.MemoryScope is contracts.MemoryScope
    assert memory.MemoryKind is contracts.MemoryKind
    assert memory.MemorySource is contracts.MemorySource
    assert skills.SKILL_SCOPE_USER is contracts.SkillScope.USER
    assert skills.SKILL_SCOPE_PROJECT is contracts.SkillScope.PROJECT
    assert constants.EFFORT_CHOICES == tuple(contracts.ReasoningEffort)
