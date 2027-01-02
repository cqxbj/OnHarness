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

    def _visit(node: ast.AST) -> None:
        if isinstance(node, ast.If) and _is_type_checking_guard(node):
            for stmt in node.orelse:
                _visit(stmt)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in sys.stdlib_module_names:
                    offenders.append(f"import {alias.name}")
            return
        if isinstance(node, ast.ImportFrom):
            if node.level > 0:
                offenders.append(f"relative import level={node.level} module={node.module}")
            else:
                top = (node.module or "").split(".")[0]
                if top not in sys.stdlib_module_names:
                    offenders.append(f"from {node.module}")
            return
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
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


def test_desktop_pure_state_modules_are_flet_controller_and_ui_free() -> None:
    """Pure state models and reducers must stay independent of Flet, controller, and ui."""
    pure_state_files = (
        SRC / "on_desktop" / "state" / "ui_state.py",
        SRC / "on_desktop" / "state" / "desktop_state.py",
        SRC / "on_desktop" / "state" / "transcript.py",
        SRC / "on_desktop" / "state" / "transcript_codec.py",
    )
    offenders: list[str] = []
    for path in pure_state_files:
        for mod in _imported_modules(path):
            parts = mod.split(".")
            if parts[0] == "flet" or any(seg in {"controller", "ui"} for seg in parts):
                offenders.append(f"{path.relative_to(ROOT)}: {mod}")
    assert offenders == []


def test_desktop_stores_never_import_controller_or_ui() -> None:
    """Reactive stores sit in state/ and must not depend upward on controller/ or ui/."""
    stores_path = SRC / "on_desktop" / "state" / "stores.py"
    offenders = [
        mod
        for mod in _imported_modules(stores_path)
        if any(seg in {"controller", "ui"} for seg in mod.split("."))
    ]
    assert offenders == []


def test_desktop_controllers_use_composition_without_pyright_suppressions() -> None:
    """Controller modules must use typed composition (no Mixins, no attribute suppressions)."""
    controller_dir = SRC / "on_desktop" / "controller"
    offenders: list[str] = []
    for path in sorted(controller_dir.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "reportAttributeAccessIssue=false" in text:
            offenders.append(f"{path.relative_to(ROOT)}: reportAttributeAccessIssue=false")
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name.endswith("Mixin"):
                offenders.append(f"{path.relative_to(ROOT)}: class {node.name}")
    assert offenders == []


def test_desktop_ui_never_uses_imperative_page_dialogs_or_overlay() -> None:
    """UI components must route modals through DialogController, never page.show_dialog."""
    ui_dir = SRC / "on_desktop" / "ui"
    allowed_dialog_slot = ui_dir / "dialogs" / "dialogs.py"
    forbidden_attrs = {"show_dialog", "pop_dialog", "_dialogs", "overlay"}
    offenders: list[str] = []
    for path in sorted(ui_dir.rglob("*.py")):
        if "__pycache__" in path.parts or path == allowed_dialog_slot:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}: .{node.attr}")
    assert offenders == []
