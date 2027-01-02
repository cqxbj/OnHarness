"""Architecture invariants for on_core's internal explicit-DAG design."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
INTERNAL = SRC / "on_core" / "_internal"

ALLOWED_DEPS: dict[str, frozenset[str]] = {
    "primitives": frozenset(),
    "state": frozenset({"primitives"}),
    "model": frozenset({"state", "primitives"}),
    "guards": frozenset({"state", "primitives"}),
    "actions": frozenset({"guards", "state", "primitives"}),
    "input": frozenset({"actions", "state", "primitives"}),
    "loop": frozenset({"input", "actions", "model", "guards", "state", "primitives"}),
}


def _resolve_relative_target(path: Path, node: ast.ImportFrom) -> list[tuple[str, ...]]:
    package = list(path.relative_to(SRC).with_suffix("").parts[:-1])
    up = node.level - 1
    if up > len(package):
        return []
    base = package[: len(package) - up]
    if node.module:
        return [tuple(base + node.module.split("."))]
    return [tuple(base + [alias.name]) for alias in node.names]


def _assert_acyclic(graph: dict[str, frozenset[str]]) -> None:
    visiting: set[str] = set()
    visited: set[str] = set()

    def _visit(node: str) -> None:
        if node in visited:
            return
        assert node not in visiting, f"dependency cycle involving {node!r}"
        visiting.add(node)
        for dep in graph[node]:
            assert dep in graph, f"unknown dependency {dep!r} referenced by {node!r}"
            _visit(dep)
        visiting.remove(node)
        visited.add(node)

    for layer in graph:
        _visit(layer)


def test_required_layers_and_single_file_modules_exist() -> None:
    actual_layers = {
        p.name for p in INTERNAL.iterdir() if p.is_dir() and not p.name.startswith("__")
    }
    assert actual_layers == set(ALLOWED_DEPS), f"layer mismatch: {actual_layers}"
    for layer in ALLOWED_DEPS:
        assert (INTERNAL / layer).is_dir(), f"missing layer directory: {layer}"
    expected_files = (
        "primitives/confined_fs.py",
        "primitives/persistence.py",
        "primitives/shell_env.py",
        "primitives/tasks.py",
        "state/types.py",
        "state/constants.py",
        "state/config.py",
        "state/memory.py",
        "state/skills.py",
        "state/checklist.py",
        "actions/mcp.py",
        "actions/tools/_base.py",
        "model/llm.py",
        "input/commands.py",
        "input/messages.py",
        "input/tool_schemas.py",
        "input/prompt.py",
        "input/prompt_checklist.py",
        "input/prompt_framing.py",
        "input/prompt_memory.py",
        "input/prompt_skill.py",
        "input/prompt_task.py",
        "input/agent.py",
        "guards/permissions.py",
        "guards/permissions_store.py",
        "guards/hooks.py",
        "guards/sandbox.py",
        "guards/_sandbox_macos.py",
        "guards/_sandbox_linux.py",
        "guards/_sandbox_windows.py",
        "loop/session_environment.py",
        "loop/session_orchestrator.py",
        "loop/queue.py",
        "loop/turn.py",
        "loop/tool_dispatch.py",
        "loop/session_models.py",
        "loop/session_store.py",
        "loop/session_bridge.py",
    )
    for rel in expected_files:
        assert (INTERNAL / rel).is_file(), f"missing module: {rel}"


def test_layer_dependencies_follow_explicit_dag() -> None:
    _assert_acyclic(ALLOWED_DEPS)
    violations: list[str] = []
    allowed_public = {("on_core", "version"), ("on_core", "events"), ("on_core", "contracts")}
    for layer, allowed_targets in ALLOWED_DEPS.items():
        for path in sorted((INTERNAL / layer).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    targets = [
                        tuple(alias.name.split("."))
                        for alias in node.names
                        if alias.name == "on_core" or alias.name.startswith("on_core.")
                    ]
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0:
                        parts = (node.module or "").split(".")
                        if parts[:2] == ["on_core", "_internal"]:
                            targets = [tuple(parts)]
                        elif parts[:1] == ["on_core"] and tuple(parts) not in allowed_public:
                            violations.append(f"{path.relative_to(ROOT)} imports {node.module}")
                            continue
                        else:
                            continue
                    else:
                        targets = _resolve_relative_target(path, node)
                else:
                    continue
                for target in targets:
                    if target[:2] != ("on_core", "_internal"):
                        if target in allowed_public:
                            continue
                        violations.append(
                            f"{path.relative_to(ROOT)} imports {'.'.join(target)}"
                        )
                        continue
                    if len(target) < 3 or target[2] == layer:
                        continue
                    target_layer = target[2]
                    if target_layer not in allowed_targets:
                        violations.append(
                            f"{path.relative_to(ROOT)} ({layer}) imports {'.'.join(target)}"
                        )
    assert violations == []


def test_prompt_module_has_no_runtime_or_feature_imports() -> None:
    forbidden = {
        "memory",
        "skills",
        "permissions",
        "mcp",
        "tools",
        "loop",
        "actions",
        "guards",
        "model",
        "sandbox",
    }
    path = INTERNAL / "input" / "prompt.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            parts = set((node.module or "").split("."))
            assert not (forbidden & parts), f"{path} imports {node.module}"


def test_tool_modules_import_only_sandbox_from_guards() -> None:
    forbidden = {
        "session_store",
        "loop",
        "session_orchestrator",
        "input",
        "model",
        "permissions",
        "permissions_store",
        "hooks",
    }
    for path in sorted((INTERNAL / "actions" / "tools").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            parts = set((node.module or "").split("."))
            assert not (forbidden & parts), f"{path} imports {node.module}"
            targets = (
                [tuple((node.module or "").split("."))]
                if node.level == 0
                else _resolve_relative_target(path, node)
            )
            for target in targets:
                if target[:3] == ("on_core", "_internal", "guards"):
                    assert target == ("on_core", "_internal", "guards", "sandbox"), (
                        f"{path.relative_to(ROOT)} may only import guards.sandbox, "
                        f"got {'.'.join(target)}"
                    )


def test_prompt_markup_lives_in_input_layer() -> None:
    markers = (
        "<memories>",
        "</memories>",
        "<harness-notice>",
        "</harness-notice>",
        "<task-result",
        "<project-instructions>",
        "</project-instructions>",
        "<agent status>",
    )
    offenders: list[str] = []
    for layer in ("primitives", "state", "actions", "model", "guards", "loop"):
        for path in sorted((INTERNAL / layer).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            for marker in markers:
                if marker in text:
                    offenders.append(f"{path.relative_to(ROOT)} contains {marker!r}")
    assert offenders == []


def test_core_does_not_import_flet() -> None:
    offenders: list[str] = []
    for path in sorted((SRC / "on_core").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(a.name == "flet" or a.name.startswith("flet.") for a in node.names):
                    offenders.append(str(path.relative_to(ROOT)))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "flet" or mod.startswith("flet."):
                    offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []

def test_permission_decision_has_no_io_imports() -> None:
    path = INTERNAL / "guards" / "permissions.py"
    forbidden = {
        "json",
        "os",
        "tempfile",
        "threading",
        "primitives",
        "persistence",
        "permissions_store",
        "sandbox",
    }
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not (forbidden & set(alias.name.split("."))), alias.name
        elif isinstance(node, ast.ImportFrom):
            parts = set((node.module or "").split("."))
            assert not (forbidden & parts), node.module


def test_tool_packages_and_exec_allowlist() -> None:
    from on_core import contracts
    from on_core._internal.actions.tools import PRIMARY_TOOLS
    from on_core._internal.state.types import ToolCapability

    tools_root = INTERNAL / "actions" / "tools"
    expected_groups = {"files", "web", "shell", "mcp", "context", "agent"}
    actual_groups = {
        p.name for p in tools_root.iterdir() if p.is_dir() and not p.name.startswith("__")
    }
    assert actual_groups == expected_groups, f"tool group mismatch: {actual_groups}"
    assert {tool.name for tool in PRIMARY_TOOLS} == set(contracts.ToolName)

    for tool in PRIMARY_TOOLS:
        assert tool.func is not None, tool.name
        rel = Path(tool.func.__code__.co_filename).resolve().relative_to(tools_root)
        assert rel.parts[0] in expected_groups, f"{tool.name} outside domain package: {rel}"

    exec_tools = {tool.name for tool in PRIMARY_TOOLS if tool.capability is ToolCapability.EXEC}
    assert exec_tools == {"shell", "mcp_call"}
