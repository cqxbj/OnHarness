"""Headless regression tests for desktop Flet components."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("flet")

import flet as ft  # noqa: E402
from flet.components.component import Renderer  # noqa: E402
from flet.controls.context import _context_page  # noqa: E402

from on_core import contracts  # noqa: E402


class _FakeSession:
    def __init__(self) -> None:
        self.scheduled: list[object] = []

    def schedule_update(self, control: object) -> None:
        self.scheduled.append(control)

    def patch_control(self, **_kwargs: object) -> None:
        pass


class _FakePage:
    def __init__(self) -> None:
        self.session = _FakeSession()


@dataclass
class _Event:
    control: object


def _walk(control: object) -> list[object]:
    found: list[object] = []
    stack: list[object] = [control]
    while stack:
        current = stack.pop()
        if current is None:
            continue
        found.append(current)
        content = getattr(current, "content", None)
        if content is not None and not isinstance(content, str):
            stack.append(content)
        controls = getattr(current, "controls", None)
        if isinstance(controls, (list, tuple)):
            stack.extend(controls)
    return found


def _texts(root: object) -> list[str]:
    return [
        control.value
        for control in _walk(root)
        if isinstance(control, ft.Text) and isinstance(control.value, str)
    ]


class _McpPanelHarness:
    """Render ``McpPanel`` headlessly and replay state-driven re-renders."""

    def __init__(self, **panel_kwargs: Any) -> None:
        from on_desktop.ui.mcp import McpPanel
        from on_desktop.ui.theme import build_palette

        self.page = _FakePage()
        self.component = Renderer(None).render(
            McpPanel, build_palette("light"), **panel_kwargs
        )
        self.component._state.mounted = True
        self._token = _context_page.set(self.page)
        self.body = self.render()

    def __enter__(self) -> _McpPanelHarness:
        return self

    def __exit__(self, *_exc: object) -> None:
        _context_page.reset(self._token)

    def render(self) -> object:
        self.component._state.hook_cursor = 0
        self.body = Renderer(self.component).render(
            self.component.fn, *self.component.args, **self.component.kwargs
        )
        return self.body

    def form(self) -> object | None:
        for control in _walk(self.body):
            if isinstance(control, ft.Container) and str(
                getattr(control, "key", "") or ""
            ).startswith("mcp-form-"):
                return control
        return None

    def fields(self) -> dict[str, ft.TextField]:
        return {
            str(control.data): control
            for control in _walk(self.form())
            if isinstance(control, ft.TextField)
        }

    def type_text(self, name: str, value: str) -> None:
        field = self.fields()[name]
        field.value = value
        assert field.on_change is not None
        before = len(self.page.session.scheduled)
        field.on_change(_Event(field))
        # Typing updates the draft ref in place without scheduling a re-render
        # (so IME composition and cursor position are never disturbed).
        assert len(self.page.session.scheduled) == before

    def click_transport(self, label: str) -> None:
        for control in _walk(self.form()):
            if not isinstance(control, ft.Container) or control.on_click is None:
                continue
            if label in _texts(control):
                control.on_click(None)
                self.render()
                return
        raise AssertionError(f"transport tab {label!r} not found")

    def form_switch(self) -> ft.Switch:
        for control in _walk(self.form()):
            if isinstance(control, ft.Switch):
                return control
        raise AssertionError("form switch not found")

    def toggle_enabled(self) -> None:
        switch = self.form_switch()
        switch.value = not bool(switch.value)
        assert switch.on_change is not None
        switch.on_change(_Event(switch))
        self.render()

    def button(self, label: str) -> Any:
        for control in _walk(self.body):
            if isinstance(control, ft.Container) and control.data == label:
                return control
        raise AssertionError(f"button {label!r} not found")


async def test_mcp_form_keeps_drafts_and_saves_them() -> None:
    saved: list[tuple[dict[str, object], str | None]] = []
    release = asyncio.Event()

    async def on_save(
        updated: dict[str, object], existing_name: str | None
    ) -> tuple[str, bool]:
        saved.append((updated, existing_name))
        await release.wait()
        return ("Saved and connected", False)

    with _McpPanelHarness(on_save_server=on_save) as harness:
        assert harness.form() is None
        harness.button("Add server").on_click(None)
        harness.render()
        fields = harness.fields()
        assert set(fields) == {"name", "timeout", "command", "cwd", "args", "env"}
        assert fields["timeout"].value == "60"

        harness.type_text("name", "filesystem")
        harness.type_text("command", "npx")
        harness.type_text("args", '["-y", "server"]')

        harness.click_transport("HTTP")
        fields = harness.fields()
        assert set(fields) == {"name", "timeout", "url", "headers"}
        assert fields["name"].value == "filesystem"
        harness.type_text("url", "https://example.com/mcp")
        harness.type_text("headers", '{"Authorization": "Bearer x"}')

        harness.click_transport("Stdio")
        fields = harness.fields()
        assert fields["name"].value == "filesystem"
        assert fields["command"].value == "npx"
        assert fields["args"].value == '["-y", "server"]'

        # Toggling Enabled must not wipe any input back to its seed value.
        harness.toggle_enabled()
        assert harness.form_switch().value is True
        fields = harness.fields()
        assert fields["name"].value == "filesystem"
        assert fields["command"].value == "npx"
        assert fields["args"].value == '["-y", "server"]'

        # Validation failures also re-render the form.
        harness.type_text("timeout", "not-a-number")
        await harness.button("Save").on_click(None)
        harness.render()
        fields = harness.fields()
        assert fields["name"].value == "filesystem"
        assert fields["timeout"].value == "not-a-number"
        assert any("Timeout must be a number" in text for text in _texts(harness.body))
        harness.type_text("timeout", "45")

        harness.click_transport("HTTP")
        fields = harness.fields()
        assert fields["name"].value == "filesystem"
        assert fields["url"].value == "https://example.com/mcp"
        assert fields["headers"].value == '{"Authorization": "Bearer x"}'

        # While save is in flight the draft stays visible and the toggle locks.
        task = asyncio.create_task(harness.button("Save").on_click(None))
        await asyncio.sleep(0)
        harness.render()
        assert harness.form_switch().disabled is True
        fields = harness.fields()
        assert fields["name"].value == "filesystem"
        assert fields["url"].value == "https://example.com/mcp"
        assert fields["headers"].value == '{"Authorization": "Bearer x"}'

        release.set()
        await task
        harness.render()
        assert saved == [
            (
                {
                    "name": "filesystem",
                    "transport": "streamable_http",
                    "url": "https://example.com/mcp",
                    "headers": (("Authorization", "Bearer x"),),
                    "enabled": True,
                    "timeout_s": 45.0,
                },
                None,
            )
        ]
        assert harness.form() is None


async def test_mcp_edit_form_keeps_and_saves_edits() -> None:
    saved: list[tuple[dict[str, object], str | None]] = []

    async def on_save(
        updated: dict[str, object], existing_name: str | None
    ) -> tuple[str, bool]:
        saved.append((updated, existing_name))
        return ("Saved and connected", False)

    server = contracts.McpServerOutput(
        name="filesystem",
        transport="stdio",
        command="npx",
        args=("-y", "server"),
        env=(("A", "1"),),
        cwd="/tmp",
        url="",
        headers=(),
        enabled=False,
        timeout_s=45.0,
        state="disabled",
        tools=(),
        error="",
    )
    with _McpPanelHarness(servers=(server,), on_save_server=on_save) as harness:
        edit = next(
            control
            for control in _walk(harness.body)
            if isinstance(control, ft.IconButton) and control.tooltip == "Edit"
        )
        edit.on_click(None)
        harness.render()
        fields = harness.fields()
        assert fields["name"].value == "filesystem"
        assert fields["args"].value == '["-y", "server"]'
        assert fields["env"].value == '{"A": "1"}'
        assert fields["timeout"].value == "45"

        harness.type_text("name", "filesystem-2")
        harness.type_text("command", "uvx")
        harness.type_text("env", '{"A": "2", "B": "3"}')
        harness.toggle_enabled()
        fields = harness.fields()
        assert fields["name"].value == "filesystem-2"
        assert fields["command"].value == "uvx"
        assert fields["env"].value == '{"A": "2", "B": "3"}'

        await harness.button("Save").on_click(None)
        harness.render()
        assert saved == [
            (
                {
                    "name": "filesystem-2",
                    "transport": "stdio",
                    "command": "uvx",
                    "args": ("-y", "server"),
                    "cwd": "/tmp",
                    "env": (("A", "2"), ("B", "3")),
                    "enabled": True,
                    "timeout_s": 45.0,
                },
                "filesystem",
            )
        ]
        assert harness.form() is None


async def test_mcp_form_preserves_multiline_args_and_env_values() -> None:
    """Issue #123: multiline values round-trip through JSON form fields."""
    saved: list[tuple[dict[str, object], str | None]] = []

    async def on_save(
        updated: dict[str, object], existing_name: str | None
    ) -> tuple[str, bool]:
        saved.append((updated, existing_name))
        return ("Saved and connected", False)

    script = "import sys\nprint(1)"
    env_json = '{"a":\n 1}'
    server = contracts.McpServerOutput(
        name="demo",
        transport="stdio",
        command="python",
        args=("-c", script),
        env=(("JSON", env_json),),
        cwd="",
        url="",
        headers=(),
        enabled=False,
        timeout_s=60.0,
        state="disabled",
        tools=(),
        error="",
    )
    with _McpPanelHarness(servers=(server,), on_save_server=on_save) as harness:
        edit = next(
            control
            for control in _walk(harness.body)
            if isinstance(control, ft.IconButton) and control.tooltip == "Edit"
        )
        edit.on_click(None)
        harness.render()
        fields = harness.fields()
        assert json.loads(fields["args"].value) == ["-c", script]
        assert json.loads(fields["env"].value) == {"JSON": env_json}

        await harness.button("Save").on_click(None)
        harness.render()
        assert saved == [
            (
                {
                    "name": "demo",
                    "transport": "stdio",
                    "command": "python",
                    "args": ("-c", script),
                    "cwd": None,
                    "env": (("JSON", env_json),),
                    "enabled": False,
                    "timeout_s": 60.0,
                },
                "demo",
            )
        ]


async def test_mcp_form_preserves_multiline_header_values() -> None:
    """Issue #123: multiline HTTP header values survive edit and save."""
    saved: list[tuple[dict[str, object], str | None]] = []

    async def on_save(
        updated: dict[str, object], existing_name: str | None
    ) -> tuple[str, bool]:
        saved.append((updated, existing_name))
        return ("Saved and connected", False)

    certificate = "-----BEGIN-----.\nabc\n-----END-----"
    server = contracts.McpServerOutput(
        name="remote",
        transport="streamable_http",
        command="",
        args=(),
        env=(),
        cwd=None,
        url="https://example.com/mcp",
        headers=(("X-Pem", certificate),),
        enabled=True,
        timeout_s=60.0,
        state="connected",
        tools=(),
        error="",
    )
    with _McpPanelHarness(servers=(server,), on_save_server=on_save) as harness:
        edit = next(
            control
            for control in _walk(harness.body)
            if isinstance(control, ft.IconButton) and control.tooltip == "Edit"
        )
        edit.on_click(None)
        harness.render()
        fields = harness.fields()
        assert json.loads(fields["headers"].value) == {"X-Pem": certificate}

        await harness.button("Save").on_click(None)
        harness.render()
        assert saved == [
            (
                {
                    "name": "remote",
                    "transport": "streamable_http",
                    "url": "https://example.com/mcp",
                    "headers": (("X-Pem", certificate),),
                    "enabled": True,
                    "timeout_s": 60.0,
                },
                "remote",
            )
        ]


async def test_mcp_form_rejects_invalid_json_structured_fields() -> None:
    """Issue #123: malformed JSON is reported instead of silently split."""
    saved: list[tuple[dict[str, object], str | None]] = []

    async def on_save(
        updated: dict[str, object], existing_name: str | None
    ) -> tuple[str, bool]:
        saved.append((updated, existing_name))
        return ("Saved and connected", False)

    with _McpPanelHarness(on_save_server=on_save) as harness:
        harness.button("Add server").on_click(None)
        harness.render()
        harness.type_text("name", "demo")
        harness.type_text("command", "python")
        harness.type_text("args", "not json")
        await harness.button("Save").on_click(None)
        harness.render()
        assert any("Arguments must be valid JSON" in text for text in _texts(harness.body))

        harness.type_text("args", '["-c", "print(1)"]')
        harness.type_text("env", '["not", "an", "object"]')
        await harness.button("Save").on_click(None)
        harness.render()
        assert any("Environment must be a JSON object" in text for text in _texts(harness.body))

        harness.type_text("env", '{"PORT": 8080}')
        await harness.button("Save").on_click(None)
        harness.render()
        assert any(
            "Environment value for 'PORT' must be a string" in text
            for text in _texts(harness.body)
        )
        assert saved == []


def test_approval_content_handles_unresolvable_workspace_and_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from on_desktop.ui.approval import approval_content
    from on_desktop.ui.theme import build_palette

    palette = build_palette("light")
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.txt"

    # Normal path inside vs outside workspace.
    inside_texts = _texts(
        approval_content(
            palette, "read", {"path": "inside.txt"}, ws, path_args=("path",)
        )
    )
    assert not any("outside the workspace" in t for t in inside_texts)
    assert not any("Could not verify" in t for t in inside_texts)

    outside_texts = _texts(
        approval_content(
            palette, "read", {"path": str(outside)}, ws, path_args=("path",)
        )
    )
    assert any("Targets a path outside the workspace:" in t for t in outside_texts)

    # Arbitrary tool with custom path_args works without hardcoding tool names.
    multi_texts = _texts(
        approval_content(
            palette,
            "custom_copy",
            {"src": "inside.txt", "dst": str(outside)},
            ws,
            path_args=("src", "dst"),
        )
    )
    assert any("Targets a path outside the workspace:" in t for t in multi_texts)

    # Target path fails resolution (NUL byte or OSError like symlink loop) -> fail-closed warning.
    bad_target_texts = _texts(
        approval_content(
            palette,
            "write",
            {"path": "bad\x00path", "content": "hi"},
            ws,
            path_args=("path",),
        )
    )
    assert any(
        "Could not verify whether target path is inside the workspace:" in t
        for t in bad_target_texts
    )

    real_resolve = Path.resolve

    def target_oserror_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "eloop.txt":
            raise OSError("symlink loop")
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", target_oserror_resolve)
    eloop_texts = _texts(
        approval_content(
            palette,
            "read",
            {"path": "eloop.txt"},
            ws,
            path_args=("path",),
        )
    )
    assert any(
        "Could not verify whether target path is inside the workspace:" in t
        for t in eloop_texts
    )

    # Workspace resolve() raises OSError (unmounted volume / revoked parent perm).
    def broken_resolve(self: Path, strict: bool = False) -> Path:
        if self == ws or str(self).startswith(str(ws)):
            raise OSError("workspace unavailable")
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", broken_resolve)

    for tool_name, tool_args in (
        ("read", {"path": "notes.txt"}),
        ("write", {"path": "notes.txt", "content": "hello"}),
        ("edit", {"path": "notes.txt", "oldString": "a", "newString": "b"}),
        ("glob", {"path": ".", "pattern": "*.py"}),
        ("grep", {"path": ".", "pattern": "foo"}),
    ):
        texts = _texts(
            approval_content(
                palette, tool_name, tool_args, ws, path_args=("path",)
            )
        )
        assert any(
            "Could not verify whether target path is inside the workspace:" in t
            for t in texts
        ), f"expected unverified warning for {tool_name}"

    # Non-path tools (e.g. shell) should also build cleanly without bogus path warnings.
    shell_texts = _texts(
        approval_content(palette, "shell", {"command": "ls"}, ws)
    )
    assert any("sandboxed shell" in t for t in shell_texts)
    assert not any("Could not verify" in t for t in shell_texts)


def test_approval_write_diff_handles_exists_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from on_desktop.ui.approval import approval_content
    from on_desktop.ui.theme import build_palette

    palette = build_palette("light")
    ws = tmp_path / "ws"
    ws.mkdir()
    target = (ws / "secret.txt").resolve()

    real_exists = Path.exists

    def broken_exists(self: Path, *, follow_symlinks: bool = True) -> bool:
        if self == target:
            raise PermissionError("permission denied")
        return real_exists(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "exists", broken_exists)

    texts = _texts(
        approval_content(
            palette,
            "write",
            {"path": "secret.txt", "content": "new content"},
            ws,
        )
    )
    assert any("The existing file could not be read" in t for t in texts)
    assert any("CURRENT (UNREADABLE)" in t for t in texts)


def test_link_confirm_dialog_renders_url_and_routes_actions() -> None:
    """Issue #166: every Markdown link destination is confirmed before opening."""
    from on_desktop.ui.dialogs import build_link_confirm_dialog
    from on_desktop.ui.theme import build_palette

    palette = build_palette("light")
    calls: list[str] = []
    dialog = build_link_confirm_dialog(
        palette,
        url="file:///Users/test/Downloads/report.app",
        on_cancel=lambda: calls.append("cancel"),
        on_confirm=lambda: calls.append("confirm"),
        on_dismiss=lambda: calls.append("dismiss"),
    )
    assert any(
        "file:///Users/test/Downloads/report.app" in text
        for text in _texts(dialog.content)
    )
    assert dialog.scrollable is True
    dialog.actions[0].on_click(None)
    dialog.actions[1].on_click(None)
    dialog.on_dismiss(None)
    assert calls == ["cancel", "confirm", "dismiss"]


def test_markdown_links_never_auto_follow_and_route_to_callback() -> None:
    """Issue #166: Markdown links require the host confirmation callback."""
    from on_desktop.ui.theme import build_palette
    from on_desktop.ui.transcript_view import _markdown_control

    class _LinkEvent:
        def __init__(self, data: str) -> None:
            self.data = data

    palette = build_palette("light")
    opened: list[str] = []
    control = _markdown_control(
        "[docs](https://example.com)", palette, opened.append
    )
    assert control.auto_follow_links is False
    assert control.on_tap_link is not None
    control.on_tap_link(_LinkEvent("file:///tmp/note.txt"))
    control.on_tap_link(_LinkEvent("smb://host/share"))
    control.on_tap_link(_LinkEvent(""))
    assert opened == ["file:///tmp/note.txt", "smb://host/share"]

    no_callback = _markdown_control("[docs](https://example.com)", palette)
    assert no_callback.auto_follow_links is False
    assert no_callback.on_tap_link is None


def test_workspace_confirm_dialog_renders_modify_warning_and_actions() -> None:
    from on_desktop.ui.dialogs import (
        build_new_project_dialog,
        build_workspace_confirm_dialog,
    )
    from on_desktop.ui.theme import build_palette

    palette = build_palette("light")
    choices: list[str] = []
    dialog = build_workspace_confirm_dialog(
        palette,
        display_path="~/projects/demo",
        on_cancel=lambda: choices.append("cancel"),
        on_confirm=lambda: choices.append("confirm"),
    )
    texts = _texts(dialog.content)
    assert any("modify" in t for t in texts)
    assert "~/projects/demo" in texts
    assert len(dialog.actions) == 2
    dialog.actions[0].on_click(None)
    dialog.actions[1].on_click(None)
    assert choices == ["cancel", "confirm"]

    new_dialog, _set_loc, _set_err = build_new_project_dialog(
        palette,
        initial_location="~/projects",
        initial_tooltip="/Users/test/projects",
        can_browse=False,
        on_browse=lambda: None,
        on_submit=lambda _name: None,
        on_cancel=lambda: None,
        on_update=lambda: None,
    )
    assert any("modify" in t for t in _texts(new_dialog.content))


def test_archived_workspace_bar_renders_readonly_and_delete_action() -> None:
    """PR E: missing workspace replaces composer with read-only archive bar + delete."""
    from on_desktop.ui.composer import _ArchivedWorkspaceBar
    from on_desktop.ui.theme import build_palette

    deleted: list[bool] = []
    bar = _ArchivedWorkspaceBar(
        build_palette("light"),
        content_width=760,
        workspace_path="~/projects/gone",
        on_delete_session=lambda: deleted.append(True),
    )
    all_nodes = list(_walk(bar))
    assert not any(isinstance(node, ft.TextField) for node in all_nodes)
    texts = _texts(bar)
    assert any("not found" in t and "~/projects/gone" in t for t in texts)
    assert any("read-only archive" in t for t in texts)
    buttons = [node for node in all_nodes if isinstance(node, ft.TextButton)]
    assert len(buttons) == 1
    buttons[0].on_click(None)
    assert deleted == [True]


def _assert_radius_requires_uniform_border(
    border: object,
    border_radius: object,
    label: str,
) -> None:
    """Mirror Flutter BoxBorder's assertion: radius requires a uniform Border."""
    if border is None or border_radius is None:
        return
    sides = [getattr(border, name, None) for name in ("left", "top", "right", "bottom")]
    if any(side is None for side in sides):
        return
    first = sides[0]
    signature = (first.width, first.color, first.style)
    uniform = all((side.width, side.color, side.style) == signature for side in sides[1:])
    assert uniform, f"{label} combines a non-uniform Border with border_radius"


def _walk_decoration_checks(control: object) -> None:
    for item in _walk(control):
        _assert_radius_requires_uniform_border(
            getattr(item, "border", None),
            getattr(item, "border_radius", None),
            type(item).__name__,
        )
        decoration = getattr(item, "decoration", None)
        if decoration is not None:
            _assert_radius_requires_uniform_border(
                getattr(decoration, "border", None),
                getattr(decoration, "border_radius", None),
                f"{type(item).__name__} decoration",
            )


def test_rendered_ui_never_pairs_nonuniform_border_with_radius(tmp_path: Path) -> None:
    """Issue #54: approval, transcript notes, and markdown quotes stay valid."""
    from on_desktop.state.transcript import NoteItem
    from on_desktop.ui.approval import approval_content
    from on_desktop.ui.theme import build_palette
    from on_desktop.ui.transcript_view import ItemView, _markdown_control

    palette = build_palette("light")
    target = tmp_path / "note.txt"
    target.write_text("old line\n", encoding="utf-8")
    for name, args in (
        ("write", {"path": str(target), "content": "new line\n"}),
        (
            "edit",
            {"path": str(target), "oldString": "old line", "newString": "new line"},
        ),
    ):
        _walk_decoration_checks(approval_content(palette, name, args, tmp_path))

    item_component = Renderer(None).render(
        ItemView, NoteItem(1, "first\nsecond"), palette
    )
    item_component._state.mounted = True
    item_body = Renderer(item_component).render(
        item_component.fn, *item_component.args, **item_component.kwargs
    )
    _walk_decoration_checks(item_body)
    markdown = _markdown_control("> quoted text", palette)
    blockquote = markdown.md_style_sheet.blockquote_decoration
    _assert_radius_requires_uniform_border(
        getattr(blockquote, "border", None),
        getattr(blockquote, "border_radius", None),
        "blockquote_decoration",
    )


def test_ui_source_never_pairs_nonuniform_border_with_radius() -> None:
    """Issue #54: static guard across all desktop UI modules."""
    import ast

    ui_dir = Path(__file__).resolve().parents[1] / "src" / "on_desktop" / "ui"
    violations: list[str] = []
    for path in sorted(ui_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg}
            if "border" not in keywords or "border_radius" not in keywords:
                continue
            border = ast.unparse(keywords["border"])
            if "Border.only" in border:
                violations.append(f"{path.name}:{node.lineno}: {border}")
                continue
            if isinstance(keywords["border"], ast.Call):
                func = ast.unparse(keywords["border"].func)
                side_names = {"left", "top", "right", "bottom"}
                sides = {
                    kw.arg: ast.unparse(kw.value)
                    for kw in keywords["border"].keywords
                    if kw.arg in side_names
                }
                if func.endswith("Border") and len(sides) > 1 and len(set(sides.values())) > 1:
                    violations.append(f"{path.name}:{node.lineno}: {border}")
    assert violations == []


def test_large_write_diff_skips_sequence_matcher_and_shows_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #59: oversized write content never reaches SequenceMatcher."""
    from on_desktop.ui import approval as approval_mod
    from on_desktop.ui.approval import approval_content
    from on_desktop.ui.theme import build_palette

    def fail_matcher(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("SequenceMatcher must not run on oversized diffs")

    monkeypatch.setattr(approval_mod.difflib, "SequenceMatcher", fail_matcher)
    palette = build_palette("light")

    # Repeated blocks with >100 distinct tokens (the quadratic repro shape).
    content = "\n".join(f"tok_{index % 150}" for index in range(20_000))
    control = approval_content(
        palette,
        "write",
        {"path": str(tmp_path / "big.txt"), "content": content},
        tmp_path,
    )
    texts = "\n".join(_texts(control))
    assert "Diff preview omitted" in texts
    assert "After write: 20000 lines" in texts

    # Line-count cap triggers even when the character budget is small.
    many_lines = "\n".join("x" for _ in range(2_001))
    line_control = approval_content(
        palette,
        "write",
        {"path": str(tmp_path / "lines.txt"), "content": many_lines},
        tmp_path,
    )
    line_texts = "\n".join(_texts(line_control))
    assert "Diff preview omitted" in line_texts
    assert "After write: 2001 lines" in line_texts


def test_large_edit_diff_skips_sequence_matcher_and_bounds_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #59: oversized edit args and exploding replacements stay bounded."""
    from on_desktop.ui import approval as approval_mod
    from on_desktop.ui.approval import approval_content
    from on_desktop.ui.theme import build_palette

    def fail_matcher(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("SequenceMatcher must not run on oversized diffs")

    monkeypatch.setattr(approval_mod.difflib, "SequenceMatcher", fail_matcher)
    palette = build_palette("light")

    # Oversized oldString/newString: summary without touching the target file.
    huge_args_control = approval_content(
        palette,
        "edit",
        {
            "path": str(tmp_path / "missing.txt"),
            "oldString": "a" * 100_001,
            "newString": "b",
        },
        tmp_path,
    )
    huge_texts = "\n".join(_texts(huge_args_control))
    assert "Diff preview omitted" in huge_texts
    assert "Requested text: 1 lines" in huge_texts

    # replaceAll whose estimated result exceeds the budget is not materialized.
    target = tmp_path / "repeat.txt"
    target.write_text("a\n" * 5_000, encoding="utf-8")
    blowup_control = approval_content(
        palette,
        "edit",
        {
            "path": str(target),
            "oldString": "a",
            "newString": "z" * 100,
            "replaceAll": True,
        },
        tmp_path,
    )
    blowup_texts = "\n".join(_texts(blowup_control))
    assert "Diff preview omitted" in blowup_texts
    assert "After edit: 5000 lines, 505000 characters" in blowup_texts




def test_dialog_builders_route_dismiss_without_button_callbacks(tmp_path: Path) -> None:
    """Issue #76: dialog dismiss uses its own callback, not a button action."""
    from on_desktop.ui.dialogs import (
        build_approval_dialog,
        build_ask_user_dialog,
        build_new_project_dialog,
        build_remove_project_dialog,
        build_workspace_confirm_dialog,
    )
    from on_desktop.ui.theme import build_palette

    palette = build_palette("light")
    calls: list[object] = []

    approval = build_approval_dialog(
        palette,
        name="shell",
        args={"command": "ls"},
        workspace=tmp_path,
        on_decision=lambda choice: calls.append(("decision", choice)),
        on_dismiss=lambda: calls.append(("approval_dismiss",)),
    )
    approval.actions[0].on_click(None)
    approval.on_dismiss(None)
    assert calls == [("decision", "deny"), ("approval_dismiss",)]

    calls.clear()
    ask = build_ask_user_dialog(
        palette,
        question="Continue?",
        options=(),
        allow_free_text=False,
        default_if_no_answer="skip",
        on_answer=lambda result: calls.append(("answer", result)),
        on_dismiss=lambda result: calls.append(("ask_dismiss", result)),
    )
    ask.on_dismiss(None)
    assert calls == [
        ("ask_dismiss", {"answer": "skip", "selected_option": None, "timed_out": True})
    ]

    calls.clear()
    remove = build_remove_project_dialog(
        palette,
        name="demo",
        display_path="~/demo",
        session_count=1,
        on_cancel=lambda: calls.append(("cancel",)),
        on_confirm=lambda: calls.append(("confirm",)),
        on_dismiss=lambda: calls.append(("remove_dismiss",)),
    )
    remove.actions[0].on_click(None)
    remove.on_dismiss(None)
    assert calls == [("cancel",), ("remove_dismiss",)]

    calls.clear()
    workspace = build_workspace_confirm_dialog(
        palette,
        display_path="~/demo",
        on_cancel=lambda: calls.append(("cancel",)),
        on_confirm=lambda: calls.append(("confirm",)),
        on_dismiss=lambda: calls.append(("workspace_dismiss",)),
    )
    workspace.on_dismiss(None)
    assert calls == [("workspace_dismiss",)]

    calls.clear()
    new_dialog, _set_loc, _set_err = build_new_project_dialog(
        palette,
        initial_location="~/projects",
        initial_tooltip="/tmp",
        can_browse=False,
        on_browse=lambda: None,
        on_submit=lambda _name: calls.append(("submit",)),
        on_cancel=lambda: calls.append(("cancel",)),
        on_update=lambda: None,
        on_dismiss=lambda: calls.append(("new_dismiss",)),
    )
    new_dialog.actions[0].on_click(None)
    new_dialog.on_dismiss(None)
    assert calls == [("cancel",), ("new_dismiss",)]
