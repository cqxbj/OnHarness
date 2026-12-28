"""Focused DesktopHost and transcript codec tests (no TUI dependency)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("flet")

import flet as ft  # noqa: E402

from on_core import Engine, events, views  # noqa: E402
from on_desktop.config import (  # noqa: E402
    DesktopConfig,
    load_desktop_config,
    save_desktop_config,
)
from on_desktop.host import DesktopHost  # noqa: E402


class FakeWindow:
    def __init__(self) -> None:
        self.destroyed = False

    async def destroy(self) -> None:
        self.destroyed = True


class FakePage:
    def __init__(self) -> None:
        self.window = FakeWindow()
        self.services: list[object] = []
        self.overlay: list[object] = []
        self.platform = None
        self.platform_brightness = ft.Brightness.DARK
        self.theme_mode = None
        self.theme = None
        self.dark_theme = None
        self.bgcolor = None
        self.title = ""
        self.width = 1280
        self.height = 800
        self.padding = 0
        self.spacing = 0
        self.on_keyboard_event = None
        self.on_platform_brightness_change = None
        self.on_resize = None
        self.updates = 0
        self.dialogs: list[object] = []
        self.popped = 0

    def show_dialog(self, dialog: object) -> None:
        self.dialogs.append(dialog)

    def pop_dialog(self) -> None:
        self.popped += 1

    def update(self, *_args: object) -> None:
        self.updates += 1

    def run_task(self, handler: Any, *args: Any, **kwargs: Any):
        return asyncio.create_task(handler(*args, **kwargs))


async def test_desktop_host_respects_persist_flag(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    fallback_root = tmp_path / "desktop"

    async with Engine() as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            fallback_root / "desktop.json",
            persist=False,
            fallback_workspace=ws,
        )
        try:
            assert host._persist is False
            await host.mount()
            await host._open_session(ws)
            host._save_entry(host.active)
            assert not (fallback_root / "sessions").exists()
        finally:
            await host._shutdown()


@pytest.mark.parametrize(("name", "call_id"), [("read", None), ("subagent", "shared")])
async def test_concurrent_tool_progress_and_saved_results(
    tmp_path: Path, name: str, call_id: str | None
) -> None:
    from on_desktop.state.transcript import AssistantItem, ToolGroup
    from on_desktop.state.transcript_codec import decode_transcript, encode_transcript

    async with Engine() as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            tmp_path / "desktop.json",
            fallback_workspace=tmp_path,
        )
        try:
            await host.mount()
            await host._open_session(tmp_path)
            entry = host.active

            def running() -> int:
                activity = host._activity_snapshot(entry)
                if name == "subagent":
                    return activity.agents_running
                return len(activity.running_tools)

            host._on_event(entry, events.TurnStartedSessionEvent(("run both",)))
            for key in ("first", "second"):
                host._on_event(
                    entry, events.ToolCallSessionEvent(name, {"path": key}, call_id, key)
                )
            assert running() == 2
            # A parse failure emits only a result. It must not finish another call.
            host._on_event(entry, events.ToolResultSessionEvent(name, "error", call_id, "other"))
            assert running() == 2
            host._on_event(entry, events.ToolResultSessionEvent(name, "beta", call_id, "second"))
            assert running() == 1
            host._on_event(entry, events.ToolResultSessionEvent(name, "alpha", call_id, "first"))
            assert running() == 0
            host._on_event(entry, events.TurnFinishedSessionEvent(False, None))

            saved = decode_transcript(encode_transcript(entry.transcript))
            turn = saved.items[-1]
            assert isinstance(turn, AssistantItem)
            group = turn.body[0]
            assert isinstance(group, ToolGroup)
            assert [call.id for call in group.calls] == [call_id or ""] * 2
            assert [call.output for call in group.calls] == ["alpha", "beta"]
        finally:
            await host._shutdown()


async def test_desktop_host_snapshot_lists_user_skills_without_active_session(
    tmp_path: Path,
) -> None:
    root = tmp_path / "desktop"
    async with Engine(root) as engine:
        engine.save_skill(
            views.SkillInput(name="demo", description="User demo", body="Body", scope="user")
        )
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=tmp_path,
        )
        try:
            await host.mount()
            assert host._active_id == ""
            snap = host._snapshot()
            assert [(skill.name, skill.scope) for skill in snap.skills] == [("demo", "user")]
        finally:
            await host._shutdown()


async def test_desktop_host_settings_refreshes_on_memory_and_skill_changes(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"
    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        snapshots: list[Any] = []

        def set_ui(update: Any) -> None:
            snapshots.append(update(host.snapshot))

        try:
            await host.mount()
            host.bind_ui(
                set_ui=set_ui,
                set_transcript=lambda _fn: None,
                set_desktop=lambda _cfg: None,
                set_core=lambda _cfg: None,
                set_seed=lambda _fn: None,
            )
            host.open_settings(panel="memory")
            snapshots.clear()

            engine.save_memory(views.MemoryInput(content="Keep this note"))
            await asyncio.sleep(0)
            assert any(
                "Keep this note" in [row.content for row in snap.memories]
                for snap in snapshots
            )

            snapshots.clear()
            engine.save_skill(views.SkillInput(name="demo", description="d", body="b"))
            await asyncio.sleep(0)
            assert any(
                [skill.name for skill in snap.skills] == ["demo"] for snap in snapshots
            )
        finally:
            await host._shutdown()


async def test_desktop_host_open_settings_dismisses_autocomplete(tmp_path: Path) -> None:
    from on_desktop.state.ui_state import Suggestion, Suggestions

    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"
    page = FakePage()
    suggestions = Suggestions(
        "command",
        "/",
        (Suggestion("/help  ·  help", "help", True),),
    )
    async with Engine(root) as engine:
        host = DesktopHost(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)
            host._suggestions = suggestions
            host._composer_text = "/"
            host._highlight = 0
            host._render_dropdown()
            assert host._dropdown is not None
            assert host._dropdown in page.overlay

            host.open_settings()
            assert host._suggestions is None
            assert host._dropdown is None
            assert host._suggestions_open is False
            assert page.overlay == []

            # Arrow navigation only drives the chat autocomplete, never Settings.
            host._suggestions = suggestions
            host._on_keyboard(SimpleNamespace(key="ArrowDown", meta=False, ctrl=False))
            assert host._highlight == 0
        finally:
            await host._shutdown()


async def test_desktop_host_memory_cache_invalidates_via_subscribe(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            rows_before, _ = host._memories_snapshot(str(ws.resolve()), ())
            assert rows_before == ()

            engine.save_memory(views.MemoryInput(content="Remember me"))
            assert host._memory_cache_dirty is True
            rows_after, _ = host._memories_snapshot(str(ws.resolve()), ())
            assert [r.content for r in rows_after] == ["Remember me"]
            assert host._memory_cache_dirty is False
        finally:
            await host._shutdown()


async def test_dialogs_do_not_pop_underlying_on_dismiss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"
    page = FakePage()

    async with Engine(root) as engine:
        engine.save_connection(
            views.ConnectionInput(
                name="Test",
                provider="custom",
                base_url="https://example.test/v1",
                api_key="k",
                default_model="m",
            )
        )

        async def fake_list_models(_name: str, *, force: bool = False):
            return ()

        monkeypatch.setattr(engine, "list_models", fake_list_models)
        host = DesktopHost(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)

            # Approval dismissal resolves as deny without popping another dialog.
            approval_task = asyncio.create_task(
                host.confirm_tool(host.active, "shell", {"command": "ls"})
            )
            await asyncio.sleep(0.02)
            approval_dialog = page.dialogs[-1]
            approval_dialog.on_dismiss(None)
            assert await asyncio.wait_for(approval_task, timeout=1.0) == "deny"
            assert page.popped == 0

            # Ask-user dismissal returns the default answer without popping.
            ask_task = asyncio.create_task(
                host.ask_user(
                    host.active,
                    views.AskUserRequest(
                        question="Continue?",
                        default_if_no_answer="fallback",
                    ),
                )
            )
            await asyncio.sleep(0.02)
            ask_dialog = page.dialogs[-1]
            ask_dialog.on_dismiss(None)
            response = await asyncio.wait_for(ask_task, timeout=1.0)
            assert response.answer == "fallback"
            assert response.timed_out is True
            assert page.popped == 0

            # Model picker dismissal is handled locally, not via pop_dialog.
            host.open_model_picker()
            await asyncio.sleep(0.02)
            picker_dialog = page.dialogs[-1]
            picker_dialog.on_dismiss(None)
            assert page.popped == 0
        finally:
            await host._shutdown()


async def test_desktop_host_ask_user_returns_typed_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"
    captured: dict[str, Any] = {}

    def fake_dialog(_palette, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("on_desktop.host.build_ask_user_dialog", fake_dialog)
    page = FakePage()

    async with Engine() as engine:
        host = DesktopHost(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)
            request = views.AskUserRequest(
                question="Proceed?",
                options=(views.AskUserOption(label="Yes", detail="Run it"),),
                allow_free_text=False,
            )
            task = asyncio.create_task(host.ask_user(host.active, request))
            await asyncio.sleep(0.02)
            assert len(page.dialogs) == 1
            captured["on_answer"]({"answer": "Yes", "selected_option": "Yes"})
            response = await asyncio.wait_for(task, timeout=1.0)
            assert isinstance(response, views.AskUserResponse)
            assert response.answer == "Yes"
            assert response.selected_option == "Yes"
            assert response.timed_out is False
            assert page.popped == 1
        finally:
            await host._shutdown()


async def test_desktop_host_confirm_tool_serializes_with_ask_user(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"
    events_log: list[str] = []
    confirm_cb: dict[str, Any] = {}
    ask_cb: dict[str, Any] = {}

    def fake_approval(_palette, **kwargs):
        events_log.append("confirm_shown")
        confirm_cb.update(kwargs)
        return object()

    def fake_ask(_palette, **kwargs):
        events_log.append("ask_shown")
        ask_cb.update(kwargs)
        return object()

    monkeypatch.setattr("on_desktop.host.build_approval_dialog", fake_approval)
    monkeypatch.setattr("on_desktop.host.build_ask_user_dialog", fake_ask)
    page = FakePage()

    async with Engine() as engine:
        host = DesktopHost(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)
            t_confirm = asyncio.create_task(
                host.confirm_tool(
                    host.active,
                    "shell",
                    {"command": "ls"},
                    reason="configured shell rule confirm: ls*",
                    stage="rule",
                    rule_id="shell.confirm",
                )
            )
            t_ask = asyncio.create_task(
                host.ask_user(host.active, views.AskUserRequest(question="Continue?"))
            )
            await asyncio.sleep(0.02)
            # Only ONE modal may be visible on the window at a time.
            assert events_log == ["confirm_shown"]
            assert confirm_cb["reason"] == "configured shell rule confirm: ls*"
            assert confirm_cb["stage"] == "rule"
            assert confirm_cb["rule_id"] == "shell.confirm"
            confirm_cb["on_decision"]("allow_once")
            assert await asyncio.wait_for(t_confirm, timeout=1.0) == "allow_once"

            await asyncio.sleep(0.02)
            assert events_log == ["confirm_shown", "ask_shown"]
            ask_cb["on_answer"]({"answer": "go"})
            resp = await asyncio.wait_for(t_ask, timeout=1.0)
            assert resp.answer == "go"
            assert page.popped == 2
        finally:
            await host._shutdown()


def test_transcript_codec_round_trip_and_version_guard() -> None:
    from on_desktop.state.transcript import (
        AssistantItem,
        NoteItem,
        Segment,
        ToolCall,
        ToolGroup,
        Transcript,
        UserItem,
    )
    from on_desktop.state.transcript_codec import (
        TranscriptCodecError,
        decode_transcript,
        encode_transcript,
    )

    transcript = Transcript(
        items=[
            UserItem(1, "hello"),
            AssistantItem(
                2,
                body=[
                    Segment(3, thinking="hmm", answer="hi", done=True),
                    ToolGroup([ToolCall("t1", "read", {"path": "a.py"}, output="ok")]),
                ],
                live=None,
            ),
            NoteItem(4, "compacted"),
        ],
        next_id=5,
    )
    encoded = encode_transcript(transcript)
    decoded = decode_transcript(encoded)
    assert decoded.next_id == 5
    assert len(decoded.items) == 3
    assert isinstance(decoded.items[0], UserItem) and decoded.items[0].text == "hello"
    assert isinstance(decoded.items[2], NoteItem) and decoded.items[2].text == "compacted"

    # Streaming assistant segments must be refused on persist.
    streaming = Transcript(
        items=[AssistantItem(1, body=[], live=Segment(2, answer="partial"))],
        next_id=3,
    )
    with pytest.raises(TranscriptCodecError):
        encode_transcript(streaming)

    with pytest.raises(TranscriptCodecError):
        decode_transcript({"version": 999})


async def test_desktop_host_open_model_picker_works_imperatively(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"
    page = FakePage()

    async with Engine() as engine:
        engine.save_connection(
            views.ConnectionInput(
                name="OpenCode",
                provider="opencode",
                api_key="k",
                default_model="deepseek-v4.1-flash",
            )
        )

        async def fake_list_models(_name: str, *, force: bool = False):
            return (
                views.ModelOptionOutput(
                    "deepseek-v4.1-flash", "DeepSeek V4.1 Flash", 200_000, True
                ),
                views.ModelOptionOutput("other-1m", "Other 1M", 1_000_000, False),
            )

        usage_state: dict[str, Any] = {
            "result": views.ConnectionUsageOutput(
                windows=(
                    views.QuotaWindowOutput("5h", 0, "ok", "2026-12-20T15:59:18.000Z"),
                    views.QuotaWindowOutput("wk", 65, "ok", "2026-12-21T00:00:00.000Z"),
                    views.QuotaWindowOutput("mo", 78, "ok", "2026-12-30T06:58:36.000Z"),
                )
            ),
            "error": None,
        }

        async def fake_get_usage(_name: str, *, force: bool = False):
            if usage_state["error"] is not None:
                raise usage_state["error"]
            return usage_state["result"]

        monkeypatch.setattr(engine, "list_models", fake_list_models)
        monkeypatch.setattr(engine, "get_connection_usage", fake_get_usage)
        host = DesktopHost(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)
            host.open_model_picker()
            await asyncio.sleep(0.02)
            assert len(page.dialogs) == 1
            dialog = page.dialogs[0]
            body_controls = dialog.content.content.controls  # type: ignore[attr-defined]
            quota_strip = body_controls[4].content.controls[1]
            window_cells = [
                c for c in quota_strip.content.controls if getattr(c, "data", "")
            ]
            assert [c.data for c in window_cells] == [
                "quota-window:5h",
                "quota-window:Week",
                "quota-window:Month",
            ]
            stale_host = body_controls[3]
            footer_controls = body_controls[6].controls
            # No Set as default checkbox: Use model only updates this session.
            assert stale_host.visible is False
            ok_ctx_btn = footer_controls[1].content.controls[0].content
            assert ok_ctx_btn.content.data == "picker-context-toggle"
            assert ok_ctx_btn.content.content.controls[1].value == "200K"
            assert len(ok_ctx_btn.items) == 3  # 128K, 200K, Custom…

            # Reopening when active session chose 128K (<= 200K limit) preserves 128K,
            # and clicking another model then clicking back still restores 128K.
            host.set_session_connection(
                "OpenCode", model="deepseek-v4.1-flash", context_window=128_000
            )
            host.open_model_picker()
            await asyncio.sleep(0.02)
            kept_body = page.dialogs[1].content.content.controls  # type: ignore[attr-defined]
            kept_rows = kept_body[4].content.controls[0].content.controls
            kept_rows[1].on_click(None)  # browse other-1m (1M)
            kept_ctx_btn = kept_body[6].controls[1].content.controls[0].content
            assert kept_ctx_btn.content.content.controls[1].value == "1M"
            kept_rows[0].on_click(None)  # click back to active deepseek-v4.1-flash
            kept_ctx_btn = kept_body[6].controls[1].content.controls[0].content
            assert kept_ctx_btn.content.content.controls[1].value == "128K"

            # Clicking Use model updates ONLY this session; saved defaults stay untouched.
            kept_rows[1].on_click(None)  # select other-1m (1M)
            apply_btn = kept_body[6].controls[1].content.controls[1].controls[1]
            apply_btn.on_click(None)
            assert host.session.snapshot().model == "other-1m"
            assert host.session.context_usage().context_window == 1_000_000
            assert engine.connections()[0].default_model == "deepseek-v4.1-flash"

            # Stale default model + usage failure -> warns stale default, shows quiet unavailable.
            usage_state["error"] = RuntimeError("boom")
            engine.set_connection_default_model("OpenCode", "retired-model")
            host.set_session_connection(
                "OpenCode", model="retired-model", context_window=300_000
            )
            host.open_model_picker()
            await asyncio.sleep(0.02)
            stale_dialog = page.dialogs[2]
            stale_body = stale_dialog.content.content.controls  # type: ignore[attr-defined]
            fallback_strip = stale_body[4].content.controls[1]
            fallback_text = fallback_strip.content.content.controls[0].controls[1].value
            assert fallback_text == "Usage unavailable"
            assert stale_body[3].visible is True
            # Unlisted/unreported model -> custom-only chip (no preset menu).
            ctx_chip = stale_body[6].controls[1].content.controls[0].content
            assert ctx_chip.data == "picker-context-custom"
            assert ctx_chip.content.controls[1].value == "300K"

            # Clicking the header settings icon closes the dialog and opens Connections.
            header_actions = stale_body[0].controls[1].controls
            assert header_actions[0].data == "picker-manage-connections"
            header_actions[0].on_click(None)
            assert host._page == "settings"
            assert host._settings_panel == "connection"
            assert page.popped == 2  # once from Use model, once from Manage connections

            # Settings default-model picker updates config ONLY (session stays on retired-model).
            host.open_default_model_picker("OpenCode")
            await asyncio.sleep(0.02)
            def_dialog = page.dialogs[3]
            def_body = def_dialog.content.content.controls  # type: ignore[attr-defined]
            assert def_body[1].visible is False  # tabs hidden in single-connection mode
            def_rows = def_body[4].content.content.controls
            # row 0 is current 'retired-model'; row 1 is deepseek-v4.1-flash (200K)
            def_rows[1].on_click(None)
            def_apply = def_body[6].controls[1].content.controls[1].controls[1]
            assert def_apply.data == "Set default"
            def_apply.on_click(None)
            assert engine.connections()[0].default_model == "deepseek-v4.1-flash"
            assert engine.connections()[0].default_context_window == 200_000
            assert host.session.snapshot().model == "retired-model"
            assert host.session.context_usage().context_window == 300_000
        finally:
            await host._shutdown()


async def test_model_picker_preserves_context_above_window_max(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"
    page = FakePage()

    async with Engine(root) as engine:
        engine.save_connection(
            views.ConnectionInput(
                name="Big",
                provider="custom",
                base_url="https://example.test/v1",
                api_key="k",
                default_model="big-model",
                default_context_window=1_048_576,
            )
        )

        async def fake_list_models(_name: str, *, force: bool = False):
            return (
                views.ModelOptionOutput("big-model", "Big Model", 1_048_576, True),
            )

        monkeypatch.setattr(engine, "list_models", fake_list_models)
        host = DesktopHost(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)
            host.set_session_connection(
                "Big", model="big-model", context_window=1_048_576
            )
            host.open_model_picker()
            await asyncio.sleep(0.02)
            body = page.dialogs[-1].content.content.controls  # type: ignore[attr-defined]
            footer = body[6].controls
            footer[1].content.controls[1].controls[1].on_click(None)
            assert host.session.snapshot().model == "big-model"
            assert host.session.context_usage().context_window == 1_048_576

            # Default picker: a stored default above 1M survives when metadata
            # is unavailable, and manual entries stay capped at max_win.
            engine.set_connection_default_model(
                "Big", "big-model", context_window=2_000_000
            )

            async def failing_list_models(_name: str, *, force: bool = False):
                raise RuntimeError("offline")

            monkeypatch.setattr(engine, "list_models", failing_list_models)
            host.open_default_model_picker("Big")
            await asyncio.sleep(0.02)
            def_body = page.dialogs[-1].content.content.controls  # type: ignore[attr-defined]
            def_footer = def_body[6].controls
            ctx_host = def_footer[1].content.controls[0]
            ctx_host.content.on_click(None)
            ctx_field = ctx_host.content
            assert ctx_field.data == "selected_ctx"
            ctx_field.value = "3000000"
            ctx_field.on_change(SimpleNamespace(control=ctx_field))
            def_footer[1].content.controls[1].controls[1].on_click(None)
            assert def_body[6].controls[0].visible is True
            assert "1,000,000" in def_body[6].controls[0].value
            assert engine.connections()[0].default_context_window == 2_000_000

            host.open_default_model_picker("Big")
            await asyncio.sleep(0.02)
            fresh_body = page.dialogs[-1].content.content.controls  # type: ignore[attr-defined]
            fresh_body[6].controls[1].content.controls[1].controls[1].on_click(None)
            assert engine.connections()[0].default_context_window == 2_000_000
        finally:
            await host._shutdown()


async def test_model_picker_typed_id_and_context_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"
    page = FakePage()

    async with Engine(root) as engine:
        engine.save_connection(
            views.ConnectionInput(
                name="Test",
                provider="custom",
                base_url="https://example.test/v1",
                api_key="k",
                default_model="deepseek-chat",
                default_context_window=200_000,
            )
        )

        async def fake_list_models(_name: str, *, force: bool = False):
            return (
                views.ModelOptionOutput("deepseek-chat", "DeepSeek Chat", 200_000, True),
                views.ModelOptionOutput("gpt-4o-mini", "GPT-4o mini", 128_000, False),
            )

        monkeypatch.setattr(engine, "list_models", fake_list_models)
        host = DesktopHost(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)
            host.set_session_connection(
                "Test", model="deepseek-chat", context_window=200_000
            )

            # A typed ID that is a substring of a listed model applies the typed ID.
            host.open_model_picker()
            await asyncio.sleep(0.02)
            body = page.dialogs[-1].content.content.controls  # type: ignore[attr-defined]
            search_field = body[2]
            search_field.value = "gpt-4o"
            search_field.on_change(SimpleNamespace(control=search_field))
            footer = body[6].controls
            footer[1].content.controls[1].controls[1].on_click(None)
            assert host.session.snapshot().model == "gpt-4o"
            assert host.session.context_usage().context_window == 300_000

            # Selecting a catalog model then typing a custom ID resets the
            # carried-over context window to the custom model's default.
            host.open_model_picker()
            await asyncio.sleep(0.02)
            body = page.dialogs[-1].content.content.controls  # type: ignore[attr-defined]
            search_field = body[2]
            search_field.value = "gpt-4o-mini"
            search_field.on_change(SimpleNamespace(control=search_field))
            rows = body[4].content.content.controls
            rows[0].on_click(None)
            search_field.value = "my-1m-model"
            search_field.on_change(SimpleNamespace(control=search_field))
            footer = body[6].controls
            footer[1].content.controls[1].controls[1].on_click(None)
            assert host.session.snapshot().model == "my-1m-model"
            assert host.session.context_usage().context_window == 300_000
        finally:
            await host._shutdown()


def test_build_connection_dialog_preserves_custom_base_url_on_preset_edit() -> None:
    from on_desktop.ui.connections import build_connection_dialog
    from on_desktop.ui.theme import build_palette

    saved: list[tuple[dict[str, object], str | None, bool]] = []
    presets = (
        views.ProviderPresetOutput(
            provider="openai",
            provider_label="OpenAI",
            base_url="https://api.openai.com/v1",
            model_hint="",
        ),
        views.ProviderPresetOutput(
            provider="custom",
            provider_label="Custom",
            base_url="",
            model_hint="",
        ),
    )
    existing = views.ConnectionOutput(
        name="EU OpenAI",
        provider="openai",
        provider_label="OpenAI",
        base_url="https://eu.api.openai.com/v1",
        has_api_key=True,
        is_default=True,
        default_model="gpt-4o",
        default_context_window=128_000,
    )
    dialog = build_connection_dialog(
        build_palette("light"),
        presets=presets,
        existing=existing,
        on_save=lambda conn, name, is_default: (
            saved.append((conn, name, is_default)) or ("Saved", False)
        ),
        on_close=lambda: None,
    )
    col = dialog.content.content.controls  # type: ignore[attr-defined]
    name_field = col[2].controls[1]
    base_field = col[3].controls[1]
    assert base_field.value == "https://eu.api.openai.com/v1"
    assert base_field.read_only is True
    name_field.value = "EU OpenAI (renamed)"
    col[7].controls[1].controls[1].on_click(None)
    assert saved[-1][0]["provider"] == "openai"
    assert saved[-1][0]["base_url"] == "https://eu.api.openai.com/v1"
    assert saved[-1][1] == "EU OpenAI"


def test_build_connection_dialog_switches_provider_and_closes_once() -> None:
    from on_desktop.ui.connections import build_connection_dialog
    from on_desktop.ui.theme import build_palette

    saved: list[tuple[dict[str, object], str | None, bool]] = []
    closed_count = 0

    def on_save(conn: dict[str, object], existing_name: str | None, is_default: bool):
        saved.append((conn, existing_name, is_default))
        if not str(conn.get("name", "")).strip():
            return "Name is required", True
        return "Saved", False

    def on_close() -> None:
        nonlocal closed_count
        closed_count += 1

    presets = (
        views.ProviderPresetOutput(
            provider="opencode",
            provider_label="OpenCode",
            base_url="https://opencode.ai/inference/go/openai/v1",
            model_hint="",
        ),
        views.ProviderPresetOutput(
            provider="custom",
            provider_label="Custom",
            base_url="",
            model_hint="",
        ),
    )
    dialog = build_connection_dialog(
        build_palette("light"),
        presets=presets,
        default_provider="opencode",
        initial_set_default=True,
        on_save=on_save,
        on_close=on_close,
    )
    col = dialog.content.content.controls  # type: ignore[attr-defined]
    name_field = col[2].controls[1]
    base_field = col[3].controls[1]
    error_text = col[5]
    footer_actions = col[7].controls[1].controls
    save_btn = footer_actions[1]

    # Empty name keeps dialog open and shows error.
    save_btn.on_click(None)
    assert closed_count == 0
    assert error_text.visible is True
    assert error_text.value == "Name is required"

    # Switching to custom unlocks base URL while keeping entered values.
    tabs = col[1].content.content.controls
    tabs[1].on_click(None)
    assert base_field.read_only is False
    base_field.value = "https://example.com/v1"
    name_field.value = "My Proxy"

    # Valid save submits once and closes dialog exactly once.
    save_btn.on_click(None)
    assert closed_count == 1
    assert saved[-1][0]["provider"] == "custom"
    assert saved[-1][0]["name"] == "My Proxy"
    assert saved[-1][0]["base_url"] == "https://example.com/v1"
    assert saved[-1][2] is True
    dialog.on_dismiss(None)
    assert closed_count == 1

    # Dismissing an open connection dialog must not pop the page dialog stack.
    dismissed_calls = 0

    def on_close_dismiss() -> None:
        nonlocal dismissed_calls
        dismissed_calls += 1

    open_dialog = build_connection_dialog(
        build_palette("light"),
        presets=presets,
        default_provider="opencode",
        on_save=on_save,
        on_close=on_close_dismiss,
    )
    open_dialog.on_dismiss(None)
    assert dismissed_calls == 0


async def test_delete_session_lands_on_blank_draft_and_ignores_draft(tmp_path: Path) -> None:
    """Deleting a real active session opens a blank draft instead of jumping."""
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)
            other_id = host._active_id
            host.active.draft = False
            host.active.persisted = False

            # Create a second real session so deleting it leaves other_id around.
            await host._open_session(ws)
            active_real_id = host._active_id
            host.active.draft = False
            host.active.persisted = False

            # Create a blank draft to verify /delete-session is ignored on drafts.
            await host._open_session(ws)
            draft_id = host._active_id
            assert draft_id not in {other_id, active_real_id}
            assert host.active.draft is True

            suggestions = host._compute_suggestions("/delete")
            assert suggestions is None or all(
                item.value != "delete-session" for item in suggestions.items
            )
            handled = await host._handle_local_command(host.active, "/delete-session")
            assert handled is True
            assert host._active_id == draft_id
            assert host.active.draft is True

            # Switch to active_real_id and delete it: must open a fresh blank
            # draft rather than jumping into other_id.
            host.switch_session(active_real_id)
            suggestions_real = host._compute_suggestions("/delete")
            assert suggestions_real is not None
            assert any(item.value == "delete-session" for item in suggestions_real.items)
            handled_real = await host._handle_local_command(host.active, "/delete-session")
            assert handled_real is True
            assert active_real_id not in host._entries
            assert other_id in host._entries
            assert host._active_id != other_id
            assert host.active.draft is True

            # Deleting a non-active session keeps the current active draft intact.
            new_draft_id = host._active_id
            await host._close_session(other_id)
            assert other_id not in host._entries
            assert host._active_id == new_draft_id
            assert host.active.draft is True
        finally:
            await host._shutdown()


async def test_clicking_active_sidebar_row_returns_to_chat_from_settings(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine() as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)
            active_id = host.active.session.session_id
            host.open_settings()
            assert host._page == "settings"  # noqa: SLF001
            host.switch_session(active_id)
            assert host._page == "chat"  # noqa: SLF001
        finally:
            await host._shutdown()


async def test_desktop_host_starts_without_default_project_and_clears_on_last_remove(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"
    desktop_path = root / "desktop.json"

    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            desktop_path,
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            assert host._active_id == ""  # noqa: SLF001
            assert host.snapshot is not None
            assert host.snapshot.workspace_path == ""
            assert host.snapshot.workspace_name == ""
            assert host.snapshot.projects == ()
            assert host.configured is False
            assert not desktop_path.exists()

            # Setting up a connection must not select a default project.
            engine.save_connection(
                views.ConnectionInput(
                    name="Test",
                    provider="custom",
                    base_url="https://example.com/v1",
                    api_key="k",
                    default_model="m",
                )
            )
            host._refresh()  # noqa: SLF001
            assert host.configured is True
            assert host.snapshot.workspace_path == ""
            assert host.snapshot.projects == ()

            # Picking a project tracks it; generic new_chat(None) returns to
            # an unselected project picker when saved projects exist.
            await host.new_chat(ws)
            assert host._active_id != ""  # noqa: SLF001
            assert len(host._snapshot().projects) == 1  # noqa: SLF001

            await host.new_chat(None)
            assert host._active_id == ""  # noqa: SLF001
            unselected = host._snapshot()  # noqa: SLF001
            assert unselected.workspace_name == ""
            assert len(unselected.projects) == 1
            assert unselected.is_draft is True
            assert unselected.model_name == "m"

            await host.remove_project(ws)
            assert host._active_id == ""  # noqa: SLF001
            snap = host._snapshot()  # noqa: SLF001
            assert snap.workspace_path == ""
            assert snap.projects == ()
        finally:
            await host._shutdown()


def test_fixed_platform_typography_and_legacy_font_family_ignored() -> None:
    from on_desktop.ui.theme import (
        MONO_FALLBACK,
        MONO_FONT,
        UI_FONT,
        UI_FONT_FALLBACK,
        build_flet_theme,
        build_palette,
    )

    cfg = DesktopConfig.from_mapping({"font_size": "large", "font_family": "Helvetica Neue"})
    assert cfg.font_size == "large"
    assert "font_family" not in cfg.to_mapping()

    theme = build_flet_theme(build_palette("light"))
    assert theme.font_family == UI_FONT
    assert UI_FONT_FALLBACK
    assert MONO_FONT != "monospace"
    assert MONO_FALLBACK
    assert theme.text_theme is not None
    assert theme.text_theme.body_medium is not None
    assert theme.text_theme.body_medium.font_family == UI_FONT
    assert theme.text_theme.body_medium.font_family_fallback == UI_FONT_FALLBACK


async def test_desktop_host_build_mode_gated_by_sandbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from on_core._internal.loop import session_orchestrator
    from on_core._internal.primitives.sandbox import SandboxStatus

    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    monkeypatch.setattr(
        session_orchestrator,
        "sandbox_status",
        lambda: SandboxStatus(enabled=False, reason="MXC not installed", installable=True),
    )

    async with Engine(root) as engine:
        engine.save_connection(views.ConnectionInput(name="c", api_key="k", default_model="m"))
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)
            host.active.draft = False
            host.active.title = "Saved"
            assert host.session.snapshot().agent_name == "plan"
            host.set_agent("build")
            assert host.session.snapshot().agent_name == "plan"
            assert host._snapshot().agent_name == "plan"
            assert not (root / "sessions").exists()

            # Once sandbox becomes available, build is selectable and persisted.
            monkeypatch.setattr(
                session_orchestrator,
                "sandbox_status",
                lambda: SandboxStatus(enabled=True, backend="mxc"),
            )
            host.set_agent("build")
            assert host.session.snapshot().agent_name == "build"
            assert (root / "sessions").exists()
        finally:
            await host._shutdown()

    async with Engine(root) as engine:
        restored = engine.restore_sessions()
        assert len(restored.sessions) == 1
        assert restored.sessions[0].session.snapshot().agent_name == "build"
        await restored.sessions[0].session.close()


def test_mode_lock_hint_all_sandbox_states() -> None:
    from on_core._internal.primitives.sandbox import SandboxStatus
    from on_desktop.ui.composer import _describe_sandbox, _mode_lock_hint
    from on_desktop.ui.theme import build_palette

    palette = build_palette("dark")
    sb_on = _describe_sandbox(palette, SandboxStatus(enabled=True, backend="mxc"))
    sb_installable = _describe_sandbox(
        palette,
        SandboxStatus(enabled=False, reason="not installed", installable=True),
    )
    sb_unavail = _describe_sandbox(
        palette,
        SandboxStatus(enabled=False, reason="unsupported", installable=False),
    )

    assert _mode_lock_hint("build", sb_on) is None
    assert (
        _mode_lock_hint("build", sb_installable, installing=True)
        == "Requires shell sandbox · downloading MXC…"
    )
    assert _mode_lock_hint("build", sb_installable) == "Requires shell sandbox · install MXC below"
    assert _mode_lock_hint("build", sb_unavail) == "Requires shell sandbox · unavailable"
    for sb in (sb_on, sb_installable, sb_unavail):
        assert _mode_lock_hint("plan", sb) is None


async def test_desktop_host_auto_installs_windows_sandbox_on_bind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from on_core._internal.primitives import sandbox as _sandbox

    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"
    install_calls = 0

    monkeypatch.setattr(
        _sandbox,
        "sandbox_status",
        lambda: _sandbox.SandboxStatus(enabled=False, reason="MXC not installed", installable=True),
    )

    async def fake_install(*, on_progress=None):
        nonlocal install_calls
        install_calls += 1
        if on_progress is not None:
            on_progress(50, 100)
            on_progress(100, 100)
        return views.SandboxStatusOutput(enabled=True, backend="mxc")

    async with Engine(root) as engine:
        monkeypatch.setattr(engine, "install_shell_sandbox", fake_install)
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            host.after_bind()
            await asyncio.sleep(0.05)
            assert install_calls == 1
            assert host._sandbox_installing is False
        finally:
            await host._shutdown()


async def test_desktop_host_dedups_sandbox_startup_warning(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"
    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            startup_warnings=[
                "Shell sandbox unavailable (missing). Only plan mode is available.",
                "Skipped corrupt session abc",
            ],
            fallback_workspace=ws,
        )
        try:
            assert host._startup_warnings == ["Skipped corrupt session abc"]
        finally:
            await host._shutdown()


async def test_desktop_host_install_sandbox_shutdown_and_retry_stress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing mid-download raises zero errors; failed downloads allow clean retry."""
    import threading
    import time

    from on_core._internal.primitives import sandbox as _sandbox

    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"
    monkeypatch.setattr(
        _sandbox,
        "sandbox_status",
        lambda: _sandbox.SandboxStatus(enabled=False, reason="MXC not installed", installable=True),
    )

    # 1. Shutdown while background download thread is still reporting progress.
    started = threading.Event()
    release = threading.Event()
    install_calls = 0

    async def hanging_install(*, on_progress=None):
        nonlocal install_calls
        install_calls += 1

        def worker():
            started.set()
            release.wait(timeout=3.0)
            if on_progress is not None:
                for pct in (25, 50, 100):
                    on_progress(pct, 100)

        await asyncio.to_thread(worker)
        return views.SandboxStatusOutput(enabled=True, backend="mxc")

    async with Engine(root) as engine:
        monkeypatch.setattr(engine, "install_shell_sandbox", hanging_install)
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        await host.mount()
        t1 = asyncio.create_task(host.install_sandbox())
        t2 = asyncio.create_task(host.install_sandbox())
        await asyncio.sleep(0.02)
        assert started.is_set()
        # Concurrent call short-circuits cleanly without double-installing.
        r2 = await t2
        assert r2[1] is False
        assert install_calls == 1
        # Closing while download is running completes without RuntimeError.
        await host._shutdown()
        release.set()
        time.sleep(0.02)
        await asyncio.wait_for(t1, timeout=2.0)

    # 2. Failed download resets state so Retry succeeds cleanly.
    attempts = 0

    async def flaky_install(*, on_progress=None):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("network offline")
        if on_progress is not None:
            on_progress(100, 100)
        return views.SandboxStatusOutput(enabled=True, backend="mxc")

    async with Engine(tmp_path / "desktop2") as engine:
        monkeypatch.setattr(engine, "install_shell_sandbox", flaky_install)
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            tmp_path / "desktop2" / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            msg1, err1 = await host.install_sandbox()
            assert err1 is True and "network offline" in msg1
            assert host._sandbox_installing is False
            assert "network offline" in host._sandbox_install_message

            msg2, err2 = await host.install_sandbox()
            assert err2 is False and "ready" in msg2.lower()
            assert host._sandbox_installing is False
            assert host._sandbox_install_message == ""
        finally:
            await host._shutdown()


def test_save_desktop_config_writes_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "desktop.json"
    original = DesktopConfig(accent="blue", workspace="/tmp/a", projects=("/tmp/a",))
    save_desktop_config(path, original)
    assert load_desktop_config(path) == original

    updated = DesktopConfig(
        accent="rose",
        workspace="/tmp/b",
        projects=("/tmp/a", "/tmp/b"),
    )

    def fail_replace(_src: object, _dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("on_desktop.config.os.replace", fail_replace)
    with pytest.raises(OSError, match="disk full"):
        save_desktop_config(path, updated)
    # The previous file stays intact and no temporary file is left behind.
    assert load_desktop_config(path) == original
    assert sorted(item.name for item in tmp_path.iterdir()) == ["desktop.json"]


async def test_load_restored_closes_sessions_with_invalid_desktop_metadata(
    tmp_path: Path,
) -> None:
    from on_desktop.restore import load_restored

    root = tmp_path / "data"
    ws = tmp_path / "ws"
    ws.mkdir()
    async with Engine(root) as engine:
        session = engine.create_session(ws)
        session_id = session.session_id
        engine.save_session(session, metadata={"transcript": {"version": 999}})

    async with Engine(root) as engine:
        restored, warnings = await load_restored(engine, ws)
        assert restored == []
        assert any(
            "Skipped saved session" in warning and session_id in warning
            for warning in warnings
        )
        assert session_id not in engine._sessions  # noqa: SLF001


async def test_preferences_save_failure_warns_without_breaking_turn_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from on_desktop.state.transcript import NoteItem

    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)
            entry = host.active
            previous_config = host.desktop_config

            def fail_save(*_args: object, **_kwargs: object) -> None:
                raise OSError("disk full")

            monkeypatch.setattr("on_desktop.host.save_desktop_config", fail_save)
            host._on_turn_started(entry, ("hello",))
            assert entry.draft is False
            assert host.desktop_config == previous_config
            notes = [
                item.text
                for item in entry.transcript.items
                if isinstance(item, NoteItem)
            ]
            assert any("Could not save desktop preferences" in text for text in notes)
            assert len(notes) == 1
            # Repeated failures do not spam the transcript.
            host._save_projects_config()
            notes = [
                item.text
                for item in entry.transcript.items
                if isinstance(item, NoteItem)
            ]
            assert len(notes) == 1
        finally:
            await host._shutdown()


async def test_draft_is_not_discarded_after_submit_before_turn_started(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        engine.save_connection(
            views.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)
            existing_id = host._active_id
            host.active.draft = False
            await host._open_session(ws)
            entry = host.active
            draft_id = entry.session.session_id
            assert entry.draft is True

            submitted: list[str] = []
            pending = asyncio.get_running_loop().create_future()
            monkeypatch.setattr(
                entry.session,
                "submit",
                lambda text: (submitted.append(text), pending)[1],
            )
            host.composer_input = SimpleNamespace(value="first message")  # type: ignore[assignment]
            host.submit_current()
            assert submitted == ["first message"]
            assert entry.draft is False

            # Neither New chat's draft cleanup nor switching away may close it.
            await host._discard_drafts()
            assert draft_id in host._entries
            host.switch_session(existing_id)
            assert draft_id in host._entries
            pending.set_result(None)
        finally:
            await host._shutdown()


async def test_concurrent_session_removal_is_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)
            entry = host.active
            entry.draft = False
            entry.persisted = True
            session_id = entry.session.session_id
            await host._open_session(ws)

            started = asyncio.Event()
            release = asyncio.Event()
            close_calls = 0
            original_close = entry.session.close

            async def slow_close() -> None:
                nonlocal close_calls
                close_calls += 1
                started.set()
                await release.wait()
                await original_close()

            monkeypatch.setattr(entry.session, "close", slow_close)
            deleted: list[str] = []
            monkeypatch.setattr(
                engine,
                "delete_session",
                lambda sid: deleted.append(sid),
            )
            first = asyncio.create_task(host._remove_session_entry(session_id, entry))
            await asyncio.wait_for(started.wait(), timeout=1)
            second = asyncio.create_task(host._remove_session_entry(session_id, entry))
            try:
                await asyncio.sleep(0)
                release.set()
                await asyncio.wait_for(asyncio.gather(first, second), timeout=1)
            finally:
                release.set()
            assert close_calls == 1
            assert deleted == [session_id]
            assert session_id not in host._entries
        finally:
            await host._shutdown()


async def test_failed_open_does_not_persist_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()

            def fail_create(_workspace: Path) -> object:
                raise OSError("workspace unavailable")

            monkeypatch.setattr(engine, "create_session", fail_create)
            await host.new_chat(ws)
            assert host._projects == []
            assert not (root / "desktop.json").exists()
            await host._activate_workspace(ws)
            assert host._projects == []
            assert not (root / "desktop.json").exists()
        finally:
            await host._shutdown()


async def test_remove_active_project_aborts_if_replacement_open_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_a = tmp_path / "a"
    project_b = tmp_path / "b"
    project_a.mkdir()
    project_b.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(
                workspace=str(project_a),
                projects=(str(project_a), str(project_b)),
            ),
            root / "desktop.json",
            fallback_workspace=project_a,
        )
        try:
            await host.mount()
            await host._open_session(project_a)
            entry = host.active
            session_id = entry.session.session_id
            entry.draft = False
            original_create = engine.create_session

            def fail_for_b(workspace: Path) -> object:
                if Path(workspace).resolve() == project_b.resolve():
                    raise OSError("b unavailable")
                return original_create(workspace)

            monkeypatch.setattr(engine, "create_session", fail_for_b)
            await host.remove_project(project_a)
            assert host._active_id == session_id
            assert session_id in host._entries
            assert str(project_a.resolve()) in host._projects
            assert entry.session.status().state != "closed"
        finally:
            await host._shutdown()


async def test_open_session_does_not_hijack_settings_or_composer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            original_start = host._start_session
            started = asyncio.Event()
            release = asyncio.Event()

            async def slow_start(entry: Any) -> None:
                started.set()
                await release.wait()
                await original_start(entry)

            monkeypatch.setattr(host, "_start_session", slow_start)
            task = asyncio.create_task(host._open_session(ws))
            await asyncio.wait_for(started.wait(), timeout=1)
            host.open_settings()
            host._composer_text = "typed draft"
            release.set()
            assert await asyncio.wait_for(task, timeout=1) is True
            assert host._page == "settings"
            assert host._composer_text == "typed draft"
        finally:
            await host._shutdown()


async def test_open_session_does_not_hijack_session_after_switching_away(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)
            existing = host.active
            existing.draft = False
            existing_id = existing.session.session_id

            started = asyncio.Event()
            release = asyncio.Event()

            async def slow_start(_entry: Any) -> None:
                started.set()
                await release.wait()

            monkeypatch.setattr(host, "_start_session", slow_start)
            task = asyncio.create_task(host._open_session(ws))
            await asyncio.wait_for(started.wait(), timeout=1)
            pending_id = host._active_id
            host.switch_session(existing_id)
            release.set()
            assert await asyncio.wait_for(task, timeout=1) is False
            assert host._active_id == existing_id
            assert host.active is existing
            assert pending_id not in host._entries
        finally:
            await host._shutdown()


async def test_remove_project_preserves_unrelated_saved_workspace(
    tmp_path: Path,
) -> None:
    project_a = tmp_path / "a"
    project_b = tmp_path / "b"
    project_c = tmp_path / "c"
    for path in (project_a, project_b, project_c):
        path.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(
                workspace=str(project_c),
                projects=(str(project_a), str(project_b), str(project_c)),
            ),
            root / "desktop.json",
            fallback_workspace=project_a,
        )
        try:
            await host.mount()
            await host._open_session(project_c)
            await host.remove_project(project_a)
            assert host.desktop_config.workspace == str(project_c)
            assert str(project_a.resolve()) not in host._projects
        finally:
            await host._shutdown()


async def test_remove_project_closes_matching_session_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(workspace=str(ws), projects=(str(ws),)),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)
            entry = host.active
            entry.draft = False
            close_calls = 0
            original_close = entry.session.close

            async def counting_close() -> None:
                nonlocal close_calls
                close_calls += 1
                await original_close()

            monkeypatch.setattr(entry.session, "close", counting_close)
            await host.remove_project(ws)
            assert close_calls == 1
        finally:
            await host._shutdown()


async def test_startup_warnings_flush_when_switching_to_restored_session(
    tmp_path: Path,
) -> None:
    from on_desktop.restore import RestoredSessionOutput
    from on_desktop.state.transcript import NoteItem, Transcript

    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        session = engine.create_session(ws)
        session_id = session.session_id
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            restored=(
                RestoredSessionOutput(
                    session=session,
                    transcript=Transcript([]),
                    title="Saved",
                ),
            ),
            startup_warnings=("Corrupt permissions.json",),
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            assert host._active_id == ""
            host.switch_session(session_id)
            notes = [
                item.text
                for item in host.active.transcript.items
                if isinstance(item, NoteItem)
            ]
            assert any("Corrupt permissions.json" in text for text in notes)
            assert host._startup_warnings == []
        finally:
            await host._shutdown()


async def test_shutdown_during_async_actions_returns_closed_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            install_started = asyncio.Event()
            install_release = asyncio.Event()

            async def slow_install(*, on_progress=None):
                install_started.set()
                await install_release.wait()
                return views.SandboxStatusOutput(enabled=True, backend="mxc")

            monkeypatch.setattr(engine, "install_shell_sandbox", slow_install)
            install_task = asyncio.create_task(host.install_sandbox())
            await asyncio.wait_for(install_started.wait(), timeout=1)
            host._closing = True
            install_release.set()
            assert await asyncio.wait_for(install_task, timeout=1) == (
                "Window is closing",
                True,
            )

            host._closing = False
            action_started = asyncio.Event()
            action_release = asyncio.Event()

            async def slow_action() -> tuple[str, ...]:
                action_started.set()
                await action_release.wait()
                return ()

            action_task = asyncio.create_task(
                host._run_mcp_action(slow_action, "Saved")
            )
            await asyncio.wait_for(action_started.wait(), timeout=1)
            host._closing = True
            action_release.set()
            assert await asyncio.wait_for(action_task, timeout=1) == (
                "MCP is not available",
                True,
            )
        finally:
            await host._shutdown()


async def test_non_fatal_warnings_keep_settings_actions_successful(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            warning = "permissions.json: ignored invalid rule at shell.deny[0]"
            monkeypatch.setattr(engine, "reload_permissions", lambda: (warning,))
            assert host.reload_permissions() == (warning, False)

            async def fake_reload_mcp() -> tuple[str, ...]:
                return ("Server B failed to connect",)

            monkeypatch.setattr(engine, "reload_mcp", fake_reload_mcp)
            assert await host.reload_mcp() == ("Server B failed to connect", False)

            async def fake_save_mcp(
                _server: object,
                existing_name: str | None = None,
            ) -> tuple[str, ...]:
                return ("Server C failed to connect",)

            monkeypatch.setattr(engine, "save_mcp_server", fake_save_mcp)
            assert await host.save_mcp_server({"name": "C"}) == (
                "Server C failed to connect",
                False,
            )

            async def fake_delete_mcp(_name: str) -> tuple[str, ...]:
                return ("Server B failed to connect",)

            monkeypatch.setattr(engine, "delete_mcp_server", fake_delete_mcp)
            assert await host.delete_mcp_server("A") == (
                "Server B failed to connect",
                False,
            )
        finally:
            await host._shutdown()


async def test_autocomplete_caches_skill_catalog_until_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from on_core._internal.state import skills as skills_module

    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        host = DesktopHost(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
            fallback_workspace=ws,
        )
        try:
            await host.mount()
            await host._open_session(ws)
            calls = 0
            original_entries = skills_module.entries

            def counting_entries(*args: object, **kwargs: object):
                nonlocal calls
                calls += 1
                return original_entries(*args, **kwargs)

            monkeypatch.setattr(skills_module, "entries", counting_entries)
            host.on_composer_change("/")
            assert calls == 1
            host.on_composer_change("/s")
            assert calls == 1

            host.refresh_skills()
            calls = 0
            host.on_composer_change("/sk")
            assert calls == 1
            host.on_composer_change("/ski")
            assert calls == 1
        finally:
            await host._shutdown()
