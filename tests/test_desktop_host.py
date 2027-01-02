"""Focused DesktopController and transcript codec tests (no TUI dependency)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("flet")

import flet as ft  # noqa: E402

from on_core import Engine, contracts, events  # noqa: E402
from on_desktop.config import DesktopConfig  # noqa: E402
from on_desktop.controller import DesktopController  # noqa: E402


class FakeWindow:
    def __init__(self) -> None:
        self.destroyed = False
        self.bgcolor: str | None = None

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
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            fallback_root / "desktop.json",
            persist=False,
        )
        try:
            assert host._persist is False
            await host.mount()
            await host._open_session(ws)
            host._save_entry(host.active)
            assert not (fallback_root / "sessions").exists()
        finally:
            await host._shutdown()


@pytest.mark.parametrize(("name", "call_id"), [("read", None), ("read", "shared")])
async def test_concurrent_tool_progress_and_saved_results(
    tmp_path: Path, name: str, call_id: str | None
) -> None:
    from on_desktop.state.transcript import AssistantItem, ToolGroup
    from on_desktop.state.transcript_codec import decode_transcript, encode_transcript

    async with Engine() as engine:
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            tmp_path / "desktop.json",
        )
        try:
            await host.mount()
            await host._open_session(tmp_path)
            entry = host.active

            def running() -> int:
                return len(host._activity_snapshot(entry).running_tools)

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


async def test_desktop_host_memory_cache_invalidates_via_subscribe(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
        )
        try:
            await host.mount()
            rows_before, _ = host._memories_snapshot(str(ws.resolve()), ())
            assert rows_before == ()

            engine.save_memory(contracts.MemoryInput(content="Remember me"))
            assert host._memory_cache_dirty is True
            rows_after, _ = host._memories_snapshot(str(ws.resolve()), ())
            assert [r.content for r in rows_after] == ["Remember me"]
            assert host._memory_cache_dirty is False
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

    monkeypatch.setattr(
        "on_desktop.controller.dialog_controller.build_ask_user_dialog", fake_dialog)
    page = FakePage()

    async with Engine() as engine:
        host = DesktopController(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
        )
        try:
            await host.mount()
            await host._open_session(ws)
            request = contracts.AskUserRequest(
                question="Proceed?",
                options=(contracts.AskUserOption(label="Yes", detail="Run it"),),
                allow_free_text=False,
            )
            task = asyncio.create_task(host.ask_user(host.active, request))
            await asyncio.sleep(0.02)
            assert len(page.dialogs) == 1
            captured["on_answer"]({"answer": "Yes", "selected_option": "Yes"})
            response = await asyncio.wait_for(task, timeout=1.0)
            assert isinstance(response, contracts.AskUserResponse)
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

    monkeypatch.setattr(
        "on_desktop.controller.dialog_controller.build_approval_dialog", fake_approval)
    monkeypatch.setattr(
        "on_desktop.controller.dialog_controller.build_ask_user_dialog", fake_ask)
    page = FakePage()

    async with Engine() as engine:
        host = DesktopController(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
        )
        try:
            await host.mount()
            await host._open_session(ws)
            t_confirm = asyncio.create_task(
                host.confirm_tool(host.active, "shell", {"command": "ls"})
            )
            t_ask = asyncio.create_task(
                host.ask_user(host.active, contracts.AskUserRequest(question="Continue?"))
            )
            await asyncio.sleep(0.02)
            # Only ONE modal may be visible on the window at a time.
            assert events_log == ["confirm_shown"]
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


async def test_background_session_modal_waits_for_activation_and_blocks_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session-bound modals never appear over another session or leak across switches."""
    from types import SimpleNamespace

    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    page = FakePage()
    captured: dict[str, Any] = {}

    def fake_approval(_palette, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        "on_desktop.controller.dialog_controller.build_approval_dialog", fake_approval)

    async with Engine(data) as engine:
        host = DesktopController(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()
            assert await host._open_session(ws)
            first_entry = host.active
            first_entry.promote()
            first_id = first_entry.session.session_id
            assert await host._open_session(ws)
            second_entry = host.active
            second_entry.promote()
            second_id = second_entry.session.session_id
            assert second_id != first_id
            confirmation = asyncio.create_task(
                host.confirm_tool(first_entry, "shell", {"command": "ls"})
            )
            await asyncio.sleep(0.02)
            assert page.dialogs == []
            assert confirmation.done() is False

            # Visiting the requesting session reveals its modal.
            host.switch_session(first_id)
            await asyncio.sleep(0.02)
            assert len(page.dialogs) == 1
            assert host.active.session.session_id == first_id

            # A modal blocks both direct switching and keyboard navigation.
            host.switch_session(second_id)
            host._on_keyboard(SimpleNamespace(key="2", meta=True, ctrl=False))  # type: ignore[arg-type]
            assert host.active.session.session_id == first_id

            captured["on_decision"](contracts.ConfirmDecision.ALLOW_ONCE)
            assert await asyncio.wait_for(confirmation, timeout=1.0) == (
                contracts.ConfirmDecision.ALLOW_ONCE
            )
            assert page.popped == 1

            host.switch_session(second_id)
            assert host.active.session.session_id == second_id
        finally:
            await host._shutdown()


async def test_model_picker_applies_to_the_session_that_opened_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    page = FakePage()
    captured: dict[str, Any] = {}

    def fake_picker(_palette, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        "on_desktop.controller.dialog_controller.build_model_picker_dialog", fake_picker)

    async with Engine(data) as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c1", api_key="k", default_model="m1")
        )
        engine.save_connection(
            contracts.ConnectionInput(name="c2", api_key="k", default_model="m2")
        )
        host = DesktopController(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()
            assert await host._open_session(ws)
            first_entry = host.active
            first_entry.promote()
            first_id = first_entry.session.session_id
            assert first_entry.session.snapshot().connection_name == "c1"
            assert await host._open_session(ws)
            second_entry = host.active
            second_entry.promote()
            second_id = second_entry.session.session_id
            assert second_entry.session.snapshot().connection_name == "c1"

            host.switch_session(first_id)
            host.open_model_picker()
            # Simulate an active-session change that bypassed the switch guard;
            # the picker must still target the session that opened it.
            host._registry.set_active_id(second_id)
            captured["on_apply"]("c2", "m2", None)

            assert first_entry.session.snapshot().connection_name == "c2"
            assert first_entry.session.snapshot().model == "m2"
            assert second_entry.session.snapshot().connection_name == "c1"
            assert page.popped == 1
        finally:
            await host._shutdown()


async def test_model_picker_dismiss_releases_modal_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dismissing a model picker must not leave session navigation blocked."""
    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    page = FakePage()
    captured: dict[str, Any] = {}

    def fake_picker(_palette, **kwargs):
        captured.clear()
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        "on_desktop.controller.dialog_controller.build_model_picker_dialog", fake_picker
    )

    async with Engine(data) as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c1", api_key="k", default_model="m1")
        )
        host = DesktopController(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()
            assert await host._open_session(ws)
            first_entry = host.active
            first_entry.promote()
            first_id = first_entry.session.session_id
            assert await host._open_session(ws)
            second_entry = host.active
            second_entry.promote()
            second_id = second_entry.session.session_id

            host.open_model_picker()
            assert host._modal_dialog_open() is True
            assert callable(captured.get("on_dismiss"))
            captured["on_dismiss"]()
            assert host._modal_dialog_open() is False

            host.open_default_model_picker("c1")
            assert host._modal_dialog_open() is True
            assert callable(captured.get("on_dismiss"))
            captured["on_dismiss"]()
            assert host._modal_dialog_open() is False

            host.switch_session(first_id)
            assert host.active.session.session_id == first_id
            host.switch_session(second_id)
            assert host.active.session.session_id == second_id
        finally:
            await host._shutdown()


async def test_project_registration_failure_keeps_session_visible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Store failures while registering a project never hide the open conversation."""
    from on_core._internal.loop.session_store import SessionStoreError

    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"

    async with Engine(data) as engine:
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()

            def fail_add_project(_path: str | Path) -> None:
                raise SessionStoreError("store unavailable")

            monkeypatch.setattr(engine, "add_project", fail_add_project)
            await host._activate_workspace(ws)
            entry = host.active
            entry.promote()
            snap = host._snapshot()
            workspace = entry.session.snapshot().workspace
            assert any(project.raw_path == workspace for project in snap.workspace.projects)
            assert [tab.id for tab in snap.workspace.sessions] == [entry.session.session_id]
        finally:
            await host._shutdown()


async def test_desktop_host_confirm_tool_resets_waiting_if_dialog_build_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    def broken_approval(_palette, **kwargs):
        raise RuntimeError("dialog build failed")

    monkeypatch.setattr(
        "on_desktop.controller.dialog_controller.build_approval_dialog", broken_approval)
    page = FakePage()

    async with Engine() as engine:
        host = DesktopController(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
        )
        try:
            await host.mount()
            await host._open_session(ws)
            entry = host.active
            assert entry is not None
            previous_phase = entry.activity_phase
            with pytest.raises(RuntimeError, match="dialog build failed"):
                await host.confirm_tool(
                    entry,
                    "write",
                    {"path": "a.txt"},
                )
            assert entry.activity_waiting is False
            assert entry.activity_phase == previous_phase
            assert page.popped == 0
        finally:
            await host._shutdown()


async def test_desktop_host_pick_workspace_confirms_before_activating(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial_ws = tmp_path / "initial"
    initial_ws.mkdir()
    picked_ws = tmp_path / "picked"
    picked_ws.mkdir()
    root = tmp_path / "desktop"

    class FakePicker:
        async def get_directory_path(self, **_kwargs: object) -> str:
            return str(picked_ws)

    callbacks: list[dict[str, Any]] = []

    def fake_confirm_dialog(_palette, **kwargs):
        callbacks.append(kwargs)
        return object()

    monkeypatch.setattr(
        "on_desktop.controller.dialog_controller.build_workspace_confirm_dialog",
        fake_confirm_dialog,
    )
    page = FakePage()

    async with Engine() as engine:
        host = DesktopController(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
        )
        try:
            await host.mount()
            await host._open_session(initial_ws)
            host._picker = FakePicker()  # type: ignore[assignment]

            # Cancel keeps the current workspace unchanged.
            task_cancel = asyncio.create_task(host.pick_workspace())
            await asyncio.sleep(0.02)
            assert len(callbacks) == 1
            callbacks[-1]["on_cancel"]()
            await asyncio.wait_for(task_cancel, timeout=1.0)
            assert Path(host.active.session.snapshot().workspace) == initial_ws.resolve()
            assert page.popped == 1

            # Confirm activates the selected workspace.
            task_confirm = asyncio.create_task(host.pick_workspace())
            await asyncio.sleep(0.02)
            assert len(callbacks) == 2
            callbacks[-1]["on_confirm"]()
            await asyncio.wait_for(task_confirm, timeout=1.0)
            assert Path(host.active.session.snapshot().workspace) == picked_ws.resolve()
            assert page.popped == 2
        finally:
            await host._shutdown()


async def test_desktop_host_loads_user_skills_without_active_project(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    skills_dir = data_dir / "skills" / "demo-skill"
    skills_dir.mkdir(parents=True)
    (skills_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: User skill visible without a project\n---\n\nBody.\n",
        encoding="utf-8",
    )
    async with Engine(data_dir=data_dir) as engine:
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data_dir / "desktop.json",
        )
        try:
            await host.mount()
            assert [s.name for s in host.state.settings.skills] == ["demo-skill"]
            assert host.state.settings.skills[0].scope == "user"

            # Refreshing skills without an active project pushes newly added user skills.
            pushed: list[Any] = []

            def on_store_change(sender: object, field: str | None) -> None:
                pushed.append(host.state.settings)

            host.subscribe(on_store_change)
            second = data_dir / "skills" / "second-skill"
            second.mkdir(parents=True)
            (second / "SKILL.md").write_text(
                "---\nname: second-skill\ndescription: Second user skill\n---\n\nBody.\n",
                encoding="utf-8",
            )
            msg, is_error = host.refresh_skills()
            assert not is_error
            assert msg == "Skills refreshed"
            assert [s.name for s in pushed[-1].skills] == ["demo-skill", "second-skill"]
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
            contracts.ConnectionInput(
                name="OpenCode",
                provider="opencode",
                api_key="k",
                default_model="deepseek-v4.1-flash",
            )
        )

        async def fake_list_models(_name: str, *, force: bool = False):
            return (
                contracts.ModelOptionOutput(
                    "deepseek-v4.1-flash", "DeepSeek V4.1 Flash", 200_000, True
                ),
                contracts.ModelOptionOutput("other-1m", "Other 1M", 1_000_000, False),
            )

        usage_state: dict[str, Any] = {
            "result": contracts.ConnectionUsageOutput(
                windows=(
                    contracts.QuotaWindowOutput("5h", 0, "ok", "2026-12-20T15:59:18.000Z"),
                    contracts.QuotaWindowOutput("wk", 65, "ok", "2026-12-21T00:00:00.000Z"),
                    contracts.QuotaWindowOutput("mo", 78, "ok", "2026-12-30T06:58:36.000Z"),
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
        host = DesktopController(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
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


def test_build_connection_dialog_switches_provider_and_closes_once() -> None:
    from on_desktop.ui.settings.connections import build_connection_dialog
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
        contracts.ProviderPresetOutput(
            provider="opencode",
            provider_label="OpenCode",
            base_url="https://opencode.ai/inference/go/openai/v1",
            model_hint="",
        ),
        contracts.ProviderPresetOutput(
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


def test_build_connection_dialog_opens_non_default_preset_url_in_custom() -> None:
    """Issue #47: preset tabs stay fixed to official URLs; custom URLs open in custom."""
    from on_desktop.ui.settings.connections import build_connection_dialog
    from on_desktop.ui.theme import build_palette

    saved: list[tuple[dict[str, object], str | None, bool]] = []
    presets = (
        contracts.ProviderPresetOutput(
            provider="openai",
            provider_label="OpenAI",
            base_url="https://api.openai.com/v1",
            model_hint="",
        ),
        contracts.ProviderPresetOutput(
            provider="custom",
            provider_label="Custom",
            base_url="",
            model_hint="",
        ),
    )
    existing = contracts.ConnectionOutput(
        name="Proxy OpenAI",
        provider="openai",
        provider_label="OpenAI",
        base_url="https://proxy.example/v1",
        has_api_key=True,
        is_default=True,
        default_model="gpt-4o",
    )

    dialog = build_connection_dialog(
        build_palette("light"),
        presets=presets,
        existing=existing,
        on_save=lambda conn, old_name, is_def: (
            saved.append((conn, old_name, is_def)),
            ("Saved", False),
        )[1],
        on_close=lambda: None,
    )
    col = dialog.content.content.controls  # type: ignore[attr-defined]
    name_field = col[2].controls[1]
    base_field = col[3].controls[1]
    save_btn = col[7].controls[1].controls[1]
    tabs = col[1].content.content.controls

    # Non-default URL opens in editable Custom instead of locking under OpenAI.
    assert base_field.value == "https://proxy.example/v1"
    assert base_field.read_only is False

    # Switching to OpenAI resets to the fixed official URL; back to Custom restores saved URL.
    tabs[0].on_click(None)
    assert base_field.value == "https://api.openai.com/v1"
    assert base_field.read_only is True
    tabs = col[1].content.content.controls
    tabs[1].on_click(None)
    assert base_field.value == "https://proxy.example/v1"
    assert base_field.read_only is False

    # Saving preserves the stored endpoint under provider="custom".
    name_field.value = "Proxy Renamed"
    save_btn.on_click(None)
    assert saved == [
        (
            {
                "name": "Proxy Renamed",
                "provider": "custom",
                "base_url": "https://proxy.example/v1",
                "api_key": "",
            },
            "Proxy OpenAI",
            True,
        )
    ]

    # Normal preset connection with the official default URL stays on the preset tab.
    standard_saved: list[dict[str, object]] = []
    standard = contracts.ConnectionOutput(
        name="Official OpenAI",
        provider="openai",
        provider_label="OpenAI",
        base_url="https://api.openai.com/v1",
        has_api_key=True,
        is_default=False,
        default_model="gpt-4o",
    )
    std_dialog = build_connection_dialog(
        build_palette("light"),
        presets=presets,
        existing=standard,
        on_save=lambda conn, _old, _def: (standard_saved.append(conn), ("Saved", False))[1],
        on_close=lambda: None,
    )
    std_col = std_dialog.content.content.controls  # type: ignore[attr-defined]
    std_base = std_col[3].controls[1]
    std_save = std_col[7].controls[1].controls[1]
    assert std_base.value == "https://api.openai.com/v1"
    assert std_base.read_only is True
    std_save.on_click(None)
    assert standard_saved == [
        {
            "name": "Official OpenAI",
            "provider": "openai",
            "base_url": "https://api.openai.com/v1",
            "api_key": "",
        }
    ]


async def test_delete_session_lands_on_blank_draft_and_ignores_draft(tmp_path: Path) -> None:
    """Deleting a real active session opens a blank draft instead of jumping."""
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine(root) as engine:
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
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


@pytest.mark.parametrize("draft", ["/", "See @"])
async def test_open_settings_dismisses_chat_autocomplete(tmp_path: Path, draft: str) -> None:
    (tmp_path / "note.txt").touch()
    page = FakePage()
    async with Engine() as engine:
        host = DesktopController(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            tmp_path / "desktop.json",
        )
        try:
            await host.mount()
            await host._open_session(tmp_path)
            other = ft.Text("unrelated overlay")
            page.overlay.append(other)
            host.on_composer_change(draft)
            assert host._suggestions is not None
            value = host._suggestions.items[0].value
            assert host.stores.autocomplete.suggestions is not None
            assert host.stores.composer.suggestions_open is True
            # Declarative AutocompleteOverlay never pollutes page.overlay.
            assert page.overlay == [other]

            host.open_settings()
            assert page.overlay == [other]
            assert host.stores.autocomplete.suggestions is None
            assert not host._snapshot().composer.suggestions_open

            # Late composer events and arrow keys must not bring back the overlay.
            host.on_composer_change("@")
            page.on_keyboard_event(
                ft.KeyboardEvent("key", page, "Arrow Down", False, False, False, False)
            )
            host.pick_suggestion(value)
            assert page.overlay == [other]
            assert host.stores.autocomplete.suggestions is None
            assert host._page == "settings"
            assert host._composer_text == draft

            host.close_page()
            host.on_composer_change(draft)
            assert host.stores.autocomplete.suggestions is not None
            assert page.overlay == [other]
        finally:
            await host._shutdown()


async def test_clicking_active_sidebar_row_returns_to_chat_from_settings(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    async with Engine() as engine:
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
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
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            desktop_path,
        )
        try:
            await host.mount()
            assert host._active_id == ""  # noqa: SLF001
            state = host.state
            assert state.conversation.workspace_path == ""
            assert state.conversation.workspace_name == ""
            assert state.workspace.projects == ()
            assert host.configured is False
            assert not desktop_path.exists()

            # Setting up a connection must not select a default project.
            engine.save_connection(
                contracts.ConnectionInput(
                    name="Test",
                    provider="custom",
                    base_url="https://example.com/v1",
                    api_key="k",
                    default_model="m",
                )
            )
            host._refresh()  # noqa: SLF001
            assert host.configured is True
            assert host.state.conversation.workspace_path == ""
            assert host.state.workspace.projects == ()

            # Picking a project tracks it; generic new_chat(None) returns to
            # an unselected project picker when saved projects exist.
            await host.new_chat(ws)
            assert host._active_id != ""  # noqa: SLF001
            assert len(host._snapshot().workspace.projects) == 1  # noqa: SLF001

            await host.new_chat(None)
            assert host._active_id == ""  # noqa: SLF001
            unselected = host._snapshot()  # noqa: SLF001
            assert unselected.conversation.workspace_name == ""
            assert len(unselected.workspace.projects) == 1
            assert unselected.conversation.is_draft is True
            assert unselected.composer.model_name == "m"

            await host.remove_project(ws)
            assert host._active_id == ""  # noqa: SLF001
            snap = host._snapshot()  # noqa: SLF001
            assert snap.conversation.workspace_path == ""
            assert snap.workspace.projects == ()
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


def test_tool_result_preview_is_fixed_and_not_persisted() -> None:
    from on_desktop.config import TOOL_RESULT_PREVIEW_CHARS

    assert TOOL_RESULT_PREVIEW_CHARS == 600
    cfg = DesktopConfig.from_mapping(
        {
            "tool_result_preview_chars": 500,
            "workspace": "/Users/example/project",
            "markdown": False,
        }
    )
    assert not hasattr(cfg, "tool_result_preview_chars")
    assert not hasattr(cfg, "workspace")
    assert cfg.markdown is False
    mapping = cfg.to_mapping()
    assert "tool_result_preview_chars" not in mapping
    assert "workspace" not in mapping


async def test_desktop_host_build_mode_gated_by_sandbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from on_core._internal.loop import session_orchestrator
    from on_core._internal.state.types import SandboxStatus

    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "desktop"

    monkeypatch.setattr(
        session_orchestrator,
        "sandbox_status",
        lambda: SandboxStatus(enabled=False, reason="MXC not installed", installable=True),
    )

    async with Engine(root) as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
        )
        try:
            await host.mount()
            await host._open_session(ws)
            host.active.draft = False
            host.active.title = "Saved"
            assert host.session.snapshot().agent_name == "plan"
            host.set_agent("build")
            assert host.session.snapshot().agent_name == "plan"
            assert host._snapshot().composer.agent_name == "plan"
            assert not (root / "projects").exists()

            # Once sandbox becomes available, build is selectable and persisted.
            monkeypatch.setattr(
                session_orchestrator,
                "sandbox_status",
                lambda: SandboxStatus(enabled=True, backend="mxc"),
            )
            host.set_agent("build")
            assert host.session.snapshot().agent_name == "build"
            assert (root / "projects").exists()
        finally:
            await host._shutdown()

    async with Engine(root) as engine:
        restored = engine.restore_sessions()
        assert len(restored.sessions) == 1
        assert restored.sessions[0].session.snapshot().agent_name == "build"
        await restored.sessions[0].session.close()


def test_mode_lock_hint_all_sandbox_states() -> None:
    from on_core._internal.state.types import SandboxStatus
    from on_desktop.ui.chat.composer import _describe_sandbox, _mode_lock_hint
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
    from on_core._internal.guards import sandbox as _sandbox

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
        return contracts.SandboxStatusOutput(enabled=True, backend="mxc")

    async with Engine(root) as engine:
        monkeypatch.setattr(engine, "install_shell_sandbox", fake_install)
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
        )
        try:
            await host.mount()
            host.after_bind()
            await asyncio.sleep(0.05)
            assert install_calls == 1
            assert host._sandbox_installing is False
        finally:
            await host._shutdown()


async def test_desktop_host_dedups_sandbox_startup_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from on_core._internal.guards import sandbox as _sandbox

    down = _sandbox.SandboxStatus(enabled=False, reason="missing", installable=False)
    monkeypatch.setattr(_sandbox, "sandbox_status", lambda: down)

    root = tmp_path / "desktop"
    engine_with_sandbox = Engine(root / "with_sb")
    try:
        warnings_default = await engine_with_sandbox.start()
        assert any("Shell sandbox" in w for w in warnings_default)
    finally:
        await engine_with_sandbox.shutdown()

    engine_no_sandbox = Engine(root / "without_sb")
    try:
        warnings_suppressed = await engine_no_sandbox.start(include_sandbox_warning=False)
        assert warnings_suppressed == ()
    finally:
        await engine_no_sandbox.shutdown()


async def test_desktop_host_install_sandbox_shutdown_and_retry_stress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing mid-download raises zero errors; failed downloads allow clean retry."""
    import threading
    import time

    from on_core._internal.guards import sandbox as _sandbox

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
        return contracts.SandboxStatusOutput(enabled=True, backend="mxc")

    async with Engine(root) as engine:
        monkeypatch.setattr(engine, "install_shell_sandbox", hanging_install)
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            root / "desktop.json",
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
        return contracts.SandboxStatusOutput(enabled=True, backend="mxc")

    async with Engine(tmp_path / "desktop2") as engine:
        monkeypatch.setattr(engine, "install_shell_sandbox", flaky_install)
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            tmp_path / "desktop2" / "desktop.json",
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


async def test_turn_start_does_not_write_desktop_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #41: turn start never writes desktop.json; project registration is separate."""
    from on_desktop.controller import settings_controller as host_mod

    ws = tmp_path / "ws"
    ws.mkdir()

    async with Engine(tmp_path / "data") as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            tmp_path / "data" / "desktop.json",
        )
        try:
            await host.mount()
            await host._activate_workspace(ws)
            assert [p.path for p in engine.projects()] == [str(ws.resolve())]

            desktop_writes: list[Path] = []

            def fail_desktop(path: Path, _cfg: DesktopConfig) -> None:
                desktop_writes.append(path)
                raise AssertionError("desktop.json must not be written on turn start")

            monkeypatch.setattr(host_mod, "save_desktop_config", fail_desktop)
            before_config = host.desktop_config
            entry = host.active
            entry.session._session_orchestrator.llm_client = FakeReplyLLM("hello back")

            reply = await entry.session.submit("first message")
            assert reply == "hello back"
            await entry.session.wait_until_idle()

            assert desktop_writes == []
            assert entry.busy is False
            assert host.desktop_config == before_config
        finally:
            await host._shutdown()


async def test_core_project_store_crud_corruption_and_failed_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-project store: CRUD, corruption isolation, save/remove, and failed opens."""
    import json

    from on_core._internal.loop import session_store as store

    root = tmp_path / "projects-root"
    proj_a = tmp_path / "proj-a"
    proj_b = tmp_path / "proj-b"
    proj_a.mkdir()
    proj_b.mkdir()

    # 1. Per-project metadata CRUD, BOM tolerance, and Linux surrogate round-trip.
    assert store.load_projects(root) == ()
    record = store.add_project(root, f"{proj_a}/")
    assert record.path == str(proj_a.resolve())
    assert store.add_project(root, proj_a).path == str(proj_a.resolve())
    meta_path = store.project_meta_path(root, proj_a)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    assert metadata["version"] == 1
    assert metadata["path"] == str(proj_a.resolve())
    assert metadata["sessions"] == []
    meta_path.write_bytes(b"\xef\xbb\xbf" + meta_path.read_bytes())
    assert [r.path for r in store.load_projects(root)] == [str(proj_a.resolve())]
    weird = str(tmp_path / "bad-\udcff-dir")
    store.add_project(root, weird)
    assert weird in [r.path for r in store.load_projects(root)]

    # Corrupt project metadata is skipped with a warning and refuses overwrite.
    corrupt_dir = root / store.project_id(proj_b)
    corrupt_dir.mkdir()
    (corrupt_dir / "project.json").write_text("{broken json", encoding="utf-8")
    warnings: list[str] = []
    loaded = store.load_projects(root, warnings=warnings)
    assert {r.path for r in loaded} == {str(proj_a.resolve()), weird}
    assert any(corrupt_dir.name in warning for warning in warnings)
    with pytest.raises(ValueError, match="Could not read project metadata"):
        store.add_project(root, proj_b)

    # 2. Engine API: save creates the project + session in one store, remove clears both.
    data = tmp_path / "engine-data"
    async with Engine(data) as engine:
        s_a = engine.create_session(proj_a)
        engine.save_session(s_a, metadata={"title": "A"})
        assert [p.path for p in engine.projects()] == [str(proj_a.resolve())]
        assert engine.projects()[0].exists is True
        projects_root = data / "projects"
        assert store.record_path(projects_root, proj_a, s_a.session_id).is_file()
        project_meta = json.loads(
            store.project_meta_path(projects_root, proj_a).read_text(encoding="utf-8")
        )
        assert [entry["id"] for entry in project_meta["sessions"]] == [s_a.session_id]
        await s_a.close()
        engine.remove_project(proj_a)
        assert engine.projects() == ()
        assert engine.restore_sessions().sessions == ()
        assert not store.project_dir(projects_root, proj_a).exists()

    # 3. Failed _open_session never registers the workspace (#78).
    async with Engine(data) as engine:
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()

            def boom_create(_ws):
                raise RuntimeError("cannot open")

            monkeypatch.setattr(engine, "create_session", boom_create)
            await host._activate_workspace(proj_b)
            assert engine.projects() == ()
        finally:
            await host._shutdown()


class FakeReplyLLM:
    def __init__(self, text: str) -> None:
        self._text = text
        self.configured = True
        self.model = "m"
        self.name = "c"

    async def chat(self, *_args, **_kwargs):
        return (
            {"role": "assistant", "content": self._text},
            {"prompt_tokens": 10, "completion_tokens": 5},
            "stop",
        )

    async def close(self) -> None:
        return None


async def test_close_interception_armed_only_after_window_handler(tmp_path: Path) -> None:
    """Issue #167: prevent_close is not set until window.on_event is installed."""
    from on_desktop.controller import configure_window

    class OrderWindow(FakeWindow):
        def __init__(self) -> None:
            super().__init__()
            self.on_event = None
            self._prevent_close = False
            self.armed_after_handler = False

        @property
        def prevent_close(self) -> bool:
            return self._prevent_close

        @prevent_close.setter
        def prevent_close(self, value: bool) -> None:
            if value:
                assert callable(self.on_event)
                self.armed_after_handler = True
            self._prevent_close = value

    page = FakePage()
    page.window = OrderWindow()  # type: ignore[assignment]
    configure_window(page, DesktopConfig())  # type: ignore[arg-type]
    assert page.window.prevent_close is False
    assert page.window.armed_after_handler is False

    async with Engine() as engine:
        host = DesktopController(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            tmp_path / "desktop.json",
            persist=False,
        )
        try:
            await host.mount()
            assert callable(page.window.on_event)
            assert page.window.prevent_close is True
            assert page.window.armed_after_handler is True
        finally:
            await host._shutdown()


async def test_failed_startup_clears_prevent_close_and_shuts_down(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #167: startup failure leaves a closable window and a released engine."""
    from on_desktop import bootstrap as app_module

    captured: dict[str, Any] = {}

    def fake_run(main_fn: Any, *, before_main: Any = None) -> None:
        captured["app_main"] = main_fn
        captured["before_main"] = before_main

    monkeypatch.setattr(app_module.ft, "run", fake_run)
    engine = Engine()
    desktop_path = tmp_path / "desktop.json"
    desktop_config = DesktopConfig()
    monkeypatch.setattr(
        app_module,
        "_prepare_runtime",
        lambda: (engine, desktop_path, desktop_config),
    )

    async def fail_after_arming(page: Any, *_args: object) -> None:
        # Simulate an initialization failure after the close handler was armed.
        page.window.prevent_close = True
        raise RuntimeError("startup exploded")

    monkeypatch.setattr(app_module, "_startup", fail_after_arming)
    app_module.main()
    page = FakePage()
    with pytest.raises(RuntimeError, match="startup exploded"):
        await captured["app_main"](page)
    assert page.window.prevent_close is False
    assert page.window.destroyed is True
    assert engine.status().state == contracts.EngineState.TERMINATED


async def test_app_runtime_reuses_single_engine_until_terminated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from on_desktop import bootstrap as app_module

    monkeypatch.setattr(app_module, "_runtime_engine", None)
    first, first_path, _ = app_module._prepare_runtime()
    second, second_path, _ = app_module._prepare_runtime()
    assert second is first
    assert second_path == first_path

    await first.shutdown()
    replacement, _, _ = app_module._prepare_runtime()
    assert replacement is not first
    assert replacement.status().state == contracts.EngineState.CREATED
    await replacement.shutdown()


async def test_new_page_startup_releases_previous_host_and_restores_sessions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second page registration must not reuse sessions started by the old page."""
    from on_desktop import bootstrap as app_module
    from on_desktop.state.transcript import Transcript
    from on_desktop.state.transcript_codec import encode_transcript

    class _RenderPage(FakePage):
        def __init__(self) -> None:
            super().__init__()
            self.rendered_hosts: list[object] = []

        def render(self, *_args: object, **kwargs: object) -> None:
            self.rendered_hosts.append(kwargs.get("controller"))

    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    engine = Engine(data)
    await engine.start()
    session = engine.create_session(ws)
    engine.save_session(
        session,
        {
            "title": "Persisted",
            "last_active_at": 1.0,
            "transcript": encode_transcript(Transcript(items=[])),
        },
    )
    session_id = session.session_id
    await session.close()

    captured: dict[str, Any] = {}

    def fake_run(main_fn: Any, *, before_main: Any = None) -> None:
        captured["app_main"] = main_fn

    monkeypatch.setattr(app_module.ft, "run", fake_run)
    monkeypatch.setattr(app_module, "_runtime_engine", engine)
    monkeypatch.setattr(app_module, "_runtime_host", None)
    monkeypatch.setattr(
        app_module,
        "_prepare_runtime",
        lambda: (engine, data / "desktop.json", DesktopConfig()),
    )
    app_module.main()

    page1 = _RenderPage()
    await captured["app_main"](page1)
    host1 = app_module._runtime_host
    assert host1 is not None
    assert session_id in host1._entries

    page2 = _RenderPage()
    await captured["app_main"](page2)
    host2 = app_module._runtime_host
    assert host2 is not None
    assert host2 is not host1
    assert page2.rendered_hosts == [host2]
    assert session_id in host2._entries
    assert not any("already started" in warning for warning in host2._startup_warnings)
    assert app_module._runtime_engine is host2.engine
    await host2.shutdown()
    app_module._runtime_host = None


async def test_remove_active_project_lands_on_unassociated_new_conversation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #49: removing the active project clears active instead of opening another."""
    from on_desktop.state.transcript import Transcript

    data = tmp_path / "data"
    ws_a = tmp_path / "project_a"
    ws_b = tmp_path / "project_b"
    ws_a.mkdir()
    ws_b.mkdir()
    desktop_path = data / "desktop.json"

    async with Engine(data) as engine:
        engine.add_project(ws_a)
        engine.add_project(ws_b)
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            desktop_path,
        )
        transcripts: list[Transcript] = [host.state.transcript]

        def on_transcript_change(sender: object, field: str | None) -> None:
            transcripts.append(host.state.transcript)

        host.subscribe(on_transcript_change)
        try:
            await host.mount()
            assert await host._open_session(ws_a)
            removed_active = host._active_id
            assert removed_active

            created: list[Path] = []
            original_create = engine.create_session

            def record_create(workspace, *args, **kwargs):
                created.append(Path(workspace))
                return original_create(workspace, *args, **kwargs)

            monkeypatch.setattr(engine, "create_session", record_create)
            await host.remove_project(ws_a)

            assert created == []
            assert host._active_id == ""
            assert removed_active not in host._entries
            assert host._entries == {}
            assert transcripts[-1].items == []
            assert [p.path for p in engine.projects()] == [str(ws_b.resolve())]
            snap = host._snapshot()
            assert snap.conversation.workspace_path == ""
            assert snap.conversation.workspace_name == ""
            assert snap.conversation.is_draft is True
        finally:
            await host._shutdown()


async def test_open_session_stops_when_closing_during_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #50: _open_session aborts after await when the window closes."""
    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    async with Engine(data) as engine:
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()

            async def start_then_close(_entry: object) -> None:
                host._closing = True

            monkeypatch.setattr(host.sessions, "start_session", start_then_close)
            assert await host._open_session(ws) is False
            assert host._startup_warnings == []
        finally:
            host._closing = False
            await host._shutdown()


async def test_new_chat_and_activate_workspace_stop_when_closing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #50: post-open engine writes are skipped when closing."""
    from types import SimpleNamespace

    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    async with Engine(data) as engine:
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()
            calls: list[str] = []

            async def open_and_close(_workspace: Path) -> bool:
                calls.append("open")
                host._closing = True
                return True

            def record_add_project(path: Path) -> SimpleNamespace:
                calls.append("add_project")
                return SimpleNamespace(path=str(Path(path).resolve()))

            monkeypatch.setattr(host.workspace, "open_session", open_and_close)
            monkeypatch.setattr(engine, "add_project", record_add_project)
            await host.new_chat(ws)
            assert calls == ["open"]

            calls.clear()
            host._closing = False
            await host._activate_workspace(ws)
            assert calls == ["open"]
        finally:
            host._closing = False
            await host._shutdown()


async def test_new_chat_none_stops_after_discard_drafts_when_closing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #50: new_chat(None) does not clear active state after closing."""
    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    async with Engine(data) as engine:
        engine.add_project(ws)
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()
            host._active_id = "sentinel"

            async def discard_then_close(*, keep: str = "") -> None:
                host._closing = True

            monkeypatch.setattr(host.workspace, "discard_drafts", discard_then_close)
            await host.new_chat(None)
            assert host._active_id == "sentinel"
        finally:
            host._closing = False
            await host._shutdown()


async def test_remove_project_stops_when_closing_after_await(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #50: remove_project does not delete records once closing starts."""
    data = tmp_path / "data"
    ws_a = tmp_path / "project_a"
    ws_b = tmp_path / "project_b"
    ws_a.mkdir()
    ws_b.mkdir()
    async with Engine(data) as engine:
        engine.add_project(ws_a)
        engine.add_project(ws_b)
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()
            assert await host._open_session(ws_a)
            sid = host._active_id
            remove_calls: list[str] = []
            monkeypatch.setattr(
                engine,
                "remove_project",
                lambda *_a, **_k: remove_calls.append("remove_project"),
            )

            async def close_then_close(_session: object) -> None:
                host._closing = True

            monkeypatch.setattr(host.sessions, "close_quietly", close_then_close)
            await host.remove_project(ws_a)
            assert host._active_id == ""
            assert remove_calls == []
            assert sid in host._entries
        finally:
            host._closing = False
            await host._shutdown()


async def test_remove_session_entry_stops_when_closing_during_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #50: session deletion stops before removing records when closing."""
    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    async with Engine(data) as engine:
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()
            assert await host._open_session(ws)
            sid = host._active_id
            entry = host._entries[sid]
            entry.persisted = True
            host._active_id = ""
            delete_calls: list[str] = []
            monkeypatch.setattr(
                engine, "delete_session", lambda session_id: delete_calls.append(session_id)
            )
            original_close = entry.session.close

            async def close_then_close() -> None:
                host._closing = True

            monkeypatch.setattr(entry.session, "close", close_then_close)
            await host._remove_session_entry(sid, entry)
            assert sid in host._entries
            assert delete_calls == []
            monkeypatch.setattr(entry.session, "close", original_close)
        finally:
            host._closing = False
            await host._shutdown()


async def test_compact_current_stops_after_await_when_closing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #50: compaction does not push notes or save after closing."""
    from on_desktop.state.transcript import Transcript

    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    async with Engine(data) as engine:
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()
            assert await host._open_session(ws)
            entry = host.active
            entry.draft = False
            entry.persisted = False
            saved: list[str] = []
            monkeypatch.setattr(
                engine, "save_session", lambda *_a, **_k: saved.append("save")
            )
            transcripts: list[Transcript] = [host.state.transcript]

            def on_compact_store_change(sender: object, field: str | None) -> None:
                transcripts.append(host.state.transcript)

            host.subscribe(on_compact_store_change)

            async def compact_then_close() -> object:
                host._closing = True
                raise RuntimeError("Engine is terminated")

            monkeypatch.setattr(entry.session, "compact", compact_then_close)
            await host.compact_current()
            assert saved == []
            texts = [getattr(item, "text", "") for item in transcripts[-1].items]
            assert not any("Context compaction failed" in text for text in texts)
        finally:
            host._closing = False
            await host._shutdown()


async def test_install_sandbox_returns_closed_status_when_closing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #50: install_sandbox reports a closed status after await on close."""
    data = tmp_path / "data"
    async with Engine(data) as engine:
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()

            async def install_then_close(*, on_progress: object = None) -> object:
                host._closing = True
                return contracts.SandboxStatusOutput(enabled=True, backend="mxc")

            monkeypatch.setattr(engine, "install_shell_sandbox", install_then_close)
            result = await host.install_sandbox()
            assert result == ("Window is closing", True)
            assert host._sandbox_installing is False

            async def install_close_error(*, on_progress: object = None) -> object:
                host._closing = True
                raise RuntimeError("Engine is terminated")

            monkeypatch.setattr(engine, "install_shell_sandbox", install_close_error)
            assert await host.install_sandbox() == ("Window is closing", True)
        finally:
            host._closing = False
            await host._shutdown()


async def test_mcp_action_returns_closed_status_when_closing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #50: MCP settings actions skip refresh and return closed status."""
    data = tmp_path / "data"
    async with Engine(data) as engine:
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()
            refreshes: list[int] = []
            monkeypatch.setattr(host, "_refresh", lambda: refreshes.append(1))

            async def action_then_close() -> tuple[str, ...]:
                host._closing = True
                return ()

            result = await host._run_mcp_action(action_then_close, "Saved")
            assert result == ("MCP is not available", True)
            assert refreshes == []

            async def action_close_raise() -> tuple[str, ...]:
                host._closing = True
                raise RuntimeError("Engine is terminated")

            result = await host._run_mcp_action(action_close_raise, "Saved")
            assert result == ("MCP is not available", True)
            assert refreshes == []
        finally:
            host._closing = False
            await host._shutdown()




async def test_dismissing_modal_dialogs_never_pops_underlying_dialog(tmp_path: Path) -> None:
    """Issue #76: on_dismiss resolves state only; it must not call pop_dialog()."""
    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    page = FakePage()

    async with Engine(data) as engine:
        host = DesktopController(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()
            assert await host._open_session(ws)

            # Approval dialog: dismiss denies without popping the stack.
            confirm = asyncio.create_task(
                host.confirm_tool(host.active, "shell", {"command": "ls"})
            )
            await asyncio.sleep(0.02)
            page.dialogs[-1].on_dismiss(None)  # type: ignore[attr-defined]
            assert await asyncio.wait_for(confirm, timeout=1.0) == contracts.ConfirmDecision.DENY
            assert page.popped == 0
            assert host.active.activity_waiting is False

            # ask_user dialog: dismiss resolves the timeout default without popping.
            ask = asyncio.create_task(
                host.ask_user(
                    host.active,
                    contracts.AskUserRequest(question="Proceed?", default_if_no_answer="skip"),
                )
            )
            await asyncio.sleep(0.02)
            page.dialogs[-1].on_dismiss(None)  # type: ignore[attr-defined]
            response = await asyncio.wait_for(ask, timeout=1.0)
            assert response.answer == "skip"
            assert response.selected_option is None
            assert response.timed_out is True
            assert page.popped == 0

            # Workspace confirmation: dismiss cancels without popping.
            confirm_ws = asyncio.create_task(host._confirm_workspace_access(ws))
            await asyncio.sleep(0.02)
            page.dialogs[-1].on_dismiss(None)  # type: ignore[attr-defined]
            assert await asyncio.wait_for(confirm_ws, timeout=1.0) is False
            assert page.popped == 0

            # Remove-project and new-project dialogs: dismiss closes state only.
            host._entries[host._active_id].draft = False
            host.request_remove_project(ws)
            page.dialogs[-1].on_dismiss(None)  # type: ignore[attr-defined]
            assert page.popped == 0
            assert host._active_id in host._entries

            host.open_new_project_dialog()
            page.dialogs[-1].on_dismiss(None)  # type: ignore[attr-defined]
            assert page.popped == 0
        finally:
            await host._shutdown()


async def test_request_open_link_confirms_before_opening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #166: no Markdown link reaches the OS without confirmation."""
    import on_desktop.controller.dialog_controller as host_module

    opened: list[str] = []
    monkeypatch.setattr(host_module, "_open_target", opened.append)
    data = tmp_path / "data"
    page = FakePage()

    async with Engine(data) as engine:
        host = DesktopController(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()

            host.request_open_link("file:///tmp/note.txt")
            assert len(page.dialogs) == 1
            assert opened == []
            page.dialogs[-1].actions[0].on_click(None)  # type: ignore[attr-defined]
            assert page.popped == 1
            assert opened == []

            host.request_open_link("https://example.com/docs")
            assert len(page.dialogs) == 2
            page.dialogs[-1].actions[1].on_click(None)  # type: ignore[attr-defined]
            assert page.popped == 2
            assert opened == ["https://example.com/docs"]

            # Dismissing the modal closes only its state; it never opens or pops.
            host.request_open_link("smb://host/share")
            assert len(page.dialogs) == 3
            page.dialogs[-1].on_dismiss(None)  # type: ignore[attr-defined]
            assert page.popped == 2
            assert opened == ["https://example.com/docs"]

            host.request_open_link("   ")
            assert len(page.dialogs) == 3

            host._closing = True
            host.request_open_link("https://example.com/ignored")
            assert len(page.dialogs) == 3
        finally:
            host._closing = False
            await host._shutdown()


def test_connection_dialog_dismiss_does_not_call_close_handler() -> None:
    """Issue #76: dismissing the connection editor does not invoke on_close/pop."""
    from on_desktop.ui.settings.connections import build_connection_dialog
    from on_desktop.ui.theme import build_palette

    closed: list[int] = []
    dialog = build_connection_dialog(
        build_palette("light"),
        presets=(
            contracts.ProviderPresetOutput(
                provider="custom",
                provider_label="Custom",
                base_url="",
                model_hint="",
            ),
        ),
        default_provider="custom",
        on_save=lambda _conn, _old, _default: ("Saved", False),
        on_close=lambda: closed.append(1),
    )
    dialog.on_dismiss(None)
    assert closed == []


async def test_model_picker_dismiss_does_not_pop_dialog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #76: dismissing the model picker does not call pop_dialog()."""
    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    page = FakePage()

    async with Engine(data) as engine:
        engine.save_connection(
            contracts.ConnectionInput(
                name="Custom",
                provider="custom",
                base_url="https://example.com/v1",
                api_key="k",
                default_model="m",
            )
        )

        async def fake_list_models(*_args: object, **_kwargs: object):
            return ()

        monkeypatch.setattr(engine, "list_models", fake_list_models)
        host = DesktopController(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()
            assert await host._open_session(ws)
            host.open_model_picker()
            await asyncio.sleep(0.02)
            assert len(page.dialogs) == 1
            page.dialogs[0].on_dismiss(None)  # type: ignore[attr-defined]
            assert page.popped == 0
        finally:
            await host._shutdown()


async def test_concurrent_remove_session_entry_is_idempotent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #42: concurrent removal closes once and deletes one record."""
    from on_desktop.controller.session_registry import SessionPhase

    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    async with Engine(data) as engine:
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()
            assert await host._open_session(ws)
            sid = host._active_id
            entry = host._entries[sid]
            entry.persisted = True
            host._active_id = ""

            started = asyncio.Event()
            gate = asyncio.Event()
            close_calls = 0
            original_close = entry.session.close

            async def slow_close() -> None:
                nonlocal close_calls
                close_calls += 1
                started.set()
                await gate.wait()
                await original_close()

            monkeypatch.setattr(entry.session, "close", slow_close)
            delete_calls: list[str] = []
            monkeypatch.setattr(
                engine,
                "delete_session",
                lambda session_id: delete_calls.append(session_id),
            )

            first = asyncio.create_task(host._remove_session_entry(sid, entry))
            await started.wait()
            assert entry.phase is SessionPhase.CLOSING
            await host._remove_session_entry(sid, entry)
            assert sid in host._entries
            gate.set()
            await first

            assert close_calls == 1
            assert delete_calls == [sid]
            assert sid not in host._entries
            assert entry.phase is SessionPhase.CLOSED
        finally:
            await host._shutdown()


async def test_submitted_draft_promotes_before_turn_started(
    tmp_path: Path,
) -> None:
    """Issue #44: a submitted draft cannot be discarded before TurnStarted."""
    from types import SimpleNamespace

    from on_desktop.controller.session_registry import SessionPhase

    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    async with Engine(data) as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()
            assert await host._open_session(ws)
            entry = host.active
            assert entry.phase is SessionPhase.DRAFT
            entry.session._session_orchestrator.llm_client = FakeReplyLLM("hello back")  # noqa: SLF001
            host.composer_input = SimpleNamespace(value="first message")  # type: ignore[assignment]

            host.submit_current()

            # Promotion is synchronous with Session.submit before the queue drain runs.
            assert entry.phase is SessionPhase.OPEN
            assert entry.draft is False
            await host._discard_drafts()
            assert entry.id in host._entries
        finally:
            await host._shutdown()


async def test_remove_project_blocks_while_live_work_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #45: request/remove project reject busy sessions and background tasks."""
    from dataclasses import replace

    from on_desktop.state.transcript import NoteItem

    ws = tmp_path / "project"
    ws.mkdir()
    data = tmp_path / "data"
    async with Engine(data) as engine:
        engine.add_project(ws)
        host = DesktopController(
            FakePage(),  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            data / "desktop.json",
        )
        try:
            await host.mount()
            assert await host._open_session(ws)
            entry = host.active
            entry.draft = False
            real_snapshot = entry.session.snapshot

            def snapshot_with_task():
                return replace(
                    real_snapshot(),
                    tasks=(
                        contracts.TaskOutput(
                            id="t1",
                            kind="shell",
                            label="sleep 60",
                            started_at=0.0,
                        ),
                    ),
                )

            monkeypatch.setattr(entry.session, "snapshot", snapshot_with_task)

            host.request_remove_project(ws)
            assert host.page.dialogs == []  # type: ignore[attr-defined]
            notes = [
                item.text
                for item in entry.transcript.items
                if isinstance(item, NoteItem)
            ]
            assert any("background tasks" in note for note in notes)

            await host.remove_project(ws)
            assert entry.id in host._entries
            assert entry.session.status().state == "started"

            monkeypatch.setattr(entry.session, "snapshot", real_snapshot)
            await host.remove_project(ws)
            assert entry.id not in host._entries
            assert engine.projects() == ()
        finally:
            await host._shutdown()


async def test_session_registry_phase_transitions(tmp_path: Path) -> None:
    """Session phases are a one-owner state machine, not independent booleans."""
    from on_desktop.controller.session_registry import SessionEntry, SessionPhase, SessionRegistry
    from on_desktop.state.transcript import Transcript

    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    async with Engine(data) as engine:
        session = engine.create_session(ws)
        entry = SessionEntry(session=session, transcript=Transcript([]), phase=SessionPhase.DRAFT)
        assert entry.draft is True
        assert entry.is_discardable_draft() is True

        entry.promote()
        assert entry.phase is SessionPhase.OPEN
        assert entry.draft is False
        assert entry.is_discardable_draft() is False

        assert entry.begin_close() is True
        assert entry.phase is SessionPhase.CLOSING
        assert entry.begin_close() is False
        entry.abort_close()
        assert entry.phase is SessionPhase.OPEN
        assert entry.begin_close() is True
        entry.mark_closed()
        assert entry.phase is SessionPhase.CLOSED

        registry = SessionRegistry()
        draft = SessionEntry(session=session, transcript=Transcript([]), phase=SessionPhase.DRAFT)
        registry.register(draft)
        registry.set_active_id(draft.id)
        assert registry.active is draft
        assert registry.discard_draft(draft) is True
        assert registry.active is None
        assert registry.entries == {}
        await session.close()


async def test_apply_theme_skips_window_bgcolor_on_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows keeps native titlebar chrome intact by leaving window.bgcolor unset."""
    from on_desktop.controller import desktop_controller as dc_module

    async with Engine(tmp_path / "data") as engine:
        win_page = FakePage()
        monkeypatch.setattr(dc_module.sys, "platform", "win32")
        win_host = DesktopController(
            win_page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            tmp_path / "desktop-win.json",
            persist=False,
        )
        try:
            win_host._apply_theme_properties()
            assert win_page.bgcolor == win_host._runtime.palette().sidebar
            assert win_page.window.bgcolor is None
        finally:
            await win_host._shutdown()

    async with Engine(tmp_path / "data-mac") as engine:
        mac_page = FakePage()
        monkeypatch.setattr(dc_module.sys, "platform", "darwin")
        mac_host = DesktopController(
            mac_page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            tmp_path / "desktop-mac.json",
            persist=False,
        )
        try:
            mac_host._apply_theme_properties()
            assert mac_page.bgcolor == mac_host._runtime.palette().sidebar
            assert mac_page.window.bgcolor == mac_host._runtime.palette().sidebar
        finally:
            await mac_host._shutdown()


def test_configure_window_clamps_to_work_area(monkeypatch: pytest.MonkeyPatch) -> None:
    """Initial window size stays comfortably inside the display work area."""
    from on_desktop.controller import window as window_module

    # 1440p @ 150% DPI scaling: 1706x912 logical work area; saved height 1000
    # must be clamped below full work-area height so it does not fill the screen.
    monkeypatch.setattr(window_module, "_work_area_size", lambda: (1706, 912))
    page = FakePage()
    window_module.configure_window(
        page,  # type: ignore[arg-type]
        DesktopConfig(window_width=1200, window_height=1000),
    )
    assert page.window.width == 1200  # type: ignore[attr-defined]
    assert page.window.height == int(912 * window_module._MAX_WORK_AREA_RATIO)  # type: ignore[attr-defined]
    assert page.window.min_width == 960  # type: ignore[attr-defined]
    assert page.window.min_height == 640  # type: ignore[attr-defined]

    # A smaller user-chosen size is preserved as-is.
    window_module.configure_window(
        page,  # type: ignore[arg-type]
        DesktopConfig(window_width=1080, window_height=700),
    )
    assert page.window.width == 1080  # type: ignore[attr-defined]
    assert page.window.height == 700  # type: ignore[attr-defined]

    # Small screen (e.g. 1080p @ 150%): min_height still respected within work area.
    monkeypatch.setattr(window_module, "_work_area_size", lambda: (1280, 672))
    window_module.configure_window(page, DesktopConfig())  # type: ignore[arg-type]
    assert page.window.width == int(1280 * window_module._MAX_WORK_AREA_RATIO)  # type: ignore[attr-defined]
    assert page.window.height == 640  # type: ignore[attr-defined]


async def test_resize_save_ignores_maximized_and_minimized_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Maximizing or minimizing must not overwrite the saved normal window size."""
    from on_desktop.controller import desktop_controller as dc_module

    monkeypatch.setattr(dc_module, "_RESIZE_DEBOUNCE_SECONDS", 0.01)
    async with Engine(tmp_path / "data") as engine:
        page = FakePage()
        desktop_path = tmp_path / "desktop.json"
        host = DesktopController(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(window_width=1100, window_height=720),
            desktop_path,
            persist=True,
        )
        try:
            page.window.width = 1706  # type: ignore[attr-defined]
            page.window.height = 912  # type: ignore[attr-defined]
            page.window.maximized = True  # type: ignore[attr-defined]
            host._schedule_window_size_save()
            await asyncio.sleep(0.05)
            assert host.desktop_config.window_width == 1100
            assert host.desktop_config.window_height == 720

            page.window.maximized = False  # type: ignore[attr-defined]
            page.window.minimized = True  # type: ignore[attr-defined]
            host._schedule_window_size_save()
            await asyncio.sleep(0.05)
            assert host.desktop_config.window_height == 720
        finally:
            await host._shutdown()
