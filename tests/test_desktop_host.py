"""Focused DesktopHost and transcript codec tests (no TUI dependency)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("flet")

import flet as ft  # noqa: E402

from on_core import Engine, events, views  # noqa: E402
from on_desktop.config import DesktopConfig  # noqa: E402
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
                host.confirm_tool(host.active, "shell", {"command": "ls"})
            )
            t_ask = asyncio.create_task(
                host.ask_user(host.active, views.AskUserRequest(question="Continue?"))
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


def test_build_connection_dialog_preserves_custom_base_url_on_edit() -> None:
    from on_desktop.ui.connections import build_connection_dialog
    from on_desktop.ui.theme import build_palette

    saved: list[tuple[dict[str, object], str | None, bool]] = []
    closed_count = 0
    presets = (
        views.ProviderPresetOutput(
            provider="openai",
            provider_label="OpenAI",
            base_url="https://api.openai.com/v1",
            model_hint="",
        ),
        views.ProviderPresetOutput(
            provider="deepseek",
            provider_label="DeepSeek",
            base_url="https://api.deepseek.com",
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
    )

    def on_save(conn: dict[str, object], existing_name: str | None, is_default: bool):
        saved.append((conn, existing_name, is_default))
        return "Saved", False

    def on_close() -> None:
        nonlocal closed_count
        closed_count += 1

    dialog = build_connection_dialog(
        build_palette("light"),
        presets=presets,
        existing=existing,
        on_save=on_save,
        on_close=on_close,
    )
    col = dialog.content.content.controls  # type: ignore[attr-defined]
    name_field = col[2].controls[1]
    base_field = col[3].controls[1]
    save_btn = col[7].controls[1].controls[1]
    tabs = col[1].content.content.controls

    # The saved custom endpoint is shown (read-only) instead of the preset default.
    assert base_field.value == "https://eu.api.openai.com/v1"
    assert base_field.read_only is True

    # Explicitly switching providers picks their preset URL; returning restores the saved one.
    tabs[1].on_click(None)
    assert base_field.value == "https://api.deepseek.com"
    tabs = col[1].content.content.controls
    tabs[0].on_click(None)
    assert base_field.value == "https://eu.api.openai.com/v1"

    # Editing another field keeps the original endpoint.
    name_field.value = "EU OpenAI renamed"
    save_btn.on_click(None)
    assert closed_count == 1
    assert saved == [
        (
            {
                "name": "EU OpenAI renamed",
                "provider": "openai",
                "base_url": "https://eu.api.openai.com/v1",
                "api_key": "",
            },
            "EU OpenAI",
            True,
        )
    ]

    # New preset connections still submit the preset base URL.
    new_saved: list[dict[str, object]] = []
    new_dialog = build_connection_dialog(
        build_palette("light"),
        presets=presets,
        default_provider="openai",
        on_save=lambda conn, _existing, _default: (
            new_saved.append(conn),
            ("Saved", False),
        )[1],
        on_close=lambda: None,
    )
    new_col = new_dialog.content.content.controls  # type: ignore[attr-defined]
    new_name_field = new_col[2].controls[1]
    new_save_btn = new_col[7].controls[1].controls[1]
    new_name_field.value = "Fresh"
    new_save_btn.on_click(None)
    assert new_saved == [
        {
            "name": "Fresh",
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


@pytest.mark.parametrize("draft", ["/", "See @"])
async def test_open_settings_dismisses_chat_autocomplete(tmp_path: Path, draft: str) -> None:
    (tmp_path / "note.txt").touch()
    page = FakePage()
    async with Engine() as engine:
        host = DesktopHost(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            tmp_path / "desktop.json",
            fallback_workspace=tmp_path,
        )
        try:
            await host.mount()
            await host._open_session(tmp_path)
            other = ft.Text("unrelated overlay")
            page.overlay.append(other)
            host.on_composer_change(draft)
            assert host._suggestions is not None
            value = host._suggestions.items[0].value
            assert host._dropdown in page.overlay

            host.open_settings()
            assert page.overlay == [other]
            assert not host._snapshot().suggestions_open

            # Late composer events and arrow keys must not bring back the overlay.
            host.on_composer_change("@")
            page.on_keyboard_event(
                ft.KeyboardEvent("key", page, "Arrow Down", False, False, False, False)
            )
            host.pick_suggestion(value)
            assert page.overlay == [other]
            assert host._page == "settings"
            assert host._composer_text == draft

            host.close_page()
            host.on_composer_change(draft)
            assert host._dropdown in page.overlay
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
