"""End-to-end turn execution, streaming events, prompt-cache notice, and compaction tests."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from pathlib import Path

import pytest
from conftest import FakeLLM

from on_core import Engine, contracts, events
from on_core._internal.actions.tools import PRIMARY_TOOLS, SUBAGENT_TOOLS
from on_core._internal.input.messages import (
    new_messages,
    record_usage,
    summarize_messages,
    usage,
)
from on_core._internal.input.tool_schemas import (
    PRIMARY_TOOL_SCHEMA_TOKENS,
    PRIMARY_TOOL_SCHEMAS,
    SUBAGENT_TOOL_SCHEMA_TOKENS,
    SUBAGENT_TOOL_SCHEMAS,
    build_tool_schemas,
)
from on_core._internal.state.checklist import ChecklistItemInternal


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
async def test_stop_hook_receives_truncated_answer(tmp_path: Path, finish_reason: str) -> None:
    fake = FakeLLM([({"role": "assistant", "content": "Partial reply"}, None, finish_reason)])
    seen: list[events.HookEvent] = []

    async with Engine() as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        engine.add_hook("stop", seen.append)
        session = engine.create_session(tmp_path)
        session._session_orchestrator.llm_client = fake
        await session.start()
        try:
            answer = await session.submit("question")
        finally:
            await session.close()

    assert answer.startswith("Partial reply\n\n(")
    assert len(seen) == 1
    assert isinstance(seen[0], events.StopHookEvent)
    assert seen[0].answer == answer


async def test_turn_emits_typed_events_and_deep_copies_tool_args(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    target = ws / "note.txt"
    target.write_text("hello world\n", encoding="utf-8")

    fake = FakeLLM(
        [
            (
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Let me read the file.",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "read",
                                "arguments": json.dumps({"path": str(target)}),
                            },
                        }
                    ],
                },
                {"prompt_tokens": 100, "completion_tokens": 20, "cached_tokens": 50},
                "tool_calls",
            ),
            (
                {"role": "assistant", "content": "The file says hello world."},
                {"prompt_tokens": 140, "completion_tokens": 10, "cached_tokens": 100},
                "stop",
            ),
        ]
    )

    seen: list[events.SessionEvent] = []
    hook_args_mutated = False

    def mutating_hook(event: events.HookEvent) -> None:
        nonlocal hook_args_mutated
        if isinstance(event, events.PreToolUseHookEvent):
            event.args["path"] = "MUTATED"
            hook_args_mutated = True

    def on_event(event: events.SessionEvent) -> None:
        if isinstance(event, events.ToolCallSessionEvent):
            event.args["injected"] = True
        seen.append(event)

    async with Engine() as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        engine.add_hook("pre_tool_use", mutating_hook)
        session = engine.create_session(ws)
        session._session_orchestrator.llm_client = fake
        await session.start(on_event=on_event)
        try:
            answer = await session.submit("Read note.txt")
        finally:
            await session.close()

    assert answer == "The file says hello world."
    assert hook_args_mutated is True
    assert isinstance(seen[0], events.TurnStartedSessionEvent)
    assert isinstance(seen[-1], events.TurnFinishedSessionEvent)
    assert seen[-1].error is None
    assert seen[-1].cancelled is False
    assert any(isinstance(e, events.ThinkingDeltaSessionEvent) for e in seen)
    assert any(isinstance(e, events.ToolStreamSessionEvent) for e in seen)
    assert any(isinstance(e, events.TextDeltaSessionEvent) for e in seen)

    tool_call_event = next(e for e in seen if isinstance(e, events.ToolCallSessionEvent))
    assert tool_call_event.name == "read"
    tool_result = next(e for e in seen if isinstance(e, events.ToolResultSessionEvent))
    assert "hello world" in tool_result.result

    usage_events = [e for e in seen if isinstance(e, events.UsageUpdatedSessionEvent)]
    assert usage_events
    assert isinstance(usage_events[-1].usage, contracts.ContextUsageOutput)
    assert usage_events[-1].usage.total_cached_tokens == 150


@pytest.mark.parametrize("call_id", [None, "", "shared"])
async def test_parallel_reads_correlate_results_in_completion_order(
    tmp_path: Path, call_id: str | None
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    first = ws / "a.txt"
    first.write_text("alpha", encoding="utf-8")
    (ws / "b.txt").write_text("beta", encoding="utf-8")

    fake = FakeLLM(
        [
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "read",
                                "arguments": json.dumps({"path": str(first)}),
                            },
                        },
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "read",
                                "arguments": json.dumps({"path": str(ws / "b.txt")}),
                            },
                        },
                    ],
                },
                {"prompt_tokens": 50, "completion_tokens": 10},
                "tool_calls",
            ),
            (
                {"role": "assistant", "content": "read both"},
                {"prompt_tokens": 80, "completion_tokens": 5},
                "stop",
            ),
        ]
    )

    calls: list[events.ToolCallSessionEvent] = []
    tool_results: list[events.ToolResultSessionEvent] = []
    second_finished = asyncio.Event()

    async def hold_first(event: events.HookEvent) -> None:
        if isinstance(event, events.PreToolUseHookEvent) and event.args["path"] == str(first):
            await asyncio.wait_for(second_finished.wait(), timeout=5)

    async with Engine() as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        engine.add_hook("pre_tool_use", hold_first)
        session = engine.create_session(ws)
        session._session_orchestrator.llm_client = fake

        def on_event(e: events.SessionEvent) -> None:
            if isinstance(e, events.ToolCallSessionEvent):
                calls.append(e)
            if isinstance(e, events.ToolResultSessionEvent):
                tool_results.append(e)
                second_finished.set()

        await session.start(on_event=on_event)
        try:
            assert await session.submit("read both") == "read both"
        finally:
            await session.close()

    assert len(calls) == len(tool_results) == 2
    # Events arrive in reverse order, but history retains the model's order and IDs.
    assert "beta" in tool_results[0].result
    assert "alpha" in tool_results[1].result
    assert [e.tool_call_id for e in calls + tool_results] == [call_id] * 4
    ids = [e.correlation_id for e in calls]
    assert all(ids) and len(set(ids)) == 2
    assert [e.correlation_id for e in tool_results] == ids[::-1]
    tool_messages = [m for m in fake.requests[1] if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == [call_id, call_id]
    assert "alpha" in tool_messages[0]["content"]
    assert "beta" in tool_messages[1]["content"]


def test_read_only_tools_are_parallel_while_mutating_tools_stay_serial() -> None:
    from on_core._internal.actions.tools import ToolMode

    tools = {tool.name: tool for tool in PRIMARY_TOOLS}
    parallel = {
        "read",
        "glob",
        "grep",
        "skill",
        "mcp_list",
        "web_search",
        "web_fetch",
        "memory_search",
    }
    serial = {
        "edit",
        "write",
        "checklist",
        "manage_tasks",
        "memory_write",
        "ask_user",
    }
    assert "multi_edit" not in tools
    assert {name for name, tool in tools.items() if tool.modes == (ToolMode.PARALLEL,)} == parallel
    assert {name for name, tool in tools.items() if tool.modes == (ToolMode.SERIAL,)} == serial
    assert tools["shell"].modes == (ToolMode.SERIAL, ToolMode.PARALLEL, ToolMode.BACKGROUND)
    assert tools["mcp_call"].modes == (ToolMode.SERIAL, ToolMode.PARALLEL)
    assert tools["subagent"].modes == (ToolMode.PARALLEL, ToolMode.BACKGROUND)


async def test_read_only_calls_run_concurrently_and_keep_emitted_order(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from on_core._internal.actions.tools.files.read import READ_TOOL
    from on_core._internal.state.constants import PARALLEL_TOOL_MAX

    ws = tmp_path / "ws"
    ws.mkdir()
    names = ("a", "b", "c", "d", "e", "f")
    paths = []
    for name in names:
        path = ws / f"{name}.txt"
        path.write_text(name, encoding="utf-8")
        paths.append(path)

    active = 0
    peak = 0

    async def slow_read(path: str) -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.03)
        finally:
            active -= 1
        return f"read:{Path(path).name}"

    fake = FakeLLM(
        [
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call-{name}",
                            "type": "function",
                            "function": {
                                "name": "read",
                                "arguments": json.dumps({"path": str(path)}),
                            },
                        }
                        for name, path in zip(names, paths)
                    ],
                },
                {"prompt_tokens": 50, "completion_tokens": 10},
                "tool_calls",
            ),
            (
                {"role": "assistant", "content": "read all"},
                {"prompt_tokens": 80, "completion_tokens": 5},
                "stop",
            ),
        ]
    )

    async with Engine() as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        runtime.tools["read"] = replace(READ_TOOL, func=slow_read)
        runtime.llm_client = fake
        await session.start()
        try:
            assert await session.submit("read all") == "read all"
        finally:
            await session.close()

    assert peak == PARALLEL_TOOL_MAX
    tool_contents = [
        m.get("content") for m in fake.requests[1] if m.get("role") == "tool"
    ]
    assert tool_contents == [f"read:{name}.txt" for name in names]


async def test_mutating_tools_stay_serial_when_emitted_together(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from on_core._internal.actions.tools.files.edit import WRITE_TOOL
    from on_core._internal.loop import session_orchestrator, tool_dispatch
    from on_core._internal.primitives.sandbox import SandboxStatus

    active_sb = lambda: SandboxStatus(enabled=True, backend="seatbelt")  # noqa: E731
    monkeypatch.setattr(session_orchestrator, "sandbox_status", active_sb)
    monkeypatch.setattr(tool_dispatch, "sandbox_status", active_sb)

    ws = tmp_path / "ws"
    ws.mkdir()
    names = ("a", "b")
    paths = [ws / f"{name}.txt" for name in names]

    active = 0
    peak = 0

    async def slow_write(path: str, content: str) -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.02)
        finally:
            active -= 1
        return f"wrote:{Path(path).name}:{content}"

    fake = FakeLLM(
        [
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call-{name}",
                            "type": "function",
                            "function": {
                                "name": "write",
                                "arguments": json.dumps(
                                    {"path": str(path), "content": name}
                                ),
                            },
                        }
                        for name, path in zip(names, paths)
                    ],
                },
                {"prompt_tokens": 50, "completion_tokens": 10},
                "tool_calls",
            ),
            (
                {"role": "assistant", "content": "wrote all"},
                {"prompt_tokens": 80, "completion_tokens": 5},
                "stop",
            ),
        ]
    )

    async with Engine() as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        runtime.tools["write"] = replace(WRITE_TOOL, func=slow_write, needs_view=False)
        runtime.llm_client = fake
        await session.start()
        try:
            assert await session.submit("write both") == "wrote all"
        finally:
            await session.close()

    assert peak == 1
    tool_contents = [
        m.get("content") for m in fake.requests[1] if m.get("role") == "tool"
    ]
    assert tool_contents == [f"wrote:{name}.txt:{name}" for name in names]


async def test_shell_parallel_opt_in_runs_concurrently_and_default_stays_serial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from on_core._internal.actions.tools.shell.shell import SHELL_TOOL
    from on_core._internal.loop import session_orchestrator, tool_dispatch
    from on_core._internal.primitives.sandbox import SandboxStatus

    active_sb = lambda: SandboxStatus(enabled=True, backend="seatbelt")  # noqa: E731
    monkeypatch.setattr(session_orchestrator, "sandbox_status", active_sb)
    monkeypatch.setattr(tool_dispatch, "sandbox_status", active_sb)

    ws = tmp_path / "ws"
    ws.mkdir()

    active = 0
    peak = 0

    async def slow_shell(
        command: str,
        timeout: int = 120000,
        mode: str = "serial",
        *,
        view,
    ) -> str:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.03)
        finally:
            active -= 1
        return f"shell:{command}:{mode}"

    def shell_call(call_id: str, command: str, mode: str | None) -> dict[str, object]:
        args: dict[str, object] = {"command": command}
        if mode is not None:
            args["mode"] = mode
        return {
            "id": call_id,
            "type": "function",
            "function": {"name": "shell", "arguments": json.dumps(args)},
        }

    fake = FakeLLM(
        [
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        shell_call("c1", "first", "parallel"),
                        shell_call("c2", "second", "parallel"),
                    ],
                },
                {"prompt_tokens": 50, "completion_tokens": 10},
                "tool_calls",
            ),
            (
                {"role": "assistant", "content": "parallel done"},
                {"prompt_tokens": 80, "completion_tokens": 5},
                "stop",
            ),
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        shell_call("c3", "third", None),
                        shell_call("c4", "fourth", None),
                    ],
                },
                {"prompt_tokens": 50, "completion_tokens": 10},
                "tool_calls",
            ),
            (
                {"role": "assistant", "content": "serial done"},
                {"prompt_tokens": 80, "completion_tokens": 5},
                "stop",
            ),
        ]
    )

    async with Engine() as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        runtime.tools["shell"] = replace(SHELL_TOOL, func=slow_shell)
        runtime.llm_client = fake
        await session.start()
        session.switch_agent("build")
        try:
            assert await session.submit("parallel") == "parallel done"
            assert peak == 2
            peak = 0
            assert await session.submit("serial") == "serial done"
            assert peak == 1
        finally:
            await session.close()

    assert peak == 1
    first_results = [
        m.get("content") for m in fake.requests[1] if m.get("role") == "tool"
    ]
    assert first_results == ["shell:first:parallel", "shell:second:parallel"]
    all_results = [
        m.get("content") for m in fake.requests[3] if m.get("role") == "tool"
    ]
    assert all_results[-2:] == ["shell:third:serial", "shell:fourth:serial"]


async def test_completed_checklist_clears_at_next_turn_and_emit_typed_event(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    checklist_events: list[tuple[contracts.ChecklistItemOutput, ...]] = []

    async with Engine() as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        session = engine.create_session(ws)
        session._session_orchestrator.llm_client = FakeLLM()
        await session.start(
            on_event=lambda e: checklist_events.append(e.checklist)
            if isinstance(e, events.ChecklistUpdatedSessionEvent)
            else None
        )
        try:
            done_item = ChecklistItemInternal(content="finish step", status="completed")
            session._session_orchestrator.apply_checklist((done_item,))
            assert len(session.snapshot().checklist) == 1
            assert checklist_events[-1] == (
                contracts.ChecklistItemOutput(content="finish step", status="completed"),
            )

            await session.submit("next step")
            assert session.snapshot().checklist == ()
            assert checklist_events[-1] == ()
        finally:
            await session.close()


async def test_session_view_tools_run_on_event_loop_thread(tmp_path: Path) -> None:
    import inspect
    import threading
    from dataclasses import replace

    from on_core._internal.loop.tool_dispatch import call_tool_function

    ws = tmp_path / "ws"
    ws.mkdir()
    main_thread = threading.get_ident()
    checklist_threads: list[int] = []
    memory_threads: list[int] = []
    mcp_threads: list[int] = []

    class FakeMcp:
        def list_tools(self, *, server=None, tool=None, query=None) -> str:
            mcp_threads.append(threading.get_ident())
            return "srv / ping"

    async with Engine() as engine:
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        view = runtime.tool_view()
        assert view.memory_dir is not None
        for name in ("checklist", "memory_search", "memory_write", "mcp_list"):
            assert inspect.iscoroutinefunction(runtime.tools[name].func), name

        await session.start(
            on_event=lambda event: checklist_threads.append(threading.get_ident())
            if isinstance(event, events.ChecklistUpdatedSessionEvent)
            else None
        )
        engine.subscribe(
            lambda domain: memory_threads.append(threading.get_ident())
            if domain == "memories"
            else None
        )
        try:
            checklist_out = await call_tool_function(
                runtime.tools,
                "checklist",
                {"items": [{"content": "ship the fix", "status": "in_progress"}]},
                view=view,
                call_id="t1",
                outputs_dir=runtime.outputs_dir,
            )
            assert "ship the fix" in checklist_out
            assert checklist_threads == [main_thread]

            cleared_out = await call_tool_function(
                runtime.tools,
                "checklist",
                {"items": []},
                view=view,
                call_id="t2",
                outputs_dir=runtime.outputs_dir,
            )
            assert cleared_out == "Cleared checklist."
            assert session.snapshot().checklist == ()

            delta_err = await call_tool_function(
                runtime.tools,
                "checklist",
                {"updates": [{"index": 1, "status": "completed"}]},
                view=view,
                call_id="t3",
                outputs_dir=runtime.outputs_dir,
            )
            assert delta_err.startswith("Error:")

            write_out = await call_tool_function(
                runtime.tools,
                "memory_write",
                {"action": "create", "scope": "user", "content": "loop-thread memory"},
                view=view,
                call_id="m1",
                outputs_dir=runtime.outputs_dir,
            )
            assert "Created memory" in write_out
            assert memory_threads == [main_thread]

            search_out = await call_tool_function(
                runtime.tools,
                "memory_search",
                {"query": "loop-thread"},
                view=view,
                call_id="m2",
                outputs_dir=runtime.outputs_dir,
            )
            assert "loop-thread memory" in search_out

            listed = await call_tool_function(
                runtime.tools,
                "mcp_list",
                {},
                view=replace(view, mcp_manager=FakeMcp()),
                call_id="mcp1",
                outputs_dir=runtime.outputs_dir,
            )
            assert "ping" in listed
            assert mcp_threads == [main_thread]
        finally:
            await session.close()


async def test_compaction_replaces_history_with_summary() -> None:
    msgs = new_messages("system prompt", context_window=2_000, compact_at_percent=80)
    for i in range(6):
        msgs.messages.append({"role": "user", "content": f"question {i}"})
        msgs.messages.append({"role": "assistant", "content": f"answer {i}"})

    fake = FakeLLM([({"role": "assistant", "content": "Concise summary."}, None, "stop")])
    result = await summarize_messages(msgs, fake, "Summarize the conversation.")
    assert result.error is None
    assert result.changed is True
    assert result.summary == "Concise summary."
    assert msgs.messages[0]["role"] == "system"
    assert any("Concise summary." in str(m.get("content", "")) for m in msgs.messages)
    assert len(msgs.messages) < 12


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
async def test_truncated_summary_preserves_history_and_usage(finish_reason: str) -> None:
    msgs = new_messages("system prompt", context_window=2_000, compact_at_percent=80)
    msgs.messages.append({"role": "user", "content": "Remember this detail."})
    msgs.messages.append({"role": "assistant", "content": "Noted."})
    record_usage(msgs, {"prompt_tokens": 500, "completion_tokens": 50})
    before = deepcopy(msgs)
    fake = FakeLLM([({"role": "assistant", "content": "Partial summary"}, None, finish_reason)])

    result = await summarize_messages(msgs, fake, "Summarize the conversation.")

    assert result.error and finish_reason in result.error
    assert not result.changed
    assert result.summary is None
    assert msgs == before


async def test_session_compact_returns_structured_compaction_result(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    fake = FakeLLM(
        [
            ({"role": "assistant", "content": "answer 1"}, None, "stop"),
            ({"role": "assistant", "content": "answer 2"}, None, "stop"),
            ({"role": "assistant", "content": "Short recap."}, None, "stop"),
        ]
    )
    async with Engine() as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        session = engine.create_session(ws)
        session._session_orchestrator.llm_client = fake
        await session.start()
        try:
            # Empty history -> structured no-op.
            noop = await session.compact()
            assert isinstance(noop, contracts.CompactionOutput)
            assert noop.changed is False
            assert noop.summarized_messages == 0
            assert noop.summary is None
            assert noop.error is None
            assert noop.message == "Nothing to compact"

            # After turns -> immediate compact() works without manual wait_until_idle().
            await session.submit("question 1")
            await session.submit("question 2")
            res = await session.compact()
            assert isinstance(res, contracts.CompactionOutput)
            assert res.changed is True
            assert res.summarized_messages > 0
            assert res.summary == "Short recap."
            assert res.error is None
            assert "Short recap." in res.message
            assert not hasattr(events.UsageUpdatedSessionEvent, "from_values")
            assert not hasattr(events.ChecklistUpdatedSessionEvent, "from_pairs")
        finally:
            await session.close()


async def test_manual_compact_emits_pre_compact_hook_and_honors_veto(tmp_path: Path) -> None:
    """Issue #165: Session.compact() dispatches pre_compact and skips on veto."""
    ws = tmp_path / "ws"
    ws.mkdir()
    fake = FakeLLM([({"role": "assistant", "content": "answer"}, None, "stop")])
    hook_events: list[events.HookEvent] = []
    notices: list[str] = []

    def veto(event: events.HookEvent) -> str | None:
        hook_events.append(event)
        return "maintenance window"

    async with Engine() as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        engine.add_hook("pre_compact", veto)
        session = engine.create_session(ws)
        session._session_orchestrator.llm_client = fake
        await session.start(
            on_event=lambda event: notices.append(event.text)
            if isinstance(event, events.NoticeSessionEvent)
            else None
        )
        try:
            await session.submit("question")
            before = deepcopy(session._session_orchestrator._messages.messages)
            requests_before = len(fake.requests)
            result = await session.compact()
            after = deepcopy(session._session_orchestrator._messages.messages)
            session_id = session.session_id
        finally:
            await session.close()

    assert any(
        isinstance(event, events.PreCompactHookEvent)
        and event.session_id == session_id
        and event.parent_session_id is None
        for event in hook_events
    )
    assert result.changed is False
    assert result.summarized_messages == 0
    assert result.error is None
    assert "Context compaction skipped: maintenance window" in result.message
    assert len(fake.requests) == requests_before
    assert after == before
    assert any(
        "Context compaction skipped: maintenance window" in notice for notice in notices
    )


async def test_manual_compact_hook_error_skips_cleanly(tmp_path: Path) -> None:
    """Issue #165: a raising pre_compact hook skips compaction instead of running it."""
    ws = tmp_path / "ws"
    ws.mkdir()
    fake = FakeLLM([({"role": "assistant", "content": "answer"}, None, "stop")])

    def explode(_event: events.HookEvent) -> None:
        raise RuntimeError("hook boom")

    async with Engine() as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        engine.add_hook("pre_compact", explode)
        session = engine.create_session(ws)
        session._session_orchestrator.llm_client = fake
        await session.start()
        try:
            await session.submit("question")
            before = deepcopy(session._session_orchestrator._messages.messages)
            requests_before = len(fake.requests)
            result = await session.compact()
            after = deepcopy(session._session_orchestrator._messages.messages)
        finally:
            await session.close()

    assert result.changed is False
    assert result.summarized_messages == 0
    assert result.error is None
    expected_skip = "Context compaction skipped: Error: pre_compact: RuntimeError: hook boom"
    assert expected_skip in result.message
    assert any("pre_compact: RuntimeError: hook boom" in err for err in engine.hook_errors())
    assert len(fake.requests) == requests_before
    assert after == before


async def test_slash_compact_runs_after_pre_compact_hook_allows(tmp_path: Path) -> None:
    """Issue #165: /compact dispatches pre_compact and compacts when not vetoed."""
    ws = tmp_path / "ws"
    ws.mkdir()
    fake = FakeLLM(
        [
            ({"role": "assistant", "content": "answer 1"}, None, "stop"),
            ({"role": "assistant", "content": "Short recap."}, None, "stop"),
        ]
    )
    hook_events: list[events.HookEvent] = []

    async with Engine() as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        engine.add_hook("pre_compact", hook_events.append)
        session = engine.create_session(ws)
        session._session_orchestrator.llm_client = fake
        await session.start()
        try:
            await session.submit("question 1")
            await session.submit("/compact")
            contents = [
                str(message.get("content") or "")
                for message in session._session_orchestrator._messages.messages
            ]
        finally:
            await session.close()

    assert any(isinstance(event, events.PreCompactHookEvent) for event in hook_events)
    assert len(fake.requests) == 2
    assert any("Short recap." in content for content in contents)


def test_tool_schema_descriptions_are_strings() -> None:
    def check(node: object, path: str) -> None:
        assert isinstance(node, dict), path
        if "description" in node:
            assert isinstance(node["description"], str), f"{path}.description"
        node_type = node.get("type")
        if node_type == "object":
            properties = node.get("properties", {})
            assert isinstance(properties, dict), f"{path}.properties"
            for name, child in properties.items():
                check(child, f"{path}.properties.{name}")
        elif node_type == "array":
            check(node.get("items"), f"{path}.items")

    for tool in (*PRIMARY_TOOLS, *SUBAGENT_TOOLS):
        check(tool.parameters, f"{tool.name}.parameters")


def test_tool_schemas_projection_and_fallback_token_estimate() -> None:
    assert [s["function"]["name"] for s in PRIMARY_TOOL_SCHEMAS] == [t.name for t in PRIMARY_TOOLS]
    assert [s["function"]["name"] for s in SUBAGENT_TOOL_SCHEMAS] == [
        t.name for t in SUBAGENT_TOOLS
    ]
    assert build_tool_schemas(PRIMARY_TOOLS) == list(PRIMARY_TOOL_SCHEMAS)
    assert PRIMARY_TOOL_SCHEMA_TOKENS > SUBAGENT_TOOL_SCHEMA_TOKENS > 0

    without_tools = new_messages("system prompt", context_window=100_000, compact_at_percent=80)
    with_tools = new_messages(
        "system prompt",
        context_window=100_000,
        compact_at_percent=80,
        tool_schema_tokens=PRIMARY_TOOL_SCHEMA_TOKENS,
    )
    snap_without = usage(without_tools)
    snap_with = usage(with_tools)
    assert snap_with.estimated is True
    assert snap_with.context_tokens - snap_without.context_tokens == PRIMARY_TOOL_SCHEMA_TOKENS

    # Provider-reported usage already includes tool schemas, so measured wins.
    record_usage(with_tools, {"prompt_tokens": 500, "completion_tokens": 50})
    measured = usage(with_tools)
    assert measured.estimated is False
    assert measured.context_tokens == 550


async def test_cancellation_mid_turn_leaves_turn_finished_cancelled(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    entered = asyncio.Event()
    finished: list[events.TurnFinishedSessionEvent] = []

    async def slow_call(_msgs) -> None:
        entered.set()
        await asyncio.sleep(10)

    async with Engine() as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        session = engine.create_session(ws)
        session._session_orchestrator.llm_client = FakeLLM(on_call=slow_call)

        def on_finished(e: events.SessionEvent) -> None:
            if isinstance(e, events.TurnFinishedSessionEvent):
                finished.append(e)

        await session.start(on_event=on_finished)
        fut = session.submit("wait forever")
        await entered.wait()
        session.stop_current_turn()
        try:
            await asyncio.wait_for(fut, timeout=2.0)
        except asyncio.CancelledError:
            pass
        await session.wait_until_idle()
        await session.close()

    assert finished and finished[-1].cancelled is True


async def test_web_toggle_keeps_tool_schema_invariant_for_prompt_cache(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    schemas_seen: list[list[str]] = []

    class SchemaCapturingLLM(FakeLLM):
        async def chat(self, reasoning_effort, messages, tools=None, **kwargs):
            schemas_seen.append([t["function"]["name"] for t in (tools or [])])
            return await super().chat(reasoning_effort, messages, tools=tools, **kwargs)

    async with Engine() as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        session = engine.create_session(ws)
        session._session_orchestrator.llm_client = SchemaCapturingLLM()
        await session.start()
        try:
            assert session.snapshot().web_search_enabled is False
            await session.submit("turn 1")
            session.set_web_search_enabled(True)
            await session.submit("turn 2")
        finally:
            await session.close()

    assert len(schemas_seen) == 2
    assert schemas_seen[0] == schemas_seen[1]
    assert "web_search" in schemas_seen[0]
    assert "web_fetch" in schemas_seen[0]


async def test_subagent_runs_isolated_child_and_rolls_cache_usage_to_parent(tmp_path: Path) -> None:
    import pytest

    from on_core._internal.loop.subagent import run_subagent_session

    ws = tmp_path / "ws"
    ws.mkdir()
    fake_parent = FakeLLM()
    fake_child = FakeLLM(
        [
            (
                {"role": "assistant", "content": "explored result"},
                {"prompt_tokens": 100, "completion_tokens": 15, "cached_tokens": 60},
                "stop",
            )
        ]
    )

    async with Engine() as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        parent = engine.create_session(ws)
        runtime = parent._session_orchestrator
        runtime.llm_client = fake_parent
        runtime._build_child_client = lambda connection, model: fake_child
        await parent.start()
        try:
            result = await run_subagent_session(runtime, agent="explore", prompt="find entry point")
            assert result == "explored result"
            assert runtime.cache_usage_totals()[0] == 60
            # The child owns its client and closes it; the parent's stays open.
            assert fake_child.closed is True
            assert fake_parent.closed is False

            with pytest.raises(ValueError, match="unknown subagent"):
                await run_subagent_session(runtime, agent="missing", prompt="nope")
        finally:
            await parent.close()


async def test_system_prompt_stays_frozen_after_start_and_agent_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import copy

    from on_core._internal.loop import session_orchestrator, tool_dispatch
    from on_core._internal.primitives.sandbox import SandboxStatus

    active_sb = lambda: SandboxStatus(enabled=True, backend="seatbelt")  # noqa: E731
    monkeypatch.setattr(session_orchestrator, "sandbox_status", active_sb)
    monkeypatch.setattr(tool_dispatch, "sandbox_status", active_sb)

    ws = tmp_path / "ws"
    ws.mkdir()
    async with Engine() as engine:
        engine.save_memory(contracts.MemoryInput(content="remember alpha"))
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        created_prompt = copy.deepcopy(runtime._messages.messages[0]["content"])
        assert "cwd:" in created_prompt
        assert str(ws.resolve()) in created_prompt
        # The frozen memory snapshot carries explicit guidance to query live
        # memories via memory_search instead of refreshing the system prompt.
        assert "session-start snapshot" in created_prompt
        assert "memory_search" in created_prompt
        await session.start()
        started_prompt = runtime._messages.messages[0]["content"]
        assert started_prompt == created_prompt

        engine.save_memory(contracts.MemoryInput(content="remember beta"))
        engine.delete_memory(engine.memories()[0].id)
        session.switch_agent("build")
        assert runtime._messages.messages[0]["content"] == created_prompt
        assert "remember alpha" in created_prompt
        assert "remember beta" not in created_prompt
        await session.close()


async def test_memory_tools_use_live_disk_while_prompt_stays_frozen(tmp_path: Path) -> None:
    import copy

    from on_core._internal.loop.tool_dispatch import call_tool_function

    ws = tmp_path / "ws"
    ws.mkdir()
    async with Engine() as engine:
        engine.save_memory(contracts.MemoryInput(content="remember alpha"))
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        prompt = copy.deepcopy(runtime._messages.messages[0]["content"])
        assert "remember alpha" in prompt

        await session.start()
        view = runtime.tool_view()

        # Engine-side writes after session creation are visible immediately.
        beta = engine.save_memory(contracts.MemoryInput(content="remember beta"))
        found_beta = await call_tool_function(
            runtime.tools,
            "memory_search",
            {"query": "beta"},
            view=view,
            call_id="mem-live-1",
            outputs_dir=runtime.outputs_dir,
        )
        assert "remember beta" in found_beta

        # Engine-side deletion is visible immediately too.
        alpha = next(m for m in engine.memories() if m.content == "remember alpha")
        engine.delete_memory(alpha.id)
        found_alpha = await call_tool_function(
            runtime.tools,
            "memory_search",
            {"query": "alpha"},
            view=view,
            call_id="mem-live-2",
            outputs_dir=runtime.outputs_dir,
        )
        assert "No memories found" in found_alpha

        # Tool-side writes hit disk and Engine reads them immediately.
        written = await call_tool_function(
            runtime.tools,
            "memory_write",
            {"action": "create", "scope": "user", "content": "remember gamma"},
            view=view,
            call_id="mem-live-3",
            outputs_dir=runtime.outputs_dir,
        )
        assert "Created memory" in written
        contents = {m.content for m in engine.memories()}
        assert contents == {"remember beta", "remember gamma"}
        assert beta.id in {m.id for m in engine.memories()}

        # The system prompt keeps its creation-time snapshot.
        assert runtime._messages.messages[0]["content"] == prompt
        assert "remember alpha" in prompt
        assert "remember beta" not in prompt
        assert "remember gamma" not in prompt
        await session.close()


async def test_mid_turn_agent_switch_keeps_running_turn_approval_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #27: switching mode mid-turn must apply only to the next turn."""
    from dataclasses import replace

    from on_core._internal.actions.tools.shell.shell import SHELL_TOOL
    from on_core._internal.loop import session_orchestrator, tool_dispatch
    from on_core._internal.primitives.sandbox import SandboxStatus

    active_sb = lambda: SandboxStatus(enabled=True, backend="seatbelt")  # noqa: E731
    monkeypatch.setattr(session_orchestrator, "sandbox_status", active_sb)
    monkeypatch.setattr(tool_dispatch, "sandbox_status", active_sb)

    ws = tmp_path / "ws"
    ws.mkdir()
    blocked_file = ws / "blocked.txt"
    allowed_file = ws / "allowed.txt"
    reverse_allowed = ws / "reverse_allowed.txt"
    reverse_blocked = ws / "reverse_blocked.txt"
    shell_runs: list[str] = []

    async def fake_shell(command: str, timeout: int = 120000, mode: str = "serial", *, view) -> str:
        shell_runs.append(command)
        return f"ran:{command}"

    def make_call(cid: str, name: str, args: dict[str, object]) -> dict[str, object]:
        return {
            "id": cid,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }

    # --- Direction 1: plan -> build mid-turn ---
    async with Engine(data_dir=tmp_path / "d1") as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        runtime.tools["shell"] = replace(SHELL_TOOL, func=fake_shell)
        switched = False

        def switch_to_build(_msgs: list[dict[str, object]]) -> None:
            nonlocal switched
            if not switched:
                switched = True
                session.switch_agent("build")

        fake = FakeLLM(
            [
                # Turn 1 (started in plan): tries write + parallel shell + serial shell.
                (
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            make_call(
                                "w1", "write", {"path": str(blocked_file), "content": "nope"}
                            ),
                            make_call("s1", "shell", {"command": "echo par", "mode": "parallel"}),
                            make_call("s2", "shell", {"command": "echo ser"}),
                        ],
                    },
                    {"prompt_tokens": 50, "completion_tokens": 10},
                    "tool_calls",
                ),
                (
                    {"role": "assistant", "content": "turn 1 done"},
                    {"prompt_tokens": 80, "completion_tokens": 5},
                    "stop",
                ),
                # Turn 2 (starts in build): write + shell succeed.
                (
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            make_call("w2", "write", {"path": str(allowed_file), "content": "ok"}),
                            make_call("s3", "shell", {"command": "echo next"}),
                        ],
                    },
                    {"prompt_tokens": 90, "completion_tokens": 10},
                    "tool_calls",
                ),
                (
                    {"role": "assistant", "content": "turn 2 done"},
                    {"prompt_tokens": 110, "completion_tokens": 5},
                    "stop",
                ),
            ],
            on_call=switch_to_build,
        )
        runtime.llm_client = fake
        session.switch_agent("plan")
        await session.start()
        try:
            assert await session.submit("turn 1") == "turn 1 done"
            assert session.snapshot().agent_name == "build"
            assert not blocked_file.exists()
            assert shell_runs == []
            turn1_tool_msgs = [
                m["content"] for m in fake.requests[1] if m.get("role") == "tool"
            ]
            assert len(turn1_tool_msgs) == 3
            assert all("not available in plan mode" in msg for msg in turn1_tool_msgs)

            assert await session.submit("turn 2") == "turn 2 done"
            assert allowed_file.read_text(encoding="utf-8") == "ok"
            assert shell_runs == ["echo next"]
        finally:
            await session.close()

    # --- Direction 2: build -> plan mid-turn ---
    shell_runs.clear()
    async with Engine(data_dir=tmp_path / "d2") as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        runtime.tools["shell"] = replace(SHELL_TOOL, func=fake_shell)
        switched = False

        def switch_to_plan(_msgs: list[dict[str, object]]) -> None:
            nonlocal switched
            if not switched:
                switched = True
                session.switch_agent("plan")

        fake2 = FakeLLM(
            [
                # Turn 1 (started in build): write + shell still run despite mid-turn switch.
                (
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            make_call(
                                "rw1", "write", {"path": str(reverse_allowed), "content": "yes"}
                            ),
                            make_call("rs1", "shell", {"command": "echo ok"}),
                        ],
                    },
                    {"prompt_tokens": 50, "completion_tokens": 10},
                    "tool_calls",
                ),
                (
                    {"role": "assistant", "content": "rev 1 done"},
                    {"prompt_tokens": 80, "completion_tokens": 5},
                    "stop",
                ),
                # Turn 2 (now plan): write is denied.
                (
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            make_call(
                                "rw2", "write", {"path": str(reverse_blocked), "content": "no"}
                            ),
                        ],
                    },
                    {"prompt_tokens": 90, "completion_tokens": 10},
                    "tool_calls",
                ),
                (
                    {"role": "assistant", "content": "rev 2 done"},
                    {"prompt_tokens": 110, "completion_tokens": 5},
                    "stop",
                ),
            ],
            on_call=switch_to_plan,
        )
        runtime.llm_client = fake2
        session.switch_agent("build")
        await session.start()
        try:
            assert await session.submit("rev 1") == "rev 1 done"
            assert session.snapshot().agent_name == "plan"
            assert reverse_allowed.read_text(encoding="utf-8") == "yes"
            assert shell_runs == ["echo ok"]

            assert await session.submit("rev 2") == "rev 2 done"
            assert not reverse_blocked.exists()
        finally:
            await session.close()


async def test_mid_turn_compaction_preserves_turn_agent_in_reinjected_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-turn compaction re-injects the turn's snapshotted approval_mode, not the live switch."""
    from on_core._internal.loop import session_orchestrator, tool_dispatch
    from on_core._internal.primitives.sandbox import SandboxStatus

    active_sb = lambda: SandboxStatus(enabled=True, backend="seatbelt")  # noqa: E731
    monkeypatch.setattr(session_orchestrator, "sandbox_status", active_sb)
    monkeypatch.setattr(tool_dispatch, "sandbox_status", active_sb)
    ws = tmp_path / "ws"
    ws.mkdir()
    readable = ws / "info.txt"
    readable.write_text("hello\n", encoding="utf-8")
    blocked_after_compact = ws / "after_compact.txt"
    allowed_next_turn = ws / "next_turn.txt"

    async with Engine(data_dir=tmp_path / "d_compact") as engine:
        engine.save_connection(
            contracts.ConnectionInput(
                name="c", api_key="k", default_model="m", default_context_window=1000
            )
        )
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        switched = False

        def switch_mid_turn(_msgs: list[dict[str, object]]) -> None:
            nonlocal switched
            if not switched:
                switched = True
                session.switch_agent("build")

        fake = FakeLLM(
            [
                # Step 1 (plan): read file + high usage to cross compaction threshold.
                (
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "r1",
                                "type": "function",
                                "function": {
                                    "name": "read",
                                    "arguments": json.dumps({"path": str(readable)}),
                                },
                            }
                        ],
                    },
                    {"prompt_tokens": 900, "completion_tokens": 80},
                    "tool_calls",
                ),
                # Compaction summary call triggered before step 2.
                (
                    {"role": "assistant", "content": "Summary of earlier work."},
                    {"prompt_tokens": 120, "completion_tokens": 20},
                    "stop",
                ),
                # Step 2 (still same plan turn after compaction): tries write -> must deny.
                (
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "w1",
                                "type": "function",
                                "function": {
                                    "name": "write",
                                    "arguments": json.dumps(
                                        {"path": str(blocked_after_compact), "content": "nope"}
                                    ),
                                },
                            }
                        ],
                    },
                    {"prompt_tokens": 150, "completion_tokens": 20},
                    "tool_calls",
                ),
                (
                    {"role": "assistant", "content": "plan turn finished"},
                    {"prompt_tokens": 180, "completion_tokens": 10},
                    "stop",
                ),
                # Turn 2 (now build): write succeeds.
                (
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "w2",
                                "type": "function",
                                "function": {
                                    "name": "write",
                                    "arguments": json.dumps(
                                        {"path": str(allowed_next_turn), "content": "ok"}
                                    ),
                                },
                            }
                        ],
                    },
                    {"prompt_tokens": 200, "completion_tokens": 10},
                    "tool_calls",
                ),
                (
                    {"role": "assistant", "content": "build turn finished"},
                    {"prompt_tokens": 220, "completion_tokens": 5},
                    "stop",
                ),
            ],
            on_call=switch_mid_turn,
        )
        runtime.llm_client = fake
        session.switch_agent("plan")
        await session.start()
        try:
            assert await session.submit("inspect") == "plan turn finished"
            assert session.snapshot().agent_name == "build"
            assert not blocked_after_compact.exists()

            # Request index 2 is step 2 right after compaction summary (index 1).
            post_compact_msgs = fake.requests[2]
            status_msgs = [
                str(m.get("content", ""))
                for m in post_compact_msgs
                if "<agent status>" in str(m.get("content", ""))
            ]
            assert status_msgs
            assert "approval_mode: plan" in status_msgs[-1]
            assert "approval_mode: build" not in status_msgs[-1]

            # Turn 2 sees build in status and allows in-workspace write.
            assert await session.submit("now write") == "build turn finished"
            assert allowed_next_turn.read_text(encoding="utf-8") == "ok"
            turn2_status = [
                str(m.get("content", ""))
                for m in fake.requests[4]
                if "<agent status>" in str(m.get("content", ""))
            ]
            assert turn2_status and "approval_mode: build" in turn2_status[-1]
        finally:
            await session.close()


async def test_mid_turn_sandbox_loss_denies_build_turn_shell_and_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Losing the sandbox mid-build-turn immediately denies non-READ tools."""
    from dataclasses import replace

    from on_core._internal.actions.tools.shell.shell import SHELL_TOOL
    from on_core._internal.loop import session_orchestrator, tool_dispatch
    from on_core._internal.primitives.sandbox import SandboxStatus

    active_sb = lambda: SandboxStatus(enabled=True, backend="seatbelt")  # noqa: E731
    down_sb = lambda: SandboxStatus(enabled=False, reason="sandbox missing")  # noqa: E731
    monkeypatch.setattr(session_orchestrator, "sandbox_status", active_sb)
    monkeypatch.setattr(tool_dispatch, "sandbox_status", active_sb)

    ws = tmp_path / "ws"
    ws.mkdir()
    written = ws / "ok.txt"
    shell_runs: list[str] = []

    async def fake_shell(command: str, timeout: int = 120000, mode: str = "serial", *, view) -> str:
        shell_runs.append(command)
        return f"ran:{command}"

    async with Engine(data_dir=tmp_path / "d_sb") as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        runtime.tools["shell"] = replace(SHELL_TOOL, func=fake_shell)
        dropped = False

        def drop_sandbox(_msgs: list[dict[str, object]]) -> None:
            nonlocal dropped
            if not dropped:
                dropped = True
                monkeypatch.setattr(tool_dispatch, "sandbox_status", down_sb)

        fake = FakeLLM(
            [
                (
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "w1",
                                "type": "function",
                                "function": {
                                    "name": "write",
                                    "arguments": json.dumps(
                                        {"path": str(written), "content": "ok"}
                                    ),
                                },
                            },
                            {
                                "id": "s1",
                                "type": "function",
                                "function": {
                                    "name": "shell",
                                    "arguments": json.dumps({"command": "echo unsandboxed"}),
                                },
                            },
                        ],
                    },
                    {"prompt_tokens": 50, "completion_tokens": 10},
                    "tool_calls",
                ),
                (
                    {"role": "assistant", "content": "done"},
                    {"prompt_tokens": 80, "completion_tokens": 5},
                    "stop",
                ),
            ],
            on_call=drop_sandbox,
        )
        runtime.llm_client = fake
        session.switch_agent("build")
        await session.start()
        try:
            assert await session.submit("run") == "done"
            assert not written.exists()
            assert shell_runs == []
        finally:
            await session.close()


async def test_prompts_with_at_tokens_pass_through_to_model(tmp_path: Path) -> None:
    """Issue #28: emails, decorators, punctuation, and @path pass through without being dropped."""
    ws = tmp_path / "ws"
    ws.mkdir()
    plan_file = ws / "plan.md"
    plan_file.write_text("# Plan\nship it\n", encoding="utf-8")
    (ws / "README.md").write_text("# Readme\n", encoding="utf-8")
    (ws / "sub").mkdir()
    (ws / "sub" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (ws / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (ws / ".hidden").mkdir()
    (ws / ".hidden" / "secret.py").write_text("k = 2\n", encoding="utf-8")
    git_dir = ws / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("[core]\n", encoding="utf-8")

    prompts = [
        "Explain the @dataclass decorator",
        "Email me at user@example.com",
        "check (@README.md)",
        "Check @../secret.txt and @.git/config",
        "@",
        "@@",
        "请看下@plan.md，再对照user@example.com。",
        "@dataclass\nclass Foo:\n    x: int",
        "Install @scope/pkg@1.2.3 from https://user@host/repo",
        "  Check @README.md!  ",
    ]

    async with Engine(data_dir=tmp_path / "d_at") as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        replies: list[tuple[dict[str, object], dict[str, int] | None, str | None]] = [
            (
                {"role": "assistant", "content": f"reply-{idx}"},
                {"prompt_tokens": 40, "completion_tokens": 5},
                "stop",
            )
            for idx in range(len(prompts))
        ]
        # Extra turn: model receives `@plan.md,` and invokes `read` tool on it.
        replies.extend(
            [
                (
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call-read-plan",
                                "type": "function",
                                "function": {
                                    "name": "read",
                                    "arguments": json.dumps({"path": str(plan_file)}),
                                },
                            }
                        ],
                    },
                    {"prompt_tokens": 60, "completion_tokens": 10},
                    "tool_calls",
                ),
                (
                    {"role": "assistant", "content": "read-plan-done"},
                    {"prompt_tokens": 90, "completion_tokens": 5},
                    "stop",
                ),
            ]
        )
        fake = FakeLLM(replies)
        runtime.llm_client = fake
        seen_events: list[events.SessionEvent] = []
        await session.start(on_event=seen_events.append)
        try:
            # 1. System prompt explains @path workspace references.
            sys_prompt = str(runtime._messages.messages[0]["content"])
            assert "`@path`" in sys_prompt

            # 2. Workspace @ completion includes nested files, strips leading @,
            #    and excludes hidden files / .git.
            all_suggestions = session.suggest_files("")
            assert "plan.md" in session.suggest_files("plan")
            assert any("app.py" in p for p in session.suggest_files("@app"))
            assert not any(".git" in p for p in all_suggestions)
            assert not any(".env" in p for p in all_suggestions)
            assert not any(".hidden" in p for p in all_suggestions)

            # 3. Every @ prompt reaches the model intact and is stored in history.
            for idx, prompt in enumerate(prompts):
                answer = await session.submit(prompt)
                assert answer == f"reply-{idx}"

            # 4. Model can read the @-referenced file in a tool round and create/see new files.
            (ws / "fresh.txt").write_text("new\n", encoding="utf-8")
            assert await session.submit("Check @plan.md, then summarize") == "read-plan-done"
            # Turn boundary invalidated the cached file index so fresh.txt is now suggested.
            assert "fresh.txt" in session.suggest_files("fresh")

            assert len(fake.requests) == len(prompts) + 2
            assert not any(
                isinstance(e, events.NoticeSessionEvent) and "Error:" in e.text
                for e in seen_events
            )
            finished = [e for e in seen_events if isinstance(e, events.TurnFinishedSessionEvent)]
            assert len(finished) == len(prompts) + 1
            assert all(e.error is None and not e.cancelled for e in finished)

            stored_user_texts = [
                str(m.get("content", ""))
                for m in runtime._messages.messages
                if m.get("role") == "user"
            ]
            for prompt in prompts:
                assert prompt.strip() in stored_user_texts
            assert "Check @plan.md, then summarize" in stored_user_texts
            # Confirm read tool actually received plan.md contents.
            tool_msgs = [
                str(m.get("content", ""))
                for m in fake.requests[-1]
                if m.get("role") == "tool"
            ]
            assert any("ship it" in msg for msg in tool_msgs)
        finally:
            await session.close()


async def test_batched_at_prompts_and_input_interpreter_commands(tmp_path: Path) -> None:
    """Queued batches with @ tokens stay intact and slash commands still route locally."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "plan.md").write_text("plan\n", encoding="utf-8")

    entered_turn1 = asyncio.Event()
    release_turn1 = asyncio.Event()

    async def gate_turn1(_msgs: list[dict[str, object]]) -> None:
        if not entered_turn1.is_set():
            entered_turn1.set()
            await release_turn1.wait()

    async with Engine(data_dir=tmp_path / "d_at_batch") as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        fake = FakeLLM(
            [
                (
                    {"role": "assistant", "content": "first-done"},
                    {"prompt_tokens": 30, "completion_tokens": 5},
                    "stop",
                ),
                (
                    {"role": "assistant", "content": "batch-done"},
                    {"prompt_tokens": 60, "completion_tokens": 5},
                    "stop",
                ),
            ],
            on_call=gate_turn1,
        )
        runtime.llm_client = fake
        seen_events: list[events.SessionEvent] = []
        await session.start(on_event=seen_events.append)
        try:
            # Start turn 1 and queue two @ prompts while busy so they batch together.
            f1 = session.submit("start @decorator")
            await entered_turn1.wait()
            f2 = session.submit("Email user@example.com")
            f3 = session.submit("Check @plan.md, and (@missing)")
            release_turn1.set()

            assert await f1 == "first-done"
            assert await f2 == "batch-done"
            assert await f3 == "batch-done"

            # Both queued prompts arrived together in request 2 without error notices.
            assert len(fake.requests) == 2
            batch_user_msgs = [
                str(m.get("content", ""))
                for m in fake.requests[1]
                if m.get("role") == "user"
            ]
            assert "Email user@example.com" in batch_user_msgs
            assert "Check @plan.md, and (@missing)" in batch_user_msgs
            assert not any(
                isinstance(e, events.NoticeSessionEvent) and "Error:" in e.text
                for e in seen_events
            )

            # Direct InputInterpreter.handle() passes plain @ prompts and routes slash commands.
            interp = runtime._input_interpreter
            assert interp is not None
            for raw in ("Explain @dataclass", "user@example.com", "  @foo\x00bar  "):
                out = await interp.handle(raw)
                assert out.note is None
                assert out.prompt == raw.strip()

            help_out = await interp.handle("/help")
            assert help_out.prompt is None and help_out.note and "/agent" in help_out.note
            sub_out = await interp.handle("/agent")
            assert (
                sub_out.prompt is None
                and sub_out.note
                and "requires a subcommand" in sub_out.note
            )
            bad_out = await interp.handle("/nonexistent")
            assert bad_out.prompt is None and bad_out.note and "unknown command" in bad_out.note
            plan_out = await interp.handle("/agent/plan")
            assert plan_out.prompt is None and session.snapshot().agent_name == "plan"

            # Blank input is still rejected synchronously by submit().
            with pytest.raises(ValueError, match="non-empty"):
                session.submit("   ")
        finally:
            await session.close()


async def test_serial_tool_errors_preserve_history_pairing_and_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issues #18 & #128: serial failures always emit and record an Error tool result."""
    from on_core._internal.loop import tool_dispatch

    ws = tmp_path / "ws"
    ws.mkdir()
    data_dir = tmp_path / "data"
    seen: list[events.SessionEvent] = []

    fake = FakeLLM(
        [
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-nul",
                            "type": "function",
                            "function": {
                                "name": "write",
                                "arguments": json.dumps(
                                    {"path": str(ws / "a\x00b"), "content": "x"}
                                ),
                            },
                        },
                        {
                            "id": "call-boom",
                            "type": "function",
                            "function": {
                                "name": "write",
                                "arguments": json.dumps(
                                    {"path": str(ws / "ok.txt"), "content": "x"}
                                ),
                            },
                        },
                    ],
                },
                {"prompt_tokens": 30, "completion_tokens": 10},
                "tool_calls",
            ),
            (
                {"role": "assistant", "content": "recovered"},
                {"prompt_tokens": 50, "completion_tokens": 5},
                "stop",
            ),
        ]
    )

    real_authorize = tool_dispatch.authorize_tool_call

    async def boom_authorize(*args, **kwargs):
        if kwargs.get("name") or (len(args) > 1 and args[1] == "write"):
            if (len(args) > 2 and args[2].get("path") == str(ws / "ok.txt")):
                raise RuntimeError("boom in authorization")
        return await real_authorize(*args, **kwargs)

    monkeypatch.setattr(tool_dispatch, "authorize_tool_call", boom_authorize)

    async with Engine(data_dir=data_dir) as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        session = engine.create_session(ws)
        session._session_orchestrator.llm_client = fake
        await session.start(on_event=seen.append)
        try:
            assert await session.submit("go") == "recovered"
            engine.save_session(session, metadata={"title": "paired"})
        finally:
            await session.close()

    tool_msgs = [m for m in fake.requests[1] if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call-nul", "call-boom"]
    assert "null characters" in tool_msgs[0]["content"]
    assert "Error: RuntimeError: boom in authorization" in tool_msgs[1]["content"]

    result_events = [e for e in seen if isinstance(e, events.ToolResultSessionEvent)]
    assert [e.result for e in result_events] == [m["content"] for m in tool_msgs]

    async with Engine(data_dir=data_dir) as engine:
        restored = engine.restore_sessions()
        assert len(restored.sessions) == 1
        assert restored.warnings == ()
        await restored.sessions[0].session.close()


@pytest.mark.parametrize(
    ("name", "depth"),
    [("write", 600), ("write", 100_000), ("shell", 100_000)],
    ids=["too-deep-to-copy", "too-deep-to-parse", "too-deep-to-read-mode"],
)
async def test_too_deeply_nested_tool_args_are_a_parse_error(
    tmp_path: Path, name: str, depth: int
) -> None:
    """Arguments too deep to parse or copy fail their own call, not the turn."""
    note = tmp_path / "note.txt"
    note.write_text("hello world\n", encoding="utf-8")
    calls = [
        ("call-deep", name, '{"path": ' + "[" * depth + "]" * depth + "}"),
        ("call-read", "read", json.dumps({"path": str(note)})),
    ]
    fake = FakeLLM(
        [
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": tool_name, "arguments": arguments},
                        }
                        for call_id, tool_name, arguments in calls
                    ],
                },
                {"prompt_tokens": 30, "completion_tokens": 10},
                "tool_calls",
            ),
            (
                {"role": "assistant", "content": "recovered"},
                {"prompt_tokens": 50, "completion_tokens": 5},
                "stop",
            ),
        ]
    )
    seen: list[events.SessionEvent] = []

    async with Engine() as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        session = engine.create_session(tmp_path)
        session._session_orchestrator.llm_client = fake
        await session.start(on_event=seen.append)
        try:
            assert await session.submit("go") == "recovered"
        finally:
            await session.close()

    tool_msgs = [m for m in fake.requests[1] if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call-deep", "call-read"]
    assert tool_msgs[0]["content"].startswith("Error: failed to parse tool arguments: ")
    assert "hello world" in tool_msgs[1]["content"]

    call_events = [e for e in seen if isinstance(e, events.ToolCallSessionEvent)]
    assert [e.tool_call_id for e in call_events] == ["call-read"]
    result_events = [e for e in seen if isinstance(e, events.ToolResultSessionEvent)]
    assert [e.result for e in result_events] == [m["content"] for m in tool_msgs]


@pytest.mark.parametrize("failing", ["authorize_tool_call", "call_tool_function", "post_tool_use"])
async def test_post_tool_use_fires_when_a_tool_call_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    """Hooks get the error result of a raising call, and cannot abort the turn themselves."""
    from on_core._internal.loop import tool_dispatch

    async def boom(*args, **kwargs):
        raise RuntimeError("boom")

    class Unprintable(Exception):
        # HookDispatcher records handler errors, so only a failure to format one escapes it.
        def __str__(self) -> str:
            raise RuntimeError("boom")

    post_hooks: list[events.HookEvent] = []

    def post_hook(event: events.HookEvent) -> None:
        post_hooks.append(event)
        if failing == "post_tool_use":
            raise Unprintable

    if failing != "post_tool_use":
        monkeypatch.setattr(tool_dispatch, failing, boom)

    note = tmp_path / "note.txt"
    note.write_text("hello world\n", encoding="utf-8")
    fake = FakeLLM(
        [
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "read",
                                "arguments": json.dumps({"path": str(note)}),
                            },
                        }
                    ],
                },
                {"prompt_tokens": 30, "completion_tokens": 10},
                "tool_calls",
            ),
            (
                {"role": "assistant", "content": "recovered"},
                {"prompt_tokens": 50, "completion_tokens": 5},
                "stop",
            ),
        ]
    )
    seen: list[events.SessionEvent] = []

    async with Engine() as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        engine.add_hook("post_tool_use", post_hook)
        session = engine.create_session(tmp_path)
        session._session_orchestrator.llm_client = fake
        await session.start(on_event=seen.append)
        try:
            assert await session.submit("go") == "recovered"
        finally:
            await session.close()

    tool_msgs = [m for m in fake.requests[1] if m.get("role") == "tool"]
    assert [m["content"] for m in tool_msgs] == ["Error: RuntimeError: boom"]
    result_events = [e for e in seen if isinstance(e, events.ToolResultSessionEvent)]
    assert [e.result for e in result_events] == ["Error: RuntimeError: boom"]

    assert len(post_hooks) == 1
    assert post_hooks[0].executed is (failing != "authorize_tool_call")
    if failing == "post_tool_use":
        assert "hello world" in post_hooks[0].result
    else:
        assert post_hooks[0].result == "Error: RuntimeError: boom"


async def test_oversized_surrogate_tool_output_falls_back_without_empty_spill(
    tmp_path: Path,
) -> None:
    """Issues #18 & #69: unpaired surrogates in oversized output leave no 0-byte spill file."""
    from on_core._internal.actions.tools import Tool
    from on_core._internal.loop.tool_dispatch import call_tool_function

    outputs_dir = tmp_path / "outputs"
    payload = "a" * 500 + "\udcff" + "b" * 500

    async def noisy() -> str:
        return payload

    tools = {
        "noisy": Tool(
            name="noisy",
            description="",
            parameters={},
            func=noisy,
            max_output_chars=100,
        )
    }
    result = await call_tool_function(
        tools, "noisy", {}, call_id="call-surrogate", outputs_dir=outputs_dir
    )
    assert "output too long" in result
    assert not outputs_dir.exists() or list(outputs_dir.iterdir()) == []


def test_checklist_tracker_resets_via_revision_flag_not_output_text() -> None:
    """ChecklistCheckpointTracker resets on checklist_updated=True without parsing text."""
    from on_core._internal.state.checklist import (
        CHECKLIST_CHECKPOINT_REPLY_THRESHOLD,
        ChecklistCheckpointTracker,
        ChecklistItemInternal,
    )

    tracker = ChecklistCheckpointTracker()
    items = (ChecklistItemInternal("step 1", contracts.ChecklistStatus.IN_PROGRESS),)
    non_checklist = [{"id": "c1", "function": {"name": contracts.ToolName.READ}}]

    assert tracker.observe(non_checklist, items, checklist_updated=False) is None
    # Updating checklist (even with identical items) resets the counter.
    assert tracker.observe(non_checklist, items, checklist_updated=True) is None
    for _ in range(CHECKLIST_CHECKPOINT_REPLY_THRESHOLD - 1):
        assert tracker.observe(non_checklist, items, checklist_updated=False) is None
    checkpoint = tracker.observe(non_checklist, items, checklist_updated=False)
    assert checkpoint is not None
    from on_core._internal.input.prompt_checklist import format_checklist_checkpoint

    notice = format_checklist_checkpoint(
        checkpoint.items,
        tool_calls_since_update=checkpoint.tool_calls_since_update,
    )
    assert "CHECKLIST CHECKPOINT" in notice


async def test_tool_result_session_event_sets_is_error_flag(tmp_path: Path) -> None:
    """ToolResultSessionEvent.is_error accurately flags failed vs succeeded calls."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("hi\n", encoding="utf-8")

    async with Engine(data_dir=tmp_path / "data_err") as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        runtime.llm_client = FakeLLM(
            [
                (
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "ok1",
                                "type": "function",
                                "function": {
                                    "name": contracts.ToolName.READ,
                                    "arguments": json.dumps({"path": str(ws / "hello.txt")}),
                                },
                            },
                            {
                                "id": "bad1",
                                "type": "function",
                                "function": {
                                    "name": contracts.ToolName.READ,
                                    "arguments": json.dumps({"path": str(ws / "missing.txt")}),
                                },
                            },
                        ],
                    },
                    {"prompt_tokens": 50, "completion_tokens": 10},
                    "tool_calls",
                ),
                (
                    {"role": "assistant", "content": "done"},
                    {"prompt_tokens": 80, "completion_tokens": 5},
                    "stop",
                ),
            ]
        )
        seen: list[events.ToolResultSessionEvent] = []
        await session.start(
            on_event=lambda e: seen.append(e)
            if isinstance(e, events.ToolResultSessionEvent)
            else None
        )
        try:
            assert await session.submit("check") == "done"
        finally:
            await session.close()

    by_id = {e.tool_call_id: e.is_error for e in seen}
    assert by_id == {"ok1": False, "bad1": True}

