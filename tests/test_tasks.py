"""Tests for primitives/tasks, TurnQueue background batching, tasks/shell, and UI host."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from on_core import Engine, contracts
from on_core._internal.actions.tools.agent.manage_tasks import manage_tasks
from on_core._internal.actions.tools.shell.shell import run_shell
from on_core._internal.loop.queue import QueuedInput, TurnQueue
from on_core._internal.primitives.tasks import TaskRegistry, TaskResult


async def test_task_registry_lifecycle_limit_and_dedup() -> None:
    changes: list[tuple[str, ...]] = []
    completed: list[TaskResult] = []
    registry = TaskRegistry(
        max_running=2,
        on_change=lambda tasks: changes.append(tuple(t.id for t in tasks)),
        on_complete=completed.append,
    )
    release_a = asyncio.Event()
    release_b = asyncio.Event()

    async def wait_event(ev: asyncio.Event, value: str) -> str:
        await ev.wait()
        return value

    t1 = registry.start(kind="test", label="first", runner=lambda: wait_event(release_a, "res-a"))
    t2 = registry.start(kind="test", label="second", runner=lambda: wait_event(release_b, "res-b"))
    assert (t1.id, t2.id) == ("t1", "t2")
    assert [t.id for t in registry.running()] == ["t1", "t2"]
    assert not registry.can_start()

    with pytest.raises(RuntimeError, match="limit reached"):
        registry.start(kind="test", label="third", runner=lambda: wait_event(release_a, "x"))

    # While running, query returns running status without consuming the task.
    mid = registry.query("t1")
    assert mid is not None and mid.status == "running"

    # Complete t1, pull via query before push claims it -> claim_completion returns None.
    release_a.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert len(completed) == 1 and completed[0].id == "t1" and completed[0].status == "done"
    assert [t.id for t in registry.running()] == ["t2"]

    # Cancelling an already-finished undelivered task never overwrites its status.
    cancel_status, cancel_res = registry.cancel("t1")
    assert cancel_status == "finished"
    assert cancel_res is not None and cancel_res.status == "done"

    pulled = registry.query("t1")
    assert pulled is not None and pulled.status == "done" and pulled.output == "res-a"
    assert registry.claim_completion("t1") is None
    assert registry.query("t1") is None

    # Complete t2, claim via push -> subsequent query returns None.
    release_b.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    pushed = registry.claim_completion("t2")
    assert pushed is not None and pushed.status == "done" and pushed.output == "res-b"
    assert registry.query("t2") is None
    assert changes[-1] == ()


async def test_task_registry_cancel_waits_for_cleanup_and_suppresses_push() -> None:
    completed: list[TaskResult] = []
    registry = TaskRegistry(max_running=2, on_complete=completed.append)
    cleaned = asyncio.Event()

    async def slow_cleanup() -> str:
        try:
            await asyncio.sleep(60)
            return "never"
        finally:
            await asyncio.sleep(0.02)
            cleaned.set()

    task = registry.start(kind="shell", label="sleep 60", runner=slow_cleanup)
    await asyncio.sleep(0)
    status, res = registry.cancel(task.id)
    assert status == "cancelled"
    assert res is not None and res.status == "cancelled"
    assert registry.running() == ()
    assert completed == []
    await registry.cancel_all()
    assert cleaned.is_set()

    # Same-tick cancel before task execution still awaits the cleanup hook.
    hook_ran = asyncio.Event()

    async def never_starts() -> str:
        await asyncio.sleep(60)
        return "never"

    t_early = registry.start(
        kind="shell",
        label="instant cancel",
        runner=never_starts,
        cleanup=lambda: _set_event(hook_ran),
    )
    status_early, _ = registry.cancel(t_early.id)
    assert status_early == "cancelled"
    await registry.cancel_all()
    assert hook_ran.is_set()

    async def instant() -> str:
        return "done"

    t2 = registry.start(kind="test", label="instant", runner=instant)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert len(registry.active()) == 1
    await registry.cancel_all()
    assert registry.active() == ()
    assert registry.claim_completion(t2.id) is None


async def _set_event(ev: asyncio.Event) -> None:
    ev.set()


async def test_task_registry_failure_becomes_failed_result() -> None:
    completed: list[TaskResult] = []
    registry = TaskRegistry(max_running=2, on_complete=completed.append)

    async def boom() -> str:
        raise ValueError("kaboom")

    task = registry.start(kind="test", label="boom", runner=boom)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert len(completed) == 1
    assert completed[0].id == task.id
    assert completed[0].status == "failed"
    assert "kaboom" in completed[0].output


async def test_turn_queue_separates_and_batches_background_entries() -> None:
    batches: list[tuple[tuple[str, ...], bool, bool]] = []

    async def execute_batch(entries: tuple[QueuedInput, ...], command_batch: bool):
        batches.append(
            (
                tuple(e.text for e in entries),
                command_batch,
                entries[0].background,
            )
        )
        return lambda: [e.completion.set_result("ok") for e in entries if not e.completion.done()]

    queue = TurnQueue(
        execute_batch=execute_batch,
        is_closed=lambda: False,
        is_busy=lambda: False,
        local_command=lambda: None,
        notice=lambda _text: None,
    )
    user_fut = queue.enqueue("hello")
    queue.enqueue_background("t1")
    queue.enqueue_background("t2")
    user_fut2 = queue.enqueue("world")
    await asyncio.gather(user_fut, user_fut2)
    await queue.wait_until_idle()

    assert batches == [
        (("hello",), False, False),
        (("t1", "t2"), False, True),
        (("world",), False, False),
    ]

    # discard_background leaves queued user prompts untouched.
    held = asyncio.Event()

    async def hold_execute(entries: tuple[QueuedInput, ...], command_batch: bool):
        if entries[0].text == "first":
            await held.wait()
        return lambda: [e.completion.set_result("ok") for e in entries if not e.completion.done()]

    queue2 = TurnQueue(
        execute_batch=hold_execute,
        is_closed=lambda: False,
        is_busy=lambda: False,
        local_command=lambda: None,
        notice=lambda _text: None,
    )
    f1 = queue2.enqueue("first")
    await asyncio.sleep(0)
    queue2.enqueue_background("t1")
    queue2.enqueue_background("t2")
    f_user = queue2.enqueue("keep me")
    assert queue2.discard_background("t1") == 1
    assert queue2.discard_background() == 1
    held.set()
    await asyncio.gather(f1, f_user)
    await queue2.wait_until_idle()


def test_shell_timeout_rules_and_background_unlimited() -> None:
    from on_core._internal.actions.tools.shell.shell import (
        SHELL_TIMEOUT_MAX_MS,
        SHELL_TIMEOUT_MS,
        _shell_timeout_seconds,
    )

    assert _shell_timeout_seconds(None) == SHELL_TIMEOUT_MS / 1000
    assert _shell_timeout_seconds(0) == SHELL_TIMEOUT_MS / 1000
    assert _shell_timeout_seconds(500) == 0.5
    assert _shell_timeout_seconds(999_999_999) == SHELL_TIMEOUT_MAX_MS / 1000

    # Background mode: omitted/0 timeout means no limit; explicit values stay bounded.
    assert _shell_timeout_seconds(None, background=True) is None
    assert _shell_timeout_seconds(0, background=True) is None
    assert _shell_timeout_seconds(500, background=True) == 0.5
    assert _shell_timeout_seconds(999_999_999, background=True) == SHELL_TIMEOUT_MAX_MS / 1000


async def test_background_shell_timeout_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from on_core._internal.actions.tools.shell import shell as shell_mod

    ws = tmp_path / "ws"
    ws.mkdir()
    seen: list[float | None] = []
    events = [asyncio.Event(), asyncio.Event()]

    async def fake_run(command, cwd, timeout_s, **kwargs):
        seen.append(timeout_s)
        return shell_mod.ShellResult(output="done", exit_code=0)

    def on_complete(_result: object) -> None:
        for event in events:
            if not event.is_set():
                event.set()
                return

    monkeypatch.setattr(shell_mod, "run_local_shell", fake_run)
    tasks = TaskRegistry(max_running=4, on_complete=on_complete)

    class _View:
        workspace = ws
        outputs_dir = tmp_path / "outputs"

    view = _View()
    view.tasks = tasks  # type: ignore[attr-defined]

    started = await run_shell(
        command="echo hi",
        mode="background",
        view=view,  # type: ignore[arg-type]
    )
    assert "no timeout" in started
    await asyncio.wait_for(events[0].wait(), timeout=5.0)

    started_bounded = await run_shell(
        command="echo hi",
        timeout=500,
        mode="background",
        view=view,  # type: ignore[arg-type]
    )
    assert "timeout 500 ms" in started_bounded
    await asyncio.wait_for(events[1].wait(), timeout=5.0)

    assert seen == [None, 0.5]


async def test_shell_background_mode_cancel_and_stop_turn_isolation(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    async with Engine() as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        await session.start()
        try:
            view = runtime.tool_view()
            started = await run_shell(
                command=f"{sys.executable} -c 'import time; time.sleep(10)'",
                mode="background",
                view=view,
            )
            assert "Started background task t1" in started
            assert len(session.snapshot().tasks) == 1

            # stop_current_turn leaves background tasks running.
            session.stop_current_turn()
            assert len(session.snapshot().tasks) == 1
            assert "background_tasks (1 active):" in runtime._render_agent_status()
            assert "t1 [shell] running:" in runtime._render_agent_status()

            listed = await manage_tasks(view=view)
            assert "t1 [shell] running" in listed
            checked = await manage_tasks(id="t1", view=view)
            assert "still running" in checked

            assert "Error:" in await manage_tasks(cancel=True, view=view)
            assert "Error:" in await manage_tasks(id="t999", view=view)

            cancelled = await manage_tasks(id="t1", cancel=True, view=view)
            assert "Cancelled background task t1" in cancelled
            assert session.snapshot().tasks == ()
            assert "background_tasks" not in runtime._render_agent_status()

            from on_core._internal.loop.tool_dispatch import validate_tool_args

            assert (
                validate_tool_args(
                    runtime.tools["shell"],
                    "shell",
                    {"command": "echo hi", "mode": "invalid"},
                )
                == "Error: shell.mode must be one of: serial, parallel, background"
            )
            with pytest.raises(ValueError, match="mode must be one of"):
                await run_shell(command="echo hi", mode="invalid", view=view)

            session.switch_agent("plan")
            from on_core._internal.loop.tool_dispatch import authorize_tool_call

            denial = await authorize_tool_call(
                runtime.tools["shell"],
                "shell",
                {"command": "echo hi", "mode": "background"},
                session=runtime,
                bridge=runtime._bridge,
                approval_mode=runtime.approval_mode,
            )
            assert denial is not None and "not available in plan mode" in denial.lower()
            assert session.snapshot().tasks == ()
        finally:
            await session.close()


async def test_clear_and_close_cancel_background_tasks(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    command = f"{sys.executable} -c 'import time; time.sleep(10)'"

    async with Engine() as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        await session.start()
        try:
            started = await run_shell(
                command=command,
                mode="background",
                view=runtime.tool_view(),
            )
            assert "Started background task t1" in started
            assert len(session.snapshot().tasks) == 1

            await session.cancel_background_tasks()
            session.clear_conversation()
            assert session.snapshot().tasks == ()

            started2 = await run_shell(
                command=command,
                mode="background",
                view=runtime.tool_view(),
            )
            assert "Started background task" in started2
            assert len(session.snapshot().tasks) == 1
        finally:
            await session.close()
        assert runtime.tasks.running() == ()


async def test_desktop_host_tasks_event_clear_and_remove_project(tmp_path: Path) -> None:
    from on_desktop.config import DesktopConfig
    from on_desktop.controller import DesktopController

    class _FakeWindow:
        width = 1200
        height = 800
        min_width = 960
        min_height = 640
        prevent_close = True
        title_bar_hidden = False
        title_bar_buttons_hidden = False
        bgcolor = None
        on_event = None

        async def destroy(self) -> None:
            return None

    class _FakePage:
        def __init__(self) -> None:
            self.window = _FakeWindow()
            self.services = []
            self.tasks: list[asyncio.Task[object]] = []

        def update(self) -> None:
            return None

        def run_task(self, handler, *args, **kwargs):
            task = asyncio.create_task(handler(*args, **kwargs))
            self.tasks.append(task)
            return task

    ws = tmp_path / "proj"
    ws.mkdir()
    page = _FakePage()
    command = f"{sys.executable} -c 'import time; time.sleep(10)'"

    async with Engine(data_dir=tmp_path / "data") as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        host = DesktopController(
            page,  # type: ignore[arg-type]
            engine,
            DesktopConfig(),
            tmp_path / "data" / "desktop.json",
            persist=False,
        )
        await host.mount()
        await host.new_chat(ws)
        entry = host.active
        runtime = entry.session._session_orchestrator
        started = await run_shell(
            command=command,
            mode="background",
            view=runtime.tool_view(),
        )
        assert "Started background task" in started
        assert len(host._snapshot().conversation.tasks) == 1
        assert entry.session.snapshot().tasks[0].kind == "shell"

        # Issue #45: live background tasks block project removal.
        await host.remove_project(ws)
        assert entry.session.status().state == "started"
        assert entry.session.snapshot().tasks

        # Once the background task is cancelled, removal can close the session.
        await entry.session.cancel_background_tasks()
        await host.remove_project(ws)
        assert entry.session.status().state == "closed"
        for task in page.tasks:
            task.cancel()
        await asyncio.gather(*page.tasks, return_exceptions=True)
