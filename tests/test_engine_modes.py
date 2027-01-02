"""Tests for Engine, lifecycle, persistence, and subscribe()."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from on_core import Engine, contracts
from on_core._internal.primitives import persistence as _persistence


def test_engine_factory_validation() -> None:
    with pytest.raises(TypeError, match="data_dir"):
        Engine(123)  # type: ignore[arg-type]


async def test_engine_lifecycle_is_idempotent_and_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from on_core._internal.primitives import sandbox as _sandbox

    monkeypatch.setattr(
        _sandbox,
        "sandbox_status",
        lambda: _sandbox.SandboxStatus(enabled=True, backend="seatbelt"),
    )
    engine = Engine()
    status = engine.status()
    assert status.state == "created"
    assert status.model_configured is False
    assert isinstance(status.sandbox, contracts.SandboxStatusOutput)
    with pytest.raises(RuntimeError, match="not running"):
        engine.connections()

    assert await engine.start() == ()
    assert engine.status().state == "running"
    assert await engine.start() == ()  # idempotent

    await engine.shutdown()
    assert engine.status().state == "terminated"
    await engine.shutdown()  # idempotent

    with pytest.raises(RuntimeError, match="terminated"):
        await engine.start()
    with pytest.raises(RuntimeError, match="terminated"):
        engine.connections()


async def test_shutdown_during_start_cannot_be_overwritten_by_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #26 Scenario A: shutdown during MCP startup stays terminated."""
    from on_core._internal.primitives import sandbox as _sandbox

    monkeypatch.setattr(
        _sandbox,
        "sandbox_status",
        lambda: _sandbox.SandboxStatus(enabled=True, backend="seatbelt"),
    )
    engine = Engine()
    mcp_entered = asyncio.Event()
    release_mcp = asyncio.Event()
    mcp_closed = 0

    async def slow_mcp_start() -> tuple[str, ...]:
        mcp_entered.set()
        await release_mcp.wait()
        return ()

    async def record_mcp_close() -> None:
        nonlocal mcp_closed
        mcp_closed += 1

    monkeypatch.setattr(engine._mcp, "start", slow_mcp_start)
    monkeypatch.setattr(engine._mcp, "close", record_mcp_close)

    start_task = asyncio.create_task(engine.start())
    await mcp_entered.wait()

    shutdown_task = asyncio.create_task(engine.shutdown())
    await asyncio.sleep(0)
    assert engine.status().state == "terminated"

    release_mcp.set()
    with pytest.raises(RuntimeError, match="terminated"):
        await start_task
    await shutdown_task

    assert engine.status().state == "terminated"
    assert mcp_closed >= 2
    assert engine._shutdown_complete is True


async def test_engine_start_can_retry_after_mcp_start_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #120: a failed start rolls back MCP without making retry impossible."""
    from on_core._internal.actions import mcp as mcp_mod
    from on_core._internal.primitives import sandbox as _sandbox

    monkeypatch.setattr(
        _sandbox,
        "sandbox_status",
        lambda: _sandbox.SandboxStatus(enabled=True, backend="seatbelt"),
    )
    calls = 0
    original_start = mcp_mod.McpManager.start

    async def flaky_start(self: mcp_mod.McpManager) -> tuple[str, ...]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("mcp boom")
        return await original_start(self)

    monkeypatch.setattr(mcp_mod.McpManager, "start", flaky_start)
    engine = Engine(tmp_path / "data")
    with pytest.raises(RuntimeError, match="mcp boom"):
        await engine.start()
    assert engine.status().state == "created"

    assert await engine.start() == ()
    assert engine.status().state == "running"
    assert calls == 2
    await engine.shutdown()


async def test_cancelled_shutdown_completes_cleanup_on_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #26 Scenario B: retrying shutdown after cancel finishes cleanup."""
    from on_core._internal.primitives import sandbox as _sandbox

    monkeypatch.setattr(
        _sandbox,
        "sandbox_status",
        lambda: _sandbox.SandboxStatus(enabled=True, backend="seatbelt"),
    )
    ws = tmp_path / "ws"
    ws.mkdir()

    engine = Engine()
    await engine.start()
    s1 = engine.create_session(ws)
    s2 = engine.create_session(ws)
    await s1.start()
    await s2.start()

    close_entered = asyncio.Event()
    release_close = asyncio.Event()
    orig_s1_close = s1.close
    mcp_closed = 0

    async def blocking_s1_close() -> None:
        close_entered.set()
        await release_close.wait()
        await orig_s1_close()

    async def record_mcp_close() -> None:
        nonlocal mcp_closed
        mcp_closed += 1

    monkeypatch.setattr(s1, "close", blocking_s1_close)
    monkeypatch.setattr(engine._mcp, "close", record_mcp_close)

    first = asyncio.create_task(engine.shutdown())
    await close_entered.wait()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first

    # Engine is terminated immediately, but cleanup is not complete yet.
    assert engine.status().state == "terminated"
    assert engine._shutdown_complete is False
    assert s2.status().state == "started"
    assert mcp_closed == 0

    # Retrying shutdown finishes closing remaining session, MCP, and listeners.
    release_close.set()
    await engine.shutdown()
    assert engine._shutdown_complete is True
    assert not engine._sessions
    assert s1.status().state == "closed"
    assert s2.status().state == "closed"
    assert mcp_closed == 1
    assert engine._change_listeners == []

    # Subsequent shutdown is a no-op.
    await engine.shutdown()
    assert mcp_closed == 1


async def test_local_mode_persists_settings_and_session_data(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    data_dir = tmp_path / "data"

    async with Engine(data_dir) as engine:
        assert engine.status().model_configured is False
        assert engine.config_dir == str(data_dir.resolve())
        assert engine.skills_dir == str((data_dir / "skills").resolve())
        assert engine.mcp_config_path == str((data_dir / "mcp.json").resolve())
        assert engine.permissions_config_path == str((data_dir / "permissions.json").resolve())

        engine.update_runtime_config(compact_at_percent=90)
        assert engine.config.compact_at_percent == 90
        with pytest.raises(ValueError, match="compact_at_percent"):
            engine.update_runtime_config(compact_at_percent=91)
        engine.update_runtime_config(compact_at_percent=60)
        assert engine.config.compact_at_percent == 60
        engine.save_connection(
            contracts.ConnectionInput(
                name="tmp2",
                api_key="k2",
                default_model="gpt-4.1-mini",
            )
        )
        assert {c.name for c in engine.connections()} == {"tmp2"}
        engine.save_permissions(contracts.ShellRules(deny=("danger *",), confirm=()))
        assert engine.permissions().shell_rules.deny == ("danger *",)
        mem = engine.save_memory(contracts.MemoryInput(content="Persisted memory"))
        assert len(engine.memories()) == 1
        engine.delete_memory(mem.id)
        await engine.save_mcp_server(
            contracts.McpServerInput(name="m", transport="stdio", command="echo", enabled=False)
        )
        await engine.delete_mcp_server("m")
        assert engine.mcp_servers() == ()

        session = engine.create_session(ws)
        await session.start()
        engine.save_session(session)
        await session.close()

    async with Engine(data_dir) as reopened:
        assert reopened.config.compact_at_percent == 60
        assert [c.name for c in reopened.connections()] == ["tmp2"]
        restored = reopened.restore_sessions()
        assert len(restored.sessions) == 1


async def test_local_mode_isolates_custom_data_dirs(tmp_path: Path) -> None:
    dir_a = tmp_path / "profile-a"
    dir_b = tmp_path / "profile-b"
    default_user_dir = _persistence.user_dir()

    async with Engine(dir_a) as a, Engine(data_dir=dir_b) as b:
        assert a.config_dir == str(dir_a.resolve())
        assert b.config_dir == str(dir_b.resolve())

        a.save_connection(contracts.ConnectionInput(name="ca", api_key="ka"))
        b.save_connection(contracts.ConnectionInput(name="cb", api_key="kb"))
        a.save_memory(contracts.MemoryInput(content="mem-a"))
        b.save_memory(contracts.MemoryInput(content="mem-b"))
        assert [c.name for c in a.connections()] == ["ca"]
        assert [c.name for c in b.connections()] == ["cb"]
        assert [m.content for m in a.memories()] == ["mem-a"]
        assert [m.content for m in b.memories()] == ["mem-b"]

    assert not default_user_dir.exists()
    async with Engine(dir_a) as reopened:
        assert [c.name for c in reopened.connections()] == ["ca"]
        assert [m.content for m in reopened.memories()] == ["mem-a"]


async def test_subscribe_emits_typed_domains_and_isolates_errors() -> None:
    seen: list[contracts.SettingsDomain] = []

    def boom(_domain: contracts.SettingsDomain) -> None:
        raise RuntimeError("broken UI subscriber")

    async with Engine() as engine:
        with pytest.raises(TypeError):
            engine.subscribe("not-callable")  # type: ignore[arg-type]
        unsub_boom = engine.subscribe(boom)
        unsub_seen = engine.subscribe(seen.append)

        engine.update_runtime_config(compact_at_percent=65)
        engine.save_connection(contracts.ConnectionInput(name="c1", api_key="k1"))
        engine.save_permissions(contracts.ShellRules(deny=("bad *",), confirm=()))
        mem = engine.save_memory(contracts.MemoryInput(content="note"))
        engine.delete_memory(mem.id)
        await engine.save_mcp_server(
            contracts.McpServerInput(name="srv", transport="stdio", command="echo", enabled=False)
        )

        unsub_seen()
        unsub_seen()  # idempotent
        unsub_boom()
        engine.update_runtime_config(compact_at_percent=75)

    assert seen == ["config", "connections", "permissions", "memories", "memories", "mcp"]


def test_user_dir_uses_platform_standard_paths_when_packaged(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_home = tmp_path / "home"
    monkeypatch.setattr(_persistence, "_is_packaged", lambda: True)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: fake_home))

    monkeypatch.setattr(_persistence.sys, "platform", "darwin")
    monkeypatch.setattr(_persistence, "_is_windows", lambda: False)
    assert _persistence.user_dir() == fake_home / "Library" / "Application Support" / "OnHarness"

    monkeypatch.setattr(_persistence.sys, "platform", "win32")
    monkeypatch.setattr(_persistence, "_is_windows", lambda: True)
    win_appdata = tmp_path / "roaming"
    monkeypatch.setenv("APPDATA", str(win_appdata))
    assert _persistence.user_dir() == win_appdata / "OnHarness"
    monkeypatch.delenv("APPDATA")
    assert _persistence.user_dir() == fake_home / "AppData" / "Roaming" / "OnHarness"

    monkeypatch.setattr(_persistence.sys, "platform", "linux")
    monkeypatch.setattr(_persistence, "_is_windows", lambda: False)
    xdg_data = tmp_path / "xdg"
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_data))
    assert _persistence.user_dir() == xdg_data / "on-harness"
    monkeypatch.setenv("XDG_DATA_HOME", "relative/ignored")
    assert _persistence.user_dir() == fake_home / ".local" / "share" / "on-harness"
    monkeypatch.delenv("XDG_DATA_HOME")
    assert _persistence.user_dir() == fake_home / ".local" / "share" / "on-harness"


async def test_engine_guards_background_tasks_and_pending_inputs(tmp_path: Path) -> None:
    """Issue #235: remove_project, delete_session, and IDLE gate reject live work."""
    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"

    async with Engine(data) as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        session = engine.create_session(ws)
        await session.start()
        engine.save_session(session, metadata={"title": "Live work"})

        # 1. Running background task blocks remove_project and delete_session even when not busy.
        gate = asyncio.Event()

        async def slow_task() -> str:
            await gate.wait()
            return "done"

        session._session_orchestrator.tasks.start(kind="shell", label="sleep", runner=slow_task)
        assert session.busy is False
        assert len(session.snapshot().tasks) == 1

        with pytest.raises(RuntimeError, match="Stop running conversations"):
            engine.remove_project(ws)
        with pytest.raises(RuntimeError, match="Cannot delete a session while a turn"):
            engine.delete_session(session.session_id)
        assert len(engine.projects()) == 1

        await session.cancel_background_tasks()
        assert session.snapshot().tasks == ()

        # 2. Queued pending input (before turn enters busy scope) blocks deletion and MCP IDLE gate.
        fut = session.submit("/help")
        assert session.busy is False
        assert session.status().pending_inputs == ("/help",)
        assert engine.settings_capabilities().mcp_servers is False

        with pytest.raises(RuntimeError, match="Cannot change MCP servers"):
            await engine.save_mcp_server(
                contracts.McpServerInput(name="m", transport="stdio", command="echo", enabled=False)
            )
        with pytest.raises(RuntimeError, match="Stop running conversations"):
            engine.remove_project(ws)
        with pytest.raises(RuntimeError, match="Cannot delete a session while a turn"):
            engine.delete_session(session.session_id)

        await fut
        await session.wait_until_idle()
        assert engine.settings_capabilities().mcp_servers is True

        # Once truly idle, deletion and removal succeed cleanly.
        engine.delete_session(session.session_id)
        engine.remove_project(ws)
        assert engine.projects() == ()
        await session.close()

