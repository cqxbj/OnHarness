"""Tests for SessionArchive, atomic session_store, TurnQueue, and close tombstones."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from on_core import Engine, contracts
from on_core._internal.loop import session_store as _store
from on_core._internal.loop.queue import TurnQueue
from on_core._internal.loop.session_models import (
    SessionArchive,
    SessionArchiveError,
    decode_archive,
    encode_archive,
)
from on_core._internal.primitives import persistence as _persistence
from on_core._internal.state.checklist import ChecklistItemInternal


def test_session_archive_round_trip_and_validation(tmp_path: Path) -> None:
    archive = SessionArchive(
        session_id="a" * 32,
        workspace=tmp_path,
        agent="build",
        messages=(
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ),
        usage={"last_prompt_tokens": 12, "last_completion_tokens": 3},
        checklist=(ChecklistItemInternal(content="step 1", status="in_progress"),),
    )
    encoded = encode_archive(archive)
    # Mutating encoded copy must not affect original dataclass fields.
    encoded["messages"][1]["content"] = "mutated"  # type: ignore[index]
    assert archive.messages[1]["content"] == "hi"

    restored = decode_archive(
        encode_archive(archive),
        session_id=archive.session_id,
        workspace=archive.workspace,
    )
    assert restored.session_id == archive.session_id
    assert restored.checklist == archive.checklist
    assert restored.usage["last_prompt_tokens"] == 12
    encoded = encode_archive(archive)
    assert "session_id" not in encoded
    assert "workspace" not in encoded

    # Legacy archives using "todos" still decode into checklist cleanly.
    legacy_payload = encode_archive(archive)
    legacy_payload["todos"] = legacy_payload.pop("checklist")
    assert (
        decode_archive(
            legacy_payload,
            session_id=archive.session_id,
            workspace=archive.workspace,
        ).checklist
        == archive.checklist
    )

    with pytest.raises(SessionArchiveError):
        decode_archive(
            {"archive_version": 999},
            session_id=archive.session_id,
            workspace=archive.workspace,
        )


async def test_session_persistence_order_restore_dedup_and_missing_workspace(
    tmp_path: Path,
) -> None:
    ws_a = tmp_path / "ws-a"
    ws_b = tmp_path / "ws-b"
    ws_a.mkdir()
    ws_b.mkdir()

    async with Engine() as engine:
        s1 = engine.create_session(ws_a)
        s2 = engine.create_session(ws_b)
        engine.save_session(s1, metadata={"title": "First"})
        engine.save_session(s2, metadata={"title": "Second"})
        id1, id2 = s1.session_id, s2.session_id
        projects_root = _persistence.projects_dir()

        # Set deterministic created_at values in each project's metadata so s2
        # sorts before s1 (most recently created first), even after s1 updates.
        for workspace, sid, ts in ((ws_a, id1, 1_000.0), (ws_b, id2, 2_000.0)):
            meta_path = _store.project_meta_path(projects_root, workspace)
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for entry in meta["sessions"]:
                if entry["id"] == sid:
                    entry["created_at"] = ts
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
        engine.save_session(s1, metadata={"title": "First (updated)"})
        s1_meta = json.loads(
            _store.project_meta_path(projects_root, ws_a).read_text(encoding="utf-8")
        )
        assert s1_meta["sessions"][0]["created_at"] == 1_000.0
        s1_payload = json.loads(
            _store.record_path(projects_root, ws_a, id1).read_text(encoding="utf-8")
        )
        assert s1_payload["session_id"] == id1
        assert set(s1_payload) == {"version", "session_id", "archive", "extra"}
        assert "workspace" not in s1_payload["archive"]

        # Restoring while live reuses the existing handles instead of duplicating.
        result = engine.restore_sessions()
        assert isinstance(result, contracts.RestoreSessionsOutput)
        assert result.warnings == ()
        assert [item.session for item in result.sessions] == [s2, s1]

    projects_root = _persistence.projects_dir()
    bad_id = "f" * 32
    bad_path = _store.record_path(projects_root, ws_a, bad_id)
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_text("{not valid json", encoding="utf-8")
    meta_path = _store.project_meta_path(projects_root, ws_a)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["sessions"].append({"id": bad_id, "created_at": 500.0})
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    # Remove ws_b so missing-workspace restoration is exercised (no fallback substitution).
    ws_b.rmdir()

    async with Engine() as reopened:
        result = reopened.restore_sessions()
        assert [item.session.session_id for item in result.sessions] == [id2, id1]
        assert [item.metadata["title"] for item in result.sessions] == ["Second", "First (updated)"]
        missing_session = result.sessions[0].session
        assert Path(missing_session.snapshot().workspace) == ws_b.resolve()
        assert missing_session.status().workspace_available is False
        assert missing_session.status().settings_editable is False
        assert any(id2 in w and "read-only archive" in w for w in result.warnings)
        assert any(bad_id in w for w in result.warnings)

        s3 = reopened.create_session(ws_a)
        reopened.save_session(s3, metadata={"title": "Third"})
        assert _store.record_path(projects_root, ws_a, s3.session_id).exists()

        reopened.delete_session(id1)
        assert not _store.record_path(projects_root, ws_a, id1).exists()
        meta_after = json.loads(meta_path.read_text(encoding="utf-8"))
        assert id1 not in [entry["id"] for entry in meta_after["sessions"]]


async def test_session_save_rolls_back_payload_when_project_commit_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    async with Engine(data) as engine:
        session = engine.create_session(ws)
        projects_root = data / "projects"
        original_write_project = _store._write_project

        def fail_project_write(_base: Path, _record: object) -> None:
            raise _store.SessionStoreError("disk full")

        monkeypatch.setattr(_store, "_write_project", fail_project_write)
        with pytest.raises(_store.SessionStoreError, match="disk full"):
            engine.save_session(session, metadata={"title": "First"})
        assert not _store.record_path(projects_root, ws, session.session_id).exists()
        assert not _store.project_meta_path(projects_root, ws).exists()

        monkeypatch.setattr(_store, "_write_project", original_write_project)
        engine.save_session(session, metadata={"title": "First"})
        project_meta = _store.project_meta_path(projects_root, ws)
        assert project_meta.is_file()
        created_before = json.loads(project_meta.read_text(encoding="utf-8"))["created_at"]

        # Updating an already registered session rewrites only its payload.
        def unexpected_project_write(_base: Path, _record: object) -> None:
            raise AssertionError("existing session save must not rewrite project metadata")

        monkeypatch.setattr(_store, "_write_project", unexpected_project_write)
        engine.save_session(session, metadata={"title": "Updated"})
        assert json.loads(project_meta.read_text(encoding="utf-8"))["created_at"] == created_before
        record = json.loads(
            _store.record_path(projects_root, ws, session.session_id).read_text(encoding="utf-8")
        )
        assert record["extra"]["title"] == "Updated"
        await session.close()


async def test_remove_project_hides_project_before_payload_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    async with Engine(data) as engine:
        session = engine.create_session(ws)
        engine.save_session(session, metadata={"title": "Keep me?"})
        session_id = session.session_id
        await session.close()

        def fail_cleanup(_path: Path) -> None:
            raise OSError("cleanup blocked")

        monkeypatch.setattr(_store.shutil, "rmtree", fail_cleanup)
        engine.remove_project(ws)
        assert engine.projects() == ()
        assert engine.restore_sessions().sessions == ()
        assert not _store.project_meta_path(data / "projects", ws).exists()
        visible = [p.name for p in (data / "projects").iterdir() if not p.name.startswith(".")]
        assert session_id not in visible


async def test_turn_queue_cancelling_local_command_resolves_future() -> None:
    started = asyncio.Event()
    executed_batches: list[tuple[str, ...]] = []

    async def execute_batch(batch, _is_cmd) -> None:
        executed_batches.append(tuple(x.text for x in batch))
        for item in batch:
            item.completion.set_result("ok")

    async def slow_local_command(_text: str) -> bool:
        started.set()
        await asyncio.sleep(10)
        return True

    queue = TurnQueue(
        execute_batch=execute_batch,
        is_closed=lambda: False,
        is_busy=lambda: False,
        local_command=lambda: slow_local_command,
        notice=lambda _text: None,
    )
    fut = queue.enqueue("/slow-ui")
    await started.wait()
    await queue.close()
    assert fut.cancelled()
    assert executed_batches == []


async def test_turn_queue_stop_before_run_batch_does_not_rerun_batch() -> None:
    """Issue #67: cancelling turn_task before _run_batch starts drops that batch only."""
    executed_batches: list[tuple[tuple[str, ...], bool]] = []

    async def execute_batch(batch, is_cmd: bool) -> None:
        executed_batches.append((tuple(x.text for x in batch), is_cmd))
        for item in batch:
            item.completion.set_result("ok")

    queue = TurnQueue(
        execute_batch=execute_batch,
        is_closed=lambda: False,
        is_busy=lambda: False,
        local_command=lambda: None,
        notice=lambda _text: None,
    )

    # Single batch cancelled before _run_batch executes must not run afterwards.
    fut = queue.enqueue("hello")
    await asyncio.sleep(0)
    queue.stop_current_turn()
    await queue.wait_until_idle()
    assert fut.cancelled()
    assert executed_batches == []

    # Later queued entries stay pending and still execute normally.
    fut1 = queue.enqueue("hello")
    fut2 = queue.enqueue("/next")
    await asyncio.sleep(0)
    queue.stop_current_turn()
    await queue.wait_until_idle()
    assert fut1.cancelled()
    assert fut2.result() == "ok"
    assert executed_batches == [(("/next",), True)]


async def test_closed_session_becomes_inert_tombstone(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    async with Engine() as engine:
        engine.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        session = engine.create_session(ws)
        await session.start()
        await session.close()
        await session.close()  # idempotent

        assert session.status().state == "closed"
        with pytest.raises(RuntimeError, match="closed"):
            session.submit("hello")
        with pytest.raises(RuntimeError, match="closed"):
            session.set_reasoning_effort("high")
        with pytest.raises(RuntimeError, match="closed"):
            session.switch_agent("build")


async def test_close_during_shell_environment_prevents_start_and_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from on_core._internal.loop import session_orchestrator as _orch

    ws = tmp_path / "ws"
    ws.mkdir()
    entered = asyncio.Event()
    release = asyncio.Event()
    emitted_events: list[object] = []

    async def fake_shell_env() -> dict[str, str]:
        entered.set()
        await release.wait()
        return {}

    monkeypatch.setattr(_orch, "shell_environment", fake_shell_env)

    async with Engine() as engine:
        session = engine.create_session(ws)
        hooks = session._session_orchestrator._env.hooks
        orig_emit = hooks.emit

        async def record_emit(event: object) -> None:
            emitted_events.append(event)
            await orig_emit(event)  # type: ignore[arg-type]

        monkeypatch.setattr(hooks, "emit", record_emit)

        start_task = asyncio.create_task(session.start())
        await entered.wait()
        await session.close()
        release.set()

        with pytest.raises(RuntimeError, match="closed"):
            await start_task

        assert session.status().state == "closed"
        assert emitted_events == []
        with pytest.raises(RuntimeError, match="closed"):
            session.submit("hello")


async def test_close_during_session_start_hook_keeps_session_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from on_core._internal.guards.hooks import SessionStartHookEvent, SessionStopHookEvent

    ws = tmp_path / "ws"
    ws.mkdir()
    entered = asyncio.Event()
    release = asyncio.Event()
    emitted_types: list[type[object]] = []

    async with Engine() as engine:
        session = engine.create_session(ws)
        hooks = session._session_orchestrator._env.hooks

        async def blocking_emit(event: object) -> None:
            emitted_types.append(type(event))
            if isinstance(event, SessionStartHookEvent):
                entered.set()
                await release.wait()

        monkeypatch.setattr(hooks, "emit", blocking_emit)

        start_task = asyncio.create_task(session.start())
        await entered.wait()
        await session.close()
        release.set()

        with pytest.raises(RuntimeError, match="closed"):
            await start_task

        assert session.status().state == "closed"
        assert SessionStartHookEvent in emitted_types
        assert SessionStopHookEvent not in emitted_types
        with pytest.raises(RuntimeError, match="closed"):
            session.submit("hello")


def test_write_json_handles_unpaired_surrogates_and_preserves_error_types(
    tmp_path: Path,
) -> None:
    # Normal Unicode stays readable UTF-8.
    normal = tmp_path / "normal.json"
    _persistence.write_json(normal, {"msg": "你好"})
    assert '"你好"' in normal.read_text(encoding="utf-8")

    # Unpaired surrogates fall back to JSON \uXXXX escapes and round-trip losslessly.
    surrogate = tmp_path / "surrogate.json"
    payload = {"msg": "bad \ud800 and \udcff name", "key_\ud801": "ok"}
    _persistence.write_json(surrogate, payload)
    assert _persistence.read_json_object(surrogate) == payload

    # Serialization failures keep their original TypeError/ValueError classes.
    bad_type = tmp_path / "bad_type.json"
    with pytest.raises(TypeError, match="could not serialize bad_type.json"):
        _persistence.write_json(bad_type, {"bad": {1, 2}})

    cycle: dict[str, object] = {}
    cycle["self"] = cycle
    bad_value = tmp_path / "bad_value.json"
    with pytest.raises(ValueError, match="could not serialize bad_value.json"):
        _persistence.write_json(bad_value, cycle)


async def test_restore_missing_workspace_clamps_to_plan_mode_and_rejects_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #172: missing workspace keeps original path, clamps to plan, and blocks build."""
    import shutil

    from on_core._internal.loop import session_orchestrator, tool_dispatch
    from on_core._internal.primitives.sandbox import SandboxStatus
    from on_desktop.restore import load_restored
    from on_desktop.state.transcript import Transcript
    from on_desktop.state.transcript_codec import encode_transcript

    up = SandboxStatus(enabled=True, backend="seatbelt")
    monkeypatch.setattr(session_orchestrator, "sandbox_status", lambda: up)
    monkeypatch.setattr(tool_dispatch, "sandbox_status", lambda: up)

    data = tmp_path / "data"
    proj_deleted = tmp_path / "proj_deleted"
    proj_alive = tmp_path / "proj_alive"
    proj_deleted.mkdir()
    proj_alive.mkdir()

    async with Engine(data_dir=data) as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        s_del = engine.create_session(proj_deleted)
        s_alive = engine.create_session(proj_alive)
        assert s_del.snapshot().agent_name == "build"
        assert s_alive.snapshot().agent_name == "build"
        engine.save_session(
            s_del,
            metadata={"title": "Deleted", "transcript": encode_transcript(Transcript(items=[]))},
        )
        engine.save_session(
            s_alive,
            metadata={"title": "Alive", "transcript": encode_transcript(Transcript(items=[]))},
        )
        del_id, alive_id = s_del.session_id, s_alive.session_id
        await s_del.close()
        await s_alive.close()

    shutil.rmtree(proj_deleted)

    async with Engine(data_dir=data) as engine_desktop:
        restored_items, warnings = await load_restored(engine_desktop)
        by_id = {item.session.session_id: item.session for item in restored_items}
        s_missing = by_id[del_id]
        s_ok = by_id[alive_id]

        assert Path(s_missing.snapshot().workspace) == proj_deleted.resolve()
        assert Path(s_missing.snapshot().workspace) != Path.home().resolve()
        assert s_missing.status().workspace_available is False
        assert s_missing.status().settings_editable is False
        assert any(del_id in w and "read-only archive" in w for w in warnings)
        await s_missing.start()
        with pytest.raises(RuntimeError, match="read-only archive"):
            s_missing.submit("hello")
        with pytest.raises(RuntimeError, match="read-only archive"):
            await s_missing.compact()
        with pytest.raises(RuntimeError, match="read-only archive"):
            s_missing.switch_agent("plan")
        with pytest.raises(RuntimeError, match="read-only archive"):
            s_missing.switch_agent("build")
        with pytest.raises(RuntimeError, match="read-only archive"):
            s_missing.set_reasoning_effort("high")
        with pytest.raises(RuntimeError, match="read-only archive"):
            s_missing.set_web_search_enabled(True)

        # Alive project keeps its saved build mode and immediately locks if deleted live.
        assert Path(s_ok.snapshot().workspace) == proj_alive.resolve()
        assert s_ok.snapshot().agent_name == "build"
        assert s_ok.status().workspace_available is True
        shutil.rmtree(proj_alive)
        assert s_ok.status().workspace_available is False
        with pytest.raises(RuntimeError, match="read-only archive"):
            s_ok.switch_agent("plan")
        await s_missing.close()
        await s_ok.close()
        engine_desktop.delete_session(del_id)


async def test_turn_queue_and_session_bridge_isolate_unexpected_exceptions() -> None:
    """Issues #41 / #164: observer or batch errors never deadlock TurnQueue or abort emit."""
    from on_core._internal.loop.session_bridge import make_session_bridge
    from on_core.events import TurnStartedSessionEvent

    # 1. SessionBridge.emit isolates observer exceptions.
    def broken_sink(_event) -> None:
        raise RuntimeError("ui exploded")

    bridge = make_session_bridge(session_id="s1", on_event=broken_sink)
    bridge.emit(TurnStartedSessionEvent(user_messages=("hi",)))

    # 2. TurnQueue._drain settles failed batch future, drains queued items, and returns to idle.
    started = asyncio.Event()
    calls: list[tuple[str, ...]] = []

    async def flaky_batch(batch, _is_cmd: bool):
        texts = tuple(item.text for item in batch)
        calls.append(texts)
        if texts == ("boom",):
            started.set()
            await asyncio.sleep(0.03)
            raise RuntimeError("unexpected batch error")
        return lambda: [
            item.completion.set_result("recovered")
            for item in batch
            if not item.completion.done()
        ]

    queue = TurnQueue(
        execute_batch=flaky_batch,
        is_closed=lambda: False,
        is_busy=lambda: False,
        local_command=lambda: None,
        notice=lambda _msg: None,
    )
    fut1 = queue.enqueue("boom")
    await started.wait()
    fut2 = queue.enqueue("/ok")

    with pytest.raises(RuntimeError, match="unexpected batch error"):
        await asyncio.wait_for(fut1, timeout=2.0)
    assert await asyncio.wait_for(fut2, timeout=2.0) == "recovered"
    await asyncio.wait_for(queue.wait_until_idle(), timeout=2.0)
    assert queue.active is False
    assert calls == [("boom",), ("/ok",)]


async def test_load_restored_closes_sessions_with_invalid_desktop_metadata(
    tmp_path: Path,
) -> None:
    """Issue #43: skipping bad desktop metadata must close the wrapped Session."""
    from on_desktop.restore import load_restored
    from on_desktop.state.transcript import Transcript
    from on_desktop.state.transcript_codec import encode_transcript

    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    async with Engine(data_dir=data) as engine:
        session = engine.create_session(ws)
        engine.save_session(
            session,
            metadata={
                "title": 123,
                "transcript": encode_transcript(Transcript(items=[])),
            },
        )
        session_id = session.session_id
        await session.close()

    async with Engine(data_dir=data) as engine_desktop:
        restored, warnings = await load_restored(engine_desktop)
        assert restored == []
        assert any(
            session_id in warning and "Skipped saved session" in warning
            for warning in warnings
        )
        assert session_id not in engine_desktop._sessions  # noqa: SLF001


async def test_missing_and_swapped_workspace_sessions_stay_locked_and_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #234: missing-at-init and swapped pinned workspaces stay locked and fail closed."""
    from on_core._internal.actions.tools.files.edit import write_file
    from on_core._internal.loop import session_orchestrator, tool_dispatch
    from on_core._internal.primitives.confined_fs import PinnedRootError
    from on_core._internal.primitives.sandbox import SandboxStatus

    up = SandboxStatus(enabled=True, backend="seatbelt")
    monkeypatch.setattr(session_orchestrator, "sandbox_status", lambda: up)
    monkeypatch.setattr(tool_dispatch, "sandbox_status", lambda: up)

    ws_missing = tmp_path / "ws_missing"
    ws_live = tmp_path / "ws_live"
    victim = tmp_path / "victim"
    other = tmp_path / "other"
    for directory in (ws_missing, ws_live, victim, other):
        directory.mkdir()
    data = tmp_path / "data"

    async with Engine(data_dir=data) as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        s1 = engine.create_session(ws_missing)
        s2 = engine.create_session(ws_live)
        engine.save_session(s1, metadata={"title": "Missing"})
        engine.save_session(s2, metadata={"title": "Live"})
        id_missing, id_live = s1.session_id, s2.session_id
        await s1.close()
        await s2.close()

    ws_missing.rmdir()

    async with Engine(data_dir=data) as engine:
        restored = {
            item.session.session_id: item.session
            for item in engine.restore_sessions().sessions
        }
        s_missing = restored[id_missing]
        s_live = restored[id_live]
        await s_missing.start()
        await s_live.start()

        # 1. Planting a symlink (or new directory) at a missing workspace's path must NOT unlock it.
        try:
            ws_missing.symlink_to(victim, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks unavailable on this platform")

        assert s_missing.status().workspace_available is False
        assert s_missing.status().settings_editable is False
        with pytest.raises(RuntimeError, match="read-only archive"):
            s_missing.switch_agent("build")
        with pytest.raises(RuntimeError, match="read-only archive"):
            s_missing.submit("hello")
        with pytest.raises(PinnedRootError):
            write_file(
                str(ws_missing / "pwn.txt"),
                "escaped",
                workspace=s_missing._session_orchestrator.tool_view().workspace,
            )
        assert not (victim / "pwn.txt").exists()

        # Even replacing with a real directory keeps the restored archive read-only.
        ws_missing.unlink()
        ws_missing.mkdir()
        assert s_missing.status().workspace_available is False
        with pytest.raises(PinnedRootError):
            write_file(
                str(ws_missing / "pwn2.txt"),
                "escaped",
                workspace=s_missing._session_orchestrator.tool_view().workspace,
            )
        assert not (ws_missing / "pwn2.txt").exists()

        # 2. Swapping a live pinned workspace with a symlink or different dir immediately locks it.
        assert s_live.status().workspace_available is True
        ws_live_backup = tmp_path / "ws_live_backup"
        ws_live.rename(ws_live_backup)
        ws_live.symlink_to(victim, target_is_directory=True)
        assert s_live.status().workspace_available is False
        with pytest.raises(RuntimeError, match="read-only archive"):
            s_live.submit("hello")

        ws_live.unlink()
        other.rename(ws_live)
        assert s_live.status().workspace_available is False
        with pytest.raises(RuntimeError, match="read-only archive"):
            s_live.switch_agent("plan")

        await s_missing.close()
        await s_live.close()

