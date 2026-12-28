"""Tests for SessionArchive, atomic session_store, TurnQueue, and close tombstones."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from on_core import Engine, views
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

    restored = decode_archive(encode_archive(archive))
    assert restored.session_id == archive.session_id
    assert restored.checklist == archive.checklist
    assert restored.usage["last_prompt_tokens"] == 12

    # Legacy archives using "todos" still decode into checklist cleanly.
    legacy_payload = encode_archive(archive)
    legacy_payload["todos"] = legacy_payload.pop("checklist")
    assert decode_archive(legacy_payload).checklist == archive.checklist

    with pytest.raises(SessionArchiveError):
        decode_archive({"version": 999})


async def test_session_persistence_order_restore_dedup_and_fallback(tmp_path: Path) -> None:
    ws_a = tmp_path / "ws-a"
    ws_b = tmp_path / "ws-b"
    fallback = tmp_path / "fallback"
    ws_a.mkdir()
    ws_b.mkdir()
    fallback.mkdir()

    async with Engine() as engine:
        s1 = engine.create_session(ws_a)
        s2 = engine.create_session(ws_b)
        engine.save_session(s1, metadata={"title": "First"})
        engine.save_session(s2, metadata={"title": "Second"})
        id1, id2 = s1.session_id, s2.session_id

        # Set deterministic created_at values so s2 sorts before s1
        # (most recently created first), even after s1 is updated later.
        sessions_root = _persistence.sessions_dir()
        for sid, ts in ((id1, 1_000.0), (id2, 2_000.0)):
            rec_path = _store.record_path(sessions_root, sid)
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            rec["created_at"] = ts
            rec_path.write_text(json.dumps(rec), encoding="utf-8")
        engine.save_session(s1, metadata={"title": "First (updated)"})
        s1_saved = json.loads(_store.record_path(sessions_root, id1).read_text(encoding="utf-8"))
        assert s1_saved["created_at"] == 1_000.0

        # Restoring while live reuses the existing handles instead of duplicating.
        result = engine.restore_sessions()
        assert isinstance(result, views.RestoreSessionsOutput)
        assert result.warnings == ()
        assert [item.session for item in result.sessions] == [s2, s1]

    # Inject a corrupt record and a legacy/newer-version index.json; restore
    # skips the bad record with a warning and leaves index.json untouched.
    bad_id = "f" * 32
    bad_path = _store.record_path(sessions_root, bad_id)
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_text("{not valid json", encoding="utf-8")
    idx_path = sessions_root / "index.json"
    legacy_index = json.dumps({"version": 999, "order": ["future"]})
    idx_path.write_text(legacy_index, encoding="utf-8")

    # Remove ws_b so fallback_workspace is exercised.
    ws_b.rmdir()

    async with Engine() as reopened:
        result = reopened.restore_sessions(fallback_workspace=fallback)
        assert [item.session.session_id for item in result.sessions] == [id2, id1]
        assert [item.metadata["title"] for item in result.sessions] == ["Second", "First (updated)"]
        assert Path(result.sessions[0].session.snapshot().workspace) == fallback.resolve()
        assert any(bad_id in w for w in result.warnings)

        # Saving and deleting never create, overwrite, or depend on index.json.
        s3 = reopened.create_session(ws_a)
        reopened.save_session(s3, metadata={"title": "Third"})
        assert idx_path.read_text(encoding="utf-8") == legacy_index

        reopened.delete_session(id1)
        assert not _store.record_path(sessions_root, id1).exists()
        assert idx_path.read_text(encoding="utf-8") == legacy_index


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


async def test_closed_session_becomes_inert_tombstone(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()

    async with Engine() as engine:
        engine.save_connection(
            views.ConnectionInput(name="c", api_key="k", default_model="m")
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
