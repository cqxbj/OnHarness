"""Focused tests for the per-project session store (metadata + payloads)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from on_core import Engine
from on_core._internal.loop import session_store as store
from on_core._internal.primitives import persistence as persistence_mod


def _archive(token: str = "hello") -> dict[str, object]:
    return {
        "archive_version": 1,
        "agent": "build",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": token},
        ],
        "usage": {},
        "checklist": [],
    }


def _save_session(
    root: Path,
    workspace: Path,
    session_id: str,
    *,
    token: str | None = None,
    metadata: dict[str, object] | None = None,
) -> None:
    store.save(
        root,
        session_id,
        workspace,
        _archive(token or session_id),
        {"title": session_id} if metadata is None else metadata,
    )


def _write_meta(root: Path, workspace: Path, mutate) -> None:
    path = store.project_meta_path(root, workspace)
    document = json.loads(path.read_text(encoding="utf-8"))
    mutate(document)
    path.write_text(json.dumps(document), encoding="utf-8")


def _make_raw_project(root: Path, workspace: Path, payload: str | dict[str, object]) -> Path:
    project_dir = root / store.project_id(workspace)
    project_dir.mkdir(parents=True, exist_ok=True)
    meta = project_dir / store.PROJECT_META_NAME
    meta.write_text(
        payload if isinstance(payload, str) else json.dumps(payload),
        encoding="utf-8",
    )
    return meta


def test_add_project_layout_idempotency_and_ignored_entries(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "data" / "projects"

    assert store.load_projects(root) == ()
    record = store.add_project(root, ws)
    assert record.path == str(ws.resolve())
    assert record.sessions == ()
    assert store.add_project(root, f"{ws}/") == record

    project_dir = root / store.project_id(ws)
    meta_path = project_dir / store.PROJECT_META_NAME
    document = json.loads(meta_path.read_text(encoding="utf-8"))
    assert document["version"] == store.PROJECT_VERSION
    assert document["path"] == record.path
    assert document["sessions"] == []
    assert store.load_projects(root) == (record,)

    (root / ".removed-orphan").mkdir()
    (root / "empty-dir").mkdir()
    (root / "stray.txt").write_text("ignored", encoding="utf-8")
    assert store.load_projects(root) == (record,)


def test_project_id_matches_equivalent_workspace_paths(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    sub = ws / "sub"
    sub.mkdir(parents=True)

    canonical = str(ws.resolve())
    assert store.project_id(ws) == store.project_id(f"{ws}/")
    assert store.project_id(sub / "..") == store.project_id(canonical)
    assert store.project_id(f"{sub}/../") == store.project_id(canonical)


def _case_alias(path: Path) -> Path:
    swapped = path.name.swapcase()
    assert swapped != path.name
    return path.with_name(swapped)


def _same_directory(left: Path, right: Path) -> bool:
    try:
        return os.path.samefile(left, right)
    except OSError:
        return False


def _case_insensitive_os() -> SimpleNamespace:
    return SimpleNamespace(
        path=SimpleNamespace(samefile=lambda _left, _right: True),
        scandir=os.scandir,
    )


def test_normalize_project_path_canonicalizes_on_disk_case(tmp_path: Path) -> None:
    mixed = tmp_path / "MyApp"
    mixed.mkdir()
    sub = mixed / "SubDir"
    sub.mkdir()
    alias = _case_alias(mixed)
    canonical = str(mixed.resolve())
    normalized = persistence_mod.normalize_project_path(mixed)
    assert normalized == canonical
    assert persistence_mod.normalize_project_path(normalized) == normalized

    if _same_directory(mixed, alias):
        assert persistence_mod.normalize_project_path(alias) == canonical
        assert persistence_mod.normalize_project_path(alias / "subdir") == str(sub.resolve())
        assert persistence_mod.normalize_project_path(alias / "NewDir") == str(
            mixed.resolve() / "NewDir"
        )
    else:
        assert persistence_mod.normalize_project_path(alias) == str(alias.resolve())
        assert persistence_mod.normalize_project_path(alias / "NewDir") == str(
            alias.resolve() / "NewDir"
        )


def test_normalize_project_path_simulates_case_insensitive_fs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the folded-name + samefile branch on Linux/any filesystem."""
    mixed = tmp_path / "MyApp"
    mixed.mkdir()
    sub = mixed / "SubDir"
    sub.mkdir()
    monkeypatch.setattr(persistence_mod, "os", _case_insensitive_os())

    alias = tmp_path / "myapp"
    assert persistence_mod.normalize_project_path(alias) == str(mixed.resolve())
    assert persistence_mod.normalize_project_path(alias / "subdir") == str(sub.resolve())
    assert persistence_mod.normalize_project_path(alias / "NewDir") == str(
        mixed.resolve() / "NewDir"
    )


def test_normalize_project_path_samefile_rejection_keeps_spelling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mixed = tmp_path / "MyApp"
    mixed.mkdir()
    alias = _case_alias(mixed)

    def reject(_left: object, _right: object) -> bool:
        raise OSError("samefile unavailable")

    fake_os = SimpleNamespace(
        path=SimpleNamespace(samefile=reject),
        scandir=os.scandir,
    )
    monkeypatch.setattr(persistence_mod, "os", fake_os)
    assert persistence_mod.normalize_project_path(alias) == str(alias.resolve())


def test_normalize_project_path_scandir_failure_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mixed = tmp_path / "MyApp"
    mixed.mkdir()

    def deny(_path: object) -> object:
        raise PermissionError("denied")

    fake_os = SimpleNamespace(path=os.path, scandir=deny)
    monkeypatch.setattr(persistence_mod, "os", fake_os)
    assert persistence_mod.normalize_project_path(mixed) == str(mixed.resolve())


def test_normalize_project_path_missing_and_surrogate_paths(tmp_path: Path) -> None:
    missing = tmp_path / "MissingCase" / "Child"
    normalized = persistence_mod.normalize_project_path(missing)
    assert normalized == str(missing.resolve())
    assert persistence_mod.normalize_project_path(normalized) == normalized

    if sys.platform != "win32":
        weird = str(tmp_path / "bad-\udcff-dir")
        weird_normalized = persistence_mod.normalize_project_path(weird)
        assert weird_normalized == str(Path(weird).resolve())
        assert persistence_mod.normalize_project_path(weird_normalized) == weird_normalized


def test_normalize_project_path_symlink_case_alias(tmp_path: Path) -> None:
    mixed = tmp_path / "MyApp"
    mixed.mkdir()
    alias = _case_alias(mixed)
    target = alias if _same_directory(mixed, alias) else mixed
    link = tmp_path / "Link"
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this platform")
    assert persistence_mod.normalize_project_path(link) == persistence_mod.normalize_project_path(
        mixed
    )


def test_normalize_project_path_unicode_normalization_alias(tmp_path: Path) -> None:
    composed = tmp_path / "Caf\u00e9"
    decomposed = tmp_path / "Cafe\u0301"
    composed.mkdir()
    if _same_directory(composed, decomposed):
        assert persistence_mod.normalize_project_path(
            decomposed
        ) == persistence_mod.normalize_project_path(composed)
    else:
        assert persistence_mod.normalize_project_path(decomposed) == str(decomposed.resolve())


@pytest.mark.skipif(sys.platform != "linux", reason="Linux filesystems are case-sensitive")
def test_normalize_project_path_linux_keeps_distinct_case_dirs(tmp_path: Path) -> None:
    upper = tmp_path / "App"
    lower = tmp_path / "app"
    upper.mkdir()
    if _same_directory(upper, lower):
        pytest.skip("filesystem is case-insensitive")
    lower.mkdir()
    assert store.project_id(upper) != store.project_id(lower)
    assert persistence_mod.normalize_project_path(upper) == str(upper.resolve())
    assert persistence_mod.normalize_project_path(lower) == str(lower.resolve())


@pytest.mark.skipif(sys.platform != "win32", reason="Windows path semantics")
def test_normalize_project_path_windows_drive_and_case_alias(tmp_path: Path) -> None:
    mixed = tmp_path / "MyApp"
    mixed.mkdir()
    assert Path(persistence_mod.normalize_project_path(mixed)).drive
    alias = _case_alias(mixed)
    resolved = str(mixed.resolve())
    if _same_directory(mixed, alias):
        assert persistence_mod.normalize_project_path(alias) == resolved
        assert persistence_mod.normalize_project_path(alias / "NewDir") == str(
            mixed.resolve() / "NewDir"
        )
    else:
        assert persistence_mod.normalize_project_path(alias) == str(alias.resolve())


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS default APFS is case-insensitive")
def test_normalize_project_path_macos_default_volume_case_alias(tmp_path: Path) -> None:
    mixed = tmp_path / "MyApp"
    mixed.mkdir()
    alias = _case_alias(mixed)
    if not _same_directory(mixed, alias):
        pytest.skip("volume is case-sensitive")
    assert store.project_id(alias) == store.project_id(mixed)
    assert persistence_mod.normalize_project_path(alias / "Nested") == str(
        mixed.resolve() / "Nested"
    )


def test_project_id_canonicalizes_on_disk_path_case(tmp_path: Path) -> None:
    mixed = tmp_path / "MyApp"
    mixed.mkdir()
    alias = _case_alias(mixed)

    if _same_directory(mixed, alias):
        # Case-insensitive filesystem: every spelling maps to one project id,
        # including not-yet-created children under an existing mixed-case dir.
        assert store.project_id(alias) == store.project_id(mixed)
        assert store.project_id(alias / "newdir") == store.project_id(mixed / "newdir")
        root = tmp_path / "projects"
        record = store.add_project(root, mixed)
        assert store.add_project(root, alias) == record
        store.save(root, "a" * 32, alias, _archive())
        loaded = store.load_projects(root)
        assert [item.path for item in loaded] == [record.path]
        assert [entry.id for entry in loaded[0].sessions] == ["a" * 32]
    else:
        # Case-sensitive filesystem: differently-cased directories stay distinct.
        alias.mkdir()
        assert store.project_id(alias) != store.project_id(mixed)


async def test_engine_canonicalizes_workspace_case_for_sessions_and_store(
    tmp_path: Path,
) -> None:
    mixed = tmp_path / "MyApp"
    mixed.mkdir()
    alias = _case_alias(mixed)
    if not _same_directory(mixed, alias):
        pytest.skip("requires a case-insensitive filesystem")

    data = tmp_path / "data"
    canonical = str(mixed.resolve())
    async with Engine(data) as engine:
        engine.add_project(alias)
        session = engine.create_session(alias)
        assert session.snapshot().workspace == canonical
        engine.save_session(session, metadata={"title": "Cased"})
        restored = engine.restore_sessions()
        assert [item.session for item in restored.sessions] == [session]
        assert restored.sessions[0].session.snapshot().workspace == canonical
        engine.remove_project(mixed)
        assert engine.projects() == ()
        await session.close()


def test_load_projects_accepts_manual_path_case_edit(tmp_path: Path) -> None:
    ws = tmp_path / "MyProject"
    ws.mkdir()
    alias = _case_alias(ws)
    if not _same_directory(ws, alias):
        pytest.skip("requires a case-insensitive filesystem")

    root = tmp_path / "projects"
    record = store.add_project(root, ws)
    sid = "c" * 32
    store.save(root, sid, ws, _archive())
    meta_path = store.project_meta_path(root, ws)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["path"] = str(alias)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    warnings: list[str] = []
    loaded = store.load_projects(root, warnings=warnings)
    assert warnings == []
    assert [item.path for item in loaded] == [record.path]
    assert [entry.id for entry in loaded[0].sessions] == [sid]


async def test_engine_restores_after_manual_project_path_case_edit(tmp_path: Path) -> None:
    ws = tmp_path / "MyProject"
    ws.mkdir()
    alias = _case_alias(ws)
    if not _same_directory(ws, alias):
        pytest.skip("requires a case-insensitive filesystem")

    data = tmp_path / "data"
    async with Engine(data) as engine:
        session = engine.create_session(ws)
        engine.save_session(session, metadata={"title": "Edited"})
        session_id = session.session_id
        await session.close()

    meta_path = store.project_meta_path(data / "projects", ws)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["path"] = str(alias)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    async with Engine(data) as engine:
        restored = engine.restore_sessions()
        assert restored.warnings == ()
        assert [item.session.session_id for item in restored.sessions] == [session_id]
        assert restored.sessions[0].session.snapshot().workspace == str(ws.resolve())
        assert [project.path for project in engine.projects()] == [str(ws.resolve())]
        await restored.sessions[0].session.close()


def test_project_ordering_sorting_and_tie_break(tmp_path: Path) -> None:
    ws_a = tmp_path / "a"
    ws_b = tmp_path / "b"
    ws_c = tmp_path / "c"
    for ws in (ws_a, ws_b, ws_c):
        ws.mkdir()
    root = tmp_path / "projects"
    for ws in (ws_b, ws_c, ws_a):
        store.add_project(root, ws)

    _write_meta(root, ws_b, lambda doc: doc.__setitem__("created_at", 20.0))
    _write_meta(root, ws_c, lambda doc: doc.__setitem__("created_at", 10.0))
    _write_meta(root, ws_a, lambda doc: doc.__setitem__("created_at", 10.0))
    assert [r.path for r in store.load_projects(root)] == [
        str(ws_a.resolve()),
        str(ws_c.resolve()),
        str(ws_b.resolve()),
    ]


def test_save_new_session_layout_and_payload_shape(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "projects"
    session_id = "a" * 32

    store.save(root, session_id, ws, _archive("hello"), {"title": "T"})

    meta_path = store.project_meta_path(root, ws)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["path"] == str(ws.resolve())
    assert [entry["id"] for entry in meta["sessions"]] == [session_id]
    assert isinstance(meta["sessions"][0]["created_at"], float)

    record_path = store.record_path(root, ws, session_id)
    assert record_path.parent.parent.name == "sessions"
    assert record_path.parent.parent.parent == meta_path.parent
    payload = json.loads(record_path.read_text(encoding="utf-8"))
    assert payload == {
        "version": store.SESSION_VERSION,
        "session_id": session_id,
        "archive": _archive("hello"),
        "extra": {"title": "T"},
    }
    assert store.outputs_dir(root, ws, session_id) == record_path.parent / "outputs"


def test_save_multiple_sessions_order_defaults_and_round_trip(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "projects"
    s1 = "1" * 32
    s2 = "2" * 32
    store.save(root, s1, ws, _archive("one"))
    store.save(root, s2, ws, _archive("two"), {"title": "Second"})

    meta = json.loads(store.project_meta_path(root, ws).read_text(encoding="utf-8"))
    assert [entry["id"] for entry in meta["sessions"]] == [s2, s1]

    warnings: list[str] = []
    archive, extra = store.read_session(root, str(ws.resolve()), s1, warnings)
    assert archive == _archive("one")
    assert extra == {}
    assert warnings == []
    archive2, extra2 = store.read_session(root, str(ws.resolve()), s2, warnings)
    assert archive2 == _archive("two")
    assert extra2 == {"title": "Second"}

    # Payload without an explicit extra mapping falls back to an empty extra.
    record = store.record_path(root, ws, s1)
    payload = json.loads(record.read_text(encoding="utf-8"))
    payload.pop("extra")
    record.write_text(json.dumps(payload), encoding="utf-8")
    assert store.read_session(root, str(ws.resolve()), s1, []) == (_archive("one"), {})


def test_save_update_preserves_created_at_and_project_metadata(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "projects"
    sid = "a" * 32
    _save_session(root, ws, sid, token="first")
    meta_path = store.project_meta_path(root, ws)
    meta_before = meta_path.read_bytes()
    created_before = json.loads(meta_before)["sessions"][0]["created_at"]

    store.save(root, sid, ws, _archive("updated"), {"title": "Changed"})
    assert meta_path.read_bytes() == meta_before
    assert json.loads(meta_path.read_text(encoding="utf-8"))["sessions"][0]["created_at"] == (
        created_before
    )
    archive, extra = store.read_session(root, str(ws.resolve()), sid, [])
    assert archive == _archive("updated")
    assert extra == {"title": "Changed"}


def test_save_rejects_invalid_inputs_without_writing(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "projects"

    for bad_id in ("", "../escape", "a" * 129, "bad/id"):
        with pytest.raises(store.SessionStoreError, match="invalid session id"):
            store.save(root, bad_id, ws, _archive())
    assert not root.exists()

    with pytest.raises(store.SessionStoreError, match="archive must be a mapping"):
        store.save(root, "a" * 32, ws, ["not", "a", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(store.SessionStoreError, match="metadata must be a mapping"):
        store.save(root, "a" * 32, ws, _archive(), ["bad"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="absolute"):
        store.save(root, "a" * 32, "relative/ws", _archive())
    assert not root.exists()

    with pytest.raises(store.SessionStoreError, match="could not serialize"):
        store.save(root, "a" * 32, ws, {"bad": {1, 2}})
    assert not store.record_path(root, ws, "a" * 32).exists()
    assert not store.project_meta_path(root, ws).exists()


def test_save_new_session_rollback_for_existing_and_new_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "projects"
    s1 = "1" * 32
    s2 = "2" * 32
    original_write_project = store._write_project

    # Existing project: only the new session directory is rolled back.
    _save_session(root, ws, s1)
    original_meta = store.project_meta_path(root, ws).read_bytes()

    def fail_project(_base: Path, _record: object) -> None:
        raise store.SessionStoreError("manifest write failed")

    monkeypatch.setattr(store, "_write_project", fail_project)
    with pytest.raises(store.SessionStoreError, match="manifest write failed"):
        _save_session(root, ws, s2)
    assert not store.record_path(root, ws, s2).exists()
    assert store.record_path(root, ws, s1).is_file()
    assert store.project_meta_path(root, ws).read_bytes() == original_meta

    # New project: the whole incomplete project directory is rolled back.
    monkeypatch.setattr(store, "_write_project", original_write_project)
    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    monkeypatch.setattr(store, "_write_project", fail_project)
    with pytest.raises(store.SessionStoreError, match="manifest write failed"):
        _save_session(root, ws2, s1)
    assert not store.project_dir(root, ws2).exists()


def test_save_payload_write_failure_leaves_project_metadata_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "projects"
    s1 = "1" * 32
    s2 = "2" * 32
    _save_session(root, ws, s1)
    meta_before = store.project_meta_path(root, ws).read_bytes()

    def fail_payload(_base: Path, _path: Path, _payload: object) -> None:
        raise store.SessionStoreError("payload write failed")

    monkeypatch.setattr(store, "_write_session_file", fail_payload)
    with pytest.raises(store.SessionStoreError, match="payload write failed"):
        _save_session(root, ws, s2)
    assert not store.record_path(root, ws, s2).exists()
    assert store.record_path(root, ws, s1).is_file()
    assert store.project_meta_path(root, ws).read_bytes() == meta_before


def test_save_rejects_corrupt_project_metadata_and_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "projects"
    sid = "a" * 32
    store.add_project(root, ws)
    meta_path = store.project_meta_path(root, ws)
    meta_path.write_text("{broken json", encoding="utf-8")

    with pytest.raises(ValueError, match="Could not read project metadata"):
        _save_session(root, ws, sid)
    assert not store.record_path(root, ws, sid).exists()

    outside = tmp_path / "outside.json"
    outside.write_text("do not touch", encoding="utf-8")
    meta_path.unlink()
    try:
        meta_path.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")
    with pytest.raises(ValueError, match="Could not read project metadata"):
        _save_session(root, ws, sid)
    assert outside.read_text(encoding="utf-8") == "do not touch"


def test_save_rejects_symlinked_session_directory_or_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "projects"
    sid = "a" * 32
    store.add_project(root, ws)
    project_dir = store.project_dir(root, ws)
    sessions_dir = project_dir / store.SESSIONS_DIR_NAME
    sessions_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "session.json"
    try:
        (sessions_dir / sid).symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")

    with pytest.raises(store.SessionStoreError):
        _save_session(root, ws, sid)
    assert not outside_file.exists()

    bad_root = tmp_path / "linked-projects"
    try:
        bad_root.symlink_to(root)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")
    with pytest.raises(store.SessionStoreError, match="symlink"):
        store.add_project(bad_root, ws)


def test_load_projects_skips_bad_metadata_and_filters_invalid_sessions(
    tmp_path: Path,
) -> None:
    root = tmp_path / "projects"
    good_ws = tmp_path / "good"
    good_ws.mkdir()
    good = store.add_project(root, good_ws)

    def corrupt(workspace_name: str, payload: object) -> str:
        ws = tmp_path / workspace_name
        ws.mkdir()
        _make_raw_project(root, ws, payload)
        return store.project_id(ws)

    bad_version = corrupt(
        "bad-version",
        {
            "version": 2,
            "path": str((tmp_path / "bad-version").resolve()),
            "created_at": 1.0,
            "sessions": [],
        },
    )
    bad_path = corrupt(
        "bad-path",
        {
            "version": 1,
            "path": "relative/path",
            "created_at": 1.0,
            "sessions": [],
        },
    )
    bad_time = corrupt(
        "bad-time",
        {
            "version": 1,
            "path": str((tmp_path / "bad-time").resolve()),
            "created_at": "yesterday",
            "sessions": [],
        },
    )
    bad_sessions = corrupt(
        "bad-sessions",
        {
            "version": 1,
            "path": str((tmp_path / "bad-sessions").resolve()),
            "created_at": 1.0,
            "sessions": {},
        },
    )

    # Directory whose project id does not match its metadata path is rejected.
    mismatched_ws = tmp_path / "mismatched"
    mismatched_ws.mkdir()
    wrong_dir = root / "0123456789abcdef"
    wrong_dir.mkdir()
    (wrong_dir / store.PROJECT_META_NAME).write_text(
        json.dumps(
            {
                "version": 1,
                "path": str(mismatched_ws.resolve()),
                "created_at": 1.0,
                "sessions": [],
            }
        ),
        encoding="utf-8",
    )

    # A valid project whose session list contains malformed entries keeps valid ones.
    mixed_ws = tmp_path / "mixed"
    mixed_ws.mkdir()
    mixed_meta = store.add_project(root, mixed_ws)
    valid_sid = "b" * 32
    _write_meta(
        root,
        mixed_ws,
        lambda doc: doc["sessions"].extend(
            [
                "not-an-object",
                {"id": "../bad", "created_at": 1.0},
                {"id": valid_sid, "created_at": 2.0},
                {"id": valid_sid, "created_at": 3.0},
                {"id": "c" * 32, "created_at": "bad"},
            ]
        ),
    )

    warnings: list[str] = []
    records = store.load_projects(root, warnings=warnings)
    assert {record.path for record in records} == {good.path, mixed_meta.path}
    mixed = next(record for record in records if record.path == mixed_meta.path)
    assert [(entry.id, entry.created_at) for entry in mixed.sessions] == [(valid_sid, 2.0)]
    joined = "\n".join(warnings)
    for project_name in (bad_version, bad_path, bad_time, bad_sessions):
        assert project_name in joined
    assert "0123456789abcdef" in joined and "id does not match path" in joined
    assert "duplicate id" in joined
    assert "invalid id" in joined
    assert "invalid entry" in joined
    assert "invalid created_at" in joined


def test_load_projects_skips_symlinked_project_dir_and_reads_bom(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    ws = tmp_path / "ws"
    ws.mkdir()
    record = store.add_project(root, ws)
    meta_path = store.project_meta_path(root, ws)
    meta_path.write_bytes(b"\xef\xbb\xbf" + meta_path.read_bytes())
    assert store.load_projects(root) == (record,)

    outside = tmp_path / "outside-project"
    outside.mkdir()
    (outside / store.PROJECT_META_NAME).write_text(
        (root / store.project_id(ws) / store.PROJECT_META_NAME).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    try:
        (root / "fedcba9876543210").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")
    assert store.load_projects(root) == (record,)
    # A project path whose project directory is a symlink is rejected on write.
    linked_ws = tmp_path / "linked-ws"
    linked_ws.mkdir()
    try:
        (root / store.project_id(linked_ws)).symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")
    with pytest.raises(store.SessionStoreError, match="symlink"):
        store.add_project(root, linked_ws)
    with pytest.raises(store.SessionStoreError, match="symlink"):
        _save_session(root, linked_ws, "a" * 32)


def test_read_session_validation_warnings(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    ws = tmp_path / "ws"
    ws.mkdir()
    store.add_project(root, ws)
    session_id = "a" * 32

    warnings: list[str] = []
    assert store.read_session(root, str(ws.resolve()), session_id, warnings) is None
    assert any("record not found" in warning for warning in warnings)

    warnings = []
    assert store.read_session(root, str(ws.resolve()), "../bad", warnings) is None
    assert any("unsafe session id" in warning for warning in warnings)

    _save_session(root, ws, session_id)
    record = store.record_path(root, ws, session_id)

    cases: list[tuple[object, str]] = [
        ("{broken", "unreadable"),
        ({"version": 2, "session_id": session_id, "archive": {}, "extra": {}}, "version"),
        ({"version": 1, "session_id": "b" * 32, "archive": {}, "extra": {}}, "id does not match"),
        (
            {"version": 1, "session_id": session_id, "archive": [], "extra": {}},
            "fields are invalid",
        ),
        (
            {"version": 1, "session_id": session_id, "archive": {}, "extra": []},
            "fields are invalid",
        ),
    ]
    for payload, expected in cases:
        record.write_text(
            payload if isinstance(payload, str) else json.dumps(payload),
            encoding="utf-8",
        )
        warnings = []
        assert store.read_session(root, str(ws.resolve()), session_id, warnings) is None
        assert any(expected in warning for warning in warnings), warnings

    # Symlinked payload records are skipped without following them.
    outside = tmp_path / "outside-session.json"
    outside.write_text(
        json.dumps(
            {"version": 1, "session_id": session_id, "archive": {}, "extra": {}}
        ),
        encoding="utf-8",
    )
    record.unlink(missing_ok=True)
    try:
        record.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")
    warnings = []
    assert store.read_session(root, str(ws.resolve()), session_id, warnings) is None
    assert any("symlink" in warning for warning in warnings)


def test_delete_session_removes_reference_payload_and_outputs(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    ws_a = tmp_path / "a"
    ws_b = tmp_path / "b"
    ws_a.mkdir()
    ws_b.mkdir()
    s1 = "1" * 32
    s2 = "2" * 32
    s3 = "3" * 32
    _save_session(root, ws_a, s1)
    _save_session(root, ws_a, s2)
    _save_session(root, ws_b, s3)
    output = store.outputs_dir(root, ws_a, s1) / "tool_1.txt"
    store.write_spill_text(output, "spill")
    assert output.is_file()

    store.delete(root, s1)
    meta_a = json.loads(store.project_meta_path(root, ws_a).read_text(encoding="utf-8"))
    assert [entry["id"] for entry in meta_a["sessions"]] == [s2]
    assert not store.record_path(root, ws_a, s1).parent.exists()
    assert store.record_path(root, ws_a, s2).is_file()
    assert store.record_path(root, ws_b, s3).is_file()

    store.delete(root, "f" * 32)  # unknown id is idempotent
    with pytest.raises(store.SessionStoreError, match="invalid session id"):
        store.delete(root, "../bad")

    store.delete(root, s3)
    meta_b = json.loads(store.project_meta_path(root, ws_b).read_text(encoding="utf-8"))
    assert meta_b["sessions"] == []
    assert store.project_meta_path(root, ws_b).is_file()


def test_delete_commit_failure_keeps_payload_and_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "projects"
    ws = tmp_path / "ws"
    ws.mkdir()
    sid = "a" * 32
    _save_session(root, ws, sid)
    meta_before = store.project_meta_path(root, ws).read_bytes()

    def fail_project(_base: Path, _record: object) -> None:
        raise store.SessionStoreError("manifest write failed")

    monkeypatch.setattr(store, "_write_project", fail_project)
    with pytest.raises(store.SessionStoreError, match="manifest write failed"):
        store.delete(root, sid)
    assert store.record_path(root, ws, sid).is_file()
    assert store.project_meta_path(root, ws).read_bytes() == meta_before


def test_delete_payload_cleanup_failure_leaves_only_orphan_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "projects"
    ws = tmp_path / "ws"
    ws.mkdir()
    sid = "a" * 32
    _save_session(root, ws, sid)
    monkeypatch.setattr(store.shutil, "rmtree", lambda *_args, **_kwargs: None)

    store.delete(root, sid)
    record = store.load_projects(root)[0]
    assert record.sessions == ()
    assert store.record_path(root, ws, sid).is_file()  # orphaned payload is unreferenced


def test_remove_project_removes_tree_and_preserves_other_projects(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    ws_a = tmp_path / "a"
    ws_b = tmp_path / "b"
    ws_a.mkdir()
    ws_b.mkdir()
    _save_session(root, ws_a, "1" * 32)
    _save_session(root, ws_a, "2" * 32)
    _save_session(root, ws_b, "3" * 32)
    store.write_spill_text(store.outputs_dir(root, ws_a, "1" * 32) / "x.txt", "x")

    store.remove_project(root, ws_a)
    assert not store.project_dir(root, ws_a).exists()
    assert store.project_dir(root, ws_b).is_dir()
    assert [record.path for record in store.load_projects(root)] == [str(ws_b.resolve())]

    store.remove_project(root, ws_a)  # idempotent
    store.remove_project(tmp_path / "missing-projects", ws_a)  # missing root is a no-op


def test_remove_project_rename_failure_keeps_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "projects"
    ws = tmp_path / "ws"
    ws.mkdir()
    sid = "a" * 32
    _save_session(root, ws, sid)

    def fail_rename(self: Path, target: object) -> Path:
        raise OSError("rename denied")

    monkeypatch.setattr(Path, "rename", fail_rename)
    with pytest.raises(store.SessionStoreError, match="could not remove project"):
        store.remove_project(root, ws)
    assert store.project_meta_path(root, ws).is_file()
    assert store.record_path(root, ws, sid).is_file()
    assert [record.path for record in store.load_projects(root)] == [str(ws.resolve())]


def test_remove_project_rejects_symlinked_project_or_root(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "projects"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("safe", encoding="utf-8")
    project_link = root / store.project_id(ws)
    try:
        project_link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")

    with pytest.raises(store.SessionStoreError, match="symlink"):
        store.remove_project(root, ws)
    assert (outside / "keep.txt").is_file()

    linked_root = tmp_path / "linked-root"
    linked_root.symlink_to(root)
    with pytest.raises(store.SessionStoreError, match="symlink"):
        store.remove_project(linked_root, ws)
    assert store.load_projects(linked_root) == ()


def test_outputs_helpers_and_spill_permissions(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    ws = tmp_path / "ws"
    ws.mkdir()
    sid = "a" * 32
    output_dir = store.outputs_dir(root, ws, sid)
    spill = output_dir / "tool_call.txt"
    store.write_spill_text(spill, "payload")
    assert spill.read_text(encoding="utf-8") == "payload"
    if os.name != "nt":
        assert spill.stat().st_mode & 0o777 == 0o600
        assert output_dir.stat().st_mode & 0o777 == 0o700
    store.clear_outputs(output_dir)
    assert not output_dir.exists()
    store.clear_outputs(output_dir)  # idempotent


async def test_engine_remove_and_delete_guard_busy_sessions(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    async with Engine(data) as engine:
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        engine.save_session(session, metadata={"title": "Busy test"})
        with runtime._operation_scope():
            with pytest.raises(RuntimeError, match="Cannot save a session while a turn"):
                engine.save_session(session)
            with pytest.raises(RuntimeError, match="Cannot delete a session while a turn"):
                engine.delete_session(session.session_id)
            with pytest.raises(RuntimeError, match="Stop running conversations"):
                engine.remove_project(ws)
        assert [project.path for project in engine.projects()] == [str(ws.resolve())]
        engine.delete_session(session.session_id)
        assert engine.projects()[0].path == str(ws.resolve())
        assert engine.restore_sessions().sessions == ()
        engine.remove_project(ws)
        assert engine.projects() == ()
        await session.close()


async def test_engine_restore_warnings_and_orphan_payload_ignored(tmp_path: Path) -> None:
    ws_a = tmp_path / "ws-a"
    ws_b = tmp_path / "ws-b"
    ws_a.mkdir()
    ws_b.mkdir()
    data = tmp_path / "data"
    async with Engine(data) as engine:
        s_ok = engine.create_session(ws_a)
        s_missing_payload = engine.create_session(ws_a)
        s_bad_archive = engine.create_session(ws_a)
        engine.save_session(s_ok, metadata={"title": "Good"})
        engine.save_session(s_missing_payload, metadata={"title": "Missing payload"})
        engine.save_session(s_bad_archive, metadata={"title": "Bad archive"})
        ids = (s_ok.session_id, s_missing_payload.session_id, s_bad_archive.session_id)
        await s_ok.close()
        await s_missing_payload.close()
        await s_bad_archive.close()

        projects_root = data / "projects"
        store.record_path(projects_root, ws_a, ids[1]).unlink()
        bad_record = store.record_path(projects_root, ws_a, ids[2])
        bad_doc = json.loads(bad_record.read_text(encoding="utf-8"))
        bad_doc["archive"]["archive_version"] = 999
        bad_record.write_text(json.dumps(bad_doc), encoding="utf-8")

        # Unreferenced payload plus corrupt project metadata.
        orphan = store.record_path(projects_root, ws_a, "f" * 32)
        orphan.parent.mkdir(parents=True)
        orphan.write_text("{}", encoding="utf-8")
        project_b = store.project_dir(projects_root, ws_b)
        store.add_project(projects_root, ws_b)
        store.project_meta_path(projects_root, ws_b).write_text("{broken", encoding="utf-8")
        assert project_b.is_dir()

    async with Engine(data) as engine:
        result = engine.restore_sessions()
        restored_ids = [item.session.session_id for item in result.sessions]
        assert restored_ids == [ids[0]]
        joined = "\n".join(result.warnings)
        assert ids[1] in joined and "record not found" in joined
        assert ids[2] in joined and "Could not restore session" in joined
        assert store.project_id(ws_b) in joined and "unreadable" in joined
        assert "f" * 32 not in joined
        await result.sessions[0].session.close()


async def test_engine_session_outputs_live_inside_project_directory(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"
    async with Engine(data) as engine:
        session = engine.create_session(ws)
        expected = store.outputs_dir(
            data / "projects",
            ws,
            session.session_id,
        ).expanduser().resolve()
        assert session._session_orchestrator.outputs_dir == expected
        assert expected.parts[-4:-1] == (
            store.project_id(ws),
            store.SESSIONS_DIR_NAME,
            session.session_id,
        )
        await session.close()


def test_workspace_paths_with_edge_whitespace_normalize_consistently(tmp_path: Path) -> None:
    ws = tmp_path / "ws "
    ws.mkdir()
    root = tmp_path / "projects"
    record = store.add_project(root, ws)
    assert record.path == store.add_project(root, str(ws)).path
    store.save(root, "a" * 32, ws, _archive())
    loaded = store.load_projects(root)
    assert [item.path for item in loaded] == [record.path]
    assert [entry.id for entry in loaded[0].sessions] == ["a" * 32]
    assert store.project_id(ws) == store.project_id(str(ws))


def test_save_rollback_preserves_spilled_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "projects"
    sid = "3" * 32
    outputs = store.outputs_dir(root, ws, sid)
    outputs.mkdir(parents=True)
    spilled = outputs / "tool_result.txt"
    spilled.write_text("keep me", encoding="utf-8")

    def fail_project(_base: Path, _record: object) -> None:
        raise store.SessionStoreError("manifest write failed")

    monkeypatch.setattr(store, "_write_project", fail_project)
    with pytest.raises(store.SessionStoreError, match="manifest write failed"):
        _save_session(root, ws, sid)
    assert not store.record_path(root, ws, sid).exists()
    assert spilled.read_text(encoding="utf-8") == "keep me"


def test_delete_removes_payload_even_when_project_metadata_is_unreadable(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "projects"
    sid = "4" * 32
    _save_session(root, ws, sid)
    store.project_meta_path(root, ws).write_text("{broken json", encoding="utf-8")

    store.delete(root, sid)

    assert not store.record_path(root, ws, sid).exists()
    assert not store.session_dir(root, ws, sid).exists()


def test_delete_refuses_to_follow_symlinked_sessions_directory(tmp_path: Path) -> None:
    """Issue #231: symlinked <project_id>/sessions must never delete outside directories."""
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "projects"
    victim = tmp_path / "victim_outside"
    sid = "a" * 32
    (victim / sid).mkdir(parents=True)
    precious = victim / sid / "precious.txt"
    precious.write_text("DO NOT DELETE", encoding="utf-8")

    store.add_project(root, ws)
    pdir = store.project_dir(root, ws)
    try:
        (pdir / store.SESSIONS_DIR_NAME).symlink_to(victim, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")

    # Branch 1: referenced session in valid project.json.
    _write_meta(root, ws, lambda doc: doc["sessions"].append({"id": sid, "created_at": 1.0}))
    store.delete(root, sid)
    assert precious.read_text(encoding="utf-8") == "DO NOT DELETE"
    # Reference is still removed from project.json.
    meta = json.loads(store.project_meta_path(root, ws).read_text(encoding="utf-8"))
    assert meta["sessions"] == []

    # Branch 2: unreadable project.json fallback scan.
    store.project_meta_path(root, ws).write_text("{corrupt", encoding="utf-8")
    store.delete(root, sid)
    assert precious.read_text(encoding="utf-8") == "DO NOT DELETE"


def test_save_and_delete_preserve_unknown_keys_and_unparsed_session_entries(
    tmp_path: Path,
) -> None:
    """Issue #232: save() and delete() preserve extra keys and skipped entries in project.json."""
    ws = tmp_path / "ws"
    ws.mkdir()
    root = tmp_path / "projects"
    s1 = "1" * 32
    s2 = "2" * 32
    bad_sid = "3" * 32
    _save_session(root, ws, s1)

    meta_path = store.project_meta_path(root, ws)
    doc = json.loads(meta_path.read_text(encoding="utf-8"))
    doc["custom_top_level"] = {"keep": True}
    doc["sessions"][0]["custom_entry_field"] = "keep-entry"
    doc["sessions"].append({"id": bad_sid, "created_at": "bad-timestamp"})
    doc["sessions"].append("non-mapping-entry")
    meta_path.write_text(json.dumps(doc), encoding="utf-8")

    # Adding a new session preserves unknown top-level keys, per-entry fields, and skipped entries.
    _save_session(root, ws, s2)
    after_save = json.loads(meta_path.read_text(encoding="utf-8"))
    assert after_save["custom_top_level"] == {"keep": True}
    s1_entry = next(
        item for item in after_save["sessions"] if isinstance(item, dict) and item.get("id") == s1
    )
    assert s1_entry["custom_entry_field"] == "keep-entry"
    assert {"id": bad_sid, "created_at": "bad-timestamp"} in after_save["sessions"]
    assert "non-mapping-entry" in after_save["sessions"]
    assert any(
        isinstance(item, dict) and item.get("id") == s2 for item in after_save["sessions"]
    )

    # Deleting s1 removes only s1 while preserving s2, extra keys, and skipped entries.
    store.delete(root, s1)
    after_delete = json.loads(meta_path.read_text(encoding="utf-8"))
    assert after_delete["custom_top_level"] == {"keep": True}
    assert not any(
        isinstance(item, dict) and item.get("id") == s1 for item in after_delete["sessions"]
    )
    assert any(
        isinstance(item, dict) and item.get("id") == s2 for item in after_delete["sessions"]
    )
    assert {"id": bad_sid, "created_at": "bad-timestamp"} in after_delete["sessions"]
    assert "non-mapping-entry" in after_delete["sessions"]

