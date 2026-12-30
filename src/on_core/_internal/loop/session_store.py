"""Atomic per-session JSON file storage.

Module functions take the sessions ``root`` directory explicitly; there is no
shared index file or in-memory store object.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from collections.abc import Mapping
from pathlib import Path

from ..primitives.confined_fs import is_symlink_or_reparse, read_confined_bytes
from ..primitives.persistence import (
    ROOT_NOT_OBJECT_ERROR,
    load_json_mapping,
    normalize_project_path,
    write_json,
)
from .session_models import is_valid_session_id

STORE_VERSION = 1
RECORD_NAME = "session.json"
MAX_RECORD_BYTES = 128 * 1024 * 1024


class SessionStoreError(RuntimeError):
    """A session record could not be written or deleted."""


def _root_dir(root: Path) -> Path:
    return Path(root).expanduser()


def session_dir(root: Path, session_id: str) -> Path:
    return _root_dir(root) / session_id


def record_path(root: Path, session_id: str) -> Path:
    return session_dir(root, session_id) / RECORD_NAME


def legacy_record_path(root: Path, session_id: str) -> Path:
    return _root_dir(root) / f"{session_id}.json"


def _valid_timestamp(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) and result >= 0 else None


def _read_timestamp(root: Path, path: Path, field: str) -> float | None:
    try:
        raw = read_confined_bytes(root, path, max_bytes=MAX_RECORD_BYTES)
        data: object = json.loads(raw.decode("utf-8-sig"))
    except (OSError, UnicodeError, ValueError):
        return None
    if not isinstance(data, Mapping):
        return None
    return _valid_timestamp(data.get(field))


def discover_session_ids(root: Path) -> tuple[str, ...]:
    """Scan saved sessions on disk, ordered most recently created first."""
    base = _root_dir(root)
    if not base.is_dir() or is_symlink_or_reparse(base):
        return ()
    found: dict[str, tuple[float, int]] = {}
    try:
        entries = list(base.iterdir())
    except OSError:
        return ()
    for entry in entries:
        if is_symlink_or_reparse(entry):
            continue
        if entry.is_dir():
            session_id = entry.name
            candidate = entry / RECORD_NAME
        elif entry.suffix == ".json":
            session_id = entry.stem
            candidate = entry
        else:
            continue
        if not is_valid_session_id(session_id) or is_symlink_or_reparse(candidate):
            continue
        try:
            st = candidate.stat()
        except OSError:
            continue
        created_at = _read_timestamp(base, candidate, "created_at")
        if created_at is None:
            created_at = _read_timestamp(base, candidate, "updated_at")
        if created_at is None:
            created_at = st.st_mtime_ns / 1_000_000_000
        key = (created_at, st.st_mtime_ns)
        if session_id not in found or key[1] > found[session_id][1]:
            found[session_id] = key
    return tuple(
        sid for sid, _key in sorted(found.items(), key=lambda item: (-item[1][0], item[0]))
    )


def session_ids_for_workspace(root: Path, workspace: str | Path) -> tuple[str, ...]:
    """Return persisted session IDs whose saved workspace matches ``workspace``."""
    target = normalize_project_path(workspace)
    base = _root_dir(root)
    matched: list[str] = []
    for session_id in discover_session_ids(base):
        warnings: list[str] = []
        loaded = read_record(base, session_id, warnings)
        if loaded is None:
            continue
        saved_workspace, _archive, _extra = loaded
        try:
            saved_key = normalize_project_path(saved_workspace)
        except ValueError:
            continue
        if saved_key == target:
            matched.append(session_id)
    return tuple(matched)


def read_record(
    root: Path, session_id: str, warnings: list[str]
) -> tuple[Path, Mapping[str, object], dict[str, object]] | None:
    if not is_valid_session_id(session_id):
        warnings.append(f"Skipped session {session_id!r}: unsafe session id")
        return None
    base = _root_dir(root)
    if is_symlink_or_reparse(base):
        warnings.append(f"Skipped session {session_id}: sessions directory is a symlink")
        return None
    path = record_path(base, session_id)
    if not path.exists() and not is_symlink_or_reparse(path):
        legacy = legacy_record_path(base, session_id)
        if legacy.exists() or is_symlink_or_reparse(legacy):
            path = legacy

    data = _read_json_object(base, path, f"session {session_id}", warnings)
    if data is None:
        return None
    if data.get("session_id") != session_id:
        warnings.append(f"Skipped session {session_id}: id does not match file")
        return None

    workspace = data.get("workspace")
    archive = data.get("archive")
    extra = data.get("extra", {})
    if (
        not isinstance(workspace, str)
        or not workspace.strip()
        or not isinstance(archive, Mapping)
        or not isinstance(extra, Mapping)
    ):
        warnings.append(f"Skipped session {session_id}: record fields are invalid")
        return None

    return Path(workspace).expanduser(), archive, dict(extra)


def write_record(
    root: Path,
    session_id: str,
    workspace: Path,
    archive: Mapping[str, object],
    metadata: Mapping[str, object],
) -> None:
    if not is_valid_session_id(session_id):
        raise SessionStoreError(f"invalid session id: {session_id!r}")
    if not isinstance(workspace, Path):
        raise SessionStoreError("workspace must be a Path")
    if not isinstance(metadata, Mapping):
        raise SessionStoreError("metadata must be a mapping")
    now = time.time()
    base = _root_dir(root)
    if is_symlink_or_reparse(base):
        raise SessionStoreError("sessions directory must not be a symlink")
    existing_path = record_path(base, session_id)
    if not existing_path.exists():
        existing_path = legacy_record_path(base, session_id)
    created_at = _read_timestamp(base, existing_path, "created_at") if base.is_dir() else None
    if created_at is None:
        created_at = now
    payload = {
        "version": STORE_VERSION,
        "session_id": session_id,
        "workspace": str(workspace),
        "created_at": created_at,
        "updated_at": now,
        "archive": archive,
        "extra": dict(metadata),
    }
    base.mkdir(parents=True, exist_ok=True)
    _write_json(base, record_path(base, session_id), payload)
    # Clean up any legacy flat ``<session_id>.json`` once the directory
    # record is safely on disk so upgrades do not leave stale duplicates.
    try:
        legacy_record_path(root, session_id).unlink(missing_ok=True)
    except OSError:
        pass


def save(
    root: Path,
    session_id: str,
    workspace: Path,
    archive: Mapping[str, object],
    metadata: Mapping[str, object] | None = None,
) -> None:
    """Atomically write one session record."""
    write_record(
        root,
        session_id,
        workspace,
        archive,
        {} if metadata is None else metadata,
    )


def remove(root: Path, session_id: str) -> None:
    """Delete one persisted session record."""
    delete(root, session_id)


def delete(root: Path, session_id: str) -> None:
    if not is_valid_session_id(session_id):
        raise SessionStoreError(f"invalid session id: {session_id!r}")
    try:
        target_dir = session_dir(root, session_id)
        if target_dir.exists():
            shutil.rmtree(target_dir)
        legacy_record_path(root, session_id).unlink(missing_ok=True)
    except OSError as exc:
        raise SessionStoreError(f"could not delete session {session_id}: {exc}") from exc


def _write_json(root: Path, path: Path, payload: Mapping[str, object]) -> None:
    try:
        write_json(
            path,
            payload,
            mode="replace",
            max_bytes=MAX_RECORD_BYTES,
            confined_root=root,
        )
    except (TypeError, ValueError) as exc:
        raise SessionStoreError(str(exc)) from exc
    except OSError as exc:
        raise SessionStoreError(f"could not write {path.name}: {exc}") from exc


def _read_json_object(
    root: Path, path: Path, label: str, warnings: list[str]
) -> Mapping[str, object] | None:
    try:
        data, error = load_json_mapping(path, confined_root=root, max_bytes=MAX_RECORD_BYTES)
    except PermissionError as exc:
        warnings.append(f"Skipped {label}: unreadable ({exc})")
        return None
    if error is not None:
        if error == ROOT_NOT_OBJECT_ERROR:
            warnings.append(f"Skipped {label}: not a JSON object")
        else:
            warnings.append(f"Skipped {label}: unreadable ({error})")
        return None
    if data is None:
        warnings.append(f"Skipped {label}: unreadable (file not found)")
        return None
    version = data.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version != STORE_VERSION:
        warnings.append(f"Skipped {label}: unsupported version {version!r}")
        return None
    return data


# ---- session runtime scratch/workspace helpers ----


def clear_outputs(outputs_dir: Path) -> None:
    """Remove a session's scratch outputs directory if present."""
    shutil.rmtree(outputs_dir, ignore_errors=True)


def write_spill_text(path: Path, text: str) -> None:
    """Write oversized tool output to a private spill file (best-effort)."""
    # Encode before creating the file so lone surrogates never leave a 0-byte file.
    data = text.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    fd = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        0o600,
    )
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
