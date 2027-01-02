"""Per-project storage for projects, sessions, and session scratch output.

Layout::

    <projects_root>/
      <project_id>/
        project.json                 # project path + ordered session entries
        sessions/
          <session_id>/
            session.json             # core archive + frontend extra
            outputs/...              # per-session spilled tool output

``project.json`` is the single source of truth for project and session
membership and ordering; ``session.json`` stores only payload. For a new
session the payload is written before the project metadata commits the
reference; deletion commits the metadata change before removing the payload,
so a crash can leave only an unreferenced payload directory, never a dangling
reference or a project/session mismatch.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

from ..primitives.confined_fs import is_symlink_or_reparse, resolve_confined_dir
from ..primitives.persistence import (
    load_json_mapping,
    normalize_project_path,
    write_json,
)
from .session_models import is_valid_session_id

PROJECT_VERSION = 1
SESSION_VERSION = 1
PROJECT_META_NAME = "project.json"
SESSIONS_DIR_NAME = "sessions"
SESSION_RECORD_NAME = "session.json"
OUTPUTS_DIR_NAME = "outputs"
MAX_RECORD_BYTES = 128 * 1024 * 1024
_PROJECT_META_MAX_BYTES = 1024 * 1024

logger = logging.getLogger(__name__)


class SessionStoreError(RuntimeError):
    """A project/session file could not be written, read, or removed."""


@dataclass(frozen=True, slots=True)
class SessionEntry:
    """One session reference stored in a project's metadata."""

    id: str
    created_at: float


@dataclass(frozen=True, slots=True)
class ProjectRecord:
    """Persisted project metadata and its ordered session references."""

    path: str
    created_at: float
    sessions: tuple[SessionEntry, ...] = ()


def _projects_root(root: Path) -> Path:
    return Path(root).expanduser()


def _project_id_for_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def project_id(workspace: str | Path) -> str:
    """Return the stable directory id for one normalized workspace path."""
    return _project_id_for_key(normalize_project_path(workspace))


def project_dir(root: Path, workspace: str | Path) -> Path:
    return _projects_root(root) / project_id(workspace)


def project_meta_path(root: Path, workspace: str | Path) -> Path:
    return project_dir(root, workspace) / PROJECT_META_NAME


def session_dir(root: Path, workspace: str | Path, session_id: str) -> Path:
    return project_dir(root, workspace) / SESSIONS_DIR_NAME / session_id


def record_path(root: Path, workspace: str | Path, session_id: str) -> Path:
    return session_dir(root, workspace, session_id) / SESSION_RECORD_NAME


def outputs_dir(root: Path, workspace: str | Path, session_id: str) -> Path:
    """Return the per-session scratch directory for spilled tool output."""
    return session_dir(root, workspace, session_id) / OUTPUTS_DIR_NAME


def _valid_timestamp(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) and result >= 0 else None


def _encode_project(project: ProjectRecord) -> dict[str, object]:
    return {
        "version": PROJECT_VERSION,
        "path": project.path,
        "created_at": project.created_at,
        "sessions": [
            {"id": entry.id, "created_at": entry.created_at}
            for entry in project.sessions
        ],
    }


def _decode_project(
    raw: Mapping[str, object],
    *,
    expected_id: str,
    label: str,
    warnings: list[str] | None,
) -> ProjectRecord | None:
    def skip(reason: str) -> None:
        if warnings is not None:
            warnings.append(f"Skipped project {label}: {reason}")
        return None

    version = raw.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version != PROJECT_VERSION:
        return skip(f"unsupported version {version!r}")

    path = raw.get("path")
    if (
        not isinstance(path, str)
        or not path
        or path != path.strip()
        or "\x00" in path
        or not Path(path).is_absolute()
    ):
        return skip("path must be an absolute string")
    try:
        path = normalize_project_path(path)
    except ValueError:
        return skip("path must be an absolute string")
    if _project_id_for_key(path) != expected_id:
        return skip("project id does not match path")
    created_at = _valid_timestamp(raw.get("created_at"))
    if created_at is None:
        return skip("invalid created_at")

    raw_sessions = raw.get("sessions")
    if not isinstance(raw_sessions, list):
        return skip("sessions must be a list")
    entries: list[SessionEntry] = []
    seen: set[str] = set()
    for index, item in enumerate(raw_sessions):
        if not isinstance(item, Mapping):
            if warnings is not None:
                warnings.append(f"Skipped project {label} session[{index}]: invalid entry")
            continue
        session_id = item.get("id")
        if not is_valid_session_id(session_id):
            if warnings is not None:
                warnings.append(f"Skipped project {label} session[{index}]: invalid id")
            continue
        assert isinstance(session_id, str)
        if session_id in seen:
            if warnings is not None:
                warnings.append(f"Skipped project {label} session[{index}]: duplicate id")
            continue
        session_created = _valid_timestamp(item.get("created_at"))
        if session_created is None:
            if warnings is not None:
                warnings.append(f"Skipped project {label} session[{index}]: invalid created_at")
            continue
        entries.append(SessionEntry(session_id, session_created))
        seen.add(session_id)

    return ProjectRecord(path=path, created_at=created_at, sessions=tuple(entries))


def _read_project(
    base: Path,
    directory: Path,
    warnings: list[str] | None,
) -> ProjectRecord | None:
    if is_symlink_or_reparse(directory) or not directory.is_dir():
        return None
    meta_path = directory / PROJECT_META_NAME
    if is_symlink_or_reparse(meta_path):
        if warnings is not None:
            warnings.append(f"Skipped project {directory.name}: metadata is a symlink")
        return None
    try:
        data, error = load_json_mapping(
            meta_path,
            confined_root=base,
            max_bytes=_PROJECT_META_MAX_BYTES,
        )
    except PermissionError as exc:
        if warnings is not None:
            warnings.append(f"Skipped project {directory.name}: unreadable ({exc})")
        return None
    if error is not None:
        if warnings is not None:
            warnings.append(f"Skipped project {directory.name}: unreadable ({error})")
        return None
    if data is None:
        return None
    return _decode_project(
        data,
        expected_id=directory.name,
        label=directory.name,
        warnings=warnings,
    )


def load_projects(
    root: Path,
    *,
    warnings: list[str] | None = None,
) -> tuple[ProjectRecord, ...]:
    """Return valid persisted projects ordered by creation time."""
    base = _projects_root(root)
    if not base.is_dir() or is_symlink_or_reparse(base):
        return ()
    try:
        directories = sorted(base.iterdir(), key=lambda item: item.name)
    except OSError:
        return ()
    records: list[ProjectRecord] = []
    for directory in directories:
        if directory.name.startswith("."):
            continue
        record = _read_project(base, directory, warnings)
        if record is not None:
            records.append(record)
    records.sort(key=lambda record: (record.created_at, record.path))
    return tuple(records)


def _ensure_base(root: Path) -> Path:
    base = _projects_root(root)
    if is_symlink_or_reparse(base):
        raise SessionStoreError("projects directory must not be a symlink")
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SessionStoreError(f"could not create projects directory: {exc}") from exc
    return base


def _merge_project_document(
    base: Path,
    target: Path,
    record: ProjectRecord,
) -> dict[str, object]:
    """Merge ``record`` onto an existing ``project.json`` preserving unknown/unparsed data.

    Unknown top-level keys, extra keys on surviving session entries, and
    skipped/unparsed entries in ``sessions`` are kept intact so unrelated
    session saves or deletes never silently destroy unparsed metadata.
    """
    encoded = _encode_project(record)
    if is_symlink_or_reparse(target):
        raise SessionStoreError("project metadata must not be a symlink")
    try:
        existing, error = load_json_mapping(
            target,
            confined_root=base,
            max_bytes=_PROJECT_META_MAX_BYTES,
        )
    except PermissionError as exc:
        raise SessionStoreError(
            f"could not read project metadata for {record.path}: {exc}"
        ) from exc
    if error is not None:
        raise SessionStoreError(
            f"could not read project metadata for {record.path}: {error}"
        )
    if existing is None:
        return encoded

    merged: dict[str, object] = dict(existing)
    merged.update(encoded)
    raw_sessions = existing.get("sessions")
    if not isinstance(raw_sessions, list):
        return merged

    live_ids = {entry.id for entry in record.sessions}
    raw_valid_by_id: dict[str, Mapping[str, object]] = {}
    preserved_unparsed: list[object] = []
    seen_valid: set[str] = set()
    for item in raw_sessions:
        if not isinstance(item, Mapping):
            preserved_unparsed.append(item)
            continue
        item_id = item.get("id")
        item_created = _valid_timestamp(item.get("created_at"))
        if not is_valid_session_id(item_id) or item_created is None:
            preserved_unparsed.append(item)
            continue
        assert isinstance(item_id, str)
        if item_id in seen_valid:
            # Keep duplicate entries only while that session id stays registered.
            if item_id in live_ids:
                preserved_unparsed.append(item)
            continue
        seen_valid.add(item_id)
        if item_id in live_ids:
            raw_valid_by_id[item_id] = item

    merged_sessions: list[object] = []
    for entry in record.sessions:
        prior = raw_valid_by_id.get(entry.id)
        if prior is not None:
            updated_entry: dict[str, object] = dict(prior)
            updated_entry["id"] = entry.id
            updated_entry["created_at"] = entry.created_at
            merged_sessions.append(updated_entry)
        else:
            merged_sessions.append({"id": entry.id, "created_at": entry.created_at})
    merged_sessions.extend(preserved_unparsed)
    merged["sessions"] = merged_sessions
    return merged


def _write_project(base: Path, record: ProjectRecord) -> None:
    target = base / _project_id_for_key(record.path) / PROJECT_META_NAME
    document = _merge_project_document(base, target, record)
    try:
        write_json(
            target,
            document,
            mode="replace",
            max_bytes=_PROJECT_META_MAX_BYTES,
            confined_root=base,
        )
    except (TypeError, ValueError) as exc:
        raise SessionStoreError(str(exc)) from exc
    except OSError as exc:
        raise SessionStoreError(
            f"could not write project metadata for {record.path}: {exc}"
        ) from exc


def _load_project_for_update(base: Path, key: str) -> ProjectRecord | None:
    directory = base / _project_id_for_key(key)
    if not directory.exists() and not is_symlink_or_reparse(directory):
        return None
    if is_symlink_or_reparse(directory):
        raise SessionStoreError("project directory must not be a symlink")
    warnings: list[str] = []
    record = _read_project(base, directory, warnings)
    if record is None:
        if not (directory / PROJECT_META_NAME).exists() and not is_symlink_or_reparse(
            directory / PROJECT_META_NAME
        ):
            return None
        detail = warnings[0] if warnings else "unreadable metadata"
        raise ValueError(f"Could not read project metadata for {key}: {detail}")
    if record.path != key:
        raise ValueError(f"Project metadata path mismatch for {key}")
    return record


def add_project(root: Path, workspace: str | Path) -> ProjectRecord:
    """Idempotently register ``workspace`` and return its project record."""
    key = normalize_project_path(workspace)
    base = _ensure_base(root)
    existing = _load_project_for_update(base, key)
    if existing is not None:
        return existing
    record = ProjectRecord(path=key, created_at=time.time())
    _write_project(base, record)
    return record


def _session_record_path(base: Path, project_path: str, session_id: str) -> Path:
    return (
        base
        / _project_id_for_key(project_path)
        / SESSIONS_DIR_NAME
        / session_id
        / SESSION_RECORD_NAME
    )


def _write_session_file(
    base: Path,
    path: Path,
    payload: Mapping[str, object],
) -> None:
    try:
        write_json(
            path,
            payload,
            mode="replace",
            max_bytes=MAX_RECORD_BYTES,
            confined_root=base,
        )
    except (TypeError, ValueError) as exc:
        raise SessionStoreError(str(exc)) from exc
    except OSError as exc:
        raise SessionStoreError(f"could not write {path.name}: {exc}") from exc


def _rollback_session_payload(base: Path, workspace_key: str, target: Path) -> None:
    """Remove a payload written by a failed save without touching spilled outputs.

    Only the ``session.json`` file and any directories left empty by its removal
    are deleted, so tool-output files referenced by the live transcript stay on
    disk even when the manifest commit fails.
    """
    try:
        target.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Could not roll back session payload %s: %s", target, exc)
    project_dir = base / _project_id_for_key(workspace_key)
    for directory in (target.parent, target.parent.parent, project_dir):
        try:
            directory.rmdir()
        except OSError:
            break


def save(
    root: Path,
    session_id: str,
    workspace: str | Path,
    archive: Mapping[str, object],
    metadata: Mapping[str, object] | None = None,
) -> None:
    """Atomically persist one session payload and commit its project reference.

    Existing sessions only rewrite ``session.json``; a new session writes the
    payload first and then commits the session reference into ``project.json``
    (creating the project metadata if needed).
    """
    if not is_valid_session_id(session_id):
        raise SessionStoreError(f"invalid session id: {session_id!r}")
    if not isinstance(archive, Mapping):
        raise SessionStoreError("archive must be a mapping")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise SessionStoreError("metadata must be a mapping")
    key = normalize_project_path(workspace)
    base = _ensure_base(root)
    record = _load_project_for_update(base, key)
    now = time.time()
    if record is None:
        record = ProjectRecord(path=key, created_at=now)
    existing = next((entry for entry in record.sessions if entry.id == session_id), None)
    created_at = existing.created_at if existing is not None else now
    payload: dict[str, object] = {
        "version": SESSION_VERSION,
        "session_id": session_id,
        "archive": dict(archive),
        "extra": dict(metadata or {}),
    }
    target = _session_record_path(base, key, session_id)
    _write_session_file(base, target, payload)
    if existing is not None:
        return
    updated = replace(
        record,
        sessions=(SessionEntry(session_id, created_at), *record.sessions),
    )
    try:
        _write_project(base, updated)
    except BaseException:
        _rollback_session_payload(base, key, target)
        raise


def read_session(
    root: Path,
    project_path: str,
    session_id: str,
    warnings: list[str],
) -> tuple[Mapping[str, object], dict[str, object]] | None:
    """Read one session payload referenced by a project record."""
    if not is_valid_session_id(session_id):
        warnings.append(f"Skipped session {session_id!r}: unsafe session id")
        return None
    base = _projects_root(root)
    if not base.is_dir() or is_symlink_or_reparse(base):
        if is_symlink_or_reparse(base):
            warnings.append(f"Skipped session {session_id}: projects directory is a symlink")
        else:
            warnings.append(f"Skipped session {session_id}: record not found")
        return None
    path = _session_record_path(base, project_path, session_id)
    if is_symlink_or_reparse(path):
        warnings.append(f"Skipped session {session_id}: record is a symlink")
        return None
    try:
        data, error = load_json_mapping(
            path,
            confined_root=base,
            max_bytes=MAX_RECORD_BYTES,
        )
    except PermissionError as exc:
        warnings.append(f"Skipped session {session_id}: unreadable ({exc})")
        return None
    if error is not None:
        warnings.append(f"Skipped session {session_id}: unreadable ({error})")
        return None
    if data is None:
        warnings.append(f"Skipped session {session_id}: record not found")
        return None
    version = data.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version != SESSION_VERSION:
        warnings.append(f"Skipped session {session_id}: unsupported version {version!r}")
        return None
    if data.get("session_id") != session_id:
        warnings.append(f"Skipped session {session_id}: id does not match file")
        return None
    archive = data.get("archive")
    extra = data.get("extra", {})
    if not isinstance(archive, Mapping) or not isinstance(extra, Mapping):
        warnings.append(f"Skipped session {session_id}: payload fields are invalid")
        return None
    return archive, dict(extra)


def _safe_rmtree_session_dir(
    base: Path,
    project_directory: Path,
    session_id: str,
) -> bool:
    """Best-effort delete a session directory strictly confined under ``base``.

    Refuses to traverse symlinks/reparse points at any component
    (``base``, ``<project_id>``, ``sessions/``, or ``<session_id>``).
    Returns True when a confined session directory was targeted for removal.
    """
    if is_symlink_or_reparse(base) or is_symlink_or_reparse(project_directory):
        return False
    sessions_dir = project_directory / SESSIONS_DIR_NAME
    if is_symlink_or_reparse(sessions_dir) or not sessions_dir.is_dir():
        return False
    payload = sessions_dir / session_id
    if is_symlink_or_reparse(payload) or not payload.is_dir():
        return False
    if resolve_confined_dir(base, payload, allow_internal_symlinks=False) is None:
        logger.warning("Refused to delete unconfined session payload %s", payload)
        return False
    try:
        shutil.rmtree(payload)
    except OSError as exc:
        logger.warning("Could not delete session payload %s: %s", payload, exc)
    return True


def delete(root: Path, session_id: str) -> None:
    """Remove a session reference first, then best-effort delete its payload."""
    if not is_valid_session_id(session_id):
        raise SessionStoreError(f"invalid session id: {session_id!r}")
    base = _projects_root(root)
    if not base.is_dir() or is_symlink_or_reparse(base):
        return
    for record in load_projects(base):
        if not any(entry.id == session_id for entry in record.sessions):
            continue
        updated = replace(
            record,
            sessions=tuple(entry for entry in record.sessions if entry.id != session_id),
        )
        _write_project(base, updated)
        _safe_rmtree_session_dir(base, base / _project_id_for_key(record.path), session_id)
        return
    # The owning project's metadata may be unreadable/skipped by load_projects;
    # still remove any payload directory matching the id so deletion is honest.
    try:
        directories = list(base.iterdir())
    except OSError:
        return
    for directory in directories:
        if directory.name.startswith("."):
            continue
        if _safe_rmtree_session_dir(base, directory, session_id):
            return


def remove_project(root: Path, workspace: str | Path) -> None:
    """Remove a project directory (metadata and all sessions) from the store."""
    key = normalize_project_path(workspace)
    base = _projects_root(root)
    if not base.exists() or is_symlink_or_reparse(base):
        if is_symlink_or_reparse(base):
            raise SessionStoreError("projects directory must not be a symlink")
        return
    directory = base / _project_id_for_key(key)
    if is_symlink_or_reparse(directory):
        raise SessionStoreError("project directory must not be a symlink")
    if not directory.exists():
        return
    trash = base / f".removed-{directory.name}-{uuid4().hex[:8]}"
    try:
        directory.rename(trash)
    except OSError as exc:
        raise SessionStoreError(f"could not remove project {key}: {exc}") from exc
    try:
        shutil.rmtree(trash)
    except OSError as exc:
        logger.warning("Could not fully remove project directory %s: %s", trash, exc)


# ---- session runtime scratch/workspace helpers ----


def clear_outputs(outputs: Path) -> None:
    """Remove a session's scratch outputs directory if present."""
    shutil.rmtree(outputs, ignore_errors=True)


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
