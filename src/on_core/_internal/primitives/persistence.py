"""Application persistence: user paths, JSON documents, and atomic writes.

This is the single physical write outlet for core-owned persisted data.
Callers keep their own schemas and prepare payloads; this module owns path
layout, JSON formatting, merge/create/replace semantics, file permissions,
and atomic replacement.
"""

from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

from .confined_fs import RootRef, confined_target, read_confined_bytes

APP_DIR = ".on-harness"  # checkout-local dir in dev and per-project data
APP_NAME = "OnHarness"  # packaged per-user dir on macOS / Windows
XDG_APP_NAME = "on-harness"  # packaged per-user dir on Linux
CONFIG_NAME = "config.json"
PERMISSIONS_NAME = "permissions.json"
MCP_NAME = "mcp.json"
PROJECTS_DIR_NAME = "projects"
SKILLS_DIR_NAME = "skills"
MEMORIES_DIR_NAME = "memories"
ROOT_NOT_OBJECT_ERROR = "root must be a JSON object"

WriteMode = Literal["replace", "merge", "create"]


def _is_windows() -> bool:
    return os.name == "nt"


def _is_packaged() -> bool:
    """Whether this process runs from a packaged build, not a source checkout.

    ``flet build`` embeds CPython through the Flet runtime, which marks the
    process with ``FLET_PLATFORM``; PyInstaller-based builds (``flet pack``)
    set ``sys.frozen`` and ``sys._MEIPASS``.
    """
    return (
        bool(getattr(sys, "frozen", False))
        or hasattr(sys, "_MEIPASS")
        or "FLET_PLATFORM" in os.environ
    )


def user_dir() -> Path:
    """Return the active application data directory.

    Anything that is not a packaged build is a development run
    (``python -m on_desktop``, ``python src/main.py``, tests, scripts) and keeps
    its files in ``<repo>/.on-harness``. Packaged builds use the per-user
    platform data directory (never inside the app bundle):
    - macOS: ``~/Library/Application Support/OnHarness``
    - Windows: ``%APPDATA%\\OnHarness``
    - Linux/other: ``$XDG_DATA_HOME/on-harness`` (or ``~/.local/share/on-harness``)
    """
    if not _is_packaged():
        # Locate the checkout root by its project metadata, not by a fixed
        # number of parent hops, so moving this module cannot change the path.
        here = Path(__file__).resolve()
        root = next(
            (parent for parent in here.parents if (parent / "pyproject.toml").is_file()),
            here.parents[4],
        )
        return root / APP_DIR
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    if _is_windows():
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        return base / APP_NAME
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".local" / "share"
    return base / XDG_APP_NAME


def config_path() -> Path:
    return user_dir() / CONFIG_NAME


def permissions_path() -> Path:
    return user_dir() / PERMISSIONS_NAME


def mcp_path() -> Path:
    return user_dir() / MCP_NAME


def projects_dir() -> Path:
    """Return the directory holding per-project metadata and sessions."""
    return user_dir() / PROJECTS_DIR_NAME


def skills_dir() -> Path:
    return user_dir() / SKILLS_DIR_NAME


def memories_dir() -> Path:
    """Return the directory holding one JSON record per long-term memory."""
    return user_dir() / MEMORIES_DIR_NAME


@dataclass(frozen=True, slots=True)
class DataPaths:
    """Per-Engine persisted directory layout rooted at one data directory."""

    root: Path

    @classmethod
    def default(cls) -> DataPaths:
        return cls(user_dir())

    @classmethod
    def from_dir(cls, directory: Path | str) -> DataPaths:
        return cls(Path(directory).expanduser().resolve())

    @property
    def config_path(self) -> Path:
        return self.root / CONFIG_NAME

    @property
    def permissions_path(self) -> Path:
        return self.root / PERMISSIONS_NAME

    @property
    def mcp_path(self) -> Path:
        return self.root / MCP_NAME

    @property
    def projects_dir(self) -> Path:
        return self.root / PROJECTS_DIR_NAME

    @property
    def skills_dir(self) -> Path:
        return self.root / SKILLS_DIR_NAME

    @property
    def memories_dir(self) -> Path:
        return self.root / MEMORIES_DIR_NAME


_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _fold_component(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


def _darwin_canonical_basename(candidate: Path) -> str | None:
    """Resolve one entry's on-disk basename on macOS via ``F_GETPATH`` without scandir."""
    if sys.platform != "darwin":
        return None
    open_fn = getattr(os, "open", None)
    close_fn = getattr(os, "close", None)
    if not callable(open_fn) or not callable(close_fn):
        return None
    try:
        import fcntl
    except ImportError:
        return None
    f_getpath = int(getattr(fcntl, "F_GETPATH", 50))
    flags = int(getattr(os, "O_RDONLY", 0)) | int(getattr(os, "O_CLOEXEC", 0))
    if hasattr(os, "O_SYMLINK"):
        flags |= int(getattr(os, "O_SYMLINK", 0))
    try:
        fd = open_fn(candidate, flags)
    except OSError:
        return None
    if not isinstance(fd, int):
        return None
    try:
        raw = fcntl.fcntl(fd, f_getpath, b"\0" * 1024)
    except OSError:
        return None
    finally:
        close_fn(fd)
    resolved = os.fsdecode(raw.split(b"\0", 1)[0])
    return Path(resolved).name or None if resolved else None


def _canonical_existing_components(path: Path) -> Path:
    """Replace existing path components with their on-disk names.

    On case-insensitive filesystems (macOS/Windows) differently-cased spellings
    reach the same directory; matching against directory entries (verified with
    ``os.path.samefile``) maps every spelling to one canonical path. On
    case-sensitive filesystems a differently-cased name that does not exist is
    never rewritten, so distinct directories stay distinct.
    """
    parts = path.parts
    if not parts:
        return path
    canonical = Path(parts[0])
    index = 1
    while index < len(parts):
        part = parts[index]
        target = _fold_component(part)
        actual: str | None = None
        folded: list[str] = []
        try:
            with os.scandir(canonical) as iterator:
                for entry in iterator:
                    if entry.name == part:
                        actual = entry.name
                        break
                    if _fold_component(entry.name) == target:
                        folded.append(entry.name)
        except PermissionError:
            # Ancestor is traverse-only (e.g. 0711/0111): resolve this entry's
            # on-disk name via macOS F_GETPATH when possible, otherwise keep
            # the existing component and continue canonicalizing readable
            # descendants instead of aborting the whole walk (#236).
            candidate_path = canonical / part
            actual = _darwin_canonical_basename(candidate_path)
            if actual is None:
                try:
                    if os.path.lexists(candidate_path):
                        actual = part
                except OSError:
                    actual = None
            if actual is None:
                break
            canonical = canonical / actual
            index += 1
            continue
        except OSError:
            break
        if actual is None:
            for candidate in folded:
                try:
                    if os.path.samefile(canonical / part, canonical / candidate):
                        actual = candidate
                        break
                except OSError:
                    continue
        if actual is None:
            break
        canonical = canonical / actual
        index += 1
    if index < len(parts):
        canonical = canonical.joinpath(*parts[index:])
    return canonical


def normalize_project_path(value: object) -> str:
    """Return a canonical absolute project path string; reject empty/relative values.

    Existing path components are canonicalized to their on-disk spelling so
    case-insensitive filesystem aliases (for example ``MyApp`` and ``myapp``)
    produce one project id and one stored path.
    """
    if isinstance(value, Path):
        raw = str(value)
    elif isinstance(value, str):
        raw = value
    else:
        raise ValueError("project must be an absolute path string")
    raw = raw.strip()
    if not raw:
        raise ValueError("project is required")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise ValueError("project must be an absolute path")
    try:
        resolved = path.resolve()
    except OSError:
        return str(path)
    try:
        return str(_canonical_existing_components(resolved))
    except OSError:
        return str(resolved)


def sanitize_utf8_text(text: str) -> str:
    """Replace unpaired UTF-16 surrogates with U+FFFD so ``text`` is valid UTF-8."""
    if text.isascii():
        return text
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return _SURROGATE_RE.sub("\ufffd", text)


def sanitize_utf8_value(value: object) -> object:
    """Recursively replace unpaired surrogates in JSON-like strings/containers."""
    if isinstance(value, str):
        return sanitize_utf8_text(value)
    if isinstance(value, list):
        changed = False
        items: list[object] = []
        for item in value:
            cleaned = sanitize_utf8_value(item)
            if cleaned is not item:
                changed = True
            items.append(cleaned)
        return items if changed else value
    if isinstance(value, tuple):
        changed = False
        items_t: list[object] = []
        for item in value:
            cleaned = sanitize_utf8_value(item)
            if cleaned is not item:
                changed = True
            items_t.append(cleaned)
        return tuple(items_t) if changed else value
    if isinstance(value, dict):
        changed = False
        out: dict[object, object] = {}
        for k, v in value.items():
            ck = sanitize_utf8_text(k) if isinstance(k, str) else k
            cv = sanitize_utf8_value(v)
            if ck is not k or cv is not v:
                changed = True
            out[ck] = cv
        return out if changed else value
    return value


def load_json_mapping(
    path: Path,
    *,
    confined_root: RootRef | None = None,
    max_bytes: int | None = None,
) -> tuple[Mapping[str, object] | None, str | None]:
    """Read one JSON object with ``utf-8-sig`` (BOM-safe) and optional confinement.

    Returns:
      - ``(None, None)``: file does not exist
      - ``(mapping, None)``: valid JSON object
      - ``(None, error_message)``: unreadable, invalid UTF-8/JSON, or non-object root

    When ``confined_root`` is set, confinement ``PermissionError`` (symlink /
    escape) propagates loudly so callers cannot mistake an attack for a missing
    file.
    """
    try:
        if confined_root is not None:
            raw_bytes = read_confined_bytes(confined_root, path, max_bytes=max_bytes)
            text = raw_bytes.decode("utf-8-sig")
        else:
            if not path.exists():
                return None, None
            if max_bytes is not None and path.stat().st_size > max_bytes:
                return None, f"{path.name} exceeds {max_bytes} bytes"
            text = path.read_text(encoding="utf-8-sig")
        data: object = json.loads(text)
    except FileNotFoundError:
        return None, None
    except PermissionError:
        if confined_root is not None:
            raise
        return None, f"permission denied reading {path.name}"
    except (OSError, UnicodeError, ValueError) as exc:
        return None, str(exc)
    if not isinstance(data, Mapping):
        return None, ROOT_NOT_OBJECT_ERROR
    return data, None


def read_json_object(path: Path) -> Mapping[str, object] | None:
    """Return a JSON object at ``path``, or None when unreadable/invalid.

    A leading UTF-8 BOM, which some Windows editors add, is ignored.
    """
    data, error = load_json_mapping(path)
    return data if error is None else None


def write_json(
    path: Path,
    payload: Mapping[str, object],
    *,
    mode: WriteMode = "replace",
    drop_keys: Sequence[str] = (),
    max_bytes: int | None = None,
    confined_root: RootRef | None = None,
    strict_utf8: bool = False,
) -> None:
    """Write one JSON document atomically (``0600`` file, ``0700`` dir).

    ``mode`` controls how the on-disk document is combined with ``payload``:

    - ``replace``: write ``payload`` as the whole document.
    - ``merge``: merge ``payload`` into the existing JSON object, preserving
      unknown top-level keys; refuses to overwrite an existing unreadable or
      corrupt JSON file (raises ``ValueError``).
    - ``create``: write only when the file does not exist yet.

    ``drop_keys`` removes those top-level keys after combining. When
    ``confined_root`` is set, parent directories and the target leaf are
    verified without following symlinks via ``confined_fs``. When
    ``strict_utf8=True``, unpaired UTF-16 surrogates raise ``ValueError``
    instead of falling back to JSON ``\\uXXXX`` escapes (reserve ``False`` for
    records that must round-trip real non-UTF-8 Linux filesystem paths).
    """
    if mode not in ("replace", "merge", "create"):
        raise ValueError(f"unknown persistence write mode: {mode!r}")
    if not isinstance(payload, Mapping):
        raise TypeError("persistence payload must be a mapping")

    if mode == "create" and path.exists():
        return

    if mode == "merge":
        existing, error = load_json_mapping(path, confined_root=confined_root)
        if error is not None:
            raise ValueError(
                f"Could not save over {path.name}: existing file cannot be parsed ({error}). "
                "Fix or remove it before saving."
            )
        document: dict[str, object] = dict(existing) if existing is not None else {}
        document.update(payload)
    else:
        document = dict(payload)
    for key in drop_keys:
        document.pop(key, None)

    try:
        text = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    except TypeError as exc:
        raise TypeError(f"could not serialize {path.name}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"could not serialize {path.name}: {exc}") from exc

    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        if strict_utf8:
            raise ValueError(
                f"{path.name} contains invalid UTF-8 surrogate characters"
            ) from exc
        # Unpaired surrogates (e.g. surrogate-escaped Linux filenames) cannot
        # be UTF-8 encoded verbatim; fall back to JSON \uXXXX escapes.
        data = (json.dumps(document, ensure_ascii=True, indent=2) + "\n").encode("utf-8")

    if max_bytes is not None and len(data) > max_bytes:
        raise ValueError(f"{path.name} exceeds the {max_bytes}-byte limit")
    _atomic_write_bytes(path, data, confined_root=confined_root)


def write_text(
    path: Path,
    text: str,
    *,
    encoding: str = "utf-8",
    mode: int = 0o644,
    dir_mode: int = 0o755,
    confined_root: RootRef | None = None,
) -> None:
    """Atomically write a UTF-8 text file through the shared atomic outlet."""
    try:
        data = text.encode(encoding)
    except UnicodeError as exc:
        raise ValueError(f"could not encode {path.name}: {exc}") from exc
    _atomic_write_bytes(path, data, mode=mode, dir_mode=dir_mode, confined_root=confined_root)


def _atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    mode: int = 0o600,
    dir_mode: int = 0o700,
    confined_root: RootRef | None = None,
) -> None:
    """Atomically write ``data`` to ``path`` via a private temporary file."""
    temp_name = f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp"
    if confined_root is not None:
        with confined_target(
            confined_root,
            path,
            allow_internal_symlinks=False,
            create_parents=True,
        ) as slot:
            slot.ensure_not_symlink()
            if slot.dir_fd is not None:
                # POSIX confined path: keep temp creation, fsync, fchmod, and
                # atomic rename pinned to the verified parent directory fd.
                flags = (
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_CLOEXEC", 0)
                )
                fd = os.open(temp_name, flags, mode, dir_fd=slot.dir_fd)
                try:
                    with os.fdopen(fd, "wb") as handle:
                        handle.write(data)
                        handle.flush()
                        os.fsync(handle.fileno())
                        if hasattr(os, "fchmod"):
                            try:
                                os.fchmod(handle.fileno(), mode)
                            except OSError:
                                pass
                    slot.ensure_not_symlink()
                    os.replace(
                        temp_name,
                        slot.target,
                        src_dir_fd=slot.dir_fd,
                        dst_dir_fd=slot.dir_fd,
                    )
                except BaseException:
                    try:
                        os.unlink(temp_name, dir_fd=slot.dir_fd)
                    except OSError:
                        pass
                    raise
                return
            # Windows fallback: slot.target is a verified absolute Path.
            target_path = Path(slot.target)
            temp = target_path.with_name(temp_name)
            fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                slot.recheck()
                os.replace(temp, target_path)
            except BaseException:
                try:
                    temp.unlink()
                except OSError:
                    pass
                raise
            return

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(dir_mode)
    except OSError:
        pass
    temp = path.with_name(temp_name)
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        try:
            path.chmod(mode)
        except OSError:
            pass
    except BaseException:
        try:
            temp.unlink()
        except OSError:
            pass
        raise
