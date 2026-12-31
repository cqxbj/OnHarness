"""Confined filesystem primitives (TOCTOU symlink defense across all layers).

Why this module exists
----------------------
Every layer that reads or writes inside a bounded root directory (``edit`` /
``write`` inside ``workspace``, ``memory``, ``skills``, ``session_store``,
``AGENTS.md``) previously rolled its own mix of ``is_symlink()``,
``resolve().is_relative_to()``, and ``O_NOFOLLOW`` checks. This module is the
single Layer-0 enforcement gate:

- ``allow_internal_symlinks=False`` (default, strict mode):
  Never calls ``target.resolve()``; checks the lexical path relative to
  ``root`` has no ``..``, then walks every component from ``root`` with
  ``O_DIRECTORY | O_NOFOLLOW`` (or Windows reparse-point checks). Any symlink
  at any depth below ``root`` is rejected.
  Used by ``memory``, ``skills``, and ``session_store``.

- ``allow_internal_symlinks=True`` (workspace mode):
  First resolves ``target`` and verifies containment inside ``root``, yielding
  a symlink-free canonical relative path, then walks that path with the exact
  same ``dir_fd + O_NOFOLLOW`` kernel lock. Legitimate in-workspace symlinks
  still work (matching ``permissions.py``), while escapes and TOCTOU races
  are blocked atomically in the kernel.
  Used by ``write`` / ``edit`` and ``AGENTS.md``.
"""

from __future__ import annotations

import errno
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

_SUPPORTS_DIR_FD_NOFOLLOW = (
    os.open in os.supports_dir_fd
    and hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "O_DIRECTORY")
)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)


class FileTooLargeError(ValueError):
    """Raised when a confined read exceeds its configured byte limit."""


class ConfinedSymlinkError(PermissionError):
    """Raised by confined filesystem operations when refusing a symlink/reparse point."""


class SymlinkPathError(ValueError):
    """Raised by domain validators when a disallowed symlink or reparse point is encountered."""


def is_symlink_or_reparse(path: Path) -> bool:
    """Return True if ``path`` is a symlink or Windows NTFS reparse point."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    return bool(getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


@dataclass(frozen=True, slots=True)
class PinnedRoot:
    """Identity snapshot of a bounded root directory taken at session start."""

    path: Path
    dev: int
    ino: int


def pin_directory(path: Path) -> PinnedRoot | None:
    """Snapshot ``(resolved_path, st_dev, st_ino)`` for an existing directory."""
    try:
        resolved = path.resolve(strict=True)
        st = os.stat(resolved)
    except OSError:
        return None
    if not stat.S_ISDIR(st.st_mode) or not st.st_ino:
        return None
    return PinnedRoot(path=resolved, dev=st.st_dev, ino=st.st_ino)


def _open_verified_root_fd(pin: PinnedRoot) -> int:
    """Open ``pin.path`` without following symlinks and verify ``fstat`` matches ``pin``."""
    try:
        resolved = pin.path.resolve(strict=True)
    except OSError as exc:
        raise PermissionError(f"Root directory is unavailable: {pin.path}") from exc
    if resolved != pin.path:
        raise PermissionError(f"Root directory changed or became a symlink: {pin.path}")
    flags = os.O_RDONLY | os.O_DIRECTORY | _O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
    try:
        root_fd = os.open(pin.path, flags)
    except OSError as exc:
        raise PermissionError(f"Root directory changed or became a symlink: {pin.path}") from exc
    try:
        st = os.fstat(root_fd)
    except BaseException:
        os.close(root_fd)
        raise
    if not stat.S_ISDIR(st.st_mode) or st.st_dev != pin.dev or st.st_ino != pin.ino:
        os.close(root_fd)
        raise PermissionError(f"Root directory identity changed: {pin.path}")
    return root_fd


def verify_pinned_root(pin: PinnedRoot) -> Path:
    """Verify ``pin.path`` still resolves to the exact pinned directory (fail closed)."""
    if _SUPPORTS_DIR_FD_NOFOLLOW:
        root_fd = _open_verified_root_fd(pin)
        os.close(root_fd)
        return pin.path
    try:
        resolved = pin.path.resolve(strict=True)
    except OSError as exc:
        raise PermissionError(f"Root directory is unavailable: {pin.path}") from exc
    if resolved != pin.path or is_symlink_or_reparse(pin.path):
        raise PermissionError(f"Root directory changed or became a symlink: {pin.path}")
    try:
        st = os.lstat(pin.path)
    except OSError as exc:
        raise PermissionError(f"Root directory is unavailable: {pin.path}") from exc
    if not stat.S_ISDIR(st.st_mode) or st.st_dev != pin.dev or st.st_ino != pin.ino:
        raise PermissionError(f"Root directory identity changed: {pin.path}")
    return pin.path


def _resolve_root_dir(root: Path) -> Path:
    try:
        root_dir = root.resolve(strict=True)
    except OSError as exc:
        raise FileNotFoundError(f"Root directory not found: {root}") from exc
    if not root_dir.is_dir():
        raise NotADirectoryError(f"Root path is not a directory: {root_dir}")
    return root_dir


def relative_to_root(target: Path, root: Path) -> Path | None:
    """Return ``target`` relative to ``root`` using filesystem identity semantics.

    Callers enforcing containment must pass already-resolved paths (so ``..``
    and symlinks are already collapsed). On case-insensitive volumes such as
    default macOS APFS, ``Path.is_relative_to()`` compares strings verbatim and
    can reject a case-variant prefix of the same directory; walking existing
    ancestors with ``os.lstat()`` + ``os.path.samestat()`` lets the OS decide
    via ``(st_dev, st_ino)`` without guessing filesystem folding rules.
    """
    if target.is_relative_to(root):
        return target.relative_to(root)
    try:
        root_stat = os.stat(root)
    except OSError:
        return None
    if not root_stat.st_ino:
        return None
    for candidate in (target, *target.parents):
        try:
            cand_stat = os.lstat(candidate)
        except OSError:
            continue
        if os.path.samestat(cand_stat, root_stat):
            return target.relative_to(candidate)
    return None


def _resolve_confined_relative(
    target: Path,
    root: Path,
    *,
    allow_internal_symlinks: bool,
    resolved_root: Path | None = None,
) -> tuple[Path, Path]:
    """Return ``(resolved_root, rel)`` after enforcing containment inside ``root``."""
    root_dir = _resolve_root_dir(root) if resolved_root is None else resolved_root

    if allow_internal_symlinks:
        try:
            resolved = target.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise PermissionError(f"Cannot safely resolve path inside root: {target}") from exc
        rel = relative_to_root(resolved, root_dir)
        if rel is None:
            raise PermissionError(f"Path is outside root: {target}")
        return root_dir, rel

    # Strict mode: do NOT call target.resolve(). Keep the lexical relative path
    # so any symlink component below root_dir is rejected by the walk below.
    if target.is_absolute():
        raw_root = root.expanduser().absolute()
        if target.is_relative_to(root_dir):
            rel = target.relative_to(root_dir)
        elif target.is_relative_to(raw_root):
            rel = target.relative_to(raw_root)
        else:
            raise PermissionError(f"Path is outside root: {target}")
    else:
        rel = target
    if ".." in rel.parts:
        raise PermissionError(f"Path is outside root: {target}")
    return root_dir, rel


def _open_parent_fd(
    root_dir: Path,
    parent_parts: tuple[str, ...],
    *,
    create: bool,
    display: Path,
    root_fd: int | None = None,
) -> int:
    """Walk ``parent_parts`` from ``root_dir`` with ``O_DIRECTORY | O_NOFOLLOW``."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | _O_CLOEXEC
    step_flags = dir_flags | os.O_NOFOLLOW
    cur_fd = os.open(root_dir, dir_flags) if root_fd is None else root_fd
    try:
        for part in parent_parts:
            try:
                next_fd = os.open(part, step_flags, dir_fd=cur_fd)
            except FileNotFoundError:
                if not create:
                    raise FileNotFoundError(f"File not found: {display}") from None
                try:
                    os.mkdir(part, 0o777, dir_fd=cur_fd)
                except FileExistsError:
                    pass
                try:
                    next_fd = os.open(part, step_flags, dir_fd=cur_fd)
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                        raise ConfinedSymlinkError(
                            f"Refusing to follow symlink inside root: {display}"
                        ) from exc
                    raise
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    try:
                        st = os.lstat(part, dir_fd=cur_fd)
                    except OSError:
                        st = None
                    if st is not None and stat.S_ISLNK(st.st_mode):
                        raise ConfinedSymlinkError(
                            f"Refusing to follow symlink inside root: {display}"
                        ) from exc
                    if not create:
                        raise FileNotFoundError(f"File not found: {display}") from exc
                raise
            os.close(cur_fd)
            cur_fd = next_fd
    except BaseException:
        os.close(cur_fd)
        raise
    return cur_fd


def _prepare_fallback_leaf(
    root_dir: Path,
    rel: Path,
    *,
    create_parents: bool,
    display: Path,
) -> Path:
    """Walk ``rel`` without ``dir_fd`` (Windows), rejecting symlinks and reparse points."""
    cur = root_dir
    for part in rel.parts[:-1]:
        cur = cur / part
        if cur.exists() or cur.is_symlink():
            if is_symlink_or_reparse(cur):
                raise ConfinedSymlinkError(f"Refusing to follow symlink inside root: {display}")
            if not cur.is_dir():
                if not create_parents:
                    raise FileNotFoundError(f"File not found: {display}")
                raise NotADirectoryError(f"{cur} is not a directory")
        else:
            if not create_parents:
                raise FileNotFoundError(f"File not found: {display}")
            cur.mkdir(exist_ok=True)
            if is_symlink_or_reparse(cur):
                raise ConfinedSymlinkError(f"Refusing to follow symlink inside root: {display}")
    leaf = cur / rel.parts[-1]
    _verify_fallback_leaf(leaf, root_dir, display)
    return leaf


def _verify_fallback_leaf(leaf: Path, root_dir: Path, display: Path) -> None:
    if is_symlink_or_reparse(leaf):
        raise ConfinedSymlinkError(f"Refusing to follow symlink inside root: {display}")
    try:
        resolved = leaf.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise PermissionError(f"Cannot safely resolve path inside root: {display}") from exc
    if relative_to_root(resolved, root_dir) is None:
        raise PermissionError(f"Path is outside root: {display}")


@dataclass(frozen=True)
class ConfinedTarget:
    """Target handle unifying POSIX ``dir_fd + O_NOFOLLOW``, Windows fallback, and direct I/O."""

    target: Path | str
    display: Path
    dir_fd: int | None = None
    nofollow: bool = False
    root_dir: Path | None = None

    def open_fd(self, flags: int, mode: int = 0o666, *, dir_as_not_found: bool = False) -> int:
        """Open the target fd with confinement flags and normalized OS errors."""
        open_flags = flags | _O_CLOEXEC
        if self.nofollow and hasattr(os, "O_NOFOLLOW"):
            open_flags |= os.O_NOFOLLOW
        # On Windows CRT, os.open() on a directory raises EACCES instead of EISDIR.
        if self.dir_fd is None and isinstance(self.target, Path) and self.target.is_dir():
            if dir_as_not_found:
                raise FileNotFoundError(f"File not found: {self.display}")
            raise IsADirectoryError(f"{self.display} is a directory")
        try:
            if self.dir_fd is not None:
                return os.open(self.target, open_flags, mode, dir_fd=self.dir_fd)
            return os.open(self.target, open_flags, mode)
        except FileNotFoundError:
            raise FileNotFoundError(f"File not found: {self.display}") from None
        except IsADirectoryError:
            if dir_as_not_found:
                raise FileNotFoundError(f"File not found: {self.display}") from None
            raise IsADirectoryError(f"{self.display} is a directory") from None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ConfinedSymlinkError(
                    f"Refusing to follow symlink inside root: {self.display}"
                ) from exc
            if exc.errno == errno.ENXIO:
                raise ValueError(
                    f"Target exists and is not a regular file: {self.display}"
                ) from exc
            raise

    def lstat(self) -> os.stat_result:
        """Stat the target without following symlinks (used for write-only files)."""
        if self.dir_fd is not None:
            return os.lstat(self.target, dir_fd=self.dir_fd)
        return os.lstat(self.target)

    def ensure_not_symlink(self) -> None:
        """Reject an existing symlink/reparse point at the leaf before atomic replacement."""
        if self.dir_fd is not None:
            try:
                st = os.lstat(self.target, dir_fd=self.dir_fd)
            except FileNotFoundError:
                return
            if stat.S_ISLNK(st.st_mode):
                raise ConfinedSymlinkError(
                    f"Refusing to follow symlink inside root: {self.display}"
                )
            return
        self.recheck()

    def recheck(self) -> None:
        """Re-verify path confinement before writing on platforms without ``O_NOFOLLOW``."""
        if self.root_dir is not None and isinstance(self.target, Path):
            _verify_fallback_leaf(self.target, self.root_dir, self.display)


@contextmanager
def confined_target(
    root: Path | PinnedRoot | None,
    target: Path,
    *,
    allow_internal_symlinks: bool = False,
    create_parents: bool = False,
) -> Iterator[ConfinedTarget]:
    """Yield a ``ConfinedTarget`` pinned inside ``root`` and release any ``dir_fd`` on exit.

    When ``root is None`` (direct unit-test calls), opens ``target`` unconfined.
    When ``root`` is a :class:`PinnedRoot`, verifies the root directory's
    identity ``(st_dev, st_ino)`` and (on POSIX) anchors traversal at the
    verified ``root_fd`` so swapping the root path cannot redirect the operation.
    """
    if root is None:
        if create_parents:
            target.parent.mkdir(parents=True, exist_ok=True)
        yield ConfinedTarget(target=target, display=target)
        return

    if isinstance(root, PinnedRoot):
        if _SUPPORTS_DIR_FD_NOFOLLOW:
            root_fd = _open_verified_root_fd(root)
            try:
                root_dir, rel = _resolve_confined_relative(
                    target,
                    root.path,
                    allow_internal_symlinks=allow_internal_symlinks,
                    resolved_root=root.path,
                )
            except BaseException:
                os.close(root_fd)
                raise
            if not rel.parts:
                os.close(root_fd)
                if create_parents:
                    raise IsADirectoryError(f"{target} is a directory")
                raise FileNotFoundError(f"File not found: {target}")
            parent_fd = _open_parent_fd(
                root_dir,
                rel.parts[:-1],
                create=create_parents,
                display=target,
                root_fd=root_fd,
            )
            try:
                yield ConfinedTarget(
                    target=rel.parts[-1],
                    display=target,
                    dir_fd=parent_fd,
                    nofollow=True,
                )
            finally:
                os.close(parent_fd)
            return
        root = verify_pinned_root(root)

    root_dir, rel = _resolve_confined_relative(
        target, root, allow_internal_symlinks=allow_internal_symlinks
    )
    if not rel.parts:
        if create_parents:
            raise IsADirectoryError(f"{target} is a directory")
        raise FileNotFoundError(f"File not found: {target}")

    if _SUPPORTS_DIR_FD_NOFOLLOW:
        parent_fd = _open_parent_fd(
            root_dir, rel.parts[:-1], create=create_parents, display=target
        )
        try:
            yield ConfinedTarget(
                target=rel.parts[-1],
                display=target,
                dir_fd=parent_fd,
                nofollow=True,
            )
        finally:
            os.close(parent_fd)
    else:
        leaf = _prepare_fallback_leaf(
            root_dir, rel, create_parents=create_parents, display=target
        )
        yield ConfinedTarget(target=leaf, display=target, root_dir=root_dir)


def read_confined_bytes(
    root: Path | PinnedRoot,
    target: Path,
    *,
    max_bytes: int | None = None,
    allow_internal_symlinks: bool = False,
) -> bytes:
    """Read a regular file inside ``root`` with ``O_NONBLOCK | O_NOFOLLOW`` and optional cap."""
    with confined_target(
        root,
        target,
        allow_internal_symlinks=allow_internal_symlinks,
        create_parents=False,
    ) as slot:
        fd = slot.open_fd(os.O_RDONLY | _O_NONBLOCK | _O_BINARY)
        try:
            st = os.fstat(fd)
            if stat.S_ISDIR(st.st_mode):
                raise IsADirectoryError(f"{target} is a directory")
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"{target.name} must be a regular file")
            if max_bytes is not None and st.st_size > max_bytes:
                raise FileTooLargeError(f"{target.name} exceeds {max_bytes} bytes")
            with os.fdopen(fd, "rb") as handle:
                fd = -1
                if max_bytes is None:
                    return handle.read()
                data = handle.read(max_bytes + 1)
        finally:
            if fd >= 0:
                os.close(fd)
    if max_bytes is not None and len(data) > max_bytes:
        raise FileTooLargeError(f"{target.name} exceeds {max_bytes} bytes")
    return data


def resolve_confined_dir(
    root: Path,
    subpath: Path | str,
    *,
    allow_internal_symlinks: bool = False,
) -> Path | None:
    """Return resolved directory inside ``root`` if no component violates confinement.

    Works even when the final subdirectory does not exist yet: existing
    components must be real directories (not symlinks/reparse points in strict
    mode). Returns ``None`` if any component is a symlink or escapes ``root``.
    """
    if is_symlink_or_reparse(root) and not allow_internal_symlinks:
        return None
    try:
        root_dir = _resolve_root_dir(root)
    except OSError:
        return None

    candidate = Path(subpath)
    try:
        if allow_internal_symlinks:
            target = candidate if candidate.is_absolute() else root_dir / candidate
            resolved = target.resolve(strict=False)
            if relative_to_root(resolved, root_dir) is None:
                return None
            return resolved
        raw_root = root.expanduser().absolute()
        if candidate.is_absolute():
            if candidate.is_relative_to(root_dir):
                rel = candidate.relative_to(root_dir)
            elif candidate.is_relative_to(raw_root):
                rel = candidate.relative_to(raw_root)
            else:
                return None
        else:
            rel = candidate
        if ".." in rel.parts:
            return None
        cur = root_dir
        for part in rel.parts:
            cur = cur / part
            if is_symlink_or_reparse(cur):
                return None
            if cur.exists() and not cur.is_dir():
                return None
        resolved = cur.resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return None
    if not resolved.is_relative_to(root_dir):
        return None
    return resolved
