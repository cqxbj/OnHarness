"""Layer-0 confined filesystem primitives (root pinning + symlink/TOCTOU defense).

Why this module exists
----------------------
Every layer that touches a bounded directory (``edit``/``write`` in ``workspace``,
``memory``, ``skills``, ``session_store``, ``AGENTS.md``) routes through this
module so path checks, symlink blocking, and root-swap defense live in one place.

Core mental model
-----------------
1. **Root identity (``RootRef = Path | PinnedRoot
RootInput = str | Path | PinnedRoot``)**:
   Callers pass either a plain ``Path`` or a session-start :class:`PinnedRoot`
   snapshot ``(path, st_dev, st_ino)``. When pinned, operations verify the root's
   on-disk identity before touching any descendant and (on POSIX) anchor every
   walk at the verified ``root_fd`` so swapping the root directory cannot
   redirect I/O.
2. **Two containment modes**:
   - ``allow_internal_symlinks=False`` (default, strict mode):
     Never calls ``target.resolve()``; keeps the lexical path under ``root`` and
     walks every component with ``O_DIRECTORY | O_NOFOLLOW`` (or Windows reparse
     checks). Any symlink at any depth is rejected. Used by ``memory``,
     ``skills``, and ``session_store``.
   - ``allow_internal_symlinks=True`` (workspace mode):
     Resolves ``target`` and verifies containment inside ``root`` (using OS
     directory identity for case-insensitive volumes), then walks the canonical
     relative path with the same ``dir_fd + O_NOFOLLOW`` kernel lock. Used by
     ``write``/``edit`` and ``AGENTS.md``.
3. **Public entry points**:
   - Pinning: ``pin_directory``, ``verify_pinned_root``, ``root_path``
   - Inspection: ``is_symlink_or_reparse``, ``relative_to_root``, ``resolve_confined_dir``
   - Confined I/O: ``confined_target``, ``read_confined_bytes``, ``list_confined_names``
"""

from __future__ import annotations

import errno
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "ConfinedSymlinkError",
    "ConfinedTarget",
    "FileTooLargeError",
    "PinnedRoot",
    "PinnedRootError",
    "RootInput",
    "RootRef",
    "SymlinkPathError",
    "confined_target",
    "is_symlink_or_reparse",
    "list_confined_names",
    "pin_directory",
    "read_confined_bytes",
    "relative_to_root",
    "resolve_confined_dir",
    "root_path",
    "verify_pinned_root",
]

# Feature detection: POSIX kernels with dir_fd + O_NOFOLLOW + O_DIRECTORY anchor
# every traversal step atomically in the kernel; Windows falls back to explicit
# reparse-point checks and pre-write re-verification.
_SUPPORTS_DIR_FD_NOFOLLOW = (
    os.open in os.supports_dir_fd
    and hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "O_DIRECTORY")
)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)


# ===========================================================================
# 1. Errors & core types
# ===========================================================================


class FileTooLargeError(ValueError):
    """Raised when a confined read exceeds its configured byte limit."""


class ConfinedSymlinkError(PermissionError):
    """Raised when a confined operation refuses a symlink or reparse point."""


class PinnedRootError(PermissionError):
    """Raised when a ``PinnedRoot`` is missing, swapped, or changed identity."""


class SymlinkPathError(ValueError):
    """Raised by domain validators when a disallowed symlink/reparse point is seen."""


@dataclass(frozen=True, slots=True)
class PinnedRoot:
    """Identity snapshot of a bounded root directory taken at session start."""

    path: Path
    dev: int
    ino: int


RootRef = Path | PinnedRoot
RootInput = str | Path | PinnedRoot


def root_path(root: RootRef) -> Path:
    """Return the underlying ``Path`` of a ``Path`` or ``PinnedRoot`` without I/O."""
    return root.path if isinstance(root, PinnedRoot) else root


@dataclass(frozen=True)
class ConfinedTarget:
    """Handle yielded by :func:`confined_target` unifying POSIX ``dir_fd`` and fallback I/O.

    - **POSIX confined**: ``dir_fd`` pins the verified parent directory, ``target``
      is the leaf filename string, and ``nofollow=True`` enforces ``O_NOFOLLOW``.
    - **Windows fallback**: ``dir_fd`` is ``None``, ``target`` is the verified
      absolute leaf ``Path``, and ``root_dir`` enables ``recheck()`` before write.
    - **Unconfined (``root=None``)**: ``dir_fd`` and ``root_dir`` are ``None``
      (used by direct unit tests calling ``write_file``/``edit_file`` without a workspace).
    """

    target: Path | str
    display: Path
    dir_fd: int | None = None
    nofollow: bool = False
    root_dir: Path | None = None

    def open_fd(self, flags: int, mode: int = 0o666, *, dir_as_not_found: bool = False) -> int:
        """Open the target fd with confinement flags and normalized OS errors."""
        open_flags = flags | _O_CLOEXEC
        if self.nofollow and _O_NOFOLLOW:
            open_flags |= _O_NOFOLLOW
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
            # ENXIO: opening a FIFO with O_WRONLY | O_NONBLOCK when no reader exists.
            if exc.errno == errno.ENXIO:
                raise ValueError(
                    f"Target exists and is not a regular file: {self.display}"
                ) from exc
            raise

    def lstat(self) -> os.stat_result:
        """Stat the leaf without following symlinks (used for write-only files)."""
        if self.dir_fd is not None:
            return os.lstat(self.target, dir_fd=self.dir_fd)
        return os.lstat(self.target)

    def ensure_not_symlink(self) -> None:
        """Reject an existing symlink/reparse point at the leaf before atomic replace."""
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


# ===========================================================================
# 2. Root identity pinning (guards against workspace root / ancestor swaps)
# ===========================================================================


def pin_directory(path: Path) -> PinnedRoot | None:
    """Snapshot ``(resolved_path, st_dev, st_ino)`` for an existing directory.

    Returns ``None`` if ``path`` does not exist, is not a directory, or resides
    on a filesystem without stable inode numbers (``st_ino == 0``).
    """
    try:
        resolved = path.resolve(strict=True)
        st = os.stat(resolved)
    except OSError:
        return None
    if not stat.S_ISDIR(st.st_mode) or not st.st_ino:
        return None
    return PinnedRoot(path=resolved, dev=st.st_dev, ino=st.st_ino)


def verify_pinned_root(pin: PinnedRoot) -> Path:
    """Verify ``pin.path`` still resolves to the exact pinned directory (fail closed).

    Raises :class:`PinnedRootError` if the root or any ancestor was removed,
    replaced by a symlink, or swapped for a different directory.
    """
    if _SUPPORTS_DIR_FD_NOFOLLOW:
        root_fd = _open_verified_root_fd(pin)
        os.close(root_fd)
        return pin.path
    try:
        resolved = pin.path.resolve(strict=True)
    except OSError as exc:
        raise PinnedRootError(f"Root directory is unavailable: {pin.path}") from exc
    if resolved != pin.path or is_symlink_or_reparse(pin.path):
        raise PinnedRootError(f"Root directory changed or became a symlink: {pin.path}")
    try:
        st = os.lstat(pin.path)
    except OSError as exc:
        raise PinnedRootError(f"Root directory is unavailable: {pin.path}") from exc
    if not stat.S_ISDIR(st.st_mode) or st.st_dev != pin.dev or st.st_ino != pin.ino:
        raise PinnedRootError(f"Root directory identity changed: {pin.path}")
    return pin.path


def _open_verified_root_fd(pin: PinnedRoot) -> int:
    """Open ``pin.path`` with ``O_DIRECTORY | O_NOFOLLOW`` and confirm ``fstat`` matches."""
    # Check full resolved path first so swapping an ancestor directory with a
    # symlink is rejected even though O_NOFOLLOW only inspects the final segment.
    try:
        resolved = pin.path.resolve(strict=True)
    except OSError as exc:
        raise PinnedRootError(f"Root directory is unavailable: {pin.path}") from exc
    if resolved != pin.path:
        raise PinnedRootError(f"Root directory changed or became a symlink: {pin.path}")

    flags = os.O_RDONLY | os.O_DIRECTORY | _O_CLOEXEC | _O_NOFOLLOW
    try:
        root_fd = os.open(pin.path, flags)
    except OSError as exc:
        raise PinnedRootError(f"Root directory changed or became a symlink: {pin.path}") from exc
    try:
        st = os.fstat(root_fd)
    except BaseException:
        os.close(root_fd)
        raise
    if not stat.S_ISDIR(st.st_mode) or st.st_dev != pin.dev or st.st_ino != pin.ino:
        os.close(root_fd)
        raise PinnedRootError(f"Root directory identity changed: {pin.path}")
    return root_fd


# ===========================================================================
# 3. Path inspection & containment helpers
# ===========================================================================


def is_symlink_or_reparse(path: Path) -> bool:
    """Return True if ``path`` is a POSIX symlink or Windows NTFS reparse point."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    return bool(getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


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
            return resolved if relative_to_root(resolved, root_dir) is not None else None

        rel = _lexical_relative_path(candidate, root, root_dir)
        if rel is None:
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
    return resolved if resolved.is_relative_to(root_dir) else None


def _resolve_root_dir(root: Path) -> Path:
    try:
        root_dir = root.resolve(strict=True)
    except OSError as exc:
        raise FileNotFoundError(f"Root directory not found: {root}") from exc
    if not root_dir.is_dir():
        raise NotADirectoryError(f"Root path is not a directory: {root_dir}")
    return root_dir


def _lexical_relative_path(target: Path, raw_root: Path, root_dir: Path) -> Path | None:
    """Strip ``root_dir`` or ``raw_root`` lexically without calling ``target.resolve()``."""
    if target.is_absolute():
        abs_root = raw_root.expanduser().absolute()
        if target.is_relative_to(root_dir):
            rel = target.relative_to(root_dir)
        elif target.is_relative_to(abs_root):
            rel = target.relative_to(abs_root)
        else:
            return None
    else:
        rel = target
    return None if ".." in rel.parts else rel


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

    # Strict mode: keep the lexical relative path so any symlink below root_dir
    # is caught during the component-by-component walk.
    rel = _lexical_relative_path(target, root, root_dir)
    if rel is None:
        raise PermissionError(f"Path is outside root: {target}")
    return root_dir, rel


# ===========================================================================
# 4. Internal traversal engines (POSIX dir_fd + O_NOFOLLOW vs Windows fallback)
# ===========================================================================


def _open_parent_fd(
    root_dir: Path,
    parent_parts: tuple[str, ...],
    *,
    create: bool,
    display: Path,
    root_fd: int | None = None,
) -> int:
    """Walk ``parent_parts`` from ``root_dir`` (or ``root_fd``) with ``O_DIRECTORY | O_NOFOLLOW``.

    Takes ownership of ``root_fd`` when supplied and guarantees it is closed on
    every error path as well as replaced on each traversal step.
    """
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | _O_CLOEXEC
    step_flags = dir_flags | _O_NOFOLLOW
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


def _open_strict_root_fd(root: Path) -> int | None:
    """Open an unpinned root directory with ``O_NOFOLLOW``; return ``None`` if absent/non-dir."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | _O_CLOEXEC | _O_NOFOLLOW
    try:
        return os.open(root, dir_flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            try:
                st = os.lstat(root)
            except OSError:
                st = None
            if st is not None and stat.S_ISLNK(st.st_mode):
                raise ConfinedSymlinkError(
                    f"Refusing to follow symlink inside root: {root}"
                ) from exc
            if exc.errno == errno.ENOTDIR:
                return None
            raise ConfinedSymlinkError(
                f"Refusing to follow symlink inside root: {root}"
            ) from exc
        raise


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


def _list_names_posix(root: RootRef, rel: Path, rel_parts: tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(root, PinnedRoot):
        root_fd: int | None = _open_verified_root_fd(root)
        root_dir = root.path
    else:
        root_fd = _open_strict_root_fd(root)
        if root_fd is None:
            return ()
        root_dir = root
    try:
        dir_fd = _open_parent_fd(
            root_dir,
            rel_parts,
            create=False,
            display=root_dir / rel,
            root_fd=root_fd,
        )
    except FileNotFoundError:
        return ()
    try:
        return tuple(sorted(os.listdir(dir_fd)))
    finally:
        os.close(dir_fd)


def _list_names_fallback(root: RootRef, rel: Path, rel_parts: tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(root, PinnedRoot):
        root_dir = verify_pinned_root(root)
    else:
        if is_symlink_or_reparse(root):
            raise ConfinedSymlinkError(f"Refusing to follow symlink inside root: {root}")
        if not root.exists() or not root.is_dir():
            return ()
        root_dir = _resolve_root_dir(root)

    cur = root_dir
    for part in rel_parts:
        cur = cur / part
        if is_symlink_or_reparse(cur):
            raise ConfinedSymlinkError(
                f"Refusing to follow symlink inside root: {root_dir / rel}"
            )
        if not cur.exists() or not cur.is_dir():
            return ()
    try:
        resolved = cur.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise PermissionError(
            f"Cannot safely resolve path inside root: {root_dir / rel}"
        ) from exc
    if relative_to_root(resolved, root_dir) is None:
        raise PermissionError(f"Path is outside root: {root_dir / rel}")
    names = tuple(sorted(os.listdir(cur)))
    if isinstance(root, PinnedRoot):
        verify_pinned_root(root)
    return names


# ===========================================================================
# 5. Public confined I/O entry points
# ===========================================================================


@contextmanager
def confined_target(
    root: RootRef | None,
    target: Path,
    *,
    allow_internal_symlinks: bool = False,
    create_parents: bool = False,
) -> Iterator[ConfinedTarget]:
    """Yield a :class:`ConfinedTarget` pinned inside ``root`` and release any ``dir_fd`` on exit.

    - ``root is None``: unconfined access (used by direct unit tests without a workspace).
    - ``root`` is :class:`PinnedRoot`: verifies ``(st_dev, st_ino)`` and (on POSIX)
      opens ``root_fd`` first so swapping ``root.path`` mid-operation cannot redirect I/O.
    - ``root`` is ``Path``: resolves ``root`` and confines traversal below it.
    """
    if root is None:
        if create_parents:
            target.parent.mkdir(parents=True, exist_ok=True)
        yield ConfinedTarget(target=target, display=target)
        return

    # 1. Resolve root identity (and on POSIX with PinnedRoot, lock root_fd early).
    root_fd: int | None = None
    if isinstance(root, PinnedRoot):
        if _SUPPORTS_DIR_FD_NOFOLLOW:
            root_fd = _open_verified_root_fd(root)
            resolved_root: Path | None = root.path
            raw_root = root.path
        else:
            raw_root = verify_pinned_root(root)
            resolved_root = raw_root
    else:
        raw_root = root
        resolved_root = None

    # 2. Compute relative path inside root; always close root_fd on error.
    try:
        root_dir, rel = _resolve_confined_relative(
            target,
            raw_root,
            allow_internal_symlinks=allow_internal_symlinks,
            resolved_root=resolved_root,
        )
        if not rel.parts:
            if create_parents:
                raise IsADirectoryError(f"{target} is a directory")
            raise FileNotFoundError(f"File not found: {target}")
    except BaseException:
        if root_fd is not None:
            os.close(root_fd)
        raise

    # 3. Walk to the parent directory and yield a ConfinedTarget handle.
    if _SUPPORTS_DIR_FD_NOFOLLOW:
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
    else:
        leaf = _prepare_fallback_leaf(
            root_dir, rel, create_parents=create_parents, display=target
        )
        yield ConfinedTarget(target=leaf, display=target, root_dir=root_dir)


def read_confined_bytes(
    root: RootRef,
    target: Path,
    *,
    max_bytes: int | None = None,
    allow_internal_symlinks: bool = False,
    truncate: bool = False,
) -> bytes:
    """Read a regular file inside ``root`` with ``O_NONBLOCK | O_NOFOLLOW`` and optional cap.

    ``O_NONBLOCK`` ensures a FIFO/device never hangs the caller before ``fstat()``
    rejects non-regular files.

    With ``max_bytes`` set, a larger file raises ``FileTooLargeError`` unless
    ``truncate=True``, in which case at most the first ``max_bytes`` bytes are
    returned without reading the rest of the file.
    """
    if truncate and max_bytes is None:
        raise ValueError("truncate requires max_bytes")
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
            if not truncate and max_bytes is not None and st.st_size > max_bytes:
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
        if truncate:
            return data[:max_bytes]
        raise FileTooLargeError(f"{target.name} exceeds {max_bytes} bytes")
    return data


def list_confined_names(
    root: RootRef,
    rel_dir: Path | str = ".",
) -> tuple[str, ...]:
    """Return sorted entry names inside ``root / rel_dir`` without following symlinks.

    Returns ``()`` when ``root`` or ``rel_dir`` does not exist (or is not a
    directory). Raises :class:`ConfinedSymlinkError` when any walked component
    is a symlink/reparse point, :class:`PinnedRootError` when a pinned root's
    identity changed, or ``PermissionError`` when ``rel_dir`` escapes ``root``.
    """
    rel = Path(rel_dir)
    if rel.is_absolute() or ".." in rel.parts:
        raise PermissionError(f"Path is outside root: {rel_dir}")
    rel_parts = tuple(part for part in rel.parts if part != ".")
    if _SUPPORTS_DIR_FD_NOFOLLOW:
        return _list_names_posix(root, rel, rel_parts)
    return _list_names_fallback(root, rel, rel_parts)
