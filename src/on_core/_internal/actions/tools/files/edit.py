"""edit and write tools, sharing line-ending and workspace-confined I/O helpers."""

from __future__ import annotations

import asyncio
import errno
import os
import stat
from pathlib import Path
from uuid import uuid4

from on_core.contracts import ToolName

from ....primitives.confined_fs import ConfinedTarget, RootRef, confined_target
from ....state.types import ToolCapability
from .._base import SessionToolView, Tool, ToolMode, absolute_path
from ._line_endings import (
    compile_crlf_pattern,
    detect_uniform_fd_newline,
    detect_uniform_text_newline,
)

_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def _atomic_replace_bytes(
    slot: ConfinedTarget,
    data: bytes,
    *,
    existing_mode: int | None,
) -> None:
    """Atomically write ``data`` to a temp file in the target dir and replace ``slot``.

    Uses a short fixed-length temp name so targets near the 255-byte filename
    limit never hit ``ENAMETOOLONG``, preserves ``existing_mode`` when
    overwriting, fsyncs before replacing, and cleans up on any failure.
    """
    temp_name = f".onh.{os.getpid()}.{uuid4().hex}.tmp"
    temp_mode = 0o600 if existing_mode is not None else 0o666
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_CLOEXEC | _O_NOFOLLOW | _O_BINARY
    dir_fd = slot.dir_fd

    if dir_fd is not None:
        temp_ref: str | Path = temp_name
        dest_ref: str | Path = slot.target
        fd = os.open(temp_name, flags, temp_mode, dir_fd=dir_fd)
    else:
        dest = Path(slot.target)
        if slot.root_dir is None:
            # Unconfined direct call (workspace=None): preserve writing through symlinks.
            dest = dest.resolve(strict=False)
        temp_path = dest.parent / temp_name
        temp_ref = temp_path
        dest_ref = dest
        fd = os.open(temp_path, flags, temp_mode)

    try:
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            if existing_mode is not None and hasattr(os, "fchmod"):
                os.fchmod(handle.fileno(), existing_mode)
        if dir_fd is not None:
            slot.ensure_not_symlink()
            os.replace(temp_ref, dest_ref, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        else:
            slot.recheck()
            os.replace(temp_ref, dest_ref)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            if dir_fd is not None:
                os.unlink(temp_ref, dir_fd=dir_fd)
            else:
                Path(temp_ref).unlink(missing_ok=True)
        except OSError:
            pass
        raise

# ---- edit -----------------------------------------------------------------

# Edits rewrite the whole file in memory, so cap the input size.
EDIT_MAX_FILE_BYTES = 16 * 1024 * 1024


def _too_large(target: Path) -> ValueError:
    return ValueError(
        f"File is too large to edit (max {EDIT_MAX_FILE_BYTES} bytes): {target}"
    )


def _span_eol(raw_text: str, start: int, end: int) -> str:
    """Choose the EOL to apply to LF newlines inserted into a matched span."""
    span = raw_text[start:end]
    if "\n" in span:
        return "\r\n" if detect_uniform_text_newline(span) == "\r\n" else "\n"
    # Single-line match: follow the enclosing line's terminator if it is CRLF.
    next_lf = raw_text.find("\n", end)
    if next_lf > 0 and raw_text[next_lf - 1] == "\r":
        return "\r\n"
    return "\n"


def _compute_edit(
    raw_text: str,
    oldString: str,
    newString: str,
    replaceAll: bool,
    target: Path,
) -> tuple[str, int]:
    """Compute replacement text and count without touching disk."""
    # Prefer an exact match so untouched bytes (including mixed EOLs and bare
    # CRs) are never rewritten and explicit EOL edits work directly.
    exact_count = raw_text.count(oldString)
    if exact_count > 0:
        if exact_count > 1 and not replaceAll:
            raise ValueError(
                f"Found {exact_count} matches for oldString, but expected exactly one. "
                "Add more surrounding context to make oldString unique, "
                "or set replaceAll=true to replace every occurrence."
            )
        replacements = exact_count if replaceAll else 1
        updated = (
            raw_text.replace(oldString, newString)
            if replaceAll
            else raw_text.replace(oldString, newString, 1)
        )
        return updated, replacements

    # Fallback: match with only CRLF normalized to LF (bare CR stays literal),
    # splicing back untouched slices verbatim outside each matched span.
    pattern = compile_crlf_pattern(oldString)
    matches = list(pattern.finditer(raw_text))
    count = len(matches)
    if count == 0:
        raise ValueError(
            f"Could not find oldString in {target}. "
            "It must match exactly, including whitespace and indentation."
        )
    if count > 1 and not replaceAll:
        raise ValueError(
            f"Found {count} matches for oldString, but expected exactly one. "
            "Add more surrounding context to make oldString unique, "
            "or set replaceAll=true to replace every occurrence."
        )

    selected = matches if replaceAll else matches[:1]
    parts: list[str] = []
    cursor = 0
    for match in selected:
        orig_start, orig_end = match.span()
        parts.append(raw_text[cursor:orig_start])
        if "\r\n" in newString:
            replacement = newString
        else:
            eol = _span_eol(raw_text, orig_start, orig_end)
            replacement = newString if eol == "\n" else newString.replace("\n", eol)
        parts.append(replacement)
        cursor = orig_end
    parts.append(raw_text[cursor:])
    updated = "".join(parts)
    if updated == raw_text:
        raise ValueError("No changes to apply: oldString and newString are identical.")
    return updated, len(selected)


def edit_file(
    path: str,
    oldString: str,
    newString: str,
    replaceAll: bool = False,
    *,
    workspace: RootRef | None = None,
) -> str:
    """Exact string replacement; oldString must be unique unless replaceAll=True."""
    if not isinstance(replaceAll, bool):
        raise ValueError("replaceAll must be a boolean")
    if not isinstance(oldString, str):
        raise ValueError("oldString must be a string")
    if not isinstance(newString, str):
        raise ValueError("newString must be a string")

    if oldString == newString:
        raise ValueError("No changes to apply: oldString and newString are identical.")
    if oldString == "":
        raise ValueError("oldString must not be empty. Use write to create or overwrite a file.")
    if isinstance(path, str) and "\x00" in path:
        raise ValueError("path must not contain null characters")

    target = absolute_path(path)
    # Pin parent dir inside workspace, read on a single regular-file fd, then
    # encode and atomically replace via a temp file so write errors preserve the original.
    with confined_target(
        workspace, target, allow_internal_symlinks=True, create_parents=False
    ) as slot:
        # 1. Open read-only (O_NOFOLLOW) and confirm it is a regular file.
        fd = slot.open_fd(os.O_RDONLY | _O_NONBLOCK | _O_BINARY, dir_as_not_found=True)
        try:
            st = os.fstat(fd)
            if stat.S_ISDIR(st.st_mode):
                raise FileNotFoundError(f"File not found: {target}")
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Target exists and is not a regular file: {target}")
            if st.st_size > EDIT_MAX_FILE_BYTES:
                raise _too_large(target)
            existing_mode = stat.S_IMODE(st.st_mode)
            handle = os.fdopen(fd, "rb")
            fd = -1
        finally:
            if fd >= 0:
                os.close(fd)
        # 2. Read, compute replacement, and UTF-8 encode BEFORE touching disk.
        with handle:
            raw_bytes = handle.read(EDIT_MAX_FILE_BYTES + 1)
        if len(raw_bytes) > EDIT_MAX_FILE_BYTES:
            raise _too_large(target)
        raw_text = raw_bytes.decode("utf-8")
        updated, replacements = _compute_edit(
            raw_text, oldString, newString, replaceAll, target
        )
        encoded = updated.encode("utf-8")
        # 3. Atomically write temp file, preserve mode, fsync, and replace.
        _atomic_replace_bytes(slot, encoded, existing_mode=existing_mode)

    suffix = "" if replacements == 1 else "s"
    return f"Edited {target} ({replacements} replacement{suffix})"


async def run_edit(
    path: str,
    oldString: str,
    newString: str,
    replaceAll: bool = False,
    *,
    view: SessionToolView,
) -> str:
    """Tool entry: run the synchronous edit in a worker thread."""
    return await asyncio.to_thread(
        edit_file,
        path,
        oldString,
        newString,
        replaceAll,
        workspace=view.workspace,
    )


EDIT_TOOL_NAME = ToolName.EDIT
WRITE_TOOL_NAME = ToolName.WRITE

EDIT_TOOL = Tool(
    name=EDIT_TOOL_NAME,
    description=(
        "Replace exact text in an existing file inside cwd. Exclude "
        "line-number prefixes from read output. Prefer over shell sed/awk."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute file path.",
            },
            "oldString": {
                "type": "string",
                "description": "Exact text to replace (unique unless replaceAll=true).",
            },
            "newString": {
                "type": "string",
                "description": "Replacement text (must differ).",
            },
            "replaceAll": {
                "type": "boolean",
                "description": "Replace every match (default false).",
            },
        },
        "required": ["path", "oldString", "newString"],
    },
    func=run_edit,
    needs_view=True,
    capability=ToolCapability.WRITE,
    modes=(ToolMode.SERIAL,),
    path_args=("path",),
)


# ---- write ----------------------------------------------------------------


def _probe_existing(
    slot: ConfinedTarget, *, need_eol: bool
) -> tuple[bool, str | None, int | None]:
    """Check whether the target exists, its uniform EOL, and mode bits (no symlink follow)."""
    try:
        read_fd = slot.open_fd(os.O_RDONLY | _O_NONBLOCK | _O_BINARY)
    except FileNotFoundError:
        return False, None, None
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EPERM):
            raise
        # Unreadable (for example, write-only): still verify it is a regular file.
        st = slot.lstat()
        if slot.nofollow and stat.S_ISLNK(st.st_mode):
            raise PermissionError(
                f"Refusing to follow symlink inside workspace: {slot.display}"
            ) from exc
        if stat.S_ISDIR(st.st_mode):
            raise IsADirectoryError(f"{slot.display} is a directory") from exc
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Target exists and is not a regular file: {slot.display}") from exc
        return True, None, stat.S_IMODE(st.st_mode)
    try:
        st = os.fstat(read_fd)
        if stat.S_ISDIR(st.st_mode):
            raise IsADirectoryError(f"{slot.display} is a directory")
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Target exists and is not a regular file: {slot.display}")
        return (
            True,
            (detect_uniform_fd_newline(read_fd) if need_eol else None),
            stat.S_IMODE(st.st_mode),
        )
    finally:
        os.close(read_fd)


def write_file(
    path: str,
    content: str,
    *,
    workspace: RootRef | None = None,
) -> str:
    """Write a file atomically (overwrite existing content, create parent directories)."""
    if not isinstance(content, str):
        raise ValueError("content must be a string")
    if isinstance(path, str) and "\x00" in path:
        raise ValueError("path must not contain null characters")
    target = absolute_path(path)
    # 1. Pin (and create) parent directories inside workspace.
    with confined_target(
        workspace, target, allow_internal_symlinks=True, create_parents=True
    ) as slot:
        # 2. Probe existing file (no symlink follow) to preserve uniform CRLF & mode.
        existed, eol, existing_mode = _probe_existing(slot, need_eol=("\r" not in content))
        if existed and eol == "\r\n":
            content = content.replace("\n", "\r\n")
        # 3. Encode before touching disk, then atomically replace via temp file.
        encoded = content.encode("utf-8")
        _atomic_replace_bytes(slot, encoded, existing_mode=existing_mode)
    action = "Wrote" if existed else "Created"
    return f"{action} file successfully: {target}"


async def run_write(
    path: str,
    content: str,
    *,
    view: SessionToolView,
) -> str:
    """Tool entry: run the synchronous write in a worker thread."""
    return await asyncio.to_thread(
        write_file,
        path,
        content,
        workspace=view.workspace,
    )


WRITE_TOOL = Tool(
    name=WRITE_TOOL_NAME,
    description=(
        "Create or overwrite a file inside cwd (creates parent dirs). "
        "Prefer edit for partial changes."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Absolute file path",
            },
            "content": {"type": "string", "description": "Full content to write"},
        },
        "required": ["path", "content"],
    },
    func=run_write,
    needs_view=True,
    capability=ToolCapability.WRITE,
    modes=(ToolMode.SERIAL,),
    path_args=("path",),
)
