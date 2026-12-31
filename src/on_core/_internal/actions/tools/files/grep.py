"""grep tool: streamed content search with honest skip/partial reporting."""

from __future__ import annotations

import asyncio
import fnmatch
import os
import re
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import regex as _regex

from on_core.contracts import ToolName

from ....state.types import ToolCapability
from .._base import Tool, ToolMode, absolute_path
from ._lines import (
    BinaryFile,
    ScanCancelled,
    iter_checked_chunks,
    iter_file_lines,
    open_regular_read,
)

GREP_DEFAULT_LIMIT = 100  # default max matching lines returned by grep
GREP_MAX_LIMIT = 10_000  # hard cap on matching lines returned by grep
GREP_MAX_LINE_CHARS = 300  # truncate long grep previews
# Search budget per line. Lines longer than this are matched only up to the
# cap and the file is reported as "partially searched": silently missing the
# tail of a giant line would make "No matches found" a lie, while reading it
# whole would blow memory. 1M characters costs at most ~4 MB (4 bytes/char) -
# a constant, independent of file size.
GREP_MAX_SEARCH_LINE_CHARS = 1_048_576
# Hard ReDoS & cancellation latency bounds for regex matching.
# Per-line timeout interrupts catastrophic backtracking in C and ensures a
# cancelled worker thread wakes up and returns to the pool promptly; the
# per-call budget bounds total wall time across many files/lines.
GREP_LINE_TIMEOUT_S = 0.5
GREP_SEARCH_TIMEOUT_S = 30.0
# Paths listed in a skip/partial note before it summarizes with "…".
_NOTE_PATH_LIMIT = 5
# Bounds on grep `include` brace expansion so short inputs cannot blow memory.
_MAX_EXPANDED_INCLUDE_PATTERNS = 256
_MAX_EXPANDED_INCLUDE_CHARS = 16 * 1024


def _iter_files(base: Path, include_hidden: bool = False) -> Iterator[Path]:
    """Yield regular files under base (or base itself).

    Hidden files/dirs are skipped by default (matching ripgrep); an explicitly
    named hidden path is still yielded. Non-regular entries (FIFOs, sockets,
    devices, broken symlinks) are skipped so open() cannot block forever.
    """
    if base.is_file():
        yield base
        return
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if include_hidden or not d.startswith("."))
        for name in sorted(filenames):
            if not include_hidden and name.startswith("."):
                continue
            candidate = Path(dirpath) / name
            if not candidate.is_file():
                continue
            yield candidate


def _files_label(count: int) -> str:
    """Singular/plural noun for result notes."""
    return "file" if count == 1 else "files"


def _note_paths(paths: list[str]) -> str:
    """Format a bounded path list for skip/partial notes."""
    shown = ", ".join(paths[:_NOTE_PATH_LIMIT])
    return shown + (" …" if len(paths) > _NOTE_PATH_LIMIT else "")


def _expand_braces(pattern: str) -> list[str]:
    """Expand simple brace patterns such as `*.{ts,tsx}` within hard bounds."""
    if len(pattern) > _MAX_EXPANDED_INCLUDE_CHARS:
        raise ValueError(
            f"include pattern is too long (max {_MAX_EXPANDED_INCLUDE_CHARS} chars)"
        )
    patterns = [pattern]
    for _ in range(10):
        expanded: list[str] = []
        total_chars = 0
        changed = False
        for current in patterns:
            match = re.search(r"\{([^{}]+)\}", current)
            if match is None:
                expanded.append(current)
                total_chars += len(current)
                continue
            changed = True
            prefix = current[: match.start()]
            suffix = current[match.end() :]
            for part in match.group(1).split(","):
                item = prefix + part + suffix
                if len(expanded) >= _MAX_EXPANDED_INCLUDE_PATTERNS:
                    raise ValueError(
                        "include pattern expands to too many patterns "
                        f"(max {_MAX_EXPANDED_INCLUDE_PATTERNS})"
                    )
                if total_chars + len(item) > _MAX_EXPANDED_INCLUDE_CHARS:
                    raise ValueError(
                        "include pattern expands beyond size limit "
                        f"(max {_MAX_EXPANDED_INCLUDE_CHARS} chars)"
                    )
                expanded.append(item)
                total_chars += len(item)
        patterns = expanded
        if not changed:
            break
    return patterns


def grep_files(
    pattern: str,
    path: str,
    include: str | None = None,
    literal: bool = False,
    caseSensitive: bool = True,
    limit: int = GREP_DEFAULT_LIMIT,
    *,
    scan_cancel: threading.Event | None = None,
    line_timeout_s: float | None = None,
    search_timeout_s: float | None = None,
) -> str:
    """Search file contents and return `Line N: text` grouped by file.

    Files are scanned as a stream: memory is bounded by the per-line search
    cap and never by file size, so large files are searched rather than
    skipped. Regex matching uses the ``regex`` engine with per-line and
    per-call hard timeouts so catastrophic backtracking (ReDoS) cannot hang a
    worker thread or ignore cancellation. Everything that could not be
    searched completely (binary files, unreadable files, lines over the search
    cap) is reported in the result - a silent skip would turn "No matches
    found" into a half-truth.
    """
    if not isinstance(pattern, str):
        raise ValueError("pattern must be a string")
    if not pattern:
        raise ValueError("pattern must not be empty")
    if include is not None and not isinstance(include, str):
        raise ValueError("include must be a string")
    if not isinstance(literal, bool):
        raise ValueError("literal must be a boolean")
    if not isinstance(caseSensitive, bool):
        raise ValueError("caseSensitive must be a boolean")
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("limit must be an integer")
    if limit < 1:
        raise ValueError("limit must be >= 1")
    limit = min(limit, GREP_MAX_LIMIT)

    compiled: _regex.Pattern[str] | None = None
    literal_needle: str | None = None
    if literal:
        literal_needle = pattern if caseSensitive else pattern.casefold()
    else:
        flags = _regex.VERSION0 | (0 if caseSensitive else _regex.IGNORECASE)
        try:
            compiled = _regex.compile(pattern, flags)
        except _regex.error as exc:
            raise ValueError(f"Invalid regex pattern: {exc}") from exc

    base = absolute_path(path)
    if not base.exists():
        raise FileNotFoundError(f"Search path does not exist: {base}")
    base_is_dir = base.is_dir()
    if not base_is_dir and not base.is_file():
        raise ValueError(f"Search path is not a regular file or directory: {base}")

    include_patterns = _expand_braces(include) if include else []
    effective_line_timeout = (
        GREP_LINE_TIMEOUT_S if line_timeout_s is None else line_timeout_s
    )
    effective_search_timeout = (
        GREP_SEARCH_TIMEOUT_S if search_timeout_s is None else search_timeout_s
    )
    deadline = time.monotonic() + max(0.0, effective_search_timeout)
    matches: list[tuple[str, int, str]] = []
    truncated = False
    cancelled = False
    binary_skipped = 0
    unreadable: list[str] = []
    partial: list[str] = []
    partial_seen: set[str] = set()

    def _timeout_error() -> TimeoutError:
        return TimeoutError(
            f"Grep search timed out after {effective_search_timeout:g}s; "
            "narrow the search path, simplify the pattern, or set literal=true."
        )

    for target in _iter_files(base):
        if scan_cancel is not None and scan_cancel.is_set():
            cancelled = True
            break
        if time.monotonic() >= deadline:
            raise _timeout_error()
        if include_patterns:
            relative_to_base = target.relative_to(base) if base_is_dir else Path(target.name)
            if not any(
                fnmatch.fnmatch(str(relative_to_base), pat)
                or fnmatch.fnmatch(target.name, pat)
                for pat in include_patterns
            ):
                continue
        target_path = str(target)
        # Buffer this file's matches until the scan finishes: a file that
        # turns out binary must contribute none (same as the old whole-file
        # NUL check), and an unreadable tail discards nothing already shown.
        file_matches: list[tuple[int, str]] = []
        try:
            handle = open_regular_read(target)
            if handle is None:
                if not base_is_dir:
                    raise ValueError(f"Search path is not a regular file or directory: {base}")
                continue
            with handle:
                for lineno, (line, oversized) in enumerate(
                    iter_file_lines(
                        handle,
                        scan_cancel,
                        max_chars=GREP_MAX_SEARCH_LINE_CHARS,
                    ),
                    start=1,
                ):
                    if scan_cancel is not None and scan_cancel.is_set():
                        raise ScanCancelled
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise _timeout_error()
                    if oversized and target_path not in partial_seen:
                        # The line was cut at the search cap; a match past
                        # the cap is invisible, so the file is partial.
                        partial_seen.add(target_path)
                        partial.append(target_path)
                    if literal_needle is not None:
                        haystack = line if caseSensitive else line.casefold()
                        matched = literal_needle in haystack
                    else:
                        assert compiled is not None
                        step_timeout = min(effective_line_timeout, remaining)
                        try:
                            matched = compiled.search(line, timeout=step_timeout) is not None
                        except TimeoutError as exc:
                            if scan_cancel is not None and scan_cancel.is_set():
                                raise ScanCancelled from exc
                            if time.monotonic() >= deadline:
                                raise _timeout_error() from exc
                            raise TimeoutError(
                                f"Regex search timed out on {target_path}:{lineno} "
                                "(possible catastrophic backtracking); "
                                "simplify the pattern or set literal=true."
                            ) from exc
                    if not matched:
                        continue
                    shown = line.rstrip()
                    if len(shown) > GREP_MAX_LINE_CHARS:
                        shown = shown[:GREP_MAX_LINE_CHARS] + "…"
                    file_matches.append((lineno, shown))
                    if len(matches) + len(file_matches) >= limit:
                        # The current chunk was already checked for NUL. Check
                        # the unread bytes without decoding or matching more lines.
                        for _ in iter_checked_chunks(handle, scan_cancel):
                            pass
                        truncated = True
                        break
        except BinaryFile:
            # Binary files contribute no matches; the count tells the model
            # they were not searched (paths would be noise: images, archives).
            binary_skipped += 1
            continue
        except TimeoutError:
            # TimeoutError is an OSError subclass in Python 3; never swallow it
            # as an unreadable file.
            raise
        except OSError:
            unreadable.append(target_path)
            continue
        except ScanCancelled:
            matches.extend((target_path, lineno, shown) for lineno, shown in file_matches)
            cancelled = True
            break
        matches.extend((target_path, lineno, shown) for lineno, shown in file_matches)
        if truncated:
            break

    notes: list[str] = []
    if binary_skipped:
        notes.append(f"(Skipped {binary_skipped} binary {_files_label(binary_skipped)}.)")
    if unreadable:
        notes.append(
            f"(Skipped {len(unreadable)} unreadable "
            f"{_files_label(len(unreadable))}: {_note_paths(unreadable)})"
        )
    if partial:
        notes.append(
            f"(Partially searched {len(partial)} "
            f"{_files_label(len(partial))} with a line over "
            f"{GREP_MAX_SEARCH_LINE_CHARS:,} chars: {_note_paths(partial)})"
        )
    if cancelled:
        notes.append("[Search stopped: cancellation requested]")

    if not matches:
        if cancelled:
            # "No matches found" would claim a complete search that did not
            # happen; the stop notice is the truthful summary.
            return "[Search stopped: cancellation requested]"
        if notes:
            return "\n".join(["No matches found", *notes])
        return "No matches found"

    lines = [f"Found {len(matches)} matches"]
    current = ""
    for target, lineno, shown in matches:
        if target != current:
            if current:
                lines.append("")
            current = target
            lines.append(f"{target}:")
        lines.append(f"  Line {lineno}: {shown}")
    if truncated:
        lines.append("")
        lines.append(
            f"(Results are truncated: showing first {limit} results. "
            "Consider using a more specific path or pattern.)"
        )
    if notes:
        lines.append("")
        lines.extend(notes)
    return "\n".join(lines)


async def run_grep(
    pattern: str,
    path: str,
    include: str | None = None,
    literal: bool = False,
    caseSensitive: bool = True,
    limit: int = GREP_DEFAULT_LIMIT,
) -> str:
    """Tool entry: search from a worker thread and stop its scan on cancel."""
    cancel = threading.Event()
    try:
        text = await asyncio.to_thread(
            grep_files,
            pattern,
            path,
            include,
            literal,
            caseSensitive,
            limit,
            scan_cancel=cancel,
        )
    except asyncio.CancelledError:
        cancel.set()
        raise
    return text


GREP_TOOL_NAME = ToolName.GREP

GREP_TOOL = Tool(
    name=GREP_TOOL_NAME,
    description=(
        "Search text inside files; returns `Line N: text` grouped by file. "
        "Prefer over shell grep/rg."
    ),
    parameters={
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "minLength": 1,
                "description": "Regex or literal text.",
            },
            "path": {
                "type": "string",
                "description": "Absolute file or directory.",
            },
            "include": {
                "type": "string",
                "description": "Filename glob filter (e.g. *.py, *.{ts,tsx}).",
            },
            "literal": {
                "type": "boolean",
                "description": "Plain-text match instead of regex (default false).",
            },
            "caseSensitive": {
                "type": "boolean",
                "description": "Case-sensitive (default true).",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": GREP_MAX_LIMIT,
                "description": f"Max matches (default {GREP_DEFAULT_LIMIT}, max {GREP_MAX_LIMIT}).",
            },
        },
        "required": ["pattern", "path"],
    },
    func=run_grep,
    capability=ToolCapability.READ,
    modes=(ToolMode.PARALLEL,),
    path_args=("path",),
    allow_in_subagent=True,
)
