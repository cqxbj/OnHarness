"""macOS Seatbelt shell sandbox backend (``/usr/bin/sandbox-exec``).

Pure stdlib, macOS-only. Kept separate from the Linux Bubblewrap and Windows
MXC backends so each platform's probing, profile syntax, and path rules stay
self-contained.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from .confined_fs import PinnedRoot, RootInput, verify_pinned_root

_PROBE_TIMEOUT_S = 3.0
_FIXED_SANDBOX_EXEC = Path("/usr/bin/sandbox-exec")
_FIXED_TRUE = Path("/usr/bin/true")

# Issue #158 IPC hardening, scoped to host services that normal development
# does not need and that let a sandboxed process act outside the workspace:
# - appleevent-send: scripting other apps (e.g. Terminal ``do script``).
# - user-preference-write: cfprefsd writes ~/Library/Preferences on our behalf.
# - job-creation: launchd job submission (launchd already refuses sandboxed
#   callers; kept as defense in depth).
#
# Deliberately allowed for development workflows:
# - lsopen: ``open``/LaunchServices (preview pages, open files/apps) must work;
#   this also allows LaunchServices to launch a workspace app bundle outside
#   the sandbox, an accepted trade-off for this cooperative harness.
# - signal: each shell call is its own Sandbox instance, so same-sandbox
#   signalling stopped dev commands from killing processes started by earlier
#   shell calls; signalling other same-user processes is allowed again.
_IPC_HARDENING: tuple[str, ...] = (
    "(deny appleevent-send)",
    "(deny user-preference-write)",
    "(deny job-creation)",
)

# Probe with the same hardening rules the real profile uses so a macOS release
# that rejects any of them reports the sandbox as unavailable instead of
# failing every wrapped command later.
_PROBE_PROFILE = "".join(("(version 1)", "(allow default)", *_IPC_HARDENING, "(deny file-write*)"))

_PROFILE_HEADER: tuple[str, ...] = (
    "(version 1)",
    "(allow default)",
    *_IPC_HARDENING,
    "(deny file-write*)",
    "(allow file-write*",
    '  (literal "/dev/null")',
    '  (literal "/dev/zero")',
    '  (literal "/dev/tty")',
    '  (literal "/dev/dtracehelper")',
    '  (regex #"^/dev/fd/")',
)


# ---------------------------------------------------------------------------
# Path & binary discovery
# ---------------------------------------------------------------------------


def _escape_sbpl_string(value: str) -> str:
    if any(ch in value for ch in ("\0", "\n", "\r")):
        raise ValueError(f"unsupported control character in sandbox path: {value!r}")
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _dedupe_resolved(paths: Sequence[RootInput]) -> tuple[Path, ...]:
    seen: set[str] = set()
    result: list[Path] = []
    for raw in paths:
        if isinstance(raw, PinnedRoot):
            resolved = verify_pinned_root(raw)
            text = str(resolved)
            if any(ch in text for ch in ("\0", "\n", "\r")):
                raise ValueError(f"unsupported control character in sandbox path: {raw!r}")
        else:
            text = str(raw).strip()
            if any(ch in text for ch in ("\0", "\n", "\r")):
                raise ValueError(f"unsupported control character in sandbox path: {raw!r}")
            if not text:
                continue
            try:
                resolved = Path(text).expanduser().resolve()
            except OSError:
                continue
        key = str(resolved)
        if key not in seen:
            seen.add(key)
            result.append(resolved)
    return tuple(result)


def resolve_sandbox_exec() -> str | None:
    """Locate ``sandbox-exec`` at its fixed macOS path or in ``PATH``."""
    if _FIXED_SANDBOX_EXEC.is_file():
        return str(_FIXED_SANDBOX_EXEC)
    return shutil.which("sandbox-exec")


def macos_temp_writable_dirs() -> tuple[Path, ...]:
    """Canonical POSIX temp directories commonly needed by macOS shells/tools."""
    candidates: list[Path | str] = ["/tmp", "/private/tmp", tempfile.gettempdir()]
    tmpdir = os.environ.get("TMPDIR", "").strip()
    if tmpdir:
        candidates.append(tmpdir)
    return _dedupe_resolved(candidates)


# ---------------------------------------------------------------------------
# Profile builder, probe, and command wrap
# ---------------------------------------------------------------------------


def _protected_unlink_literals(
    writable_dirs: Sequence[Path],
    temp_roots: Sequence[Path],
) -> tuple[Path, ...]:
    """Return workspace roots and temp-resident ancestors to shield from rename/unlink."""
    seen: set[str] = set()
    protected: list[Path] = []
    temp_set = set(temp_roots)
    for directory in writable_dirs:
        if directory in temp_set:
            continue
        key = str(directory)
        if key not in seen:
            seen.add(key)
            protected.append(directory)
        for temp_root in temp_roots:
            if directory.is_relative_to(temp_root):
                cur = directory.parent
                while cur != temp_root and cur != cur.parent:
                    cur_key = str(cur)
                    if cur_key not in seen:
                        seen.add(cur_key)
                        protected.append(cur)
                    cur = cur.parent
    return tuple(protected)


def _build_seatbelt_profile(
    resolved_writable: Sequence[Path],
    resolved_protected: Sequence[Path] = (),
) -> str:
    subpaths = [f'  (subpath "{_escape_sbpl_string(str(d))}")' for d in resolved_writable]
    lines = [*_PROFILE_HEADER, *subpaths, ")"]
    for protected in resolved_protected:
        lines.append(f'(deny file-write-unlink (literal "{_escape_sbpl_string(str(protected))}"))')
    return "\n".join(lines)


def seatbelt_profile(
    writable_dirs: Sequence[RootInput],
    *,
    protected_dirs: Sequence[RootInput] = (),
) -> str:
    """Build an SBPL profile allowing reads/network, limiting writes, and denying IPC escapes."""
    return _build_seatbelt_profile(
        _dedupe_resolved(writable_dirs),
        _dedupe_resolved(protected_dirs),
    )


def probe_seatbelt() -> tuple[bool, str, str | None]:
    """Probe macOS Seatbelt availability: ``(enabled, reason, executable)``."""
    exe = resolve_sandbox_exec()
    if exe is None:
        return False, "sandbox-exec not found", None
    true_bin = str(_FIXED_TRUE) if _FIXED_TRUE.is_file() else (shutil.which("true") or "true")
    try:
        completed = subprocess.run(
            [exe, "-p", _PROBE_PROFILE, true_bin],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False, "sandbox-exec unavailable", None
    if completed.returncode != 0:
        return False, "sandbox-exec unavailable", None
    return True, "", exe


def wrap_seatbelt(
    executable: str,
    argv: Sequence[str],
    writable_dirs: Sequence[RootInput],
) -> tuple[str, ...]:
    """Wrap a POSIX command argv with ``sandbox-exec -p <profile>``."""
    temp_roots = macos_temp_writable_dirs()
    resolved_dirs = _dedupe_resolved(writable_dirs)
    protected = _protected_unlink_literals(resolved_dirs, temp_roots)
    seen: set[str] = set()
    roots: list[Path] = []
    for directory in (*temp_roots, *resolved_dirs):
        key = str(directory)
        if key not in seen:
            seen.add(key)
            roots.append(directory)
    return (executable, "-p", _build_seatbelt_profile(roots, protected), *argv)
