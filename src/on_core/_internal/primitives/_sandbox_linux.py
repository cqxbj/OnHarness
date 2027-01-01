"""Linux Bubblewrap shell sandbox backend (``bwrap``).

Pure stdlib, Linux-only. Kept separate from the macOS Seatbelt and Windows MXC
backends so each platform's probing, mount flags, and path rules stay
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
_FIXED_BWRAP = Path("/usr/bin/bwrap")
_TRUE_CANDIDATES = (Path("/usr/bin/true"), Path("/bin/true"))

# Read-only host root with minimal writable devices/proc and parent-death cleanup.
# Network is intentionally shared (no --unshare-net) to match macOS and Windows.
# PID namespaces are intentionally NOT unshared: each shell call is a separate
# sandbox invocation, so hiding host PIDs made it impossible for a later shell
# call to signal processes started earlier (dev servers, watchers). Keeping the
# host PID namespace plus a read-only host /proc matches macOS Seatbelt's dev
# workflow; write isolation still comes from the read-only root + bind mounts.
_BASE_ARGS: tuple[str, ...] = (
    "--ro-bind",
    "/",
    "/",
    "--dev",
    "/dev",
    "--tmpfs",
    "/dev/shm",
    "--ro-bind",
    "/proc",
    "/proc",
    "--die-with-parent",
)

_USERNS_HINTS = (
    "permission denied",
    "operation not permitted",
    "uid map",
    "userns",
    "namespace",
)


# ---------------------------------------------------------------------------
# Path & binary discovery
# ---------------------------------------------------------------------------


def _validate_path(raw: Path | str) -> str:
    text = str(raw).strip()
    if any(ch in text for ch in ("\0", "\n", "\r")):
        raise ValueError(f"unsupported control character in sandbox path: {raw!r}")
    return text


def _dedupe_resolved(
    paths: Sequence[RootInput],
    *,
    existing_only: bool = False,
) -> tuple[Path, ...]:
    seen: set[str] = set()
    result: list[Path] = []
    for raw in paths:
        if isinstance(raw, PinnedRoot):
            resolved = verify_pinned_root(raw)
            _validate_path(resolved)
        else:
            text = _validate_path(raw)
            if not text:
                continue
            try:
                resolved = Path(text).expanduser().resolve()
            except OSError:
                continue
        if existing_only and not resolved.is_dir():
            continue
        key = str(resolved)
        if key not in seen:
            seen.add(key)
            result.append(resolved)
    return tuple(result)


def resolve_bwrap() -> str | None:
    """Locate ``bwrap`` in ``PATH`` or at its standard ``/usr/bin/bwrap`` path."""
    return shutil.which("bwrap") or (str(_FIXED_BWRAP) if _FIXED_BWRAP.is_file() else None)


def _resolve_true() -> str:
    for candidate in _TRUE_CANDIDATES:
        if candidate.is_file():
            return str(candidate)
    return shutil.which("true") or "true"


def linux_temp_writable_dirs() -> tuple[Path, ...]:
    """Existing POSIX temp directories commonly needed by Linux shells and tools."""
    candidates: list[Path | str] = ["/tmp", tempfile.gettempdir()]
    tmpdir = os.environ.get("TMPDIR", "").strip()
    if tmpdir:
        candidates.append(tmpdir)
    return _dedupe_resolved(candidates, existing_only=True)


# ---------------------------------------------------------------------------
# Argument builder, probe, and command wrap
# ---------------------------------------------------------------------------


def _build_bwrap_args(resolved_dirs: Sequence[Path]) -> tuple[str, ...]:
    args = list(_BASE_ARGS)
    for directory in resolved_dirs:
        path_str = str(directory)
        args.extend(("--bind", path_str, path_str))
    return tuple(args)


def bwrap_args(writable_dirs: Sequence[RootInput]) -> tuple[str, ...]:
    """Build ``bwrap`` arguments allowing reads/network and limiting writes."""
    return _build_bwrap_args(_dedupe_resolved(writable_dirs))


def probe_bwrap() -> tuple[bool, str, str | None]:
    """Probe Linux Bubblewrap availability: ``(enabled, reason, executable)``."""
    exe = resolve_bwrap()
    if exe is None:
        return False, "bwrap not found (install bubblewrap)", None
    try:
        completed = subprocess.run(
            [exe, *_BASE_ARGS, "--", _resolve_true()],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=_PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False, "bwrap unavailable", None
    if completed.returncode != 0:
        err = (completed.stderr or "").lower()
        if any(hint in err for hint in _USERNS_HINTS):
            return False, "bwrap blocked by kernel/AppArmor user namespaces", None
        return False, "bwrap unavailable", None
    return True, "", exe


def wrap_bwrap(
    executable: str,
    argv: Sequence[str],
    writable_dirs: Sequence[RootInput],
) -> tuple[str, ...]:
    """Wrap a POSIX command argv with ``bwrap <args> -- <argv>``."""
    temp_roots = linux_temp_writable_dirs()
    resolved_dirs = _dedupe_resolved(writable_dirs)
    seen: set[str] = set()
    roots: list[Path] = []
    for directory in (*temp_roots, *resolved_dirs):
        key = str(directory)
        if key not in seen:
            seen.add(key)
            roots.append(directory)
    return (executable, *_build_bwrap_args(roots), "--", *argv)
