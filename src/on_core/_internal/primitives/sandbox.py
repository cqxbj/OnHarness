"""OS-level shell sandbox facade: dispatches to platform-specific backends.

Pure stdlib, zero domain logic. Platform implementations live in dedicated
sibling modules so macOS, Linux, and Windows logic never interleave:

- **macOS (`_sandbox_macos.py`)**: Seatbelt via ``/usr/bin/sandbox-exec``.
- **Linux (`_sandbox_linux.py`)**: Bubblewrap via ``bwrap``.
- **Windows (`_sandbox_windows.py`)**: MXC ProcessContainer via
  ``wxc-exec.exe --config-env``.
- **Other OSes**: explicit ``enabled=False`` fallback; commands run unchanged.

All enabled backends enforce the same contract: reads and network stay allowed,
while shell writes are restricted to the session workspace and temp
directories. There is no disable toggle: when a backend is available it is
always applied.

On Linux, Bubblewrap also mounts private ``/tmp`` and ``/run`` tmpfs trees,
isolates the IPC namespace, and drops host IPC/socket environment variables
before the shell starts (``sandbox_shell_env``).
"""

from __future__ import annotations

import platform
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from on_core.contracts import SandboxBackend

from . import _sandbox_linux as _linux
from . import _sandbox_macos as _macos
from . import _sandbox_windows as _windows
from ._sandbox_linux import bwrap_args
from ._sandbox_macos import seatbelt_profile
from ._sandbox_windows import MXC_CONFIG_ENV_VAR, WXC_EXEC_ENV_VAR, mxc_request
from .confined_fs import RootInput

__all__ = [
    "MXC_CONFIG_ENV_VAR",
    "WXC_EXEC_ENV_VAR",
    "SandboxStatus",
    "bwrap_args",
    "clear_sandbox_cache",
    "install_windows_sandbox",
    "mxc_request",
    "sandbox_shell_env",
    "sandbox_status",
    "sandbox_warning",
    "seatbelt_profile",
    "wrap_command",
    "wrap_windows_shell",
]

_CACHE_LOCK = threading.Lock()
_INSTALL_LOCK = threading.Lock()
_cached_probe: tuple[SandboxStatus, str | None] | None = None


@dataclass(frozen=True, slots=True)
class SandboxStatus:
    """Point-in-time availability and active backend of the shell sandbox."""

    enabled: bool
    backend: str = ""
    reason: str = ""
    installable: bool = False


def _probe_platform() -> tuple[SandboxStatus, str | None]:
    """Probe the active OS backend once and return ``(status, executable)``."""
    # --- macOS: Seatbelt (/usr/bin/sandbox-exec) ---
    if sys.platform == "darwin":
        ok, reason, exe = _macos.probe_seatbelt()
        return SandboxStatus(
            enabled=ok, backend=SandboxBackend.SEATBELT if ok else "", reason=reason
        ), exe

    # --- Linux: Bubblewrap (bwrap) ---
    if sys.platform.startswith("linux"):
        ok, reason, exe = _linux.probe_bwrap()
        return SandboxStatus(
            enabled=ok, backend=SandboxBackend.BWRAP if ok else "", reason=reason
        ), exe

    # --- Windows: MXC ProcessContainer (wxc-exec.exe) ---
    if sys.platform == "win32":
        ok, reason, exe, installable = _windows.probe_mxc()
        return (
            SandboxStatus(
                enabled=ok,
                backend=SandboxBackend.MXC if ok else "",
                reason=reason,
                installable=installable,
            ),
            exe,
        )

    # --- Other platforms: explicit unavailable fallback ---
    os_name = platform.system() or sys.platform
    return SandboxStatus(enabled=False, reason=f"Unsupported OS ({os_name})"), None


def _current_probe() -> tuple[SandboxStatus, str | None]:
    """Return the atomic ``(status, executable)`` probe snapshot."""
    global _cached_probe
    with _CACHE_LOCK:
        if _cached_probe is None:
            _cached_probe = _probe_platform()
        return _cached_probe


def sandbox_status() -> SandboxStatus:
    """Return the cached shell sandbox status, probing once on first call."""
    return _current_probe()[0]


def clear_sandbox_cache() -> None:
    """Clear the cached probe result (for tests and post-install re-probe)."""
    global _cached_probe
    with _CACHE_LOCK:
        _cached_probe = None


def install_windows_sandbox(
    *,
    on_progress: Callable[[int, int], None] | None = None,
) -> SandboxStatus:
    """Install standalone ``wxc-exec.exe`` on Windows and re-probe availability."""
    if sys.platform != "win32":
        raise RuntimeError("MXC shell sandbox installation is only supported on Windows.")
    with _INSTALL_LOCK:
        _windows.install_wxc_exec(on_progress=on_progress)
        clear_sandbox_cache()
        return sandbox_status()


def sandbox_warning(status: SandboxStatus | None = None) -> str:
    """Return a concise startup warning when no shell sandbox is active, else ``""``."""
    current = sandbox_status() if status is None else status
    if current.enabled:
        return ""
    detail = current.reason or "unavailable on this host"
    if current.installable:
        return (
            f"Shell sandbox is not installed ({detail}). "
            "Configuring MXC; plan mode only until ready."
        )
    return f"Shell sandbox unavailable ({detail}). Only plan mode is available."


# ---------------------------------------------------------------------------
# Fail-closed backend guard and command wrapping
# ---------------------------------------------------------------------------


def _require_enabled_backend(
    expected_backends: tuple[str, ...],
) -> tuple[SandboxStatus, str]:
    """Return ``(status, exe)`` for an enabled backend, or fail closed."""
    status, exe = _current_probe()
    if not status.enabled:
        detail = status.reason or "unavailable on this host"
        raise RuntimeError(f"shell sandbox is unavailable: {detail}")
    if status.backend not in expected_backends:
        raise RuntimeError(
            f"shell sandbox backend '{status.backend}' is unsupported for this command"
        )
    if not exe:
        raise RuntimeError("shell sandbox is marked enabled but has no executable")
    return status, exe


def wrap_command(
    argv: Sequence[str],
    writable_dirs: Sequence[RootInput],
) -> tuple[str, ...]:
    """Wrap POSIX ``argv`` with the active sandbox; fail closed when unavailable."""
    status, exe = _require_enabled_backend(("seatbelt", "bwrap"))
    if status.backend == "seatbelt":
        return _macos.wrap_seatbelt(exe, argv, writable_dirs)
    return _linux.wrap_bwrap(exe, argv, writable_dirs)


def sandbox_shell_env(env: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of ``env`` safe for the active OS shell sandbox.

    Linux Bubblewrap hides host ``/tmp`` and ``/run`` and isolates IPC, so host
    IPC/socket variables are stripped there (see ``_sandbox_linux.sanitize_env``).
    Other platforms return an unchanged copy. The input is never modified.
    """
    if sys.platform.startswith("linux"):
        return _linux.sanitize_env(env)
    return dict(env)


def wrap_windows_shell(
    command: str,
    cwd: RootInput,
    writable_dirs: Sequence[RootInput],
    *,
    comspec: str | None = None,
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Return ``(argv, extra_env)`` for Windows MXC; fail closed when unavailable."""
    _status, exe = _require_enabled_backend(("mxc",))
    return _windows.wrap_mxc(
        exe,
        command,
        cwd,
        writable_dirs,
        comspec=comspec,
    )
