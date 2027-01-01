"""Linux Bubblewrap shell sandbox backend (``bwrap``).

Pure stdlib, Linux-only. Kept separate from the macOS Seatbelt and Windows MXC
backends so each platform's probing, mount flags, and path rules stay
self-contained.

Isolation model:
- Bind the host root read-only, then bind explicit workspace roots read-write.
- Mount private tmpfs trees for ``/tmp``, ``/run``, and ``/dev/shm`` so host
  temp files and runtime sockets (D-Bus, Wayland, X11, tmux, agents) are not
  reachable; Unix socket connect() works even on read-only bind mounts.
- Unshare the IPC namespace to isolate System V IPC.
- Keep the host PID namespace with a read-only host ``/proc`` bind: separate
  shell calls must still see and signal processes started by earlier calls,
  matching the current macOS dev workflow.
- Keep the network namespace shared (no ``--unshare-net``).
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from .confined_fs import PinnedRoot, RootInput, verify_pinned_root

_PROBE_TIMEOUT_S = 3.0
_FIXED_BWRAP = Path("/usr/bin/bwrap")
_TRUE_CANDIDATES = (Path("/usr/bin/true"), Path("/bin/true"))

# Base mounts and namespaces for every sandboxed Linux shell invocation.
# Mount order matters: private /tmp and /run tmpfs mounts must come before
# preserved read-only binds and workspace binds that may live underneath them.
_BASE_ARGS: tuple[str, ...] = (
    "--ro-bind",
    "/",
    "/",
    "--dev",
    "/dev",
    "--tmpfs",
    "/dev/shm",
    "--tmpfs",
    "/tmp",
    "--tmpfs",
    "/run",
    "--unshare-ipc",
    # Host PID namespace + read-only host /proc keep cross-invocation process
    # visibility/signalling; do NOT add --unshare-pid/--proc here.
    "--ro-bind",
    "/proc",
    "/proc",
    "--die-with-parent",
)

# Host IPC/socket endpoints forwarded through the environment. The sandboxed
# shell runs with private /tmp and /run and an isolated IPC namespace, so these
# pointers would only lead tools toward host daemons outside the boundary.
_HOST_IPC_ENV_VARS: frozenset[str] = frozenset(
    {
        # D-Bus / desktop session
        "DBUS_SESSION_BUS_ADDRESS",
        "DBUS_STARTER_ADDRESS",
        "DBUS_STARTER_BUS_TYPE",
        "AT_SPI_BUS_ADDRESS",
        # X11 / Wayland / session manager
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "WAYLAND_SOCKET",
        "XAUTHORITY",
        "ICEAUTHORITY",
        "SESSION_MANAGER",
        "XDG_ACTIVATION_TOKEN",
        # Per-user runtime directory (sockets for bus, compositor, agents, ...)
        "XDG_RUNTIME_DIR",
        # Terminal multiplexers
        "TMUX",
        "TMUX_PANE",
        "STY",
        # Agents and keyrings
        "SSH_AUTH_SOCK",
        "SSH_AGENT_PID",
        "GPG_AGENT_INFO",
        "GNOME_KEYRING_CONTROL",
        # Audio servers
        "PULSE_SERVER",
        "PULSE_RUNTIME_PATH",
        "PIPEWIRE_REMOTE",
        "PIPEWIRE_RUNTIME_DIR",
        # Compositor IPC
        "SWAYSOCK",
        "I3SOCK",
        "HYPRLAND_INSTANCE_SIGNATURE",
        "NIRI_SOCKET",
        # systemd activation / notification / WSL interop
        "NOTIFY_SOCKET",
        "LISTEN_FDS",
        "LISTEN_PID",
        "LISTEN_FDNAMES",
        "WSL_INTEROP",
        # Container runtimes
        "DOCKER_HOST",
        "CONTAINER_HOST",
        "PODMAN_HOST",
        "BUILDKIT_HOST",
        # Editor / terminal IPC bridges
        "VSCODE_IPC_HOOK",
        "VSCODE_IPC_HOOK_CLI",
        "VSCODE_GIT_IPC_HANDLE",
        "KITTY_LISTEN_ON",
    }
)

# /tmp is a private tmpfs; host temp overrides would point at hidden or
# read-only paths inside the sandbox, so redirect them to that mount.
_TEMP_ENV_VARS: tuple[str, ...] = ("TMPDIR", "TMP", "TEMP")
_SANDBOX_TMP_DIR = "/tmp"

_USERNS_HINTS = (
    "permission denied",
    "operation not permitted",
    "uid map",
    "userns",
    "namespace",
)


# ---------------------------------------------------------------------------
# Path, environment & binary discovery
# ---------------------------------------------------------------------------


def _validate_path(raw: Path | str) -> str:
    text = str(raw).strip()
    if any(ch in text for ch in ("\0", "\n", "\r")):
        raise ValueError(f"unsupported control character in sandbox path: {raw!r}")
    return text


def _dedupe_resolved(paths: Sequence[RootInput]) -> tuple[Path, ...]:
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


def sanitize_env(env: Mapping[str, str]) -> dict[str, str]:
    """Return ``env`` without host IPC/socket endpoints for a sandboxed shell.

    Host IPC/socket variables are dropped (D-Bus, Wayland/X11, tmux,
    ssh-agent, ...) and temp-directory overrides are redirected to the private
    ``/tmp`` tmpfs mounted inside the sandbox. The input mapping is not
    modified.
    """
    cleaned = {key: value for key, value in env.items() if key not in _HOST_IPC_ENV_VARS}
    for key in _TEMP_ENV_VARS:
        if key in cleaned:
            cleaned[key] = _SANDBOX_TMP_DIR
    return cleaned


# ---------------------------------------------------------------------------
# Argument builder, probe, and command wrap
# ---------------------------------------------------------------------------


def _preserved_run_binds(
    resolv: Path = Path("/etc/resolv.conf"),
    run_dir: Path = Path("/run"),
    current_system: Path = Path("/run/current-system"),
) -> tuple[str, ...]:
    """Read-only host paths under ``/run`` that must survive the ``/run`` tmpfs.

    ``/etc/resolv.conf`` is commonly a symlink into ``/run`` (systemd-resolved,
    NetworkManager, resolvconf); hiding ``/run`` would leave DNS configuration
    dangling. Bind the resolved file back read-only at the symlink target (and
    at the resolved path for multi-hop links). NixOS also keeps its system
    profile (including PATH entries) under ``/run/current-system`` and setuid
    wrappers under ``/run/wrappers``.
    """
    try:
        resolved_run = run_dir.resolve()
    except OSError:
        resolved_run = run_dir
    mounts: list[tuple[str, str]] = []
    if resolv.is_symlink():
        try:
            target = resolv.resolve(strict=True)
            link = resolv.readlink()
            hop = link if link.is_absolute() else resolv.parent / link
            hop = hop.parent.resolve(strict=True) / hop.name
        except OSError:
            pass
        else:
            if target.is_file():
                if hop.is_relative_to(resolved_run):
                    mounts.append((str(target), str(hop)))
                if target.is_relative_to(resolved_run) and target != hop:
                    mounts.append((str(target), str(target)))
    if current_system.exists():
        mounts.append((str(current_system), str(current_system)))
    wrappers = run_dir / "wrappers"
    if wrappers.is_dir():
        mounts.append((str(wrappers), str(wrappers)))

    args: list[str] = []
    seen: set[str] = set()
    for source, dest in mounts:
        if dest in seen:
            continue
        seen.add(dest)
        args.extend(("--ro-bind", source, dest))
    return tuple(args)


def _base_bwrap_args() -> tuple[str, ...]:
    return (*_BASE_ARGS, *_preserved_run_binds())


def _build_bwrap_args(resolved_dirs: Sequence[Path]) -> tuple[str, ...]:
    args = list(_base_bwrap_args())
    for directory in resolved_dirs:
        path_str = str(directory)
        args.extend(("--bind", path_str, path_str))
    return tuple(args)


def bwrap_args(writable_dirs: Sequence[RootInput]) -> tuple[str, ...]:
    """Build ``bwrap`` arguments with isolated IPC/temp/runtime mounts."""
    return _build_bwrap_args(_dedupe_resolved(writable_dirs))


def probe_bwrap() -> tuple[bool, str, str | None]:
    """Probe Linux Bubblewrap availability: ``(enabled, reason, executable)``."""
    exe = resolve_bwrap()
    if exe is None:
        return False, "bwrap not found (install bubblewrap)", None
    try:
        completed = subprocess.run(
            [exe, *_base_bwrap_args(), "--", _resolve_true()],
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
    resolved_dirs = _dedupe_resolved(writable_dirs)
    return (executable, *_build_bwrap_args(resolved_dirs), "--", *argv)
