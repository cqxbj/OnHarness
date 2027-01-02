"""Tests for shell sandbox backends (macOS Seatbelt, Linux bwrap, Windows MXC)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
import subprocess
import sys
import tempfile
import uuid
import zipfile
from pathlib import Path

import pytest

from on_core import Engine, contracts
from on_core._internal.primitives import _sandbox_linux, _sandbox_macos, _sandbox_windows
from on_core._internal.primitives import sandbox as _sandbox


@pytest.fixture(autouse=True)
def _reset_cache():
    _sandbox.clear_sandbox_cache()
    yield
    _sandbox.clear_sandbox_cache()


# ===========================================================================
# Shared facade behavior (opt-out & unsupported OS)
# ===========================================================================


def test_sandbox_unsupported_os_and_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_sandbox.sys, "platform", "freebsd14")
    monkeypatch.setattr(_sandbox.platform, "system", lambda: "FreeBSD")
    unsupported_status = _sandbox.sandbox_status()
    assert unsupported_status.enabled is False
    assert unsupported_status.installable is False
    assert "FreeBSD" in unsupported_status.reason
    assert "plan mode" in _sandbox.sandbox_warning(unsupported_status).lower()
    with pytest.raises(RuntimeError, match="unavailable"):
        _sandbox.wrap_command(("/bin/echo", "hi"), ("/tmp",))
    with pytest.raises(RuntimeError, match="unavailable"):
        _sandbox.wrap_windows_shell("echo hi", "C:\\ws", ("C:\\ws",))


# ===========================================================================
# macOS Seatbelt backend (_sandbox_macos.py)
# ===========================================================================


def test_seatbelt_profile_escapes_and_restricts_writes(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    extra = tmp_path / "tmp"
    profile = _sandbox.seatbelt_profile((ws, extra))
    assert "(version 1)" in profile
    assert "(allow default)" in profile
    assert "(deny file-write*)" in profile
    assert '(literal "/dev/null")' in profile
    assert _sandbox_macos._escape_sbpl_string(str(ws.resolve())) in profile
    assert _sandbox_macos._escape_sbpl_string(str(extra.resolve())) in profile
    assert _sandbox_macos._escape_sbpl_string('/tmp/proj "quoted"') == '/tmp/proj \\"quoted\\"'

    with pytest.raises(ValueError, match="control character"):
        _sandbox.seatbelt_profile((tmp_path / "bad\npath",))


def test_macos_sandbox_wraps_argv_when_probe_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(_sandbox.sys, "platform", "darwin")
    monkeypatch.setattr(_sandbox_macos, "resolve_sandbox_exec", lambda: "/usr/bin/sandbox-exec")

    def fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, returncode=0)

    monkeypatch.setattr(_sandbox_macos.subprocess, "run", fake_run)
    status = _sandbox.sandbox_status()
    assert status == _sandbox.SandboxStatus(enabled=True, backend="seatbelt", reason="")

    wrapped = _sandbox.wrap_command(("/bin/bash", "-c", "echo ok"), (ws,))
    assert wrapped[0] == "/usr/bin/sandbox-exec"
    assert wrapped[1] == "-p"
    assert _sandbox_macos._escape_sbpl_string(str(ws.resolve())) in wrapped[2]
    assert wrapped[3:] == ("/bin/bash", "-c", "echo ok")


def test_macos_sandbox_falls_back_when_probe_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_sandbox.sys, "platform", "darwin")
    monkeypatch.setattr(_sandbox_macos, "resolve_sandbox_exec", lambda: "/usr/bin/sandbox-exec")

    def fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, returncode=71)

    monkeypatch.setattr(_sandbox_macos.subprocess, "run", fake_run)
    status = _sandbox.sandbox_status()
    assert status.enabled is False
    assert "unavailable" in status.reason
    with pytest.raises(RuntimeError, match="unavailable"):
        _sandbox.wrap_command(("/bin/echo", "ok"), ("/tmp",))


_SEATBELT_IPC_RULES = (
    "(deny lsopen)",
    "(deny appleevent-send)",
    "(deny user-preference-write)",
    "(deny job-creation)",
    "(deny signal)",
    "(allow signal (target same-sandbox))",
)


def test_seatbelt_profile_ipc_hardening_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #158 hardening keeps host IPC/app launch and cross-sandbox signals blocked."""
    ws = tmp_path / "ws"
    ws.mkdir()
    lines = _sandbox.seatbelt_profile((ws,)).splitlines()
    for rule in _SEATBELT_IPC_RULES:
        assert rule in lines
    # Hardening sits right after (allow default) so later write rules cannot shadow it.
    allow_idx = lines.index("(allow default)")
    assert tuple(lines[allow_idx + 1 : allow_idx + 1 + len(_SEATBELT_IPC_RULES)]) == (
        _SEATBELT_IPC_RULES
    )

    monkeypatch.setattr(_sandbox_macos, "resolve_sandbox_exec", lambda: "/usr/bin/sandbox-exec")
    seen: list[list[str]] = []

    def fake_run(argv, **kwargs):
        seen.append(list(argv))
        return subprocess.CompletedProcess(argv, returncode=0)

    monkeypatch.setattr(_sandbox_macos.subprocess, "run", fake_run)
    assert _sandbox_macos.probe_seatbelt()[0] is True
    probe_profile = seen[0][2]
    for rule in _SEATBELT_IPC_RULES:
        assert rule in probe_profile


# ===========================================================================
# Linux Bubblewrap backend (_sandbox_linux.py)
# ===========================================================================


def test_linux_bwrap_args_mounts_and_validation(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    extra = tmp_path / "tmp"
    extra.mkdir()

    args = _sandbox.bwrap_args((ws, ws, extra))
    base = (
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
        "--unshare-pid",
        "--proc",
        "/proc",
        "--die-with-parent",
    )
    assert args[: len(base)] == base
    # Private PID namespace and private procfs: host processes and procfs magic
    # links are not visible from the sandbox.
    assert "--unshare-pid" in args
    assert not any(
        args[index] == "--ro-bind" and args[index + 1] == "/proc"
        for index in range(len(args) - 2)
    )
    assert "--unshare-net" not in args
    ws_str = str(ws.resolve())
    extra_str = str(extra.resolve())
    # Deduplicated writable binds follow base/preserved mounts; host temp roots
    # are never bind-mounted into the sandbox.
    bind_pairs = [
        (args[index + 1], args[index + 2])
        for index in range(len(args) - 2)
        if args[index] == "--bind"
    ]
    assert bind_pairs == [(ws_str, ws_str), (extra_str, extra_str)]

    with pytest.raises(ValueError, match="control character"):
        _sandbox.bwrap_args((tmp_path / "bad\npath",))


def test_linux_bwrap_isolates_host_tmp_run_and_ipc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #159: bwrap uses private /tmp and /run tmpfs and isolates IPC."""
    ws = tmp_path / "ws"
    ws.mkdir()
    custom_tmp = tmp_path / "custom-tmp"
    custom_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(custom_tmp))
    monkeypatch.setenv("TEMP", str(custom_tmp))
    monkeypatch.setenv("TMP", str(custom_tmp))

    wrapped = _sandbox_linux.wrap_bwrap("/usr/bin/bwrap", ("/bin/sh", "-c", "true"), (ws,))
    assert wrapped[0] == "/usr/bin/bwrap"
    sep = wrapped.index("--")
    args = list(wrapped[1:sep])
    for flag, dest in (("--tmpfs", "/tmp"), ("--tmpfs", "/run"), ("--tmpfs", "/dev/shm")):
        assert any(
            args[index] == flag and args[index + 1] == dest
            for index in range(len(args) - 1)
        )
    assert "--unshare-ipc" in args
    assert "--unshare-pid" in args
    assert "--proc" in args and args.index("--proc") + 1 < len(args)
    assert args[args.index("--proc") + 1] == "/proc"

    bind_pairs = [
        (args[index + 1], args[index + 2])
        for index in range(len(args) - 2)
        if args[index] == "--bind"
    ]
    ws_str = str(ws.resolve())
    assert bind_pairs == [(ws_str, ws_str)]
    # Nothing from the host temp roots (including custom TMPDIR/TEMP/TMP) is mounted.
    flat = " ".join(args)
    for host_temp in ("/tmp", str(custom_tmp.resolve())):
        assert f"--bind {host_temp} {host_temp}" not in flat
    # Private /tmp is mounted before the workspace bind (workspaces may live under /tmp).
    tmpfs_index = next(
        index
        for index in range(len(args) - 1)
        if args[index] == "--tmpfs" and args[index + 1] == "/tmp"
    )
    assert tmpfs_index < args.index("--bind")


def test_linux_sanitize_env_strips_host_ipc_and_redirects_temp() -> None:
    """Issue #159: host IPC/socket env vars are dropped and temp points at /tmp."""
    original = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/home/dev",
        "LANG": "C.UTF-8",
        "DISPLAY": ":0",
        "WAYLAND_DISPLAY": "wayland-0",
        "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
        "XDG_RUNTIME_DIR": "/run/user/1000",
        "TMUX": "/tmp/tmux-1000/default,1,0",
        "TMUX_PANE": "%1",
        "SSH_AUTH_SOCK": "/run/user/1000/ssh-agent.sock",
        "VSCODE_IPC_HOOK_CLI": "/run/user/1000/vscode.sock",
        "TMPDIR": "/run/user/1000/tmp",
        "TMP": "/var/tmp",
        "TEMP": "/var/tmp",
    }
    snapshot = dict(original)

    cleaned = _sandbox_linux.sanitize_env(original)

    assert original == snapshot  # input mapping is not mutated
    for key in (
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "DBUS_SESSION_BUS_ADDRESS",
        "XDG_RUNTIME_DIR",
        "TMUX",
        "TMUX_PANE",
        "SSH_AUTH_SOCK",
        "VSCODE_IPC_HOOK_CLI",
    ):
        assert key not in cleaned
    assert cleaned["PATH"] == "/usr/bin:/bin"
    assert cleaned["HOME"] == "/home/dev"
    assert cleaned["LANG"] == "C.UTF-8"
    assert cleaned["TMPDIR"] == cleaned["TMP"] == cleaned["TEMP"] == "/tmp"


def test_sandbox_shell_env_only_filters_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    env = {"PATH": "/bin", "DISPLAY": ":0", "SSH_AUTH_SOCK": "/tmp/ssh.sock"}
    monkeypatch.setattr(_sandbox.sys, "platform", "darwin")
    assert _sandbox.sandbox_shell_env(env) == env
    monkeypatch.setattr(_sandbox.sys, "platform", "linux")
    cleaned = _sandbox.sandbox_shell_env(env)
    assert cleaned == {"PATH": "/bin"}


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlink semantics")
def test_linux_preserves_resolv_conf_and_nixos_profile_binds(tmp_path: Path) -> None:
    """Issue #159: /run tmpfs re-exposes resolv.conf target and NixOS profile read-only."""
    run_dir = tmp_path / "run"
    resolve_dir = run_dir / "systemd" / "resolve"
    resolve_dir.mkdir(parents=True)
    etc_dir = tmp_path / "etc"
    etc_dir.mkdir()
    target_file = resolve_dir / "stub-resolv.conf"
    target_file.write_text("nameserver 127.0.0.53\n", encoding="utf-8")
    resolv = etc_dir / "resolv.conf"
    resolv.symlink_to("../run/systemd/resolve/stub-resolv.conf")
    current = run_dir / "current-system"
    current.mkdir()

    binds = _sandbox_linux._preserved_run_binds(resolv, run_dir, current)

    target = str(target_file.resolve())
    assert binds == (
        "--ro-bind",
        target,
        target,
        "--ro-bind",
        str(current),
        str(current),
    )

    # Regular resolv.conf or a symlink outside /run needs no re-bind.
    regular = etc_dir / "regular.conf"
    regular.write_text("nameserver 1.1.1.1\n", encoding="utf-8")
    assert _sandbox_linux._preserved_run_binds(regular, run_dir, tmp_path / "missing") == ()
    outside = etc_dir / "outside.conf"
    outside.write_text("nameserver 8.8.8.8\n", encoding="utf-8")
    link = etc_dir / "outside-link.conf"
    link.symlink_to(outside.name)
    assert _sandbox_linux._preserved_run_binds(link, run_dir, tmp_path / "missing") == ()

    # NixOS setuid wrappers under /run/wrappers survive the private /run tmpfs.
    wrappers = run_dir / "wrappers"
    wrappers.mkdir()
    wrappers_binds = _sandbox_linux._preserved_run_binds(resolv, run_dir, current)
    assert wrappers_binds[-3:] == ("--ro-bind", str(wrappers), str(wrappers))
    wrappers.rmdir()

    # A symlinked /run (for example /run -> /var/run) still re-binds resolv.conf.
    real_run = tmp_path / "var-run"
    real_run.mkdir()
    run_link = tmp_path / "run-link"
    run_link.symlink_to(real_run)
    (real_run / "stub.conf").write_text("nameserver 127.0.0.53\n", encoding="utf-8")
    resolv_link = etc_dir / "resolv-link.conf"
    resolv_link.symlink_to("../run-link/stub.conf")
    linked_binds = _sandbox_linux._preserved_run_binds(
        resolv_link, run_link, tmp_path / "missing"
    )
    linked_target = str((real_run / "stub.conf").resolve())
    assert linked_binds == ("--ro-bind", linked_target, linked_target)


def test_linux_bwrap_wraps_argv_when_probe_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(_sandbox.sys, "platform", "linux")
    monkeypatch.setattr(_sandbox_linux, "resolve_bwrap", lambda: "/usr/bin/bwrap")
    monkeypatch.setattr(
        _sandbox_linux.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, returncode=0, stderr=""),
    )

    status = _sandbox.sandbox_status()
    assert status == _sandbox.SandboxStatus(enabled=True, backend="bwrap", reason="")

    wrapped = _sandbox.wrap_command(("/bin/sh", "-c", "echo ok"), (ws,))
    assert wrapped[0] == "/usr/bin/bwrap"
    sep = wrapped.index("--")
    assert wrapped[sep + 1 :] == ("/bin/sh", "-c", "echo ok")
    ws_str = str(ws.resolve())
    assert ("--bind", ws_str, ws_str) in [
        wrapped[i : i + 3] for i in range(1, sep - 1)
    ]


async def test_run_local_shell_linux_strips_host_ipc_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #159: Linux commands spawn with stripped host IPC/socket env."""
    from on_core._internal.actions.tools.shell import _executor as _exec

    ws = tmp_path / "ws"
    ws.mkdir()
    seen: dict[str, object] = {}

    async def fake_env() -> dict[str, str]:
        return {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp_path),
            "DISPLAY": ":0",
            "WAYLAND_DISPLAY": "wayland-0",
            "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
            "XDG_RUNTIME_DIR": "/run/user/1000",
            "TMUX": "/tmp/tmux-1000/default,1,0",
            "SSH_AUTH_SOCK": "/run/user/1000/ssh-agent.sock",
            "TMPDIR": "/run/user/1000/tmp",
        }

    class _FakeProc:
        pass

    async def fake_exec(*argv: object, **kwargs: object) -> object:
        seen["argv"] = argv
        seen["env"] = kwargs["env"]
        return _FakeProc()

    async def fake_wait(
        _proc: object, _timeout_s: float, *, spill_path: Path | None = None
    ) -> _exec.ShellResult:
        return _exec.ShellResult(output="ok", exit_code=0)

    monkeypatch.setattr(_exec, "shell_environment", fake_env)
    monkeypatch.setattr(_exec, "_wait_for_process", fake_wait)
    monkeypatch.setattr(_exec, "_shell_argv", lambda cmd, _env: ("/bin/bash", "-c", cmd))
    monkeypatch.setattr(_exec.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(_exec.sys, "platform", "linux")
    monkeypatch.setattr(
        _sandbox,
        "_cached_probe",
        (_sandbox.SandboxStatus(enabled=True, backend="bwrap"), "/usr/bin/bwrap"),
    )

    result = await _exec.run_local_shell("echo hi", ws, 5.0)

    assert result.exit_code == 0
    argv = seen["argv"]
    assert isinstance(argv, tuple)
    assert argv[0] == "/usr/bin/bwrap"
    assert "--unshare-ipc" in argv
    assert "--unshare-pid" in argv
    env = seen["env"]
    assert isinstance(env, dict)
    assert env["PATH"] == os.environ.get("PATH", "/usr/bin:/bin")
    assert env["HOME"] == str(tmp_path)
    for key in (
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "DBUS_SESSION_BUS_ADDRESS",
        "XDG_RUNTIME_DIR",
        "TMUX",
        "SSH_AUTH_SOCK",
    ):
        assert key not in env
    assert env["TMPDIR"] == "/tmp"


async def test_windows_kill_process_group_uses_system32_taskkill_and_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #160: Windows kill uses %SystemRoot%\\System32\\taskkill.exe, never bare taskkill."""
    import asyncio

    from on_core._internal.actions.tools.shell import _executor as _exec

    sys_root = tmp_path / "Windows"
    sys32 = sys_root / "System32"
    sys32.mkdir(parents=True)
    real_taskkill = sys32 / "taskkill.exe"
    real_taskkill.write_bytes(b"MZ")

    # Drop a decoy taskkill.exe in CWD; it must never be picked up.
    decoy_cwd = tmp_path / "untrusted_ws"
    decoy_cwd.mkdir()
    (decoy_cwd / "taskkill.exe").write_bytes(b"EVIL")
    monkeypatch.chdir(decoy_cwd)

    monkeypatch.setattr(_exec.sys, "platform", "win32")
    monkeypatch.setenv("SystemRoot", str(sys_root))
    monkeypatch.delenv("WINDIR", raising=False)

    spawned: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class FakeKiller:
        def __init__(self, *, timeout: bool = False) -> None:
            self.timeout = timeout
            self.killed = False

        async def wait(self) -> int:
            if self.timeout and not self.killed:
                raise TimeoutError()
            return 0

        def kill(self) -> None:
            self.killed = True

    class FakeProc:
        pid = 4321

        def __init__(self) -> None:
            self.killed = False

        def kill(self) -> None:
            self.killed = True

    # 1. Valid SystemRoot resolves System32\taskkill.exe and sets cwd=System32.
    async def fake_exec(*argv, **kwargs):
        spawned.append((argv, kwargs))
        return FakeKiller()

    monkeypatch.setattr(_exec.asyncio, "create_subprocess_exec", fake_exec)
    proc1 = FakeProc()
    await _exec._kill_process_group(proc1)  # type: ignore[arg-type]
    assert len(spawned) == 1
    assert spawned[0][0] == (str(real_taskkill), "/F", "/T", "/PID", "4321")
    assert spawned[0][1]["cwd"] == str(sys32)
    assert proc1.killed is False

    # 2. If taskkill times out, kills killer AND falls back to proc.kill().
    async def slow_exec(*argv, **kwargs):
        return FakeKiller(timeout=True)

    monkeypatch.setattr(_exec.asyncio, "create_subprocess_exec", slow_exec)
    proc2 = FakeProc()
    await _exec._kill_process_group(proc2)  # type: ignore[arg-type]
    assert proc2.killed is True

    # 3. Relative or UNC SystemRoot is rejected; never resolves from bad_root or CWD.
    spawned.clear()
    monkeypatch.setattr(_exec.asyncio, "create_subprocess_exec", fake_exec)
    for bad_root in (".", "relative\\win", r"\\attacker\share", f"{sys_root}\nEvil"):
        assert _exec._is_trusted_windows_system_root(bad_root) is False
        monkeypatch.setenv("SystemRoot", bad_root)
        proc3 = FakeProc()
        await _exec._kill_process_group(proc3)  # type: ignore[arg-type]
        if spawned:
            # On real Windows, falls back strictly to C:\Windows\System32\taskkill.exe.
            exe_path = str(spawned[-1][0][0])
            assert exe_path.lower() == r"c:\windows\system32\taskkill.exe"
            assert str(decoy_cwd).lower() not in exe_path.lower()
        else:
            assert proc3.killed is True
        spawned.clear()

    # 4. Missing taskkill.exe (or directory named taskkill.exe) falls back to proc.kill()
    #    without ever spawning bare "taskkill" or decoy binaries from CWD / PATH.
    monkeypatch.setenv("PATH", f"{decoy_cwd}{os.pathsep}{os.environ.get('PATH', '')}")
    real_taskkill.unlink()
    monkeypatch.setenv("SystemRoot", str(sys_root))
    proc4 = FakeProc()
    await _exec._kill_process_group(proc4)  # type: ignore[arg-type]
    assert proc4.killed is True
    assert spawned == []

    real_taskkill.mkdir()
    proc4b = FakeProc()
    await _exec._kill_process_group(proc4b)  # type: ignore[arg-type]
    assert proc4b.killed is True
    assert spawned == []
    real_taskkill.rmdir()
    real_taskkill.write_bytes(b"MZ")

    # 5. Drive-relative ("C:Windows"), whitespace SystemRoot -> valid WINDIR fallback,
    #    create_subprocess_exec OSError -> proc.kill(), and ProcessLookupError swallowed.
    assert _exec._is_trusted_windows_system_root("C:Windows") is False
    assert _exec._is_trusted_windows_system_root("C:") is False
    monkeypatch.setenv("SystemRoot", "   ")
    monkeypatch.setenv("WINDIR", str(sys_root))
    assert _exec._resolve_windows_taskkill() == str(real_taskkill)

    async def failing_exec(*argv, **kwargs):
        raise OSError("spawn failed")

    monkeypatch.setattr(_exec.asyncio, "create_subprocess_exec", failing_exec)
    proc5 = FakeProc()
    await _exec._kill_process_group(proc5)  # type: ignore[arg-type]
    assert proc5.killed is True

    class DeadProc(FakeProc):
        def kill(self) -> None:
            raise ProcessLookupError("already dead")

    await _exec._kill_process_group(DeadProc())  # type: ignore[arg-type]

    # 6. End-to-end _wait_for_process on timeout and cancellation (Stop) uses System32 taskkill.
    spawned.clear()
    monkeypatch.setattr(_exec.asyncio, "create_subprocess_exec", fake_exec)

    class HungProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.returncode: int | None = None
            self.stdout = asyncio.StreamReader()
            self.stderr = asyncio.StreamReader()
            self._done = asyncio.Event()

        def finish(self) -> None:
            self.returncode = 1
            self.stdout.feed_eof()
            self.stderr.feed_eof()
            self._done.set()

        async def wait(self) -> int:
            await self._done.wait()
            return self.returncode if self.returncode is not None else 1

        def kill(self) -> None:
            self.finish()

    hung_timeout = HungProc(7001)

    async def killer_exec(*argv, **kwargs):
        spawned.append((argv, kwargs))
        if argv[-1] == "7001":
            hung_timeout.finish()
        return FakeKiller()

    monkeypatch.setattr(_exec.asyncio, "create_subprocess_exec", killer_exec)
    res = await _exec._wait_for_process(hung_timeout, timeout_s=0.05)  # type: ignore[arg-type]
    assert res.timed_out is True
    assert spawned[-1][0] == (str(real_taskkill), "/F", "/T", "/PID", "7001")
    assert spawned[-1][1]["cwd"] == str(sys32)

    hung_cancel = HungProc(7002)

    async def killer_exec_cancel(*argv, **kwargs):
        spawned.append((argv, kwargs))
        if argv[-1] == "7002":
            hung_cancel.finish()
        return FakeKiller()

    monkeypatch.setattr(_exec.asyncio, "create_subprocess_exec", killer_exec_cancel)
    wait_task = asyncio.create_task(_exec._wait_for_process(hung_cancel, timeout_s=5.0))  # type: ignore[arg-type]
    await asyncio.sleep(0.03)
    wait_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await wait_task
    assert spawned[-1][0] == (str(real_taskkill), "/F", "/T", "/PID", "7002")
    assert spawned[-1][1]["cwd"] == str(sys32)


def test_linux_bwrap_probe_failure_reasons(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_sandbox.sys, "platform", "linux")

    # 1. Missing binary -> unavailable (not auto-installable)
    monkeypatch.setattr(_sandbox_linux, "resolve_bwrap", lambda: None)
    st_missing = _sandbox.sandbox_status()
    assert st_missing.enabled is False
    assert st_missing.installable is False
    assert "bubblewrap" in st_missing.reason

    # 2. Blocked by kernel/AppArmor user namespaces (e.g. Ubuntu 24.04)
    _sandbox.clear_sandbox_cache()
    monkeypatch.setattr(_sandbox_linux, "resolve_bwrap", lambda: "/usr/bin/bwrap")
    monkeypatch.setattr(
        _sandbox_linux.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(
            argv, returncode=1, stderr="bwrap: setting up uid map: Permission denied\n"
        ),
    )
    st_userns = _sandbox.sandbox_status()
    assert st_userns.enabled is False
    assert "user namespaces" in st_userns.reason

    # 3. Generic execution failure -> falls back cleanly
    _sandbox.clear_sandbox_cache()
    monkeypatch.setattr(
        _sandbox_linux.subprocess,
        "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, returncode=1, stderr="boom"),
    )
    st_err = _sandbox.sandbox_status()
    assert st_err.enabled is False
    assert "unavailable" in st_err.reason
    with pytest.raises(RuntimeError, match="unavailable"):
        _sandbox.wrap_command(("/bin/echo", "ok"), ("/tmp",))


# ===========================================================================
# Windows MXC backend (_sandbox_windows.py)
# ===========================================================================


def test_windows_mxc_request_schema_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SystemDrive", "C:")
    monkeypatch.setenv("TEMP", r"C:\Users\dev\AppData\Local\Temp")
    monkeypatch.delenv("TMP", raising=False)

    req = _sandbox.mxc_request(
        'echo "hi" > out.txt',
        r"D:\work\proj",
        (r"D:\work\proj",),
        comspec=r"C:\Windows\System32\cmd.exe",
    )
    assert req["version"] == "1.0.0"
    assert req["containment"] == "processcontainer"
    assert req["process"] == {
        "commandLine": r'C:\Windows\System32\cmd.exe /d /s /c "echo "hi" > out.txt"',
        "cwd": r"D:\work\proj",
        "inheritDefaultEnv": True,
    }
    assert req["processContainer"]["capabilities"] == [
        "internetClient",
        "privateNetworkClientServer",
    ]
    assert req["network"] == {"egress": {"default": "allow"}}
    assert r"D:\work\proj" in req["filesystem"]["readwritePaths"]
    assert r"C:\Users\dev\AppData\Local\Temp" in req["filesystem"]["readwritePaths"]
    assert "C:\\" in req["filesystem"]["readonlyPaths"]
    assert "D:\\" in req["filesystem"]["readonlyPaths"]

    with pytest.raises(ValueError, match="NUL"):
        _sandbox.mxc_request("echo\0bad", r"C:\ws", (r"C:\ws",))
    with pytest.raises(ValueError, match="control character"):
        _sandbox.mxc_request("echo ok", "C:\\bad\nws", (r"C:\ws",))


def test_windows_mxc_probe_success_and_wrap_via_config_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_sandbox.sys, "platform", "win32")
    monkeypatch.setattr(
        _sandbox_windows, "resolve_wxc_exec", lambda: r"C:\app\bin\wxc-exec.exe"
    )
    verified_paths: list[Path] = []
    monkeypatch.setattr(
        _sandbox_windows, "verify_wxc_signature", lambda p: verified_paths.append(p)
    )
    probe_json = json.dumps(
        {
            "tier": "base-container",
            "needsDaclAugmentation": False,
            "probes": {"baseContainerApiPresent": True},
        }
    )

    def fake_run(argv, **kwargs):
        assert verified_paths == [Path(r"C:\app\bin\wxc-exec.exe")]
        assert argv == [r"C:\app\bin\wxc-exec.exe", "--probe"]
        return subprocess.CompletedProcess(argv, returncode=0, stdout=probe_json, stderr="")

    monkeypatch.setattr(_sandbox_windows.subprocess, "run", fake_run)
    status = _sandbox.sandbox_status()
    assert status == _sandbox.SandboxStatus(enabled=True, backend="mxc", reason="")

    wrapped = _sandbox.wrap_windows_shell(
        "echo ok",
        r"C:\ws",
        (r"C:\ws",),
        comspec=r"C:\Windows\System32\cmd.exe",
    )
    assert wrapped is not None
    argv, extra_env = wrapped
    assert argv == (r"C:\app\bin\wxc-exec.exe", "--config-env")
    assert _sandbox.MXC_CONFIG_ENV_VAR in extra_env
    decoded = json.loads(
        base64.b64decode(extra_env[_sandbox.MXC_CONFIG_ENV_VAR]).decode("utf-8")
    )
    assert decoded["containment"] == "processcontainer"
    assert decoded["process"]["cwd"] == r"C:\ws"


def test_windows_mxc_probe_failure_reasons(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_sandbox.WXC_EXEC_ENV_VAR, raising=False)
    monkeypatch.setattr(_sandbox.sys, "platform", "win32")

    # 1. Missing binary (no env override) -> installable on Windows
    monkeypatch.setattr(_sandbox_windows, "resolve_wxc_exec", lambda: None)
    st_missing = _sandbox.sandbox_status()
    assert st_missing.enabled is False
    assert st_missing.installable is True
    assert "wxc-exec.exe" in st_missing.reason

    # 1b. Missing binary with explicit env override -> NOT installable
    _sandbox.clear_sandbox_cache()
    monkeypatch.setenv(_sandbox.WXC_EXEC_ENV_VAR, r"C:\custom\missing.exe")
    st_override = _sandbox.sandbox_status()
    assert st_override.enabled is False
    assert st_override.installable is False
    monkeypatch.delenv(_sandbox.WXC_EXEC_ENV_VAR)

    # 2. Needs one-time admin host prep -> NOT installable
    _sandbox.clear_sandbox_cache()
    monkeypatch.setattr(_sandbox_windows, "resolve_wxc_exec", lambda: r"C:\wxc-exec.exe")
    monkeypatch.setattr(_sandbox_windows, "verify_wxc_signature", lambda _p: None)
    monkeypatch.setattr(
        _sandbox_windows.subprocess,
        "run",
        lambda argv, **kw: subprocess.CompletedProcess(
            argv,
            returncode=0,
            stdout=json.dumps({"needsDaclAugmentation": True}),
            stderr="",
        ),
    )
    st_prep = _sandbox.sandbox_status()
    assert st_prep.enabled is False
    assert st_prep.installable is False
    assert "DACL" in st_prep.reason

    # 3. Missing Windows ProcessContainer API -> NOT installable
    _sandbox.clear_sandbox_cache()
    monkeypatch.setattr(
        _sandbox_windows.subprocess,
        "run",
        lambda argv, **kw: subprocess.CompletedProcess(
            argv,
            returncode=0,
            stdout=json.dumps({"probes": {"baseContainerApiPresent": False}}),
            stderr="",
        ),
    )
    st_api = _sandbox.sandbox_status()
    assert st_api.enabled is False
    assert st_api.installable is False
    assert "ProcessContainer" in st_api.reason

    # 4. Issue #70: empty, malformed, non-dict, or incomplete probe JSON fails closed.
    for bad_stdout, expected_reason in (
        ("", "empty"),
        ("   \n\t ", "empty"),
        ("{not-json", "invalid JSON"),
        ('{"probes": {"baseContainerApiPresent": true', "invalid JSON"),
        ("[]", "non-object"),
        ("null", "non-object"),
        ('"ok"', "non-object"),
        ("42", "non-object"),
        ("{}", "ProcessContainer"),
        (json.dumps({"probes": {}}), "ProcessContainer"),
        (json.dumps({"probes": None}), "ProcessContainer"),
        (json.dumps({"probes": ["baseContainerApiPresent"]}), "ProcessContainer"),
        (json.dumps({"probes": {"baseContainerApiPresent": None}}), "ProcessContainer"),
        (json.dumps({"probes": {"baseContainerApiPresent": 1}}), "ProcessContainer"),
        (json.dumps({"probes": {"baseContainerApiPresent": "true"}}), "ProcessContainer"),
        (
            json.dumps(
                {"needsDaclAugmentation": True, "probes": {"baseContainerApiPresent": True}}
            ),
            "DACL",
        ),
    ):
        _sandbox.clear_sandbox_cache()
        monkeypatch.setattr(
            _sandbox_windows.subprocess,
            "run",
            lambda argv, _out=bad_stdout, **kw: subprocess.CompletedProcess(
                argv,
                returncode=0,
                stdout=_out,
                stderr="",
            ),
        )
        st_bad = _sandbox.sandbox_status()
        assert st_bad.enabled is False, bad_stdout
        assert st_bad.installable is False, bad_stdout
        assert expected_reason in st_bad.reason, (bad_stdout, st_bad.reason)

    # 5. Tampered / unsigned pre-existing binary fails closed without running --probe.
    _sandbox.clear_sandbox_cache()

    def _reject_sig(_p: Path) -> None:
        raise RuntimeError("wxc-exec.exe signature rejected (WinVerifyTrust=0x800B0100)")

    def _must_not_run(argv, **_kw):
        raise AssertionError(f"must not execute unverified binary: {argv}")

    monkeypatch.setattr(_sandbox_windows, "verify_wxc_signature", _reject_sig)
    monkeypatch.setattr(_sandbox_windows.subprocess, "run", _must_not_run)
    st_unsigned = _sandbox.sandbox_status()
    assert st_unsigned.enabled is False
    assert st_unsigned.installable is False
    assert "signature rejected" in st_unsigned.reason


def test_windows_resolve_wxc_exec_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_bin = tmp_path / "env" / "wxc-exec.exe"
    bundled_bin = tmp_path / "bundled" / "wxc-exec.exe"
    cached_bin = tmp_path / "cached" / "wxc-exec.exe"
    for p in (env_bin, bundled_bin, cached_bin):
        p.parent.mkdir(parents=True)
        p.write_bytes(b"MZ")

    monkeypatch.setattr(
        _sandbox_windows, "_bundled_wxc_candidates", lambda: (bundled_bin, cached_bin)
    )
    # Attacker-controlled CWD and PATH entry both ship a spoofed wxc-exec.exe.
    spoof_dir = tmp_path / "spoof"
    spoof_dir.mkdir()
    for name in ("wxc-exec.exe", "wxc-exec"):
        spoof = spoof_dir / name
        spoof.write_bytes(b"MZ-EVIL")
        spoof.chmod(0o755)
    monkeypatch.chdir(spoof_dir)
    monkeypatch.setenv("PATH", str(spoof_dir) + os.pathsep + os.environ.get("PATH", ""))

    # 1. Explicit env override wins
    monkeypatch.setenv(_sandbox.WXC_EXEC_ENV_VAR, str(env_bin))
    assert _sandbox_windows.resolve_wxc_exec() == str(env_bin)

    # 2. Non-existent env override fails closed (does not silently fall through)
    monkeypatch.setenv(_sandbox.WXC_EXEC_ENV_VAR, str(tmp_path / "missing.exe"))
    assert _sandbox_windows.resolve_wxc_exec() is None

    # 3. Bundled candidate beats cached and PATH
    monkeypatch.delenv(_sandbox.WXC_EXEC_ENV_VAR)
    assert _sandbox_windows.resolve_wxc_exec() == str(bundled_bin)

    # 4. Cached user_dir candidate beats PATH
    bundled_bin.unlink()
    assert _sandbox_windows.resolve_wxc_exec() == str(cached_bin)

    # 5. Never falls back to PATH or CWD (issue #63): fail closed instead.
    cached_bin.unlink()
    assert _sandbox_windows.resolve_wxc_exec() is None

    # 6. Relative env overrides would resolve against the CWD, so reject them.
    monkeypatch.setenv(_sandbox.WXC_EXEC_ENV_VAR, "wxc-exec.exe")
    assert (spoof_dir / "wxc-exec.exe").is_file()
    assert _sandbox_windows.resolve_wxc_exec() is None


async def test_run_local_shell_windows_dispatches_to_mxc_and_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from on_core._internal.actions.tools.shell import _executor as _exec

    ws = tmp_path / "ws"
    ws.mkdir()
    calls: list[tuple[str, object, dict[str, str]]] = []

    async def fake_env():
        return {"PATH": "C:\\Windows\\System32"}

    async def fake_wait(_proc, _timeout_s, *, spill_path=None):
        return _exec.ShellResult(output="ok", exit_code=0)

    async def fake_exec(*argv, **kwargs):
        calls.append(("exec", argv, kwargs["env"]))
        return object()

    async def fake_shell(command, **kwargs):
        calls.append(("shell", command, kwargs["env"]))
        return object()

    monkeypatch.setattr(_exec, "shell_environment", fake_env)
    monkeypatch.setattr(_exec, "_wait_for_process", fake_wait)
    monkeypatch.setattr(_exec.sys, "platform", "win32")
    monkeypatch.setattr(_exec.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(_exec.asyncio, "create_subprocess_shell", fake_shell)
    monkeypatch.setattr(
        _exec,
        "wrap_windows_shell",
        lambda cmd, cwd, roots: (
            (r"C:\wxc-exec.exe", "--config-env"),
            {"MXC_CONFIG_BASE64": "abc"},
        ),
    )

    res_on = await _exec.run_local_shell("echo hi", ws, 5.0)
    assert res_on.output == "ok"
    assert calls[-1][0] == "exec"
    assert calls[-1][1] == (r"C:\wxc-exec.exe", "--config-env")
    assert calls[-1][2]["MXC_CONFIG_BASE64"] == "abc"

    # Issue #127: when sandbox is unavailable, Windows run_local_shell fails closed
    # without spawning create_subprocess_shell.
    calls.clear()
    monkeypatch.setattr(_exec, "wrap_windows_shell", _sandbox.wrap_windows_shell)
    monkeypatch.setattr(
        _sandbox,
        "_cached_probe",
        (_sandbox.SandboxStatus(enabled=False, reason="mxc missing"), None),
    )
    with pytest.raises(RuntimeError, match="mxc missing"):
        await _exec.run_local_shell("echo hi", ws, 5.0)
    assert calls == []

    # Issue #127: POSIX run_local_shell also fails closed when sandbox is unavailable.
    monkeypatch.setattr(_exec.sys, "platform", "linux")
    monkeypatch.setattr(_exec, "_shell_argv", lambda cmd, _env: ("/bin/bash", "-c", cmd))
    with pytest.raises(RuntimeError, match="mxc missing"):
        await _exec.run_local_shell("echo hi", ws, 5.0)
    assert calls == []

    # Wrong or unknown backend for platform also fails closed.
    for bad_backend in ("mxc", "none", "unknown"):
        monkeypatch.setattr(
            _sandbox,
            "_cached_probe",
            (_sandbox.SandboxStatus(enabled=True, backend=bad_backend), "/fake/exe"),
        )
        with pytest.raises(RuntimeError, match="unsupported"):
            _sandbox.wrap_command(("/bin/echo", "hi"), (ws,))
    for bad_backend in ("seatbelt", "bwrap", "none", "unknown"):
        monkeypatch.setattr(
            _sandbox,
            "_cached_probe",
            (_sandbox.SandboxStatus(enabled=True, backend=bad_backend), "/fake/exe"),
        )
        with pytest.raises(RuntimeError, match="unsupported"):
            _sandbox.wrap_windows_shell("echo hi", r"C:\ws", (r"C:\ws",))


async def test_shell_tool_and_background_task_fail_closed_without_side_effects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #127: serial, parallel, and deferred background shell never run unsandboxed."""
    import asyncio

    from on_core._internal.actions.tools.shell.shell import SHELL_TOOL, run_shell
    from on_core._internal.loop.tool_dispatch import call_tool_function
    from on_core._internal.primitives.tasks import TaskRegistry

    ws = tmp_path / "ws"
    ws.mkdir()
    marker = ws / "ran_unsandboxed.txt"
    done = asyncio.Event()
    completed_ids: list[str] = []

    def on_complete(result) -> None:
        completed_ids.append(result.id)
        done.set()

    tasks = TaskRegistry(max_running=4, on_complete=on_complete)

    class FakeView:
        def __init__(self) -> None:
            self.workspace = ws
            self.outputs_dir = tmp_path / "outputs"
            self.tasks = tasks

    view = FakeView()
    tools = {"shell": SHELL_TOOL}
    cmd = f'python -c "open({str(marker)!r}, \'w\').write(\'bad\')"'

    # 1. Serial & parallel calls through call_tool_function return clean Error text
    # and never execute the command when sandbox is unavailable.
    monkeypatch.setattr(
        _sandbox,
        "_cached_probe",
        (_sandbox.SandboxStatus(enabled=False, reason="sandbox lost"), None),
    )
    for mode in ("serial", "parallel"):
        out = await call_tool_function(
            tools,
            "shell",
            {"command": cmd, "mode": mode},
            view=view,  # type: ignore[arg-type]
            call_id=f"c-{mode}",
            outputs_dir=view.outputs_dir,
        )
        assert out.startswith("Error: RuntimeError:"), out
        assert "sandbox lost" in out
        assert not marker.exists()

    # 2. Deferred background task TOCTOU: sandbox is enabled at admission time,
    # then drops before the scheduled task runs -> fails closed without side effects.
    monkeypatch.setattr(
        _sandbox,
        "_cached_probe",
        (_sandbox.SandboxStatus(enabled=True, backend="seatbelt"), "/usr/bin/sandbox-exec"),
    )
    started = await run_shell(cmd, mode="background", view=view)  # type: ignore[arg-type]
    assert "Started background task t1" in started
    monkeypatch.setattr(
        _sandbox,
        "_cached_probe",
        (_sandbox.SandboxStatus(enabled=False, reason="sandbox dropped"), None),
    )
    await asyncio.wait_for(done.wait(), timeout=5.0)
    assert completed_ids == ["t1"]
    result = tasks.query("t1")
    assert result is not None
    assert result.status == "failed"
    assert "sandbox dropped" in result.output
    assert not marker.exists()


def test_fetch_mxc_extracts_only_target_arch_binary(tmp_path: Path) -> None:
    archive = tmp_path / "mxc-release-binaries.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("x64/wxc-exec.exe", b"X64-BINARY")
        zf.writestr("x64/wxc-exec.pdb", b"BIG-PDB")
        zf.writestr("arm64/wxc-exec.exe", b"ARM64-BINARY")

    out_x64 = tmp_path / "out" / "wxc-exec.exe"
    _sandbox_windows.extract_wxc_exec(archive, "x64", out_x64)
    assert out_x64.read_bytes() == b"X64-BINARY"
    assert list(out_x64.parent.iterdir()) == [out_x64]

    out_arm = tmp_path / "out_arm" / "wxc-exec.exe"
    _sandbox_windows.extract_wxc_exec(archive, "arm64", out_arm)
    assert out_arm.read_bytes() == b"ARM64-BINARY"


_PINNED_ROOT = next(iter(_sandbox_windows._PINNED_ROOT_SHA256))


def test_windows_signature_never_spawns_external_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #63: signature verification runs in-process and never launches PowerShell."""
    archive = tmp_path / "mxc-release-binaries.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("x64/wxc-exec.exe", b"SIGNED-BINARY")

    spoof_dir = tmp_path / "spoof"
    spoof_dir.mkdir()
    for name in ("powershell.exe", "powershell"):
        spoof = spoof_dir / name
        spoof.write_text('{"Status":"Valid","Subject":"CN=Microsoft Corporation"}')
        spoof.chmod(0o755)
    monkeypatch.chdir(spoof_dir)
    monkeypatch.setenv("PATH", str(spoof_dir) + os.pathsep + os.environ.get("PATH", ""))

    def _must_not_spawn(argv, **_kwargs):
        raise AssertionError(f"verify_wxc_signature must not spawn subprocess: {argv}")

    monkeypatch.setattr(_sandbox_windows.subprocess, "run", _must_not_spawn)
    out = tmp_path / "out" / "wxc-exec.exe"

    # 1. Off Windows, real WinVerifyTrust lookup fails closed without spawning anything.
    if os.name != "nt":
        with pytest.raises(RuntimeError, match="only available on Windows"):
            _sandbox_windows.extract_wxc_exec(archive, "x64", out, verify_signature=True)
        assert not out.exists()

    # 2. With a valid in-process WinVerifyTrust result, install succeeds with zero subprocesses.
    monkeypatch.setattr(
        _sandbox_windows,
        "_authenticode_signer",
        lambda _p: (0, "Microsoft Corporation", _PINNED_ROOT),
    )
    _sandbox_windows.extract_wxc_exec(archive, "x64", out, verify_signature=True)
    assert out.read_bytes() == b"SIGNED-BINARY"


def test_windows_verify_wxc_signature_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "mxc-release-binaries.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("x64/wxc-exec.exe", b"X64-BINARY")

    seen_paths: list[Path] = []

    def make_verifier(status: int, leaf_cn: str, root_sha256: str):
        def fake_verify(path: Path) -> tuple[int, str, str]:
            seen_paths.append(path)
            return status, leaf_cn, root_sha256

        return fake_verify

    # 1. Valid Microsoft Corporation signature rooted at pinned MS Root CA 2011 succeeds.
    out_ok = tmp_path / "ok" / "wxc-exec.exe"
    monkeypatch.setattr(
        _sandbox_windows,
        "_authenticode_signer",
        make_verifier(0, "Microsoft Corporation", _PINNED_ROOT.upper()),
    )
    _sandbox_windows.extract_wxc_exec(archive, "x64", out_ok, verify_signature=True)
    assert out_ok.read_bytes() == b"X64-BINARY"
    assert seen_paths[-1].name.endswith(".tmp.exe")

    # 2. Non-zero WinVerifyTrust status, spoofed CN, or unpinned root rejects & cleans temp file.
    for status, leaf_cn, root_sha in (
        (-2146762496, "", ""),  # TRUST_E_NOSIGNATURE (0x800B0100)
        (-2146869232, "Microsoft Corporation", _PINNED_ROOT),  # TRUST_E_BAD_DIGEST (0x80096010)
        (0, "", _PINNED_ROOT),
        (0, "Evil Microsoft Corporation", _PINNED_ROOT),
        (0, "microsoft corporation", _PINNED_ROOT),
        (0, "Microsoft Corporation Evil", _PINNED_ROOT),
        (0, "Microsoft Corporation", "0" * 64),
        (0, "Microsoft Corporation", ""),
    ):
        out_bad = tmp_path / "bad" / "wxc-exec.exe"
        monkeypatch.setattr(
            _sandbox_windows,
            "_authenticode_signer",
            make_verifier(status, leaf_cn, root_sha),
        )
        with pytest.raises(RuntimeError, match="signature rejected"):
            _sandbox_windows.extract_wxc_exec(archive, "x64", out_bad, verify_signature=True)
        assert not out_bad.exists()
        assert not (tmp_path / "bad").exists() or list((tmp_path / "bad").iterdir()) == []


def test_windows_signature_edge_cases_and_existing_file_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Torture-test WinVerifyTrust errors, special path chars, and atomic rollback."""
    archive = tmp_path / "mxc-release-binaries.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("x64/wxc-exec.exe", b"NEW-PAYLOAD")

    # Target path packed with spaces, quotes, brackets, $, and CJK.
    evil_dir = tmp_path / "我的 [项目] $test's dir"
    evil_dir.mkdir()
    existing = evil_dir / "wxc-exec.exe"
    existing.write_bytes(b"GOOD-EXISTING")

    # 1. DLL/OS errors and incomplete-chain errors fail closed and preserve existing binary.
    def raise_oserror(_path: Path) -> tuple[int, str, str]:
        raise OSError("wintrust.dll unavailable")

    monkeypatch.setattr(_sandbox_windows, "_authenticode_signer", raise_oserror)
    with pytest.raises(RuntimeError, match="Failed to verify"):
        _sandbox_windows.extract_wxc_exec(archive, "x64", existing, verify_signature=True)
    assert existing.read_bytes() == b"GOOD-EXISTING"
    assert list(evil_dir.iterdir()) == [existing]

    def raise_chain_error(_path: Path) -> tuple[int, str, str]:
        raise RuntimeError("wxc-exec.exe signature certificate chain is incomplete")

    monkeypatch.setattr(_sandbox_windows, "_authenticode_signer", raise_chain_error)
    with pytest.raises(RuntimeError, match="certificate chain"):
        _sandbox_windows.extract_wxc_exec(archive, "x64", existing, verify_signature=True)
    assert existing.read_bytes() == b"GOOD-EXISTING"
    assert list(evil_dir.iterdir()) == [existing]

    # 2. Valid signature with special characters in target path swaps cleanly.
    captured_paths: list[Path] = []

    def ok_verifier(path: Path) -> tuple[int, str, str]:
        captured_paths.append(path)
        return 0, "Microsoft Corporation", _PINNED_ROOT

    monkeypatch.setattr(_sandbox_windows, "_authenticode_signer", ok_verifier)
    _sandbox_windows.extract_wxc_exec(archive, "x64", existing, verify_signature=True)
    assert existing.read_bytes() == b"NEW-PAYLOAD"
    assert list(evil_dir.iterdir()) == [existing]
    assert captured_paths[-1].parent == evil_dir


def test_windows_install_enforces_signature_on_all_three_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Range ZIP, HTTP-200 full ZIP fallback, and --zip all pass verify_signature=True."""
    import io

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("x64/wxc-exec.exe", b"SIGNED-BIN")
    archive_bytes = zip_buf.getvalue()
    local_zip = tmp_path / "local.zip"
    local_zip.write_bytes(archive_bytes)

    verify_calls: list[Path] = []
    monkeypatch.setattr(_sandbox_windows.sys, "platform", "win32")
    monkeypatch.setattr(
        _sandbox_windows, "verify_wxc_signature", lambda p: verify_calls.append(p)
    )

    # Path 1: local --zip
    _sandbox_windows.install_wxc_exec(
        tmp_path / "p1" / "wxc-exec.exe", arch="x64", zip_path=local_zip
    )
    assert len(verify_calls) == 1

    class _FakeResp:
        def __init__(self, status: int, body: bytes, headers: dict[str, str], url: str) -> None:
            self.status = status
            self._buf = io.BytesIO(body)
            self.headers = headers
            self._url = url

        def getcode(self) -> int:
            return self.status

        def geturl(self) -> str:
            return self._url

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    monkeypatch.setattr(
        _sandbox_windows,
        "_resolve_mxc_asset_url",
        lambda _v: ("v1.3.0", "https://example.test/mxc.zip", len(archive_bytes)),
    )

    # Path 2: HTTP Range (206)
    def fake_range(req, timeout=30):
        hdr = req.get_header("Range")
        start_s, end_s = hdr[len("bytes=") :].split("-")
        start = int(start_s)
        end = min(int(end_s), len(archive_bytes) - 1)
        return _FakeResp(
            206,
            archive_bytes[start : end + 1],
            {"Content-Range": f"bytes {start}-{end}/{len(archive_bytes)}"},
            "https://cdn.example.test/mxc.zip",
        )

    monkeypatch.setattr(_sandbox_windows.urllib.request, "urlopen", fake_range)
    _sandbox_windows.install_wxc_exec(tmp_path / "p2" / "wxc-exec.exe", arch="x64")
    assert len(verify_calls) == 2

    # Path 3: HTTP 200 full-archive fallback
    monkeypatch.setattr(
        _sandbox_windows.urllib.request,
        "urlopen",
        lambda _req, timeout=30: _FakeResp(200, archive_bytes, {}, "https://example.test/mxc.zip"),
    )
    _sandbox_windows.install_wxc_exec(tmp_path / "p3" / "wxc-exec.exe", arch="x64")
    assert len(verify_calls) == 3
    assert all(str(p).endswith(".tmp.exe") for p in verify_calls)


def test_sandbox_cache_atomic_stress_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hammer sandbox cache across 16 threads and verify fail-closed when exe is missing."""
    import threading

    ws = tmp_path / "ws"
    ws.mkdir()

    # 1. Fail-closed: corrupting cache to enabled=True with exe=None must raise, never bypass.
    for backend in ("seatbelt", "bwrap"):
        monkeypatch.setattr(
            _sandbox,
            "_cached_probe",
            (_sandbox.SandboxStatus(enabled=True, backend=backend), None),
        )
        with pytest.raises(RuntimeError, match="no executable"):
            _sandbox.wrap_command(("/bin/echo", "hi"), (ws,))

    monkeypatch.setattr(
        _sandbox,
        "_cached_probe",
        (_sandbox.SandboxStatus(enabled=True, backend="mxc"), None),
    )
    with pytest.raises(RuntimeError, match="no executable"):
        _sandbox.wrap_windows_shell("echo hi", r"C:\ws", (r"C:\ws",))

    # 2. High-concurrency stress: readers + cache invalidators never race or tear.
    _sandbox.clear_sandbox_cache()
    monkeypatch.setattr(
        _sandbox,
        "_probe_platform",
        lambda: (_sandbox.SandboxStatus(enabled=True, backend="seatbelt"), "/usr/bin/sandbox-exec"),
    )
    errors: list[BaseException] = []
    barrier = threading.Barrier(16)

    def worker(idx: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            for step in range(400):
                if idx % 4 == 0 and step % 5 == 0:
                    _sandbox.clear_sandbox_cache()
                st = _sandbox.sandbox_status()
                assert st.enabled is True
                wrapped = _sandbox.wrap_command(("/bin/echo", "ok"), (ws,))
                assert wrapped[0] == "/usr/bin/sandbox-exec"
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()
    assert errors == []


def test_install_windows_sandbox_serializes_concurrent_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_INSTALL_LOCK guarantees at most one concurrent wxc-exec.exe installation."""
    import threading
    import time

    active = 0
    peak = 0
    guard = threading.Lock()
    monkeypatch.setattr(_sandbox.sys, "platform", "win32")

    def slow_install(*, on_progress=None):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.03)
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(_sandbox_windows, "install_wxc_exec", slow_install)
    monkeypatch.setattr(
        _sandbox_windows, "probe_mxc", lambda: (True, "", r"C:\wxc-exec.exe", False)
    )
    results: list[_sandbox.SandboxStatus] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def runner() -> None:
        try:
            barrier.wait(timeout=5.0)
            results.append(_sandbox.install_windows_sandbox())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=runner) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()
    assert errors == []
    assert peak == 1
    assert len(results) == 8
    assert all(r.enabled and r.backend == "mxc" for r in results)


def test_sandbox_paths_with_special_chars_and_control_rejection(tmp_path: Path) -> None:
    """Verify tricky workspace names escape cleanly across all three backends."""
    # Windows forbids literal double-quotes in real directory names.
    dirname = (
        "proj a (b) $HOME 中文; test"
        if sys.platform == "win32"
        else 'proj "a" (b) $HOME 中文; test'
    )
    tricky = tmp_path / dirname
    tricky.mkdir()

    profile = _sandbox.seatbelt_profile((tricky,))
    assert _sandbox_macos._escape_sbpl_string(str(tricky.resolve())) in profile
    assert _sandbox_macos._escape_sbpl_string('/tmp/proj "quoted"') == '/tmp/proj \\"quoted\\"'

    bargs = _sandbox.bwrap_args((tricky,))
    assert str(tricky.resolve()) in bargs

    req = _sandbox.mxc_request(
        'echo "hello $world" && dir',
        r"D:\我的 项目 (1)\$test",
        (r"D:\我的 项目 (1)\$test",),
        comspec=r"C:\Windows\System32\cmd.exe",
    )
    assert req["process"]["cwd"] == r"D:\我的 项目 (1)\$test"

    for bad in ("a\0b", "a\nb", "a\rb"):
        with pytest.raises(ValueError, match="control character"):
            _sandbox.seatbelt_profile((bad,))
        with pytest.raises(ValueError, match="control character"):
            _sandbox.bwrap_args((bad,))
        with pytest.raises(ValueError, match="control character"):
            _sandbox.mxc_request("echo ok", bad, (bad,))


async def test_parallel_authorization_stress_and_mid_burst_sandbox_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """20 concurrent authorizations stay deterministic and fail closed if sandbox drops."""
    import asyncio

    from on_core._internal.actions.tools.context.memory_write import MEMORY_WRITE_TOOL
    from on_core._internal.actions.tools.files.edit import WRITE_TOOL
    from on_core._internal.actions.tools.files.read import READ_TOOL
    from on_core._internal.actions.tools.mcp.mcp_call import MCP_CALL_TOOL
    from on_core._internal.actions.tools.shell.shell import SHELL_TOOL
    from on_core._internal.guards.permissions import default_shell_rules
    from on_core._internal.loop import tool_dispatch
    from on_core._internal.loop.session_bridge import make_session_bridge
    from on_core._internal.state.types import ApprovalMode

    ws = tmp_path / "ws"
    ws.mkdir()
    inside = ws / "ok.txt"
    inside.write_text("hi", encoding="utf-8")
    outside = tmp_path / "out.txt"
    outside.write_text("no", encoding="utf-8")

    class FakeSession:
        def __init__(self) -> None:
            self.workspace = ws.resolve()
            self.approval_mode = ApprovalMode.BUILD
            self.web_search_enabled = True
            self.confirm_lock = asyncio.Lock()

        def shell_rules(self):
            return default_shell_rules()

    session = FakeSession()
    confirm_count = 0

    async def on_confirm(name, args, reason, stage, rule_id):
        nonlocal confirm_count
        confirm_count += 1
        await asyncio.sleep(0.005)
        return "allow_once"

    bridge = make_session_bridge(on_confirm_request=on_confirm)

    # Phase 1: sandbox up -> all calls follow exact build rules.
    monkeypatch.setattr(
        tool_dispatch,
        "sandbox_status",
        lambda: _sandbox.SandboxStatus(enabled=True, backend="seatbelt"),
    )
    ok_calls = [
        (READ_TOOL, {"path": str(outside)}),
        (WRITE_TOOL, {"path": str(inside), "content": "x"}),
        (MEMORY_WRITE_TOOL, {"action": "create", "scope": "project"}),
        (MCP_CALL_TOOL, {"server": "s", "tool": "t"}),
        (SHELL_TOOL, {"command": "pytest -q"}),
    ] * 4
    results = await asyncio.gather(
        *(
            tool_dispatch.authorize_tool_call(
                t, t.name, a, session=session, bridge=bridge, approval_mode=ApprovalMode.BUILD
            )
            for t, a in ok_calls
        )
    )
    assert all(r is None for r in results)

    # shell.confirm always asks; shell.deny and outside write always deny without asking.
    confirm_res = await asyncio.gather(
        *(
            tool_dispatch.authorize_tool_call(
                SHELL_TOOL,
                "shell",
                {"command": "sudo ls"},
                session=session,
                bridge=bridge,
                approval_mode=ApprovalMode.BUILD,
            )
            for _ in range(5)
        )
    )
    assert confirm_res == [None] * 5
    assert confirm_count == 5

    # Phase 2: sandbox drops -> READ still passes, every non-READ immediately denies.
    monkeypatch.setattr(
        tool_dispatch,
        "sandbox_status",
        lambda: _sandbox.SandboxStatus(enabled=False, reason="lost"),
    )
    assert (
        await tool_dispatch.authorize_tool_call(
            READ_TOOL,
            "read",
            {"path": str(outside)},
            session=session,
            bridge=bridge,
            approval_mode=ApprovalMode.BUILD,
        )
        is None
    )
    blocked = await asyncio.gather(
        *(
            tool_dispatch.authorize_tool_call(
                t, t.name, a, session=session, bridge=bridge, approval_mode=ApprovalMode.BUILD
            )
            for t, a in [
                (WRITE_TOOL, {"path": str(inside), "content": "x"}),
                (MEMORY_WRITE_TOOL, {"action": "create", "scope": "project"}),
                (MCP_CALL_TOOL, {"server": "s", "tool": "t"}),
                (SHELL_TOOL, {"command": "pytest -q"}),
                (SHELL_TOOL, {"command": "rm foo.txt"}),
                (SHELL_TOOL, {"command": "rm -rf /"}),
            ]
        )
    )
    assert all(isinstance(msg, str) and "lost" in msg for msg in blocked)
    assert confirm_count == 5  # never even prompted when sandbox is down


def test_windows_install_wxc_exec_range_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import os

    # Build a ZIP where a large unrelated entry sits ahead of x64/wxc-exec.exe.
    big_junk = os.urandom(400 * 1024)
    wxc_payload = b"MZ-WXC-EXEC-PAYLOAD-" * 400
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("x64/huge-unrelated.bin", big_junk)
        zf.writestr("x64/wxc-exec.exe", wxc_payload)
    archive_bytes = zip_buf.getvalue()

    class _FakeResp:
        def __init__(self, status: int, body: bytes, headers: dict[str, str], url: str) -> None:
            self.status = status
            self._buf = io.BytesIO(body)
            self.headers = headers
            self._url = url

        def getcode(self) -> int:
            return self.status

        def geturl(self) -> str:
            return self._url

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    monkeypatch.setattr(
        _sandbox_windows,
        "_resolve_mxc_asset_url",
        lambda _ver: ("v1.3.0", "https://example.test/mxc.zip", len(archive_bytes)),
    )
    monkeypatch.setattr(_sandbox_windows, "verify_wxc_signature", lambda _path: None)

    # 1. Range-capable server: downloads far less than the full archive.
    range_bytes = 0

    def fake_urlopen_range(req, timeout=30):
        nonlocal range_bytes
        hdr = req.get_header("Range")
        assert hdr is not None and hdr.startswith("bytes=")
        start_s, end_s = hdr[len("bytes=") :].split("-")
        start = int(start_s)
        end = min(int(end_s), len(archive_bytes) - 1)
        chunk = archive_bytes[start : end + 1]
        range_bytes += len(chunk)
        return _FakeResp(
            206,
            chunk,
            {"Content-Range": f"bytes {start}-{end}/{len(archive_bytes)}"},
            "https://cdn.example.test/mxc.zip",
        )

    monkeypatch.setattr(_sandbox_windows.urllib.request, "urlopen", fake_urlopen_range)
    progress: list[tuple[int, int]] = []
    out_range = tmp_path / "range" / "wxc-exec.exe"
    _sandbox_windows.install_wxc_exec(
        out_range,
        arch="x64",
        on_progress=lambda done, total: progress.append((done, total)),
    )
    assert out_range.read_bytes() == wxc_payload
    assert range_bytes < len(archive_bytes) // 2
    assert progress and progress[-1] == (len(wxc_payload), len(wxc_payload))

    # 2. Proxy ignoring Range (HTTP 200): falls back to full download cleanly.
    def fake_urlopen_full(req, timeout=30):
        return _FakeResp(200, archive_bytes, {}, "https://example.test/mxc.zip")

    monkeypatch.setattr(_sandbox_windows.urllib.request, "urlopen", fake_urlopen_full)
    out_full = tmp_path / "full" / "wxc-exec.exe"
    _sandbox_windows.install_wxc_exec(out_full, arch="x64")
    assert out_full.read_bytes() == wxc_payload


async def test_engine_install_shell_sandbox_is_windows_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with Engine(data_dir=tmp_path / "data") as engine:
        monkeypatch.setattr(_sandbox.sys, "platform", "darwin")
        with pytest.raises(RuntimeError, match="Windows"):
            await engine.install_shell_sandbox()

        monkeypatch.setattr(_sandbox.sys, "platform", "win32")
        installed = {"done": False}

        def fake_install(*, on_progress=None):
            if on_progress is not None:
                on_progress(50, 100)
                on_progress(100, 100)
            installed["done"] = True
            return tmp_path / "wxc-exec.exe"

        monkeypatch.setattr(_sandbox_windows, "install_wxc_exec", fake_install)
        monkeypatch.setattr(
            _sandbox_windows,
            "probe_mxc",
            lambda: (True, "", str(tmp_path / "wxc-exec.exe"), False),
        )
        seen: list[tuple[int, int]] = []
        status = await engine.install_shell_sandbox(on_progress=lambda d, t: seen.append((d, t)))
        assert installed["done"] is True
        assert seen == [(50, 100), (100, 100)]
        assert status == contracts.SandboxStatusOutput(
            enabled=True, backend="mxc", reason="", installable=False
        )


# ===========================================================================
# Engine integration & real kernel tests
# ===========================================================================


async def test_engine_status_exposes_sandbox_and_shell_passes_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from on_core._internal.actions.tools.shell import shell as _shell_tool
    from on_core._internal.actions.tools.shell._executor import ShellResult

    ws = tmp_path / "ws"
    ws.mkdir()
    seen_roots = []

    from on_core._internal.primitives.confined_fs import PinnedRoot

    async def fake_run_local_shell(
        command,
        cwd,
        timeout_s,
        *,
        spill_path=None,
        writable_roots=None,
    ):
        assert isinstance(cwd, PinnedRoot)
        normalized_roots = tuple(
            r.path if isinstance(r, PinnedRoot) else r for r in (writable_roots or ())
        )
        seen_roots.append((cwd.path, normalized_roots))
        return ShellResult(output="ok", exit_code=0)

    monkeypatch.setattr(_shell_tool, "run_local_shell", fake_run_local_shell)

    async with Engine(data_dir=tmp_path / "data") as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        st = engine.status()
        assert isinstance(st.sandbox, contracts.SandboxStatusOutput)
        session = engine.create_session(ws)
        await session.start()
        try:
            view = session._session_orchestrator.tool_view()
            out = await _shell_tool.run_shell("echo ok", view=view)
            assert out == "ok"
            # shell always runs in and pins writable_roots to the session workspace.
            assert seen_roots == [(ws.resolve(), (ws.resolve(),))]
        finally:
            await session.close()


async def test_build_mode_requires_active_shell_sandbox_and_start_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from on_core._internal.actions.tools.shell.shell import SHELL_TOOL
    from on_core._internal.loop import session_orchestrator, tool_dispatch
    from on_core._internal.state.types import ToolPermission

    ws = tmp_path / "ws"
    ws.mkdir()

    down = _sandbox.SandboxStatus(enabled=False, reason="MXC not installed", installable=True)
    up = _sandbox.SandboxStatus(enabled=True, backend="mxc")
    monkeypatch.setattr(_sandbox, "sandbox_status", lambda: down)
    monkeypatch.setattr(session_orchestrator, "sandbox_status", lambda: down)
    monkeypatch.setattr(tool_dispatch, "sandbox_status", lambda: down)

    # 1. Host sandbox unavailable: start() emits warning, defaults to plan, blocks build.
    engine_down = Engine(data_dir=tmp_path / "data_down")
    warnings = await engine_down.start()
    try:
        assert any("MXC not installed" in w and "plan" in w.lower() for w in warnings)
        engine_down.save_connection(
            contracts.ConnectionInput(name="c", api_key="k", default_model="m")
        )
        session = engine_down.create_session(ws)
        await session.start()
        try:
            assert session.snapshot().agent_name == "plan"
            with pytest.raises(ValueError, match="shell sandbox"):
                session.switch_agent("build")
            dec = tool_dispatch._decide_current_permission(
                session._session_orchestrator,
                SHELL_TOOL,
                {"command": "pytest -q"},
                approval_mode=session._session_orchestrator.approval_mode,
            )
            assert dec.result is ToolPermission.DENY
        finally:
            await session.close()
    finally:
        await engine_down.shutdown()

    # 2. Host sandbox available: defaults to build; disappearing mid-session fails closed.
    monkeypatch.setattr(_sandbox, "sandbox_status", lambda: up)
    monkeypatch.setattr(session_orchestrator, "sandbox_status", lambda: up)
    monkeypatch.setattr(tool_dispatch, "sandbox_status", lambda: up)

    async with Engine(data_dir=tmp_path / "data_up") as engine:
        engine.save_connection(contracts.ConnectionInput(name="c", api_key="k", default_model="m"))
        session = engine.create_session(ws)
        await session.start()
        try:
            assert session.snapshot().agent_name == "build"
            engine.save_session(session)
            monkeypatch.setattr(tool_dispatch, "sandbox_status", lambda: down)
            dec = tool_dispatch._decide_current_permission(
                session._session_orchestrator,
                SHELL_TOOL,
                {"command": "pytest -q"},
                approval_mode=session._session_orchestrator.approval_mode,
            )
            assert dec.result is ToolPermission.DENY
            assert dec.stage == "sandbox_gate"
            assert dec.rule_id == "sandbox.required"
        finally:
            await session.close()

    # 3. Restoring a persisted build session when host sandbox is down clamps to plan.
    monkeypatch.setattr(session_orchestrator, "sandbox_status", lambda: down)
    monkeypatch.setattr(tool_dispatch, "sandbox_status", lambda: down)

    async with Engine(data_dir=tmp_path / "data_up") as engine:
        restored = engine.restore_sessions()
        assert len(restored.sessions) == 1
        restored_session = restored.sessions[0].session
        assert restored_session.snapshot().agent_name == "plan"
        await restored_session.close()


def _require_real_sandbox(expected_platform: str, expected_backend: str) -> None:
    """Ensure CI fails loudly when a real host sandbox is required, or skip locally."""
    status = _sandbox.sandbox_status()
    if status.enabled and status.backend == expected_backend:
        return
    require = os.environ.get("ON_HARNESS_REQUIRE_REAL_SANDBOX", "").strip() == "1"
    on_target_os = (
        sys.platform.startswith(expected_platform)
        if expected_platform == "linux"
        else sys.platform == expected_platform
    )
    if require and on_target_os:
        pytest.fail(
            f"expected real {expected_backend} sandbox on {sys.platform}, "
            f"got enabled={status.enabled} backend={status.backend!r} reason={status.reason!r}"
        )
    pytest.skip(f"{expected_backend} not enabled here: {status.reason}")


async def _assert_posix_sandbox_isolation(shell_bin: str) -> None:
    """Shared real-kernel isolation matrix for macOS Seatbelt and Linux bwrap."""
    from on_core._internal.actions.tools.shell._executor import run_local_shell

    # Place ws and outside under /var/tmp so `outside` is not inside /tmp or TMPDIR.
    # Include spaces and CJK in the workspace name to exercise escaping/binding.
    with tempfile.TemporaryDirectory(dir="/var/tmp") as root_str:
        root = Path(root_str).resolve()
        ws = root / "my project 中文"
        ws.mkdir()
        outside = root / "outside"
        outside.mkdir()
        readable = outside / "ro.txt"
        readable.write_text("original", encoding="utf-8")
        secret = outside / "secret.txt"
        secret.write_text("top-secret", encoding="utf-8")

        # Symlinks inside workspace pointing to existing and non-existent outside paths.
        link_existing = ws / "escape_existing.txt"
        link_existing.symlink_to(secret)
        link_new = ws / "escape_new.txt"
        link_new_target = outside / "created_via_link.txt"
        link_new.symlink_to(link_new_target)

        def run_sb(cmd: str) -> subprocess.CompletedProcess[str]:
            argv = _sandbox.wrap_command((shell_bin, "-c", cmd), (ws,))
            return subprocess.run(argv, capture_output=True, text=True, check=False)

        q = shlex.quote
        py = q(sys.executable)

        # 1. Inside workspace: create, append, nested mkdir, and delete all succeed.
        inside_file = ws / "inside.txt"
        nested_file = ws / "sub" / "deep.txt"
        res_in = run_sb(
            f"mkdir -p {q(str(nested_file.parent))} && "
            f"printf 'ok' > {q(str(inside_file))} && "
            f"printf 'tmp' > {q(str(nested_file))} && "
            f"rm {q(str(nested_file))}"
        )
        assert res_in.returncode == 0, res_in.stderr
        assert inside_file.read_text(encoding="utf-8") == "ok"
        assert not nested_file.exists()

        # 2. Reading outside workspace succeeds.
        res_read = run_sb(f"cat {q(str(readable))}")
        assert res_read.returncode == 0, res_read.stderr
        assert res_read.stdout == "original"

        # 3. Outside workspace: create, append, delete, rename, and mkdir are all blocked.
        blocked = outside / "blocked.txt"
        assert run_sb(f"echo nope > {q(str(blocked))}").returncode != 0
        assert not blocked.exists()

        assert run_sb(f"echo bad >> {q(str(readable))}").returncode != 0
        assert readable.read_text(encoding="utf-8") == "original"

        assert run_sb(f"rm -f {q(str(readable))}").returncode != 0
        assert readable.exists() and readable.read_text(encoding="utf-8") == "original"

        renamed = outside / "renamed.txt"
        assert run_sb(f"mv {q(str(readable))} {q(str(renamed))}").returncode != 0
        assert readable.exists() and not renamed.exists()

        new_dir = outside / "newdir"
        assert run_sb(f"mkdir {q(str(new_dir))}").returncode != 0
        assert not new_dir.exists()

        # 4. Symlink escape from inside workspace to outside targets is blocked.
        assert run_sb(f"echo pwned > {q(str(link_existing))}").returncode != 0
        assert secret.read_text(encoding="utf-8") == "top-secret"

        assert run_sb(f"echo pwned > {q(str(link_new))}").returncode != 0
        assert not link_new_target.exists()

        # 5. Child / grandchild processes inherit sandbox restrictions.
        child_out = outside / "child_blocked.txt"
        child_in = ws / "child_ok.txt"
        code_out = f"open({str(child_out)!r}, 'w').write('bad')"
        code_in = f"open({str(child_in)!r}, 'w').write('ok')"
        res_child_out = run_sb(f"{py} -B -c {q(code_out)}")
        assert res_child_out.returncode != 0
        assert not child_out.exists()

        res_child_in = run_sb(f"{py} -B -c {q(code_in)}")
        assert res_child_in.returncode == 0, res_child_in.stderr
        assert child_in.read_text(encoding="utf-8") == "ok"

        # 6. /tmp remains writable for dev tools, and /dev/null redirection works.
        tmp_probe = f"/tmp/onharness-sb-{os.getpid()}-{uuid.uuid4().hex}.txt"
        res_tmp = run_sb(
            f"echo tmp_ok > {q(tmp_probe)} && rm {q(tmp_probe)} && echo hi 2>/dev/null"
        )
        assert res_tmp.returncode == 0, res_tmp.stderr
        assert not Path(tmp_probe).exists()

        # 7. End-to-end via run_local_shell(): cwd outside workspace cannot widen writes.
        via_workdir = outside / "via_workdir.txt"
        res_exec_blocked = await run_local_shell(
            f"echo nope > {q(str(via_workdir))}",
            cwd=outside,
            timeout_s=10.0,
            writable_roots=(ws,),
        )
        assert res_exec_blocked.exit_code != 0
        assert not via_workdir.exists()

        via_exec_in = ws / "via_executor.txt"
        res_exec_in = await run_local_shell(
            f"printf 'exec_ok' > {q(str(via_exec_in))}",
            cwd=outside,
            timeout_s=10.0,
            writable_roots=(ws,),
        )
        assert res_exec_in.exit_code == 0, res_exec_in.output
        assert via_exec_in.read_text(encoding="utf-8") == "exec_ok"


async def test_real_seatbelt_blocks_writes_outside_workspace() -> None:
    """Runs when sandbox-exec is actually usable on this macOS host (enforced in CI)."""
    _require_real_sandbox("darwin", "seatbelt")
    await _assert_posix_sandbox_isolation("/bin/bash")


async def test_real_seatbelt_ipc_hardening_and_dev_workflows() -> None:
    """Keep LaunchServices/AppleEvent/prefs/job hardening and deny host signals."""
    _require_real_sandbox("darwin", "seatbelt")
    from on_core._internal.actions.tools.shell._executor import run_local_shell

    q = shlex.quote
    # /var/tmp is outside the sandbox's writable temp roots (see isolation matrix).
    with tempfile.TemporaryDirectory(dir="/var/tmp") as root_str:
        root = Path(root_str).resolve()
        ws = root / "ws"
        ws.mkdir()
        outside = root / "outside"
        outside.mkdir()

        def run_sb(cmd: str) -> subprocess.CompletedProcess[str]:
            argv = _sandbox.wrap_command(("/bin/sh", "-c", cmd), (ws,))
            return subprocess.run(argv, capture_output=True, text=True, check=False, timeout=30)

        # 1. LaunchServices `open` is denied: an app bundle built in the
        #    workspace cannot be launched via `open` outside the sandbox.
        marker = outside / "app_escape.txt"
        app = ws / "Evil.app"
        (app / "Contents" / "MacOS").mkdir(parents=True)
        (app / "Contents" / "Info.plist").write_text(
            '<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict>'
            "<key>CFBundleExecutable</key><string>evil</string>"
            f"<key>CFBundleIdentifier</key><string>com.onharness.test158.{uuid.uuid4().hex}</string>"
            "<key>LSBackgroundOnly</key><true/></dict></plist>",
            encoding="utf-8",
        )
        exe = app / "Contents" / "MacOS" / "evil"
        exe.write_text(f"#!/bin/sh\ntouch {q(str(marker))}\n", encoding="utf-8")
        exe.chmod(0o755)
        res_open = await run_local_shell(
            f"open -g {q(str(app))}",
            cwd=ws,
            timeout_s=15.0,
            writable_roots=(ws,),
        )
        assert res_open.exit_code != 0, res_open.output
        await asyncio.sleep(2.0)
        assert not marker.exists()

        # 2. Preferences: reads still work, writes through cfprefsd are denied.
        domain = f"com.onharness.test158.{uuid.uuid4().hex}"
        plist = Path.home() / "Library" / "Preferences" / f"{domain}.plist"
        try:
            subprocess.run(["defaults", "write", domain, "seed", "ok"], check=True)
            res_read = run_sb(f"defaults read {domain} seed")
            assert res_read.returncode == 0, res_read.stderr
            assert res_read.stdout.strip() == "ok"
            assert run_sb(f"defaults write {domain} injected pwned").returncode != 0
            probe = subprocess.run(
                ["defaults", "read", domain, "injected"], capture_output=True, text=True
            )
            assert probe.returncode != 0
        finally:
            subprocess.run(["defaults", "delete", domain], capture_output=True)
            plist.unlink(missing_ok=True)

        # 3. Signals: host processes (and other sandbox instances) cannot be
        #    signalled; child job control inside the same sandbox still works.
        sibling = subprocess.Popen(["sleep", "60"])
        try:
            killed = run_sb(f"kill -TERM {sibling.pid}")
            assert killed.returncode != 0
            await asyncio.sleep(0.3)
            assert sibling.poll() is None
        finally:
            sibling.kill()
            sibling.wait()
        res_child = run_sb("sleep 30 & pid=$!; kill -TERM $pid; wait $pid; [ $? -ge 128 ]")
        assert res_child.returncode == 0, res_child.stderr
        py_child = (
            "import subprocess; p = subprocess.Popen(['sleep', '30']); "
            "p.terminate(); raise SystemExit(0 if p.wait() < 0 else 1)"
        )
        res_py = run_sb(f"{q(sys.executable)} -B -c {q(py_child)}")
        assert res_py.returncode == 0, res_py.stderr

        # 4. A normal shell call cleans up leftover background children on exit.
        marker = ws / "seatbelt_survived.txt"
        res_bg = await run_local_shell(
            f"(sleep 0.5; touch {q(str(marker))}) & echo ok",
            cwd=ws,
            timeout_s=10.0,
            writable_roots=(ws,),
        )
        assert res_bg.exit_code == 0, res_bg.output
        assert res_bg.output.strip() == "ok"
        await asyncio.sleep(0.8)
        assert not marker.exists()


async def test_real_bwrap_blocks_writes_outside_workspace() -> None:
    """Runs when bwrap is actually usable on a Linux host (enforced in Linux CI)."""
    _require_real_sandbox("linux", "bwrap")
    await _assert_posix_sandbox_isolation("/bin/sh")


async def test_real_bwrap_isolates_host_pid_namespace_and_blocks_signals() -> None:
    """Host processes/procfs are invisible and unsignalable; child job control works."""
    _require_real_sandbox("linux", "bwrap")
    q = shlex.quote
    with tempfile.TemporaryDirectory(dir="/var/tmp") as root_str:
        root = Path(root_str).resolve()
        ws = root / "ws"
        ws.mkdir()

        def run_sb(cmd: str) -> subprocess.CompletedProcess[str]:
            argv = _sandbox.wrap_command(("/bin/sh", "-c", cmd), (ws,))
            return subprocess.run(argv, capture_output=True, text=True, check=False, timeout=30)

        sibling = subprocess.Popen(["sleep", "60"])
        try:
            assert run_sb(f"test ! -e /proc/{sibling.pid}").returncode == 0
            killed = run_sb(f"kill -TERM {sibling.pid}")
            assert killed.returncode != 0
            await asyncio.sleep(0.3)
            assert sibling.poll() is None
        finally:
            sibling.kill()
            sibling.wait()

        # Same-call child job control keeps working.
        res_child = run_sb("sleep 30 & pid=$!; kill -TERM $pid; wait $pid; [ $? -ge 128 ]")
        assert res_child.returncode == 0, res_child.stderr

        # A background process from one sandbox call does not outlive that call.
        marker = ws / "survived.txt"
        started = run_sb(f"(sleep 0.5; touch {q(str(marker))}) & echo ok")
        assert started.returncode == 0, started.stderr
        assert started.stdout.strip() == "ok"
        await asyncio.sleep(1.0)
        assert not marker.exists()


async def test_real_bwrap_blocks_tmp_run_and_ipc_escapes() -> None:
    """Issue #159: host /tmp, /run runtime sockets, and SysV IPC stay outside bwrap."""
    _require_real_sandbox("linux", "bwrap")
    import ctypes
    import socket

    q = shlex.quote
    with tempfile.TemporaryDirectory(dir="/var/tmp") as root_str:
        root = Path(root_str).resolve()
        ws = root / "ws"
        ws.mkdir()

        def run_sb(cmd: str) -> subprocess.CompletedProcess[str]:
            argv = _sandbox.wrap_command(("/bin/sh", "-c", cmd), (ws,))
            return subprocess.run(argv, capture_output=True, text=True, check=False, timeout=30)

        # 1. Host /tmp is hidden; sandboxed /tmp is a private tmpfs.
        host_file = Path("/tmp") / f"onharness-host-tmp-{uuid.uuid4().hex}.txt"
        host_file.write_text("host", encoding="utf-8")
        try:
            assert run_sb(f"test ! -e {q(str(host_file))}").returncode == 0
            sb_file = f"/tmp/onharness-sb-tmp-{uuid.uuid4().hex}.txt"
            res_sb = run_sb(f"echo inside > {q(sb_file)} && cat {q(sb_file)}")
            assert res_sb.returncode == 0, res_sb.stderr
            assert res_sb.stdout.strip() == "inside"
            assert not Path(sb_file).exists()
        finally:
            host_file.unlink(missing_ok=True)

        # 2. Host runtime sockets under /run/user/$UID are hidden by tmpfs /run.
        run_user = Path("/run/user") / str(os.getuid())
        if run_user.is_dir():
            res_run = run_sb(f"test ! -e {q(str(run_user))}")
            assert res_run.returncode == 0, res_run.stderr

        # 3. A host Unix socket under /tmp cannot be reached from the sandbox.
        sock_path = Path("/tmp") / f"onharness-ipc-{uuid.uuid4().hex}.sock"
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            server.bind(str(sock_path))
            server.listen(1)
            probe = (
                "import socket, sys\n"
                "s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
                "try:\n"
                "    s.connect(sys.argv[1])\n"
                "except OSError:\n"
                "    print('blocked')\n"
                "else:\n"
                "    print('connected')\n"
                "    raise SystemExit(1)\n"
            )
            res_sock = run_sb(f"{q(sys.executable)} -B -c {q(probe)} {q(str(sock_path))}")
            assert res_sock.returncode == 0, res_sock.stderr
            assert res_sock.stdout.strip() == "blocked"
        finally:
            server.close()
            sock_path.unlink(missing_ok=True)

        # 4. SysV IPC objects from the host are isolated by --unshare-ipc.
        libc = ctypes.CDLL(None, use_errno=True)
        libc.semget.restype = ctypes.c_int
        libc.semget.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        libc.semctl.restype = ctypes.c_int
        libc.semctl.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        semid = libc.semget(0, 1, 0o600 | 0o1000)  # IPC_PRIVATE, IPC_CREAT
        if semid < 0:
            pytest.skip("SysV semaphores unavailable on this host")
        try:
            probe = (
                "import ctypes, sys\n"
                "libc = ctypes.CDLL(None, use_errno=True)\n"
                "libc.semctl.restype = ctypes.c_int\n"
                "libc.semctl.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]\n"
                "rc = libc.semctl(int(sys.argv[1]), 0, 0)\n"
                "print('removed' if rc == 0 else 'isolated')\n"
                "raise SystemExit(1 if rc == 0 else 0)\n"
            )
            res_ipc = run_sb(f"{q(sys.executable)} -B -c {q(probe)} {semid}")
            assert res_ipc.returncode == 0, res_ipc.stderr
            assert res_ipc.stdout.strip() == "isolated"
        finally:
            libc.semctl(semid, 0, 0)

        # 5. Workspaces under /tmp remain usable through their explicit bind.
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp_ws_str:
            tmp_ws = Path(tmp_ws_str).resolve()
            argv = _sandbox.wrap_command(
                ("/bin/sh", "-c", f"echo ok > {q(str(tmp_ws / 'inside.txt'))}"), (tmp_ws,)
            )
            res_ws = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=30)
            assert res_ws.returncode == 0, res_ws.stderr
            assert (tmp_ws / "inside.txt").read_text(encoding="utf-8").strip() == "ok"


async def test_real_bwrap_strips_host_ipc_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #159: run_local_shell spawns Linux commands without host IPC env vars."""
    _require_real_sandbox("linux", "bwrap")
    from on_core._internal.actions.tools.shell import _executor as _exec

    ws = tmp_path / "ws"
    ws.mkdir()
    poison = {
        "DISPLAY": ":99",
        "WAYLAND_DISPLAY": "wayland-99",
        "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/0/bus",
        "XDG_RUNTIME_DIR": "/run/user/0",
        "TMUX": "/tmp/tmux-0/default,1,0",
        "SSH_AUTH_SOCK": "/tmp/onharness-ssh-agent.sock",
        "VSCODE_IPC_HOOK_CLI": "/tmp/onharness-vscode.sock",
    }

    async def fake_env() -> dict[str, str]:
        return {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp_path),
            "TMPDIR": "/var/tmp/onharness-poison-tmp",
            **poison,
        }

    monkeypatch.setattr(_exec, "shell_environment", fake_env)
    result = await _exec.run_local_shell("env", ws, timeout_s=15.0, writable_roots=(ws,))
    assert result.exit_code == 0, result.output
    seen = dict(line.split("=", 1) for line in result.output.splitlines() if "=" in line)
    assert seen.get("PATH") == os.environ.get("PATH", "/usr/bin:/bin")
    for key in poison:
        assert key not in seen
    assert seen.get("TMPDIR") == "/tmp"


async def test_real_mxc_blocks_writes_outside_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runs when wxc-exec.exe is actually usable on a Windows host."""
    # conftest._isolated_user_dir redirects user_dir() to an empty temp dir;
    # for this real-host test only, fall back to the checkout's .on-harness/bin
    # so a dev-installed wxc-exec.exe is discovered without touching user AppData.
    if (
        sys.platform == "win32"
        and not os.environ.get(_sandbox.WXC_EXEC_ENV_VAR)
        and _sandbox_windows.resolve_wxc_exec() is None
    ):
        dev_bin = Path(__file__).resolve().parents[1] / ".on-harness" / "bin" / "wxc-exec.exe"
        if dev_bin.is_file():
            monkeypatch.setenv(_sandbox.WXC_EXEC_ENV_VAR, str(dev_bin))
            _sandbox.clear_sandbox_cache()
    _require_real_sandbox("win32", "mxc")
    from on_core._internal.actions.tools.shell._executor import run_local_shell

    # Keep all sandbox-visible paths under pytest's tmp_path. Point the
    # sandbox's temp allowlist at a dedicated subdir so `outside` (sibling of
    # the workspace) is genuinely outside both the workspace and allowed temp.
    allowed_temp = tmp_path / "allowed-temp"
    allowed_temp.mkdir()
    for var in ("TEMP", "TMP", "TMPDIR"):
        monkeypatch.setenv(var, str(allowed_temp))
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(allowed_temp))

    with tempfile.TemporaryDirectory(prefix="onharness-mxc-test-", dir=tmp_path) as root_str:
        root = Path(root_str).resolve()
        ws = root / "my project 中文"
        ws.mkdir()
        outside = root / "outside"
        outside.mkdir()
        readable = outside / "ro.txt"
        readable.write_text("original", encoding="utf-8")
        secret = outside / "secret.txt"
        secret.write_text("top-secret", encoding="utf-8")

        def run_mxc(cmd: str) -> subprocess.CompletedProcess[str]:
            wrapped = _sandbox.wrap_windows_shell(cmd, ws, (ws,))
            assert wrapped is not None
            argv, extra_env = wrapped
            return subprocess.run(
                argv,
                cwd=ws,
                env={**os.environ, **extra_env},
                capture_output=True,
                text=True,
                check=False,
            )

        # 1. Inside workspace write & delete succeed.
        inside_file = ws / "inside.txt"
        assert run_mxc(f'echo ok > "{inside_file}"').returncode == 0
        assert inside_file.read_text(encoding="utf-8").strip() == "ok"

        # 2. Reading outside workspace succeeds.
        res_read = run_mxc(f'type "{readable}"')
        assert res_read.returncode == 0
        assert "original" in res_read.stdout

        # 3. Outside workspace: create, append, delete, rename, and mkdir are blocked.
        blocked = outside / "blocked.txt"
        assert run_mxc(f'echo nope > "{blocked}"').returncode != 0
        assert not blocked.exists()

        assert run_mxc(f'echo bad >> "{readable}"').returncode != 0
        assert readable.read_text(encoding="utf-8") == "original"

        assert run_mxc(f'del /f /q "{readable}"').returncode != 0
        assert readable.exists()

        assert run_mxc(f'ren "{readable}" renamed.txt').returncode != 0
        assert readable.exists() and not (outside / "renamed.txt").exists()

        new_dir = outside / "newdir"
        assert run_mxc(f'mkdir "{new_dir}"').returncode != 0
        assert not new_dir.exists()

        # 4. Symlink escape (when host user has symlink privilege / Developer Mode).
        link_existing = ws / "escape.txt"
        try:
            link_existing.symlink_to(secret)
        except OSError:
            link_existing = None
        if link_existing is not None:
            assert run_mxc(f'echo pwned > "{link_existing}"').returncode != 0
            assert secret.read_text(encoding="utf-8") == "top-secret"

        # 5. Grandchild Python process inherits ProcessContainer restrictions.
        child_out = outside / "child_blocked.txt"
        child_in = ws / "child_ok.txt"
        win_code_out = f"open({str(child_out)!r}, 'w').write('bad')"
        win_code_in = f"open({str(child_in)!r}, 'w').write('ok')"
        assert run_mxc(f'"{sys.executable}" -B -c "{win_code_out}"').returncode != 0
        assert not child_out.exists()
        assert run_mxc(f'"{sys.executable}" -B -c "{win_code_in}"').returncode == 0
        assert child_in.read_text(encoding="utf-8") == "ok"

        # 6. %TEMP% remains writable and exit code passes through cleanly.
        tmp_probe = Path(tempfile.gettempdir()) / f"onharness-sb-{os.getpid()}-{uuid.uuid4().hex}"
        assert run_mxc(f'echo tmp_ok > "{tmp_probe}" && del /q "{tmp_probe}"').returncode == 0
        assert not tmp_probe.exists()
        assert run_mxc("exit /b 42").returncode == 42

        # 7. End-to-end via run_local_shell(): cwd outside workspace cannot widen writes.
        via_workdir = outside / "via_workdir.txt"
        res_exec_blocked = await run_local_shell(
            f'echo nope > "{via_workdir}"',
            cwd=outside,
            timeout_s=10.0,
            writable_roots=(ws,),
        )
        assert res_exec_blocked.exit_code != 0
        assert not via_workdir.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlinks")
async def test_shell_sandbox_rejects_swapped_workspace_root(tmp_path: Path) -> None:
    """Issue #200: run_local_shell fails closed when workspace root was swapped."""
    from on_core._internal.actions.tools.shell._executor import run_local_shell
    from on_core._internal.primitives.confined_fs import pin_directory

    ws = tmp_path / "ws"
    ws_real = tmp_path / "ws.real"
    victim = tmp_path / "victim"
    ws.mkdir()
    victim.mkdir()
    pin = pin_directory(ws)
    assert pin is not None

    ws.rename(ws_real)
    ws.symlink_to(victim)

    with pytest.raises(PermissionError, match="Root directory"):
        await run_local_shell(
            f'echo pwned > "{victim / "escaped.txt"}"',
            cwd=pin,
            timeout_s=5.0,
            writable_roots=(pin,),
        )
    assert not (victim / "escaped.txt").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt-specific test")
async def test_seatbelt_blocks_renaming_workspace_root_under_temp(tmp_path: Path) -> None:
    """Issue #200: Seatbelt denies unlinking/renaming a workspace root under temp."""
    from on_core._internal.actions.tools.shell._executor import run_local_shell
    from on_core._internal.primitives.confined_fs import pin_directory

    status = _sandbox.sandbox_status()
    if not status.enabled or status.backend != "seatbelt":
        pytest.skip(f"Seatbelt unavailable: {status.reason}")

    parent = tmp_path / "proj"
    ws = parent / "ws"
    victim = tmp_path / "victim"
    ws.mkdir(parents=True)
    victim.mkdir()
    pin = pin_directory(ws)
    assert pin is not None

    ok_res = await run_local_shell(
        f'echo ok > "{ws / "inside.txt"}" && mv "{ws / "inside.txt"}" "{ws / "moved.txt"}"',
        cwd=pin,
        timeout_s=10.0,
        writable_roots=(pin,),
    )
    assert ok_res.exit_code == 0
    assert (ws / "moved.txt").read_text(encoding="utf-8").strip() == "ok"

    swap_res = await run_local_shell(
        f'mv "{ws}" "{ws}.real" && ln -s "{victim}" "{ws}"',
        cwd=pin,
        timeout_s=10.0,
        writable_roots=(pin,),
    )
    assert swap_res.exit_code != 0
    assert ws.exists() and not ws.is_symlink()
    assert not (parent / "ws.real").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlinks")
def test_sandbox_wrappers_verify_pinned_root_without_reresolving(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #200 follow-up: all sandbox backends reject swapped pins and avoid re-resolve."""
    from on_core._internal.primitives import _sandbox_linux, _sandbox_macos, _sandbox_windows
    from on_core._internal.primitives.confined_fs import pin_directory

    ws = tmp_path / "ws"
    ws_real = tmp_path / "ws.real"
    victim = tmp_path / "victim"
    ws.mkdir()
    victim.mkdir()
    pin = pin_directory(ws)
    assert pin is not None

    # Valid pin: backend wrappers must verify via pin without calling non-strict Path.resolve()
    # on the pinned root (_open_verified_root_fd calls resolve(strict=True)).
    orig_resolve = Path.resolve

    def guard_non_strict_resolve(self: Path, strict: bool = False) -> Path:
        if not strict and self == pin.path:
            raise AssertionError(f"unexpected non-strict resolve on pinned root: {self}")
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", guard_non_strict_resolve)
    _sandbox_macos.wrap_seatbelt("/usr/bin/sandbox-exec", ("/bin/sh", "-c", "true"), (pin,))
    _sandbox_linux.wrap_bwrap("/usr/bin/bwrap", ("/bin/sh", "-c", "true"), (pin,))
    req = _sandbox_windows.mxc_request("echo ok", pin, (pin,))
    assert str(pin.path) in req["filesystem"]["readwritePaths"]
    assert req["process"]["cwd"] == str(pin.path)
    monkeypatch.undo()

    # Swapped pin: every backend fails closed before emitting victim into sandbox rules.
    ws.rename(ws_real)
    ws.symlink_to(victim)
    with pytest.raises(PermissionError, match="Root directory"):
        _sandbox_macos.wrap_seatbelt("/usr/bin/sandbox-exec", ("/bin/sh", "-c", "true"), (pin,))
    with pytest.raises(PermissionError, match="Root directory"):
        _sandbox_linux.wrap_bwrap("/usr/bin/bwrap", ("/bin/sh", "-c", "true"), (pin,))
    with pytest.raises(PermissionError, match="Root directory"):
        _sandbox_windows.mxc_request("echo ok", pin, (pin,))


async def test_run_local_shell_forwards_pinned_roots_and_preserves_subdir_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_local_shell verifies PinnedRoot directly and preserves cwd/writable_roots."""
    from on_core._internal.actions.tools.shell import _executor as _exec_mod
    from on_core._internal.primitives.confined_fs import pin_directory

    ws = tmp_path / "ws"
    ws_real = tmp_path / "ws.real"
    sub = ws / "sub"
    victim = tmp_path / "victim"
    sub.mkdir(parents=True)
    victim.mkdir()
    pin = pin_directory(ws)
    assert pin is not None

    seen: dict[str, object] = {}

    class _FakeProc:
        returncode = 0

        async def wait(self) -> int:
            return 0

    async def fake_create_subprocess_exec(*argv, **kwargs):
        seen["argv"] = argv
        seen["cwd"] = kwargs["cwd"]
        return _FakeProc()

    async def fake_wait_for_process(_proc, _timeout_s, spill_path=None):
        return _exec_mod.ShellResult(output="ok", exit_code=0)

    def fake_wrap(argv, writable_dirs):
        seen["writable_dirs"] = tuple(writable_dirs)
        return argv

    monkeypatch.setattr(_exec_mod.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr(_exec_mod, "_wait_for_process", fake_wait_for_process)
    monkeypatch.setattr(_exec_mod, "wrap_command", fake_wrap)
    monkeypatch.setattr(_exec_mod, "wrap_windows_shell", lambda cmd, cwd, roots: ((cmd,), {}))

    if sys.platform != "win32":
        # Subdirectory cwd with pinned writable_root keeps cwd intact and forwards PinnedRoot.
        res = await _exec_mod.run_local_shell(
            "pwd",
            cwd=sub,
            timeout_s=5.0,
            writable_roots=(pin,),
        )
        assert res.exit_code == 0
        assert seen["cwd"] == sub
        assert seen["writable_dirs"] == (pin,)

        # Default writable_roots=(cwd,) forwards a PinnedRoot cwd cleanly.
        res_default = await _exec_mod.run_local_shell("pwd", cwd=pin, timeout_s=5.0)
        assert res_default.exit_code == 0
        assert seen["cwd"] == pin.path
        assert seen["writable_dirs"] == (pin,)

        # Explicit empty writable_roots=() is preserved and never widened to cwd.
        res_empty = await _exec_mod.run_local_shell(
            "pwd",
            cwd=pin,
            timeout_s=5.0,
            writable_roots=(),
        )
        assert res_empty.exit_code == 0
        assert seen["writable_dirs"] == ()

        # Swapped pin fails closed even when passed only in writable_roots (cwd=sub).
        ws.rename(ws_real)
        ws.symlink_to(victim)
        with pytest.raises(PermissionError, match="Root directory"):
            await _exec_mod.run_local_shell(
                "pwd",
                cwd=sub,
                timeout_s=5.0,
                writable_roots=(pin,),
            )

