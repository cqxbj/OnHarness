"""Tests for built-in tools, line endings, shell executor, and web SSRF guards."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from pathlib import Path
from unittest.mock import Mock

import httpx2
import pytest

from on_core import Engine
from on_core._internal.actions.tools.files._line_endings import detect_uniform_file_newline
from on_core._internal.actions.tools.files.edit import edit_file, write_file
from on_core._internal.actions.tools.files.grep import (
    _MAX_EXPANDED_INCLUDE_CHARS,
    _MAX_EXPANDED_INCLUDE_PATTERNS,
    GREP_MAX_LIMIT,
    GREP_TOOL,
    _expand_braces,
    grep_files,
)
from on_core._internal.actions.tools.shell._executor import run_local_shell
from on_core._internal.actions.tools.web._fetch import (
    MAX_REDIRECTS,
    _assert_public_host,
    _is_public_address,
    _validate_url,
    fetch_page,
)
from on_core._internal.loop.tool_dispatch import call_tool_function
from on_core._internal.primitives import shell_env
from on_core._internal.state.constants import MAX_OUTPUT_CHARS


async def test_file_tools_round_trip_and_preserve_crlf(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    async with Engine() as engine:
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        view = runtime.tool_view()

        await call_tool_function(
            runtime.tools,
            "write",
            {"path": str(ws / "sample.txt"), "content": "one\r\ntwo\r\nthree\r\n"},
            view=view,
            call_id="w1",
            outputs_dir=runtime.outputs_dir,
        )
        read_out = await call_tool_function(
            runtime.tools,
            "read",
            {"path": str(ws / "sample.txt")},
            view=view,
            call_id="r1",
            outputs_dir=runtime.outputs_dir,
        )
        assert "one" in read_out and "two" in read_out

        await call_tool_function(
            runtime.tools,
            "edit",
            {"path": str(ws / "sample.txt"), "oldString": "two", "newString": "TWO"},
            view=view,
            call_id="e1",
            outputs_dir=runtime.outputs_dir,
        )
        raw = (ws / "sample.txt").read_bytes()
        assert raw == b"one\r\nTWO\r\nthree\r\n"

        glob_out = await call_tool_function(
            runtime.tools,
            "glob",
            {"pattern": "*.txt", "path": str(ws)},
            view=view,
            call_id="g1",
            outputs_dir=runtime.outputs_dir,
        )
        assert "sample.txt" in glob_out

        grep_out = await call_tool_function(
            runtime.tools,
            "grep",
            {"pattern": "TWO", "path": str(ws)},
            view=view,
            call_id="gr1",
            outputs_dir=runtime.outputs_dir,
        )
        assert "TWO" in grep_out
        await session.close()


async def test_tools_own_path_validation_and_write_containment(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    async with Engine() as engine:
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        view = runtime.tool_view()
        try:
            out = await call_tool_function(
                runtime.tools,
                "write",
                {"path": str(outside), "content": "nope"},
                view=view,
                call_id="w-out",
                outputs_dir=runtime.outputs_dir,
            )
            assert out.startswith("Error:")
            assert not outside.exists()

            rel = await call_tool_function(
                runtime.tools,
                "read",
                {"path": "relative.txt"},
                view=view,
                call_id="r-rel",
                outputs_dir=runtime.outputs_dir,
            )
            assert rel.startswith("Error:") and "absolute" in rel

            nul = await call_tool_function(
                runtime.tools,
                "read",
                {"path": f"{ws / 'a.txt'}\x00"},
                view=view,
                call_id="r-nul",
                outputs_dir=runtime.outputs_dir,
            )
            assert nul.startswith("Error:") and "null" in nul
        finally:
            await session.close()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows skips the login-shell probe")
async def test_shell_environment_isolates_waiter_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    calls = 0

    def probe(_base: dict[str, str]) -> dict[str, str]:
        nonlocal calls
        calls += 1
        loop.call_soon_threadsafe(started.set)
        if not release.wait(timeout=5):
            raise TimeoutError("probe was not released")
        return {"PATH": "/fake/bin"}

    monkeypatch.setattr(shell_env, "_read_login_environment", probe)
    monkeypatch.setattr(shell_env, "_environment_task", None)
    monkeypatch.setenv("ON_HARNESS_SHELL_ENV", "on")

    first = asyncio.create_task(shell_env.shell_environment())
    second = asyncio.create_task(shell_env.shell_environment())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    finally:
        release.set()

    result = await second
    assert result == {"PATH": "/fake/bin"}
    result.clear()
    assert await shell_env.shell_environment() == {"PATH": "/fake/bin"}
    assert calls == 1


@pytest.mark.skipif(sys.platform == "win32", reason="Windows skips the login-shell probe")
@pytest.mark.parametrize("failure", [asyncio.CancelledError, RuntimeError])
async def test_shell_environment_retries_after_probe_failure(
    monkeypatch: pytest.MonkeyPatch, failure: type[BaseException]
) -> None:
    probe = Mock(side_effect=[failure, {"PATH": "/retry/bin"}])
    monkeypatch.setattr(shell_env, "_read_login_environment", probe)
    monkeypatch.setattr(shell_env, "_environment_task", None)
    monkeypatch.setenv("ON_HARNESS_SHELL_ENV", "on")

    if failure is asyncio.CancelledError:
        with pytest.raises(asyncio.CancelledError):
            await shell_env.shell_environment()
    else:
        assert await shell_env.shell_environment() == dict(os.environ)

    assert await shell_env.shell_environment() == {"PATH": "/retry/bin"}


def _allow_executor_without_host_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    """In unit tests for _executor behavior, bypass wrapping only if host has no sandbox."""
    from on_core._internal.actions.tools.shell import _executor
    from on_core._internal.primitives import sandbox as _sandbox

    if _sandbox.sandbox_status().enabled:
        return
    if sys.platform == "win32":
        comspec = os.environ.get("COMSPEC") or r"C:\Windows\System32\cmd.exe"
        monkeypatch.setattr(
            _executor,
            "wrap_windows_shell",
            lambda cmd, _cwd, _roots: ((comspec, "/d", "/s", "/c", cmd), {}),
        )
    else:
        monkeypatch.setattr(_executor, "wrap_command", lambda argv, _roots: tuple(argv))


async def test_shell_executor_runs_command_and_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _allow_executor_without_host_sandbox(monkeypatch)
    res = await run_local_shell("echo hello-harness", tmp_path, timeout_s=5)
    assert "hello-harness" in res.output
    assert res.exit_code == 0

    timed_out = await run_local_shell("sleep 5", tmp_path, timeout_s=1)
    assert timed_out.exit_code is None


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX process groups")
async def test_shell_executor_unlimited_timeout_runs_until_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _allow_executor_without_host_sandbox(monkeypatch)
    task = asyncio.create_task(
        run_local_shell(
            f"{sys.executable} -c 'import time; time.sleep(30)'",
            tmp_path,
            timeout_s=None,
        )
    )
    await asyncio.sleep(0.2)
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_shell_executor_spawns_with_devnull_stdin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from on_core._internal.actions.tools.shell import _executor

    spawned: list[dict[str, object]] = []

    async def fake_env() -> dict[str, str]:
        return {"PATH": os.environ.get("PATH", "")}

    async def fake_spawn(*_args: object, **kwargs: object) -> object:
        spawned.append(kwargs)
        return object()

    async def fake_wait(
        _proc: object, _timeout_s: float, *, spill_path: Path | None = None
    ) -> _executor.ShellResult:
        return _executor.ShellResult(output="ok", exit_code=0)

    monkeypatch.setattr(_executor, "shell_environment", fake_env)
    monkeypatch.setattr(_executor, "wrap_command", lambda argv, _roots: tuple(argv))
    monkeypatch.setattr(
        _executor,
        "wrap_windows_shell",
        lambda cmd, _cwd, _roots: (("cmd.exe", "/d", "/s", "/c", cmd), {}),
    )
    monkeypatch.setattr(_executor.asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(_executor, "_wait_for_process", fake_wait)

    result = await _executor.run_local_shell("echo hi", tmp_path, timeout_s=5)

    assert result.exit_code == 0
    assert spawned
    for kwargs in spawned:
        assert kwargs["stdin"] is asyncio.subprocess.DEVNULL


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX pipe stdin semantics")
async def test_shell_executor_stdin_does_not_inherit_harness_fd0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _allow_executor_without_host_sandbox(monkeypatch)
    # Point the harness's fd 0 at an open pipe (writer stays open). A child
    # that inherits fd 0 blocks in read(2); stdin=DEVNULL gets immediate EOF.
    read_fd, write_fd = os.pipe()
    saved_stdin = os.dup(0)
    try:
        os.dup2(read_fd, 0)
        result = await run_local_shell("cat", tmp_path, timeout_s=3)
    finally:
        os.dup2(saved_stdin, 0)
        os.close(saved_stdin)
        os.close(read_fd)
        os.close(write_fd)

    assert result.timed_out is False
    assert result.exit_code == 0
    assert result.output == ""


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX background process groups")
async def test_shell_executor_kills_leftover_background_child_on_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A normal shell call cleans up background children when it returns."""
    from on_core._internal.actions.tools.shell import _executor

    monkeypatch.setattr(_executor, "_EXIT_DRAIN_GRACE_S", 0.2)
    monkeypatch.setattr(_executor, "wrap_command", lambda argv, _roots: tuple(argv))
    marker = tmp_path / "done.txt"
    writer = tmp_path / "writer.py"
    writer.write_text(
        "import sys, time\n"
        "time.sleep(0.5)\n"
        "sys.stdout.write('x' * 400_000)\n"
        "sys.stdout.flush()\n"
        f"open({str(marker)!r}, 'w', encoding='utf-8').write('ok')\n",
        encoding="utf-8",
    )
    before_fds = len(os.listdir("/dev/fd")) if Path("/dev/fd").is_dir() else None
    result = await run_local_shell(
        f"{sys.executable} {writer} & echo started",
        tmp_path,
        timeout_s=5,
    )
    assert result.timed_out is False
    assert result.exit_code == 0
    assert result.output == "started\n"
    assert not _executor._BACKGROUND_DRAIN_TASKS

    # The writer must be killed with the call's process group, not run on.
    await asyncio.sleep(0.7)
    assert not marker.exists()
    if before_fds is not None:
        assert len(os.listdir("/dev/fd")) == before_fds


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/a",
        "http://",
    ],
)
def test_web_fetch_rejects_non_http_urls(bad_url: str) -> None:
    with pytest.raises(ValueError):
        _validate_url(bad_url)


@pytest.mark.parametrize(
    ("ip", "expected"),
    [
        ("127.0.0.1", False),
        ("10.0.0.5", False),
        ("192.168.1.10", False),
        ("169.254.169.254", False),
        ("::1", False),
        ("93.184.216.34", True),
        ("2606:4700::1111", True),
        # IPv4 embedded in IPv6 is judged by the IPv4 target.
        ("::ffff:127.0.0.1", False),
        ("::ffff:93.184.216.34", True),
        ("::ffff:0:127.0.0.1", False),
        ("::127.0.0.1", False),
        ("64:ff9b::127.0.0.1", False),
        ("64:ff9b::10.0.0.1", False),
        ("64:ff9b::169.254.169.254", False),
        ("64:ff9b::93.184.216.34", True),
        # Local-use NAT64, 6to4, and Teredo are never public.
        ("64:ff9b:1::93.184.216.34", False),
        ("2002:7f00:1::1", False),
        ("2001:0:7f00:1::1", False),
    ],
)
def test_web_fetch_public_address_classification(ip: str, expected: bool) -> None:
    assert _is_public_address(ip) is expected


@pytest.mark.parametrize("address", ["127.0.0.1", "64:ff9b::a9fe:a9fe"])
async def test_web_fetch_blocks_dns_resolving_to_private_host(address: str) -> None:
    async def private_resolver(_host: str, _port: int) -> list[str]:
        return [address]

    parts = _validate_url("https://public.example/page")
    with pytest.raises(ValueError):
        await _assert_public_host(parts, private_resolver)


async def test_web_fetch_revalidates_redirects_and_refuses_downgrade() -> None:
    async def resolver(host: str, _port: int) -> list[str]:
        if host == "internal.example":
            return ["10.0.0.9"]
        return ["93.184.216.34"]

    def handler_private(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(302, headers={"location": "https://internal.example/secret"})

    with pytest.raises(ValueError, match="private/reserved"):
        await fetch_page(
            "https://public.example/start",
            transport=httpx2.MockTransport(handler_private),
            resolver=resolver,
        )

    def handler_downgrade(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(302, headers={"location": "http://public.example/insecure"})

    with pytest.raises(ValueError, match="downgrade"):
        await fetch_page(
            "https://public.example/start",
            transport=httpx2.MockTransport(handler_downgrade),
            resolver=resolver,
        )

    def handler_loop(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(302, headers={"location": "https://public.example/loop"})

    with pytest.raises(RuntimeError, match=f"more than {MAX_REDIRECTS}"):
        await fetch_page(
            "https://public.example/start",
            transport=httpx2.MockTransport(handler_loop),
            resolver=resolver,
        )


async def test_web_fetch_renders_html_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import threading
    import time

    from on_core._internal.actions.tools.web import _fetch as fetch_mod

    loop_thread = threading.get_ident()
    render_threads: list[int] = []
    closed_before_render: list[bool] = []
    closed_flags: dict[str, bool] = {}

    class TrackedStream(httpx2.AsyncByteStream):
        def __init__(self, key: str, body: bytes) -> None:
            self._key = key
            self._body = body

        async def __aiter__(self):
            yield self._body

        async def aclose(self) -> None:
            closed_flags[self._key] = True

    def fake_extract(html: str, url: str) -> str:
        render_threads.append(threading.get_ident())
        closed_before_render.append(closed_flags.get(url, False))
        time.sleep(0.15)
        return f"md:{url}:{len(html)}"

    monkeypatch.setattr(fetch_mod, "html_to_markdown", fake_extract)

    async def resolver(_host: str, _port: int) -> list[str]:
        return ["93.184.216.34"]

    def handler(request: httpx2.Request) -> httpx2.Response:
        key = str(request.url)
        closed_flags[key] = False
        return httpx2.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            stream=TrackedStream(key, b"<html><body><p>hello</p></body></html>"),
        )

    transport = httpx2.MockTransport(handler)
    ticks = 0
    done = False

    async def ticker() -> None:
        nonlocal ticks
        while not done:
            await asyncio.sleep(0.01)
            ticks += 1

    tick_task = asyncio.create_task(ticker())
    try:
        r1, r2 = await asyncio.gather(
            fetch_page("https://public.example/a", transport=transport, resolver=resolver),
            fetch_page("https://public.example/b", transport=transport, resolver=resolver),
        )
    finally:
        done = True
        await tick_task

    assert r1.text.startswith("md:https://public.example/a:")
    assert r2.text.startswith("md:https://public.example/b:")
    assert len(render_threads) == 2
    assert all(tid != loop_thread for tid in render_threads)
    assert closed_before_render == [True, True]
    assert ticks >= 5


def test_edit_file_rejects_missing_and_ambiguous_matches(tmp_path: Path) -> None:
    target = tmp_path / "dup.txt"
    target.write_text("foo bar foo\n", encoding="utf-8")

    with pytest.raises(ValueError):
        edit_file(str(target), "missing", "baz", workspace=tmp_path)
    with pytest.raises(ValueError):
        edit_file(str(target), "foo", "baz", workspace=tmp_path)
    edit_file(str(target), "foo", "baz", replaceAll=True, workspace=tmp_path)
    assert target.read_text(encoding="utf-8") == "baz bar baz\n"


def test_edit_and_write_preserve_mixed_eol_and_bare_cr(tmp_path: Path) -> None:
    # Issue #29 reproducer: single-line edit must leave untouched EOLs alone.
    mixed = tmp_path / "mixed.sh"
    mixed.write_bytes(b"#!/bin/sh\necho one\necho two\r\necho three\n")
    edit_file(str(mixed), "two", "TWO", workspace=tmp_path)
    assert mixed.read_bytes() == b"#!/bin/sh\necho one\necho TWO\r\necho three\n"

    # Multi-line LF fallback matches a CRLF span without rewriting untouched LF lines.
    edit_file(str(mixed), "echo TWO\necho three", "echo 2\necho 3", workspace=tmp_path)
    assert mixed.read_bytes() == b"#!/bin/sh\necho one\necho 2\r\necho 3\n"

    # Literal CR inside a line is neither converted nor treated as a line break.
    with_cr = tmp_path / "progress.txt"
    with_cr.write_bytes(b"a\rb\nkeep\r\n")
    edit_file(str(with_cr), "keep", "KEEP", workspace=tmp_path)
    assert with_cr.read_bytes() == b"a\rb\nKEEP\r\n"
    with pytest.raises(ValueError, match="Could not find oldString"):
        edit_file(str(with_cr), "a\nb", "x", workspace=tmp_path)

    # Explicit EOL fix works instead of being rejected as a no-op.
    eol_fix = tmp_path / "fix.txt"
    eol_fix.write_bytes(b"a\r\nb\r\n")
    edit_file(str(eol_fix), "a\r\nb", "a\nb", workspace=tmp_path)
    assert eol_fix.read_bytes() == b"a\nb\r\n"

    # Pure CRLF file edited with LF multi-line content keeps CRLF for the span.
    crlf = tmp_path / "win.txt"
    crlf.write_bytes(b"one\r\ntwo\r\nthree\r\n")
    with pytest.raises(ValueError, match="No changes to apply"):
        edit_file(str(crlf), "one\ntwo", "one\r\ntwo", workspace=tmp_path)
    edit_file(str(crlf), "one\ntwo", "ONE\nTWO", workspace=tmp_path)
    assert crlf.read_bytes() == b"ONE\r\nTWO\r\nthree\r\n"

    # write does not force CRLF when overwriting mixed-EOL files or when CR is explicit.
    write_file(str(mixed), "x\ny\nz\n", workspace=tmp_path)
    assert mixed.read_bytes() == b"x\ny\nz\n"
    write_file(str(crlf), "x\ny\nz\n", workspace=tmp_path)
    assert crlf.read_bytes() == b"x\r\ny\r\nz\r\n"
    write_file(str(crlf), "x\ny\r\nz\n", workspace=tmp_path)
    assert crlf.read_bytes() == b"x\ny\r\nz\n"


def test_detect_uniform_file_newline_handles_chunk_boundaries(tmp_path: Path) -> None:
    split_crlf = tmp_path / "split_crlf.txt"
    split_crlf.write_bytes(b"a" * 65535 + b"\r\n" + b"b" * 10 + b"\r\n")
    assert detect_uniform_file_newline(split_crlf) == "\r\n"

    mixed_across_chunks = tmp_path / "mixed_chunks.txt"
    mixed_across_chunks.write_bytes(b"a" * 65535 + b"\r\n" + b"b" * 10 + b"\n")
    assert detect_uniform_file_newline(mixed_across_chunks) is None

    bare_cr_boundary = tmp_path / "bare_cr_boundary.txt"
    bare_cr_boundary.write_bytes(b"a" * 65535 + b"\rb\n")
    assert detect_uniform_file_newline(bare_cr_boundary) is None

    trailing_bare_cr = tmp_path / "trailing_cr.txt"
    trailing_bare_cr.write_bytes(b"a\r\nb\r")
    assert detect_uniform_file_newline(trailing_bare_cr) is None

    no_newlines = tmp_path / "single.txt"
    no_newlines.write_bytes(b"hello")
    assert detect_uniform_file_newline(no_newlines) is None


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX FIFO semantics")
def test_grep_and_write_do_not_block_on_fifo_or_non_regular_files(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    fifo_link = tmp_path / "pipe_link"
    fifo_link.symlink_to(fifo)
    broken = tmp_path / "broken_link"
    broken.symlink_to(tmp_path / "missing_target")

    regular = tmp_path / "a.txt"
    regular.write_text("needle line\n", encoding="utf-8")
    regular_link = tmp_path / "a_link.txt"
    regular_link.symlink_to(regular)

    # grep skips FIFOs, FIFO symlinks, and broken symlinks when walking a directory.
    out = grep_files("needle", str(tmp_path))
    assert "a.txt" in out
    assert "needle line" in out

    # grep rejects explicit non-regular targets instead of hanging or lying.
    with pytest.raises(ValueError, match="not a regular file"):
        grep_files("needle", str(fifo))
    with pytest.raises(ValueError, match="not a regular file"):
        grep_files("needle", str(fifo_link))

    # write rejects existing FIFOs and symlinks to FIFOs without blocking.
    with pytest.raises(ValueError, match="not a regular file"):
        write_file(str(fifo), "hello", workspace=tmp_path)
    with pytest.raises(ValueError, match="not a regular file"):
        write_file(str(fifo_link), "hello", workspace=tmp_path)

    # write through a symlink to a regular file still works.
    write_file(str(regular_link), "updated\n", workspace=tmp_path)
    assert regular.read_text(encoding="utf-8") == "updated\n"

    # edit also rejects FIFOs without blocking.
    with pytest.raises(ValueError, match="not a regular file"):
        edit_file(str(fifo), "a", "b", workspace=tmp_path)
    with pytest.raises(ValueError, match="not a regular file"):
        edit_file(str(fifo), "a", "b", workspace=tmp_path)


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlink / dir_fd semantics")
async def test_write_and_edit_block_symlink_escape_and_toctou_swaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #157: write/edit confine opens with dir_fd + O_NOFOLLOW inside workspace."""
    from on_core._internal.actions.tools.files import edit as edit_mod
    from on_core._internal.primitives import confined_fs as confined_mod

    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("SAFE\n", encoding="utf-8")

    # 1. Direct outside paths and symlinks pointing outside workspace are rejected.
    with pytest.raises(PermissionError, match="outside root"):
        write_file(str(secret), "PWNED\n", workspace=ws)
    with pytest.raises(PermissionError, match="outside root"):
        edit_file(str(secret), "SAFE", "PWNED", workspace=ws)

    leaf_escape = ws / "leaf_escape.txt"
    leaf_escape.symlink_to(secret)
    with pytest.raises(PermissionError, match="outside root"):
        write_file(str(leaf_escape), "PWNED\n", workspace=ws)
    with pytest.raises(PermissionError, match="outside root"):
        edit_file(str(leaf_escape), "SAFE", "PWNED", workspace=ws)

    broken_escape = ws / "broken_escape.txt"
    broken_escape.symlink_to(outside / "created.txt")
    with pytest.raises(PermissionError, match="outside root"):
        write_file(str(broken_escape), "PWNED\n", workspace=ws)
    assert not (outside / "created.txt").exists()

    dir_escape = ws / "dir_escape"
    dir_escape.symlink_to(outside)
    with pytest.raises(PermissionError, match="outside root"):
        write_file(str(dir_escape / "new.txt"), "PWNED\n", workspace=ws)
    assert not (outside / "new.txt").exists()

    # 2. Simulated leaf TOCTOU swap right after _resolve_confined_relative passes:
    #    O_NOFOLLOW rejects the swapped symlink atomically without touching secret.
    race_file = ws / "race.txt"
    race_file.write_text("SAFE\n", encoding="utf-8")
    orig_resolve = confined_mod._resolve_confined_relative

    def swap_leaf_after_resolve(target: Path, workspace: Path, **kwargs):
        root, rel = orig_resolve(target, workspace, **kwargs)
        if target == race_file:
            race_file.unlink()
            race_file.symlink_to(secret)
        return root, rel

    monkeypatch.setattr(confined_mod, "_resolve_confined_relative", swap_leaf_after_resolve)
    with pytest.raises(PermissionError, match="symlink"):
        write_file(str(race_file), "PWNED\n", workspace=ws)
    assert secret.read_text(encoding="utf-8") == "SAFE\n"

    race_file.unlink()
    race_file.write_text("SAFE\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="symlink"):
        edit_file(str(race_file), "SAFE", "PWNED", workspace=ws)
    assert secret.read_text(encoding="utf-8") == "SAFE\n"

    # 3. Simulated parent-directory TOCTOU swap right after _resolve_confined_relative:
    #    O_DIRECTORY | O_NOFOLLOW rejects the swapped directory symlink.
    sub_dir = ws / "sub"
    sub_dir.mkdir()
    sub_target = sub_dir / "secret.txt"
    sub_target.write_text("SAFE\n", encoding="utf-8")

    def swap_parent_after_resolve(target: Path, workspace: Path, **kwargs):
        root, rel = orig_resolve(target, workspace, **kwargs)
        if target == sub_target:
            sub_target.unlink()
            sub_dir.rmdir()
            sub_dir.symlink_to(outside)
        return root, rel

    monkeypatch.setattr(confined_mod, "_resolve_confined_relative", swap_parent_after_resolve)
    with pytest.raises(PermissionError, match="symlink"):
        write_file(str(sub_target), "PWNED\n", workspace=ws)
    assert secret.read_text(encoding="utf-8") == "SAFE\n"

    sub_dir.unlink()
    sub_dir.mkdir()
    sub_target.write_text("SAFE\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="symlink"):
        edit_file(str(sub_target), "SAFE", "PWNED", workspace=ws)
    assert secret.read_text(encoding="utf-8") == "SAFE\n"

    # 4. Simulated late TOCTOU swap between EOL probe and final write open.
    monkeypatch.setattr(confined_mod, "_resolve_confined_relative", orig_resolve)
    late_file = ws / "late.txt"
    late_file.write_bytes(b"a\r\nb\r\n")
    orig_probe = edit_mod._probe_existing

    def swap_after_probe(slot, *, need_eol: bool):
        res = orig_probe(slot, need_eol=need_eol)
        late_file.unlink()
        late_file.symlink_to(secret)
        return res

    monkeypatch.setattr(edit_mod, "_probe_existing", swap_after_probe)
    with pytest.raises(PermissionError, match="symlink"):
        write_file(str(late_file), "x\ny\n", workspace=ws)
    assert secret.read_text(encoding="utf-8") == "SAFE\n"
    monkeypatch.setattr(edit_mod, "_probe_existing", orig_probe)

    # 5. Legitimate in-workspace nested write, CRLF preservation, in-workspace symlink,
    #    workspace-root rejection, and write-only file overwrite all work cleanly.
    nested = ws / "nested" / "deep" / "doc.txt"
    assert "Created" in write_file(str(nested), "one\r\ntwo\r\n", workspace=ws)
    assert "Wrote" in write_file(str(nested), "alpha\nbeta\n", workspace=ws)
    assert nested.read_bytes() == b"alpha\r\nbeta\r\n"

    in_link = ws / "in_link.txt"
    in_link.symlink_to(nested)
    assert "Edited" in edit_file(str(in_link), "beta", "BETA", workspace=ws)
    assert nested.read_bytes() == b"alpha\r\nBETA\r\n"

    with pytest.raises(IsADirectoryError):
        write_file(str(ws), "x", workspace=ws)
    with pytest.raises(FileNotFoundError):
        edit_file(str(ws), "a", "b", workspace=ws)

    # 6. End-to-end tool dispatch passes view.workspace into WRITE_TOOL / EDIT_TOOL.
    async with Engine() as engine:
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        view = runtime.tool_view()
        err_w = await call_tool_function(
            runtime.tools,
            "write",
            {"path": str(leaf_escape), "content": "NOPE"},
            view=view,
            call_id="tw1",
            outputs_dir=runtime.outputs_dir,
        )
        err_e = await call_tool_function(
            runtime.tools,
            "edit",
            {"path": str(leaf_escape), "oldString": "SAFE", "newString": "NOPE"},
            view=view,
            call_id="te1",
            outputs_dir=runtime.outputs_dir,
        )
        assert "PermissionError" in err_w
        assert "PermissionError" in err_e
        assert secret.read_text(encoding="utf-8") == "SAFE\n"
        await session.close()


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX symlink / dir_fd semantics")
def test_write_and_edit_survive_live_concurrent_toctou_race_and_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #157: real multi-threaded symlink swap race + edge cases on POSIX & fallback."""
    import threading
    import time
    import types

    from on_core._internal.primitives import confined_fs as confined_mod

    ws = tmp_path / "proj"
    ws.mkdir()
    sibling = tmp_path / "proj2"
    sibling.mkdir()
    secret = sibling / "secret.txt"
    secret.write_text("UNTOUCHED\n", encoding="utf-8")

    # 1. Live concurrent leaf & parent symlink swap stress test (zero leaks, zero breaches).
    before_fds = len(os.listdir("/dev/fd")) if Path("/dev/fd").is_dir() else None
    race_target = ws / "race.txt"
    race_target.write_text("UNTOUCHED\n", encoding="utf-8")
    stop = threading.Event()

    def swap_leaf() -> None:
        tmp_link = ws / ".swap_link"
        tmp_reg = ws / ".swap_reg"
        while not stop.is_set():
            try:
                tmp_link.unlink(missing_ok=True)
                tmp_link.symlink_to(secret)
                os.replace(tmp_link, race_target)
                tmp_reg.write_text("UNTOUCHED\n", encoding="utf-8")
                os.replace(tmp_reg, race_target)
            except OSError:
                pass

    worker = threading.Thread(target=swap_leaf, daemon=True)
    worker.start()
    try:
        deadline = time.monotonic() + 0.35
        while time.monotonic() < deadline:
            try:
                write_file(str(race_target), "UNTOUCHED\n", workspace=ws)
            except (PermissionError, FileNotFoundError):
                pass
            try:
                edit_file(str(race_target), "UNTOUCHED", "MODIFIED", workspace=ws)
            except (PermissionError, FileNotFoundError, ValueError):
                pass
    finally:
        stop.set()
        worker.join(timeout=2.0)

    assert secret.read_text(encoding="utf-8") == "UNTOUCHED\n"
    after_fds = len(os.listdir("/dev/fd")) if Path("/dev/fd").is_dir() else None
    if before_fds is not None and after_fds is not None:
        assert before_fds == after_fds

    # 2. Edge cases across both POSIX dir_fd mode and Windows fallback mode.
    for use_dir_fd in (True, False):
        monkeypatch.setattr(confined_mod, "_SUPPORTS_DIR_FD_NOFOLLOW", use_dir_fd)

        # Sibling prefix collision (/proj vs /proj2) and .. traversal are blocked.
        with pytest.raises(PermissionError, match="outside root"):
            write_file(str(secret), "NO\n", workspace=ws)
        with pytest.raises(PermissionError, match="outside root"):
            write_file(str(ws / "a" / ".." / ".." / "proj2" / "secret.txt"), "NO\n", workspace=ws)

        # Circular symlinks fail closed.
        loop_a = ws / f"loop_a_{int(use_dir_fd)}"
        loop_b = ws / f"loop_b_{int(use_dir_fd)}"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        with pytest.raises(PermissionError):
            write_file(str(loop_a), "NO\n", workspace=ws)

        # Multi-chunk CRLF preservation across 64KB chunk boundary stays intact.
        big_crlf = ws / f"big_crlf_{int(use_dir_fd)}.txt"
        big_crlf.write_bytes(b"a" * 65535 + b"\r\n" + b"b" * 10 + b"\r\n")
        write_file(str(big_crlf), "one\ntwo\n", workspace=ws)
        assert big_crlf.read_bytes() == b"one\r\ntwo\r\n"

        # Regular file used as parent directory and subdir as file target fail cleanly.
        blocker = ws / f"blocker_{int(use_dir_fd)}"
        blocker.write_text("x", encoding="utf-8")
        with pytest.raises(NotADirectoryError):
            write_file(str(blocker / "child.txt"), "x", workspace=ws)
        with pytest.raises(FileNotFoundError):
            edit_file(str(blocker / "child.txt"), "a", "b", workspace=ws)

        sub = ws / f"subdir_{int(use_dir_fd)}"
        sub.mkdir()
        with pytest.raises(IsADirectoryError):
            write_file(str(sub), "x", workspace=ws)
        with pytest.raises(FileNotFoundError):
            edit_file(str(sub), "a", "b", workspace=ws)

        # Write-only existing regular file (0o200) can still be overwritten safely.
        wo = ws / f"wo_{int(use_dir_fd)}.txt"
        wo.write_text("old", encoding="utf-8")
        os.chmod(wo, 0o200)
        try:
            write_file(str(wo), "updated\n", workspace=ws)
            os.chmod(wo, 0o644)
            assert wo.read_text(encoding="utf-8") == "updated\n"
        finally:
            os.chmod(wo, 0o644)

    # 3. Simulated Windows NTFS reparse-point junction (S_ISDIR + FILE_ATTRIBUTE_REPARSE_POINT).
    monkeypatch.setattr(confined_mod, "_SUPPORTS_DIR_FD_NOFOLLOW", False)
    junc_dir = ws / "ntfs_junction"
    junc_dir.mkdir()
    orig_lstat = confined_mod.os.lstat

    def fake_lstat(p):
        st = orig_lstat(p)
        if Path(p) == junc_dir:
            return types.SimpleNamespace(st_mode=st.st_mode, st_file_attributes=0x0400)
        return st

    monkeypatch.setattr(confined_mod.os, "lstat", fake_lstat)
    with pytest.raises(PermissionError, match="symlink"):
        write_file(str(junc_dir / "x.txt"), "NO\n", workspace=ws)
    assert secret.read_text(encoding="utf-8") == "UNTOUCHED\n"


def test_grep_discards_matches_if_the_last_byte_is_nul(tmp_path: Path) -> None:
    target = tmp_path / "binary.dat"
    # The match fills the limit in the first chunk, before the NUL is read.
    target.write_bytes(b"needle\n" + b"x" * 70_000 + b"\x00")

    out = grep_files("needle", str(target), limit=1)
    assert out == "No matches found\n(Skipped 1 binary file.)"


def test_grep_binary_matches_do_not_consume_the_limit(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"needle first\n")
    (tmp_path / "b.bin").write_bytes(b"needle binary\n" + b"x" * 70_000 + b"\x00tail")
    (tmp_path / "c.txt").write_bytes(b"no match\n")
    (tmp_path / "d.txt").write_bytes(b"needle second\nneedle extra\n")
    (tmp_path / "e.bin").write_bytes(b"\x00")  # Should not be scanned after the limit.

    out = grep_files("needle", str(tmp_path), limit=2)
    assert "needle first" in out and "needle second" in out
    assert "needle binary" not in out and "needle extra" not in out
    assert "showing first 2 results" in out
    assert "(Skipped 1 binary file.)" in out


def test_grep_clamps_limit_to_max_limit(tmp_path: Path) -> None:
    limit_schema = GREP_TOOL.parameters["properties"]["limit"]
    assert limit_schema["maximum"] == GREP_MAX_LIMIT
    assert f"max {GREP_MAX_LIMIT}" in limit_schema["description"]

    target = tmp_path / "many.txt"
    target.write_text("needle\n" * (GREP_MAX_LIMIT + 5), encoding="utf-8")

    out = grep_files("needle", str(target), limit=1_000_000_000)
    assert out.startswith(f"Found {GREP_MAX_LIMIT} matches\n")
    assert f"showing first {GREP_MAX_LIMIT} results" in out


def test_grep_include_brace_expansion_is_bounded(tmp_path: Path) -> None:
    # Normal, multi-group, nested, and plain patterns keep exact behavior.
    assert _expand_braces("*.py") == ["*.py"]
    assert _expand_braces("*.{ts,tsx}") == ["*.ts", "*.tsx"]
    assert _expand_braces("{src,test}/*.{js,ts}") == [
        "src/*.js",
        "src/*.ts",
        "test/*.js",
        "test/*.ts",
    ]
    # Nested braces preserve existing innermost-first expansion behavior.
    assert _expand_braces("{a,{b,c}}") == ["a", "b", "a", "c"]

    # Exact pattern-count limit is allowed (2**8 == 256).
    assert len(_expand_braces("{a,b}" * 8)) == _MAX_EXPANDED_INCLUDE_PATTERNS

    # Pattern-count cap triggers even when total expanded chars stay small (2**9 == 512).
    with pytest.raises(ValueError, match="too many patterns"):
        _expand_braces("{a,b}" * 9)

    # Exponential group explosion fails cleanly before allocating millions of strings.
    bomb = "{a,b,c,d,e,f,g,h,i,j}" * 6
    with pytest.raises(ValueError, match="size limit"):
        _expand_braces(bomb)

    # Input length cap and expanded total-char cap both trigger independently.
    with pytest.raises(ValueError, match="too long"):
        _expand_braces("a" * (_MAX_EXPANDED_INCLUDE_CHARS + 1))

    wide_parts = ",".join(f"p{i}" for i in range(17))
    with pytest.raises(ValueError, match="size limit"):
        _expand_braces("x" * 1000 + "{" + wide_parts + "}")

    # End-to-end grep_files honors valid brace filters and rejects explosive ones.
    (tmp_path / "keep.py").write_text("needle\n", encoding="utf-8")
    (tmp_path / "keep.ts").write_text("needle\n", encoding="utf-8")
    (tmp_path / "skip.txt").write_text("needle\n", encoding="utf-8")
    out = grep_files("needle", str(tmp_path), include="*.{py,ts}")
    assert "keep.py" in out and "keep.ts" in out and "skip.txt" not in out
    with pytest.raises(ValueError, match="too many patterns|size limit"):
        grep_files("needle", str(tmp_path), include=bomb)


async def test_large_tool_output_spills_to_outputs_dir(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    big_file = ws / "big.txt"
    line = "x" * 100 + "\n"
    big_file.write_text(line * ((MAX_OUTPUT_CHARS // 80) + 50), encoding="utf-8")

    async with Engine() as engine:
        session = engine.create_session(ws)
        runtime = session._session_orchestrator
        out = await call_tool_function(
            runtime.tools,
            "read",
            {"path": str(big_file), "limit": 2000},
            view=runtime.tool_view(),
            call_id="big-1",
            outputs_dir=runtime.outputs_dir,
        )
        assert len(out) <= MAX_OUTPUT_CHARS + 2_000
        spilled = list(runtime.outputs_dir.glob("*")) if runtime.outputs_dir.exists() else []
        assert spilled or "truncated" in out.lower()
        await session.close()


def test_all_tool_functions_are_coroutines() -> None:
    import inspect

    from on_core._internal.actions.tools import PRIMARY_TOOLS

    for tool in PRIMARY_TOOLS:
        assert tool.func is not None, tool.name
        assert inspect.iscoroutinefunction(tool.func), tool.name


def test_edit_file_lone_surrogate_preserves_original_content(tmp_path: Path) -> None:
    """Issue #173: encoding happens before replacing, so bad surrogates keep original data."""
    target = tmp_path / "note.txt"
    target.write_text("original data\n", encoding="utf-8")

    with pytest.raises(UnicodeEncodeError):
        edit_file(str(target), "original", "bad\ud800", workspace=tmp_path)

    assert target.read_text(encoding="utf-8") == "original data\n"
    assert [p.name for p in tmp_path.iterdir()] == ["note.txt"]


def test_write_and_edit_preserve_permissions_and_cleanup_on_replace_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #173: atomic replace preserves file modes and cleans up temp files on error."""
    import stat

    from on_core._internal.primitives import confined_fs as confined_mod

    for use_dir_fd in (True, False):
        if use_dir_fd and sys.platform == "win32":
            continue
        with monkeypatch.context() as mp:
            mp.setattr(confined_mod, "_SUPPORTS_DIR_FD_NOFOLLOW", use_dir_fd)
            sub = tmp_path / f"mode_{int(use_dir_fd)}"
            sub.mkdir()
            target = sub / "run.sh"
            target.write_text("#!/bin/sh\necho old\n", encoding="utf-8")
            if os.name != "nt":
                os.chmod(target, 0o755)

            write_file(str(target), "#!/bin/sh\necho new\n", workspace=sub)
            assert target.read_text(encoding="utf-8") == "#!/bin/sh\necho new\n"
            if os.name != "nt":
                assert stat.S_IMODE(target.stat().st_mode) == 0o755

            edit_file(str(target), "new", "edited", workspace=sub)
            assert target.read_text(encoding="utf-8") == "#!/bin/sh\necho edited\n"
            if os.name != "nt":
                assert stat.S_IMODE(target.stat().st_mode) == 0o755

            def boom(*_args, **_kwargs) -> None:
                raise OSError("simulated replace failure")

            with monkeypatch.context() as mp_fail:
                mp_fail.setattr(os, "replace", boom)
                with pytest.raises(OSError, match="simulated replace failure"):
                    write_file(str(target), "broken", workspace=sub)
                with pytest.raises(OSError, match="simulated replace failure"):
                    edit_file(str(target), "edited", "broken", workspace=sub)

            assert target.read_text(encoding="utf-8") == "#!/bin/sh\necho edited\n"
            assert [p.name for p in sub.iterdir()] == ["run.sh"]


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX RLIMIT_FSIZE")
def test_write_and_edit_preserve_original_on_rlimit_fsize(tmp_path: Path) -> None:
    """Issue #173: EFBIG / disk-full mid-write leaves the existing file intact."""
    import subprocess

    target = tmp_path / "important.txt"
    target.write_text("ORIGINAL CONTENT\n", encoding="utf-8")
    script = (
        "import resource, sys\n"
        "from pathlib import Path\n"
        "from on_core._internal.actions.tools.files.edit import edit_file, write_file\n"
        "p = Path(sys.argv[1])\n"
        "ws = Path(sys.argv[2])\n"
        "soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE, (10, hard))\n"
        "for fn in (lambda: write_file(str(p), 'NEW' * 1000, workspace=ws),\n"
        "           lambda: edit_file(str(p), 'ORIGINAL', 'NEW' * 1000, workspace=ws)):\n"
        "    try:\n"
        "        fn()\n"
        "    except OSError:\n"
        "        pass\n"
        "    else:\n"
        "        raise AssertionError('expected OSError from RLIMIT_FSIZE')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    proc = subprocess.run(
        [sys.executable, "-c", script, str(target), str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert target.read_text(encoding="utf-8") == "ORIGINAL CONTENT\n"
    assert [p.name for p in tmp_path.iterdir()] == ["important.txt"]

    # Targets near the 255-byte single-segment limit must not hit ENAMETOOLONG.
    if sys.platform != "win32":
        long_dir = tmp_path / "long"
        long_dir.mkdir()
        long_target = long_dir / ("a" * 240 + ".txt")
        write_file(str(long_target), "ok\n", workspace=long_dir)
        edit_file(str(long_target), "ok", "done", workspace=long_dir)
        assert long_target.read_text(encoding="utf-8") == "done\n"


def test_grep_catastrophic_backtracking_times_out_within_bound(tmp_path: Path) -> None:
    """Issue #201: ReDoS patterns on long single-char lines abort within bounded time."""
    import time

    target = tmp_path / "redos.txt"
    target.write_text("a" * 100_000 + "!\n", encoding="utf-8")

    for pattern in ("(a|aa)+$", r"(a+)+\w*$"):
        t0 = time.monotonic()
        with pytest.raises(TimeoutError, match="Regex search timed out"):
            grep_files(pattern, str(target), line_timeout_s=0.1, search_timeout_s=5.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0, f"{pattern} took too long: {elapsed:.2f}s"

    # Nested quantifier pattern from the issue report also stays strictly bounded.
    t0 = time.monotonic()
    try:
        grep_files("(a+)+$", str(target), line_timeout_s=0.1, search_timeout_s=5.0)
    except TimeoutError:
        pass
    assert time.monotonic() - t0 < 2.0

    # Overall search budget fails fast even before per-line timeout expires.
    with pytest.raises(TimeoutError, match="Grep search timed out"):
        grep_files("(a|aa)+$", str(target), line_timeout_s=5.0, search_timeout_s=0.05)

    # literal=True uses linear substring search and never backtracks.
    literal_target = tmp_path / "literal.txt"
    literal_target.write_text("prefix (A|AA)+$ suffix\n", encoding="utf-8")
    out = grep_files("(a|aa)+$", str(literal_target), literal=True, caseSensitive=False)
    assert "Found 1 matches" in out
    assert "prefix (A|AA)+$ suffix" in out


async def test_grep_cancellation_interrupts_backtracking_worker_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #201: setting scan_cancel or cancelling run_grep stops a ReDoS worker promptly."""
    import threading
    import time

    from on_core._internal.actions.tools.files import grep as grep_mod

    target = tmp_path / "hang.txt"
    target.write_text("a" * 50 + "!\n", encoding="utf-8")

    # 1. Direct scan_cancel interrupts mid-backtrack within one line_timeout slice.
    cancel = threading.Event()
    result: list[str] = []
    errors: list[BaseException] = []

    def runner() -> None:
        try:
            result.append(
                grep_files(
                    "(a|aa)+$",
                    str(target),
                    scan_cancel=cancel,
                    line_timeout_s=0.15,
                    search_timeout_s=5.0,
                )
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    worker = threading.Thread(target=runner, daemon=True)
    t0 = time.monotonic()
    worker.start()
    time.sleep(0.03)
    cancel.set()
    worker.join(timeout=2.0)
    assert not worker.is_alive(), "grep worker thread hung after scan_cancel"
    assert not errors, f"unexpected error: {errors}"
    assert result == ["[Search stopped: cancellation requested]"]
    assert time.monotonic() - t0 < 2.0

    # 2. Async cancellation of run_grep sets scan_cancel and propagates CancelledError.
    monkeypatch.setattr(grep_mod, "GREP_LINE_TIMEOUT_S", 0.15)
    task = asyncio.create_task(grep_mod.run_grep("(a|aa)+$", str(target)))
    await asyncio.sleep(0.03)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

