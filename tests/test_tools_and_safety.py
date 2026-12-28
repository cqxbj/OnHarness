"""Tests for built-in tools, line endings, shell executor, and web SSRF guards."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import httpx
import pytest

from on_core import Engine
from on_core._internal.actions.tools.files._line_endings import detect_uniform_file_newline
from on_core._internal.actions.tools.files.edit import edit_file, write_file
from on_core._internal.actions.tools.files.grep import (
    GREP_MAX_LIMIT,
    GREP_TOOL,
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


async def test_shell_executor_runs_command_and_times_out(tmp_path: Path) -> None:
    res = await run_local_shell("echo hello-harness", tmp_path, timeout_s=5)
    assert "hello-harness" in res.output
    assert res.exit_code == 0

    timed_out = await run_local_shell("sleep 5", tmp_path, timeout_s=1)
    assert timed_out.exit_code is None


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
    monkeypatch.setattr(_executor, "wrap_windows_shell", lambda *_args: None)
    monkeypatch.setattr(_executor.asyncio, "create_subprocess_exec", fake_spawn)
    monkeypatch.setattr(_executor.asyncio, "create_subprocess_shell", fake_spawn)
    monkeypatch.setattr(_executor, "_wait_for_process", fake_wait)

    result = await _executor.run_local_shell("echo hi", tmp_path, timeout_s=5)

    assert result.exit_code == 0
    assert spawned
    for kwargs in spawned:
        assert kwargs["stdin"] is asyncio.subprocess.DEVNULL


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX pipe stdin semantics")
async def test_shell_executor_stdin_does_not_inherit_harness_fd0(tmp_path: Path) -> None:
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


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX background pipe semantics")
async def test_shell_executor_drains_surviving_background_writer_without_deadlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #22: post-exit drain detaches in discard mode so writers never block or leak fds."""
    from on_core._internal.actions.tools.shell import _executor

    monkeypatch.setattr(_executor, "_EXIT_DRAIN_GRACE_S", 0.2)
    # Bypass Linux bwrap (--unshare-pid / --die-with-parent), which kills the
    # entire namespace when bash exits before a surviving writer can run.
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

    # Wait for the surviving writer to finish writing past pipe capacity and exit.
    for _ in range(50):
        if marker.exists() and not _executor._BACKGROUND_DRAIN_TASKS:
            break
        await asyncio.sleep(0.05)
    assert marker.read_text(encoding="utf-8") == "ok"
    assert not _executor._BACKGROUND_DRAIN_TASKS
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
    ],
)
def test_web_fetch_public_address_classification(ip: str, expected: bool) -> None:
    assert _is_public_address(ip) is expected


async def test_web_fetch_blocks_dns_resolving_to_private_host() -> None:
    async def private_resolver(_host: str, _port: int) -> list[str]:
        return ["127.0.0.1"]

    parts = _validate_url("https://public.example/page")
    with pytest.raises(ValueError):
        await _assert_public_host(parts, private_resolver)


async def test_web_fetch_revalidates_redirects_and_refuses_downgrade() -> None:
    async def resolver(host: str, _port: int) -> list[str]:
        if host == "internal.example":
            return ["10.0.0.9"]
        return ["93.184.216.34"]

    def handler_private(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://internal.example/secret"})

    with pytest.raises(ValueError, match="private/reserved"):
        await fetch_page(
            "https://public.example/start",
            transport=httpx.MockTransport(handler_private),
            resolver=resolver,
        )

    def handler_downgrade(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "http://public.example/insecure"})

    with pytest.raises(ValueError, match="downgrade"):
        await fetch_page(
            "https://public.example/start",
            transport=httpx.MockTransport(handler_downgrade),
            resolver=resolver,
        )

    def handler_loop(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://public.example/loop"})

    with pytest.raises(RuntimeError, match=f"more than {MAX_REDIRECTS}"):
        await fetch_page(
            "https://public.example/start",
            transport=httpx.MockTransport(handler_loop),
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

    class TrackedStream(httpx.AsyncByteStream):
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

    def handler(request: httpx.Request) -> httpx.Response:
        key = str(request.url)
        closed_flags[key] = False
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            stream=TrackedStream(key, b"<html><body><p>hello</p></body></html>"),
        )

    transport = httpx.MockTransport(handler)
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
        edit_file(str(target), "missing", "baz")
    with pytest.raises(ValueError):
        edit_file(str(target), "foo", "baz")
    edit_file(str(target), "foo", "baz", replaceAll=True)
    assert target.read_text(encoding="utf-8") == "baz bar baz\n"


def test_edit_and_write_preserve_mixed_eol_and_bare_cr(tmp_path: Path) -> None:
    # Issue #29 reproducer: single-line edit must leave untouched EOLs alone.
    mixed = tmp_path / "mixed.sh"
    mixed.write_bytes(b"#!/bin/sh\necho one\necho two\r\necho three\n")
    edit_file(str(mixed), "two", "TWO")
    assert mixed.read_bytes() == b"#!/bin/sh\necho one\necho TWO\r\necho three\n"

    # Multi-line LF fallback matches a CRLF span without rewriting untouched LF lines.
    edit_file(str(mixed), "echo TWO\necho three", "echo 2\necho 3")
    assert mixed.read_bytes() == b"#!/bin/sh\necho one\necho 2\r\necho 3\n"

    # Literal CR inside a line is neither converted nor treated as a line break.
    with_cr = tmp_path / "progress.txt"
    with_cr.write_bytes(b"a\rb\nkeep\r\n")
    edit_file(str(with_cr), "keep", "KEEP")
    assert with_cr.read_bytes() == b"a\rb\nKEEP\r\n"
    with pytest.raises(ValueError, match="Could not find oldString"):
        edit_file(str(with_cr), "a\nb", "x")

    # Explicit EOL fix works instead of being rejected as a no-op.
    eol_fix = tmp_path / "fix.txt"
    eol_fix.write_bytes(b"a\r\nb\r\n")
    edit_file(str(eol_fix), "a\r\nb", "a\nb")
    assert eol_fix.read_bytes() == b"a\nb\r\n"

    # Pure CRLF file edited with LF multi-line content keeps CRLF for the span.
    crlf = tmp_path / "win.txt"
    crlf.write_bytes(b"one\r\ntwo\r\nthree\r\n")
    with pytest.raises(ValueError, match="No changes to apply"):
        edit_file(str(crlf), "one\ntwo", "one\r\ntwo")
    edit_file(str(crlf), "one\ntwo", "ONE\nTWO")
    assert crlf.read_bytes() == b"ONE\r\nTWO\r\nthree\r\n"

    # write does not force CRLF when overwriting mixed-EOL files or when CR is explicit.
    write_file(str(mixed), "x\ny\nz\n")
    assert mixed.read_bytes() == b"x\ny\nz\n"
    write_file(str(crlf), "x\ny\nz\n")
    assert crlf.read_bytes() == b"x\r\ny\r\nz\r\n"
    write_file(str(crlf), "x\ny\r\nz\n")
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
        write_file(str(fifo), "hello")
    with pytest.raises(ValueError, match="not a regular file"):
        write_file(str(fifo_link), "hello")

    # write through a symlink to a regular file still works.
    write_file(str(regular_link), "updated\n")
    assert regular.read_text(encoding="utf-8") == "updated\n"


def test_grep_clamps_limit_to_max_limit(tmp_path: Path) -> None:
    limit_schema = GREP_TOOL.parameters["properties"]["limit"]
    assert limit_schema["maximum"] == GREP_MAX_LIMIT
    assert f"max {GREP_MAX_LIMIT}" in limit_schema["description"]

    target = tmp_path / "many.txt"
    target.write_text("needle\n" * (GREP_MAX_LIMIT + 5), encoding="utf-8")

    out = grep_files("needle", str(target), limit=1_000_000_000)
    assert out.startswith(f"Found {GREP_MAX_LIMIT} matches\n")
    assert f"showing first {GREP_MAX_LIMIT} results" in out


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

    from on_core._internal.actions.tools import PRIMARY_TOOLS, SUBAGENT_TOOLS

    for tool in (*PRIMARY_TOOLS, *SUBAGENT_TOOLS):
        assert tool.func is not None, tool.name
        assert inspect.iscoroutinefunction(tool.func), tool.name
