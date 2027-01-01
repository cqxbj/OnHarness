"""Tests for LLM stream assembly, transient retry policy, and retired client draining."""

from __future__ import annotations

from types import SimpleNamespace

import httpx2
import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError

from on_core._internal.model import llm as _llm


def _chunk(
    *,
    content: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[object] | None = None,
    finish_reason: str | None = None,
    usage: object | None = None,
    no_choices: bool = False,
) -> SimpleNamespace:
    if no_choices:
        return SimpleNamespace(choices=[], usage=usage)
    delta = SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
        reasoning=None,
        tool_calls=tool_calls,
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


def _tool_delta(index: int, *, id: str | None = None, name: str | None = None, args: str = ""):
    fn = SimpleNamespace(name=name, arguments=args)
    return SimpleNamespace(index=index, id=id, function=fn)


async def _aiter(items):
    for item in items:
        yield item


async def test_consume_stream_assembles_fragments_reasoning_tools_and_usage() -> None:
    chunks = [
        _chunk(reasoning_content="think "),
        _chunk(reasoning_content="more"),
        _chunk(content="Hello "),
        _chunk(content="world"),
        _chunk(tool_calls=[_tool_delta(0, id="c1", name="read", args='{"pa')]),
        # Duplicate id/name from tolerant providers must not overwrite or duplicate.
        _chunk(tool_calls=[_tool_delta(0, id="c1", name="read", args='th": "a.txt"}')]),
        _chunk(finish_reason="tool_calls"),
        _chunk(
            no_choices=True,
            usage=SimpleNamespace(
                prompt_tokens=120,
                completion_tokens=30,
                prompt_tokens_details=SimpleNamespace(cached_tokens=80),
            ),
        ),
    ]

    text_seen: list[str] = []
    think_seen: list[str] = []
    stream_seen: list[tuple[str, str]] = []
    output_signals = 0

    def on_output() -> None:
        nonlocal output_signals
        output_signals += 1

    msg, usage, finish_reason = await _llm._consume_stream(
        _aiter(chunks),
        on_content=text_seen.append,
        on_thinking=think_seen.append,
        on_tool_stream=lambda n, a: stream_seen.append((n, a)),
        on_output=on_output,
    )

    assert "".join(text_seen) == "Hello world"
    assert "".join(think_seen) == "think more"
    assert msg["content"] == "Hello world"
    assert msg["reasoning_content"] == "think more"
    assert "finish_reason" not in msg  # must never be replayed on assistant messages
    assert finish_reason == "tool_calls"
    assert msg["tool_calls"] == [
        {
            "id": "c1",
            "type": "function",
            "function": {"name": "read", "arguments": '{"path": "a.txt"}'},
        }
    ]
    assert usage == {"prompt_tokens": 120, "completion_tokens": 30, "cached_tokens": 80}
    assert output_signals >= 1
    assert stream_seen


def _status_error(status: int, headers: dict[str, str] | None = None) -> APIStatusError:
    req = httpx2.Request("POST", "https://example.com/v1/chat/completions")
    resp = httpx2.Response(status, headers=headers or {}, request=req)
    return APIStatusError(f"HTTP {status}", response=resp, body=None)


def test_transient_retry_classification_and_retry_after_headers() -> None:
    req = httpx2.Request("POST", "https://example.com/v1/chat/completions")

    r429_ms = _llm._transient_retry(_status_error(429, {"retry-after-ms": "250"}), 1)
    assert r429_ms is not None
    assert r429_ms[0] == "Rate limited"
    assert r429_ms[1] == pytest.approx(0.25)

    r429_s = _llm._transient_retry(_status_error(429, {"retry-after": "2"}), 1)
    assert r429_s is not None and r429_s[1] == pytest.approx(2.0)

    assert _llm._transient_retry(_status_error(408), 1) is not None
    assert _llm._transient_retry(_status_error(503), 1) is not None
    assert _llm._transient_retry(APITimeoutError(request=req), 1) is not None
    assert _llm._transient_retry(APIConnectionError(request=req), 1) is not None

    # Non-transient client errors must NOT retry.
    assert _llm._transient_retry(_status_error(400), 1) is None
    assert _llm._transient_retry(_status_error(401), 1) is None
    assert _llm._transient_retry(_status_error(404), 1) is None
    assert _llm._transient_retry(ValueError("bad"), 1) is None


async def test_drain_retired_clients_closes_all_and_ignores_close_errors() -> None:
    closed: list[str] = []

    class GoodClient:
        async def close(self) -> None:
            closed.append("good")

    class BadClient:
        async def close(self) -> None:
            closed.append("bad")
            raise RuntimeError("close failure")

    _llm._retire_sdk_client(GoodClient())
    _llm._retire_sdk_client(BadClient())
    await _llm.drain_retired_clients()
    assert set(closed) == {"good", "bad"}


@pytest.mark.parametrize(
    "value, expected",
    [
        (-5, 0),
        (-5.0, 0),
        ("-5", 0),
        (0, 0),
        (0.0, 0),
        ("0", 0),
        (5, 5),
        (5.0, 5),
        ("5", 5),
        (True, 0),
        (False, 0),
        (None, 0),
        ("unknown", 0),
        (float("inf"), 0),
        (float("nan"), 0),
        (10**50, 10**50),
    ],
)
def test_provider_token_count_is_a_non_negative_integer(value, expected) -> None:
    count = _llm._token_count(value)
    assert count == expected
    assert type(count) is int


@pytest.mark.parametrize("negative_field", ["prompt_tokens", "completion_tokens", "cached_tokens"])
async def test_consumed_negative_usage_preserves_session_archive(negative_field, tmp_path) -> None:
    from on_core._internal.input.messages import new_messages, record_usage
    from on_core._internal.loop.session_models import SessionArchive, decode_archive, encode_archive

    state = new_messages("system", 1000, 80)
    record_usage(state, {"prompt_tokens": 20, "completion_tokens": 3, "cached_tokens": 2})
    raw = {"prompt_tokens": 5, "completion_tokens": 3, "cached_tokens": 1}
    raw[negative_field] = -5
    wire_usage = SimpleNamespace(
        prompt_tokens=raw["prompt_tokens"],
        completion_tokens=raw["completion_tokens"],
        prompt_tokens_details=SimpleNamespace(cached_tokens=raw["cached_tokens"]),
    )
    _, measured, _ = await _llm._consume_stream(
        _aiter([_chunk(no_choices=True, usage=wire_usage)])
    )
    record_usage(state, measured)
    archive = SessionArchive(
        session_id="a" * 32,
        workspace=tmp_path,
        agent="plan",
        messages=tuple(state.messages),
        usage={
            "last_prompt_tokens": state.last_prompt_tokens,
            "last_completion_tokens": state.last_completion_tokens,
            "last_usage_available": state.last_usage_available,
            "total_cached_tokens": state.total_cached_tokens,
            "total_cache_prompt_tokens": state.total_cache_prompt_tokens,
        },
    )
    restored = decode_archive(
        encode_archive(archive),
        session_id=archive.session_id,
        workspace=archive.workspace,
    )
    assert restored.usage["last_prompt_tokens"] == max(0, raw["prompt_tokens"])
    assert restored.usage["last_completion_tokens"] == max(0, raw["completion_tokens"])
    assert restored.usage["total_cached_tokens"] == 2 + max(0, raw["cached_tokens"])
    assert restored.usage["total_cache_prompt_tokens"] == 20 + max(0, raw["prompt_tokens"])
    assert restored.usage["last_usage_available"] is True


async def test_negative_deepseek_cache_count_is_clamped() -> None:
    raw = SimpleNamespace(prompt_tokens=5, completion_tokens=3, prompt_cache_hit_tokens=-1)
    _, usage, _ = await _llm._consume_stream(_aiter([_chunk(no_choices=True, usage=raw)]))
    assert usage == {"prompt_tokens": 5, "completion_tokens": 3, "cached_tokens": 0}


async def test_unpaired_surrogates_sanitized_at_stream_tool_and_chat_gates(tmp_path) -> None:
    """Issue #170: Gate 3 (2 ingress + 1 egress) keeps sessions working without patching memory."""
    import json

    from openai import AsyncOpenAI

    from on_core import Engine, contracts
    from on_core._internal.actions.tools._base import Tool, ToolMode
    from on_core._internal.primitives.persistence import sanitize_utf8_text, sanitize_utf8_value
    from on_core._internal.state.types import ToolCapability

    # 1. Helper preserves valid UTF-8 (ASCII, CJK, emoji) and replaces lone surrogates with U+FFFD.
    assert sanitize_utf8_text("hello 世界 😀") == "hello 世界 😀"
    assert sanitize_utf8_text("bad \ud800 and \udfff end") == "bad \ufffd and \ufffd end"
    clean_payload = {"ok": "你好", "items": [1, "x"]}
    assert sanitize_utf8_value(clean_payload) is clean_payload
    assert sanitize_utf8_value({"k\ud801": ["v\ud802", ("t\ud803",)]}) == {
        "k\ufffd": ["v\ufffd", ("t\ufffd",)]
    }

    # 2. Ingress 1: _consume_stream sanitizes content, reasoning, and tool-call fields.
    seen_content: list[str] = []
    seen_think: list[str] = []
    chunks = [
        _chunk(reasoning_content="think \ud800"),
        _chunk(content="reply \ud801 😀"),
        SimpleNamespace(
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    delta=SimpleNamespace(
                        content=None,
                        reasoning_content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="id\ud802",
                                function=SimpleNamespace(
                                    name="read\ud803",
                                    arguments='{"path": "/tmp/\ud804"}',
                                ),
                            )
                        ],
                    ),
                )
            ],
        ),
    ]
    msg, _, _ = await _llm._consume_stream(
        _aiter(chunks),
        on_content=seen_content.append,
        on_thinking=seen_think.append,
    )
    assert "".join(seen_content) == "reply \ufffd 😀"
    assert "".join(seen_think) == "think \ufffd"
    assert msg["content"] == "reply \ufffd 😀"
    assert msg["reasoning_content"] == "think \ufffd"
    assert msg["tool_calls"] == [
        {
            "id": "id\ufffd",
            "type": "function",
            "function": {"name": "read\ufffd", "arguments": '{"path": "/tmp/\ufffd"}'},
        }
    ]

    # 3. Ingress 2: process_one_tool_call sanitizes tool outputs, errors, and
    #    oversized fallbacks for hooks, UI events, and model history alike.
    from on_core._internal.guards.hooks import HookDispatcher
    from on_core._internal.loop.session_bridge import make_session_bridge
    from on_core._internal.loop.tool_dispatch import process_one_tool_call
    from on_core._internal.state.types import ApprovalMode

    async def bad_tool() -> str:
        return "file /tmp/bad\udcff.txt"

    async def boom_tool() -> str:
        raise RuntimeError("boom \ud800")

    async def huge_bad_tool() -> str:
        return "A" * 10 + "\udcff" + "M" * 60 + "\udcff" + "B" * 10

    outputs_dir = tmp_path / "outputs"
    tools = {
        "bad": Tool(
            name="bad",
            description="returns surrogate",
            parameters={"type": "object", "properties": {}},
            func=bad_tool,
            capability=ToolCapability.READ,
            modes=(ToolMode.PARALLEL,),
        ),
        "boom": Tool(
            name="boom",
            description="raises surrogate",
            parameters={"type": "object", "properties": {}},
            func=boom_tool,
            capability=ToolCapability.READ,
            modes=(ToolMode.PARALLEL,),
        ),
        "huge": Tool(
            name="huge",
            description="spills surrogate",
            parameters={"type": "object", "properties": {}},
            func=huge_bad_tool,
            capability=ToolCapability.READ,
            modes=(ToolMode.PARALLEL,),
            max_output_chars=50,
        ),
    }
    emitted: list[object] = []
    fake_session = SimpleNamespace(
        session_id="s1",
        workspace=tmp_path,
        outputs_dir=outputs_dir,
        shell_rules=lambda: (),
        web_search_enabled=True,
        sandbox_active=True,
        sandbox_reason="",
        tool_view=lambda: None,
    )
    bridge = make_session_bridge(session_id="s1", on_event=emitted.append)
    hooks = HookDispatcher()

    def _call(cid: str, name: str) -> dict[str, object]:
        return {"id": cid, "type": "function", "function": {"name": name, "arguments": "{}"}}

    _, r_bad = await process_one_tool_call(
        _call("c1", "bad"),
        tools=tools,
        session=fake_session,
        hooks=hooks,
        bridge=bridge,
        approval_mode=ApprovalMode.PLAN,
    )
    _, r_boom = await process_one_tool_call(
        _call("c2", "boom"),
        tools=tools,
        session=fake_session,
        hooks=hooks,
        bridge=bridge,
        approval_mode=ApprovalMode.PLAN,
    )
    _, r_huge = await process_one_tool_call(
        _call("c3", "huge"),
        tools=tools,
        session=fake_session,
        hooks=hooks,
        bridge=bridge,
        approval_mode=ApprovalMode.PLAN,
    )
    assert r_bad == "file /tmp/bad\ufffd.txt"
    assert r_boom == "Error: RuntimeError: boom \ufffd"
    assert "output too long" in r_huge
    assert "\udcff" not in r_huge
    assert "\ufffd" in r_huge

    # 4. Egress hard guarantee: real AsyncOpenAI request encoding never fails even when
    #    memory, SSE stream, live history, and restored archives contain raw lone surrogates.
    received_bodies: list[dict[str, object]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        received_bodies.append(body)
        if len(received_bodies) == 1:
            sse = (
                'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m",'
                '"choices":[{"index":0,"delta":{"role":"assistant",'
                '"content":"bad \\ud800 reply"},"finish_reason":null}]}\n\n'
                'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m",'
                '"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            )
        else:
            sse = (
                'data: {"id":"c2","object":"chat.completion.chunk","created":1,"model":"m",'
                '"choices":[{"index":0,"delta":{"role":"assistant",'
                '"content":"clean ok"},"finish_reason":null}]}\n\n'
                'data: {"id":"c2","object":"chat.completion.chunk","created":1,"model":"m",'
                '"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            )
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse.encode("utf-8"),
        )

    def _bind_mock_sdk(session) -> None:
        http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
        session._session_orchestrator.llm_client._client = AsyncOpenAI(
            api_key="test-key",
            base_url="https://mock.test/v1",
            http_client=http_client,
            max_retries=0,
        )

    ws = tmp_path / "ws"
    ws.mkdir()
    data = tmp_path / "data"

    async with Engine(data_dir=data) as engine:
        engine.save_connection(
            contracts.ConnectionInput(
                name="mock",
                base_url="https://mock.test/v1",
                api_key="test-key",
                default_model="m",
            )
        )
        # memory.py enforces strict_utf8=True (matching skills), rejecting new surrogates on write.
        with pytest.raises(ValueError, match="surrogate"):
            engine.save_memory(
                contracts.MemoryInput(content="remember bad \ud800 marker", tags=("tag\udfff",))
            )
        # Seed a legacy on-disk memory JSON with \ud800; egress gate still keeps sessions working.
        mem_dir = data / "memories"
        mem_dir.mkdir(parents=True, exist_ok=True)
        (mem_dir / "abcdef012345.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "id": "abcdef012345",
                    "content": "remember bad \ud800 marker",
                    "scope": "user",
                    "project": "",
                    "kind": "fact",
                    "tags": [],
                    "pinned": True,
                    "source": "manual",
                    "source_session_id": "",
                    "created_at": 1.0,
                    "updated_at": 1.0,
                },
                ensure_ascii=True,
            ),
            encoding="utf-8",
        )

        session = engine.create_session(ws)
        _bind_mock_sdk(session)
        await session.start()
        try:
            r1 = await session.submit("turn 1")
            assert r1 == "bad \ufffd reply"
            session._session_orchestrator._messages.messages.append(
                {"role": "user", "content": "direct \ud800 message"}
            )
            r2 = await session.submit("turn 2")
            assert r2 == "clean ok"
            engine.save_session(session)
        finally:
            await session.close()

    # Corrupt the saved session archive on disk with a literal \ud800 escape and restore.
    session_files = list((data / "projects").glob("*/sessions/*/session.json"))
    assert len(session_files) == 1
    raw_archive = session_files[0].read_text(encoding="utf-8")
    session_files[0].write_text(
        raw_archive.replace("clean ok", "legacy \\ud800 ok"),
        encoding="utf-8",
    )

    async with Engine(data_dir=data) as engine2:
        restored = engine2.restore_sessions()
        assert len(restored.sessions) == 1
        s2 = restored.sessions[0].session
        _bind_mock_sdk(s2)
        await s2.start()
        try:
            r3 = await s2.submit("turn 3 after restore")
            assert r3 == "clean ok"
        finally:
            await s2.close()

    assert len(received_bodies) == 3
    # Confirm egress sanitized the memory marker in the outbound system prompt.
    assert "remember bad \ufffd marker" in received_bodies[0]["messages"][0]["content"]
