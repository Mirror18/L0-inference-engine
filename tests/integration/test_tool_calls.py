"""P7 测试：OpenAI 工具调用协议（tool_calls 解析、流式 delta、模板渲染与 API 契约）。

使用 FakeEngine + 真实 TokenizerWrapper 驱动 API，不需要加载模型权重/GPU；
确定性覆盖非流式、SSE 流式、工具历史回填、tool_choice 与非法输出回退。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from api.app import (
    ChatCompletionRequest,
    ChatMessage,
    ToolCallFunction,
    ToolCallMessage,
    create_app,
    normalize_messages,
    resolve_tools,
)
from api.tool_calls import (
    ToolCallStreamParser,
    parse_tool_calls,
    to_stream_deltas,
)
from model.tokenizer import TokenizerWrapper

ADD_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "add",
        "description": "Add two integers",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    },
}
MULTIPLY_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "multiply",
        "description": "Multiply two integers",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    },
}
TOOLS = [ADD_TOOL, MULTIPLY_TOOL]


@pytest.fixture(scope="module")
def tok() -> TokenizerWrapper:
    return TokenizerWrapper.from_dir("models/Qwen3-0.6B")


class FakeEngine:
    """Engine 测试替身：用真实 tokenizer 编码脚本输出，按 token 逐个回调。"""

    def __init__(
        self,
        tokenizer: TokenizerWrapper,
        output_text: str,
        finish_reason: str = "stop",
        max_model_len: int = 4096,
    ) -> None:
        self.tokenizer = tokenizer
        self._token_ids = tokenizer.encode(output_text)
        self._finish_reason = finish_reason
        self.sched_cfg = SimpleNamespace(max_model_len=max_model_len)
        self.on_token: Any = None
        self.on_finish: Any = None
        self.num_requests = 0
        self._active: dict[str, list[int]] = {}
        self.last_prompt_ids: list[int] = []

    def add_request(self, req_id: str, prompt_token_ids: list[int], params: Any) -> Any:
        self.last_prompt_ids = list(prompt_token_ids)
        self._active[req_id] = list(self._token_ids)
        self.num_requests = len(self._active)
        return SimpleNamespace(req_id=req_id, ttft=None)

    def step(self) -> None:
        for req_id in list(self._active):
            ids = self._active[req_id]
            if ids and self.on_token is not None:
                self.on_token(req_id, ids.pop(0))
            if not ids:
                del self._active[req_id]
                self.num_requests = len(self._active)
                if self.on_finish is not None:
                    self.on_finish(
                        SimpleNamespace(
                            req_id=req_id,
                            finish_reason=self._finish_reason,
                            prompt_len=len(self.last_prompt_ids),
                            output_token_ids=[],
                            ttft=None,
                            finished_at=None,
                            created_at=0.0,
                        )
                    )

    def abort_request(self, req_id: str) -> None:
        self._active.pop(req_id, None)
        self.num_requests = len(self._active)


def _run_chat(
    tok: TokenizerWrapper,
    payload: dict[str, Any],
    output_text: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trace_id: str | None = None,
) -> tuple[httpx.Response, FakeEngine]:
    monkeypatch.setenv("AICODING_TRACE_DIR", str(tmp_path / "traces"))
    engine = FakeEngine(tok, output_text)
    app = create_app(engine)

    async def _run() -> httpx.Response:
        try:
            transport = httpx.ASGITransport(app=app)
            headers = {"X-Trace-Id": trace_id} if trace_id else {}
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post(
                    "/v1/chat/completions", json=payload, headers=headers
                )
        finally:
            await app.state.async_engine.stop()

    return asyncio.run(_run()), engine


# ---------------------------------------------------------------------------
# 解析器单测
# ---------------------------------------------------------------------------


def test_parse_tool_calls_single_with_text() -> None:
    text = (
        '先调用工具。\n<tool_call>\n{"name": "add", "arguments": {"a": 12, "b": 7}}\n'
        "</tool_call>\n"
    )
    content, calls = parse_tool_calls(text)
    assert content == "先调用工具。"
    assert len(calls) == 1
    call = calls[0]
    assert call["type"] == "function"
    assert call["function"]["name"] == "add"
    assert json.loads(call["function"]["arguments"]) == {"a": 12, "b": 7}
    assert call["id"].startswith("call_")
    assert len(call["id"]) == len("call_") + 16


def test_parse_tool_calls_multiple_and_string_arguments() -> None:
    text = (
        '<tool_call>{"name": "add", "arguments": "{\\"a\\": 1, \\"b\\": 2}"}</tool_call>'
        '<tool_call>{"name": "multiply", "arguments": {"a": 3, "b": 4}}</tool_call>'
    )
    content, calls = parse_tool_calls(text)
    assert content == ""
    assert [c["function"]["name"] for c in calls] == ["add", "multiply"]
    assert calls[0]["function"]["arguments"] == '{"a": 1, "b": 2}'
    assert json.loads(calls[1]["function"]["arguments"]) == {"a": 3, "b": 4}
    assert calls[0]["id"] != calls[1]["id"]


def test_parse_tool_calls_default_arguments_and_missing_name() -> None:
    content, calls = parse_tool_calls('<tool_call>{"name": "now"}</tool_call>')
    assert content == ""
    assert calls[0]["function"]["arguments"] == "{}"

    bad = '<tool_call>{"arguments": {"a": 1}}</tool_call>'
    content, calls = parse_tool_calls(bad)
    assert calls == []
    assert content == bad


def test_parse_tool_calls_malformed_or_truncated_kept_as_text() -> None:
    malformed = "前文<tool_call>{not json}</tool_call>"
    content, calls = parse_tool_calls(malformed)
    assert calls == []
    assert content == malformed

    truncated = '<tool_call>{"name": "add", "arguments": {}}'
    content, calls = parse_tool_calls(truncated)
    assert calls == []
    assert content == truncated
    assert content.count("<tool_call>") == 1


def test_stream_parser_handles_split_tags_and_unicode() -> None:
    parser = ToolCallStreamParser()
    chunks = [
        "你好，",
        "我来计算。<tool",
        '_call>\n{"name": "add", ',
        '"arguments": {"a": 12, "b": 7}}\n</tool_',
        "call>\n完成",
    ]
    content = ""
    calls: list[dict[str, Any]] = []
    for ch in chunks:
        c, new_calls = parser.feed(ch)
        content += c
        calls.extend(new_calls)
    content += parser.flush()
    assert content == "你好，我来计算。\n完成"
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "add"
    assert json.loads(calls[0]["function"]["arguments"]) == {"a": 12, "b": 7}


def test_stream_parser_flush_returns_unclosed_block_as_text() -> None:
    parser = ToolCallStreamParser()
    content, calls = parser.feed('前缀<tool_call>{"name": "add"')
    assert content == "前缀"
    assert calls == []
    assert parser.flush() == '<tool_call>{"name": "add"'


def test_to_stream_deltas_indexes() -> None:
    calls = parse_tool_calls(
        '<tool_call>{"name": "a", "arguments": {}}</tool_call>'
        '<tool_call>{"name": "b", "arguments": {}}</tool_call>'
    )[1]
    deltas = to_stream_deltas(calls, start_index=3)
    assert [d["index"] for d in deltas] == [3, 4]
    assert [d["function"]["name"] for d in deltas] == ["a", "b"]
    assert all(d["type"] == "function" and d["id"].startswith("call_") for d in deltas)


# ---------------------------------------------------------------------------
# 消息规范化 / tool_choice / 模板渲染
# ---------------------------------------------------------------------------


def test_normalize_messages_preserves_tool_fields() -> None:
    msgs = [
        ChatMessage(role="system", content="sys"),
        ChatMessage(
            role="user",
            content=[{"type": "text", "text": "hi"}, {"type": "text", "text": "!"}],
        ),
        ChatMessage(
            role="assistant",
            content=None,
            tool_calls=[
                ToolCallMessage(
                    id="call_1",
                    function=ToolCallFunction(
                        name="add", arguments='{"a": 1, "b": 2}'
                    ),
                )
            ],
        ),
        ChatMessage(role="tool", content="3", tool_call_id="call_1", name="add"),
    ]
    out = normalize_messages(msgs)
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[1]["content"] == "hi!"
    assert out[2]["content"] == ""
    assert out[2]["tool_calls"][0]["id"] == "call_1"
    assert out[2]["tool_calls"][0]["function"]["name"] == "add"
    assert out[2]["tool_calls"][0]["function"]["arguments"] == '{"a": 1, "b": 2}'
    assert out[3] == {
        "role": "tool",
        "content": "3",
        "tool_call_id": "call_1",
        "name": "add",
    }


def test_resolve_tools_tool_choice() -> None:
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], tools=TOOLS)
    resolved = resolve_tools(req)
    assert resolved is not None
    assert [t["function"]["name"] for t in resolved] == ["add", "multiply"]

    req_none = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}], tools=TOOLS, tool_choice="none"
    )
    assert resolve_tools(req_none) is None

    req_one = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hi"}],
        tools=TOOLS,
        tool_choice={"type": "function", "function": {"name": "multiply"}},
    )
    resolved_one = resolve_tools(req_one)
    assert resolved_one is not None
    assert [t["function"]["name"] for t in resolved_one] == ["multiply"]


def test_template_renders_tools_and_tool_history(tok: TokenizerWrapper) -> None:
    msgs = normalize_messages(
        [
            ChatMessage(role="system", content="You are helpful."),
            ChatMessage(role="user", content="12*7 等于多少？"),
            ChatMessage(
                role="assistant",
                content=None,
                tool_calls=[
                    ToolCallMessage(
                        id="call_prev",
                        function=ToolCallFunction(
                            name="multiply", arguments='{"a": 12, "b": 7}'
                        ),
                    )
                ],
            ),
            ChatMessage(
                role="tool", content="84", tool_call_id="call_prev", name="multiply"
            ),
        ]
    )
    prompt = tok.apply_chat_template(
        msgs,
        add_generation_prompt=True,
        enable_thinking=False,
        tools=[t for t in [ADD_TOOL, MULTIPLY_TOOL]],
    )
    assert "# Tools" in prompt
    assert '"name": "add"' in prompt and '"name": "multiply"' in prompt
    assert "<tool_call>" in prompt
    assert '{"name": "multiply", "arguments": {"a": 12, "b": 7}}' in prompt
    assert "<tool_response>\n84\n</tool_response>" in prompt


# ---------------------------------------------------------------------------
# API 契约（FakeEngine + 真实 tokenizer，无需 GPU）
# ---------------------------------------------------------------------------


def test_api_non_stream_tool_call(
    tok: TokenizerWrapper, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = '<tool_call>\n{"name": "add", "arguments": {"a": 12, "b": 7}}\n</tool_call>'
    payload = {
        "model": "qwen3-0.6b",
        "messages": [{"role": "user", "content": "12+7 等于多少？"}],
        "tools": TOOLS,
        "temperature": 0.0,
        "max_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp, engine = _run_chat(
        tok, payload, output, tmp_path, monkeypatch, trace_id="tr_tool_nonstream"
    )
    assert resp.status_code == 200
    data = resp.json()
    choice = data["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    msg = choice["message"]
    assert msg["role"] == "assistant"
    assert msg["content"] == ""
    assert len(msg["tool_calls"]) == 1
    tc = msg["tool_calls"][0]
    assert tc["type"] == "function"
    assert tc["id"].startswith("call_")
    assert tc["function"]["name"] == "add"
    assert json.loads(tc["function"]["arguments"]) == {"a": 12, "b": 7}
    assert data["usage"]["prompt_tokens"] > 0 and data["usage"]["completion_tokens"] > 0

    prompt = tok.decode(engine.last_prompt_ids)
    assert "# Tools" in prompt
    assert '"name": "add"' in prompt
    assert "<tool_call>" in prompt

    trace_lines = (tmp_path / "traces" / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    tr = json.loads(trace_lines[-1])
    assert tr["trace_id"] == "tr_tool_nonstream"
    assert tr["attrs"]["finish_reason"] == "tool_calls"
    assert tr["attrs"]["tool_calls"] == 1


def test_api_tool_history_reaches_prompt(
    tok: TokenizerWrapper, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = "结果是 84。"
    payload = {
        "model": "qwen3-0.6b",
        "messages": [
            {"role": "user", "content": "12*7 等于多少？"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_prev",
                        "type": "function",
                        "function": {
                            "name": "multiply",
                            "arguments": '{"a": 12, "b": 7}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": "84",
                "tool_call_id": "call_prev",
                "name": "multiply",
            },
        ],
        "tools": TOOLS,
        "temperature": 0.0,
        "max_tokens": 32,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp, engine = _run_chat(tok, payload, output, tmp_path, monkeypatch)
    assert resp.status_code == 200
    data = resp.json()
    choice = data["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["content"] == "结果是 84。"
    assert "tool_calls" not in choice["message"]

    prompt = tok.decode(engine.last_prompt_ids)
    assert "<tool_call>" in prompt
    assert '"name": "multiply"' in prompt
    assert "<tool_response>\n84\n</tool_response>" in prompt


def test_api_stream_tool_calls(
    tok: TokenizerWrapper, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = (
        "我先计算。\n"
        '<tool_call>\n{"name": "add", "arguments": {"a": 12, "b": 7}}\n</tool_call>\n'
        '<tool_call>\n{"name": "multiply", "arguments": {"a": 12, "b": 7}}\n</tool_call>\n'
    )
    payload = {
        "model": "qwen3-0.6b",
        "messages": [{"role": "user", "content": "计算 12*7"}],
        "tools": TOOLS,
        "temperature": 0.0,
        "max_tokens": 256,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp, _ = _run_chat(
        tok, payload, output, tmp_path, monkeypatch, trace_id="tr_tool_stream"
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers.get("content-type", "")
    chunks: list[dict[str, Any]] = []
    has_done = False
    for line in resp.text.splitlines():
        if line.strip() == "data: [DONE]":
            has_done = True
            continue
        if line.startswith("data: "):
            chunks.append(json.loads(line[len("data: "):]))
    assert has_done

    content = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in chunks
        if c.get("choices")
    )
    assert "我先计算。" in content
    assert "<tool_call>" not in content
    assert "multiply" not in content

    tool_deltas: list[dict[str, Any]] = []
    for c in chunks:
        for choice in c.get("choices", []):
            tool_deltas.extend(choice["delta"].get("tool_calls", []))
    assert [t["index"] for t in tool_deltas] == [0, 1]
    assert [t["function"]["name"] for t in tool_deltas] == ["add", "multiply"]
    assert [json.loads(t["function"]["arguments"]) for t in tool_deltas] == [
        {"a": 12, "b": 7},
        {"a": 12, "b": 7},
    ]
    assert all(t["id"].startswith("call_") and t["type"] == "function" for t in tool_deltas)

    finish_reasons = [
        choice["finish_reason"]
        for c in chunks
        if c.get("choices")
        for choice in c["choices"]
        if choice.get("finish_reason")
    ]
    assert finish_reasons == ["tool_calls"]

    usage_chunks = [c for c in chunks if c.get("usage")]
    assert len(usage_chunks) == 1
    assert usage_chunks[0]["usage"]["completion_tokens"] > 0

    trace_lines = (tmp_path / "traces" / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    tr = json.loads(trace_lines[-1])
    assert tr["trace_id"] == "tr_tool_stream"
    assert tr["attrs"]["finish_reason"] == "tool_calls"
    assert tr["attrs"]["tool_calls"] == 2


def test_api_malformed_tool_call_kept_as_content(
    tok: TokenizerWrapper, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = "<tool_call>not-json</tool_call>"
    payload = {
        "model": "qwen3-0.6b",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": TOOLS,
        "max_tokens": 64,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp, _ = _run_chat(tok, payload, output, tmp_path, monkeypatch)
    assert resp.status_code == 200
    choice = resp.json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert "tool_calls" not in choice["message"]
    assert choice["message"]["content"] == output


def test_api_tool_choice_none_hides_tools(
    tok: TokenizerWrapper, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {
        "model": "qwen3-0.6b",
        "messages": [{"role": "user", "content": "你好"}],
        "tools": TOOLS,
        "tool_choice": "none",
        "max_tokens": 16,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp, engine = _run_chat(tok, payload, "你好！", tmp_path, monkeypatch)
    assert resp.status_code == 200
    prompt = tok.decode(engine.last_prompt_ids)
    assert "# Tools" not in prompt
    assert "<tools>" not in prompt
