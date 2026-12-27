"""P5 验收测试：OpenAI 兼容 API、SSE 流式、Trace 日志与块守恒。"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
import torch

from api.app import create_app
from config import SchedulerConfig
from engine.engine import Engine
from model.loader import load_model
from model.tokenizer import TokenizerWrapper


@pytest.fixture(scope="module")
def shared_engine() -> Engine:
    """模块级复用模型与 Engine 实例。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model("models/Qwen3-0.6B", device=device, dtype=torch.bfloat16)
    tok = TokenizerWrapper.from_dir("models/Qwen3-0.6B")
    cfg = SchedulerConfig(
        block_size=16, num_blocks=64, max_num_batched_tokens=256,
        max_num_seqs=4, max_model_len=1024,
    )
    return Engine(model=model, tokenizer=tok, sched_cfg=cfg, device=device, seed=42)


@pytest.fixture
def app(shared_engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AICODING_TRACE_DIR", str(tmp_path / "traces"))
    app_instance = create_app(shared_engine)
    yield app_instance
    # 测试完成后停止后台 step 任务
    asyncio.run(app_instance.state.async_engine.stop())


def test_healthz_and_models(app) -> None:
    """验证健康检查与模型列表接口规范。"""
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/healthz")
            assert resp.status_code == 200
            assert resp.json() == {"status": "ok"}

            resp_models = await client.get("/v1/models")
            assert resp_models.status_code == 200
            data = resp_models.json()
            assert data.get("object") == "list"
            model_ids = [m["id"] for m in data.get("data", [])]
            assert "qwen3-0.6b" in model_ids

    asyncio.run(_run())


def test_chat_completion_non_streaming(app, tmp_path: Path) -> None:
    """验证非流式 chat/completions 接口、Trace JSONL 记录与 X-Trace-Id 传播。"""
    async def _run():
        trace_dir = tmp_path / "traces"
        trace_file = trace_dir / "trace.jsonl"

        transport = httpx.ASGITransport(app=app)
        custom_trace_id = "tr_test_nonstream_12345"
        custom_span_id = "sp_parent_test"

        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            payload = {
                "model": "qwen3-0.6b",
                "messages": [{"role": "user", "content": "你好，请用一句话介绍你自己。"}],
                "max_tokens": 16,
                "temperature": 0.0,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            resp = await client.post(
                "/v1/chat/completions",
                json=payload,
                headers={"X-Trace-Id": custom_trace_id, "X-Parent-Span-Id": custom_span_id},
            )
            assert resp.status_code == 200
            assert resp.headers.get("x-trace-id") == custom_trace_id

            data = resp.json()
            assert data.get("object") == "chat.completion"
            assert data.get("model") == "qwen3-0.6b"
            choices = data.get("choices", [])
            assert len(choices) == 1
            msg = choices[0].get("message", {})
            assert msg.get("role") == "assistant"
            assert len(msg.get("content", "")) > 0
            assert choices[0].get("finish_reason") in ("stop", "length")

            usage = data.get("usage", {})
            assert usage.get("prompt_tokens") > 0
            assert usage.get("completion_tokens") > 0
            assert usage.get("total_tokens") == usage["prompt_tokens"] + usage["completion_tokens"]

        # 验证 Trace 文件记录
        assert trace_file.is_file()
        lines = [
            json.loads(line) for line in trace_file.read_text(encoding="utf-8").strip().split("\n")
        ]
        assert len(lines) >= 1
        tr = lines[-1]
        assert tr["trace_id"] == custom_trace_id
        assert tr["parent_id"] == custom_span_id
        assert tr["layer"] == "L0"
        assert tr["kind"] == "llm"
        assert tr["name"] == "chat_completion"
        assert tr["model"] == "qwen3-0.6b"
        assert tr["status"] == "ok"
        assert tr["input_tokens"] == usage["prompt_tokens"]
        assert tr["output_tokens"] == usage["completion_tokens"]
        assert tr["latency_ms"] > 0
        assert tr["attrs"]["stream"] is False

    asyncio.run(_run())


def test_chat_completion_streaming(app, tmp_path: Path) -> None:
    """验证 SSE 流式 chat/completions 接口契约及分块组装。"""
    async def _run():
        trace_dir = tmp_path / "traces"
        trace_file = trace_dir / "trace.jsonl"

        transport = httpx.ASGITransport(app=app)
        custom_trace_id = "tr_test_streaming_9999"

        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            payload = {
                "model": "qwen3-0.6b",
                "messages": [{"role": "user", "content": "1+1等于几？"}],
                "max_tokens": 12,
                "temperature": 0.0,
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            resp = await client.post(
                "/v1/chat/completions",
                json=payload,
                headers={"X-Trace-Id": custom_trace_id},
            )
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")
            assert resp.headers.get("x-trace-id") == custom_trace_id

            chunks = []
            assembled_text = ""
            has_done = False

            for raw_line in resp.text.split("\n"):
                line = raw_line.strip()
                if not line:
                    continue
                if line == "data: [DONE]":
                    has_done = True
                    continue
                if line.startswith("data: "):
                    chunk_data = json.loads(line[len("data: ") :])
                    chunks.append(chunk_data)
                    delta = chunk_data["choices"][0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        assembled_text += content

            assert has_done, "SSE 流应以 data: [DONE] 结尾"
            assert len(chunks) >= 2, "应至少包含首包和结束包"
            assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"
            assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")
            assert len(assembled_text) > 0

        # 验证 Trace 文件包含 stream=True
        assert trace_file.is_file()
        lines = [
            json.loads(line) for line in trace_file.read_text(encoding="utf-8").strip().split("\n")
        ]
        last_tr = lines[-1]
        assert last_tr["trace_id"] == custom_trace_id
        assert last_tr["attrs"]["stream"] is True

    asyncio.run(_run())


def test_validation_errors(app) -> None:
    """验证参数非法时的 400 校验错误。"""
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 空 messages
            resp = await client.post("/v1/chat/completions", json={"messages": []})
            assert resp.status_code == 400
            assert "messages 不能为空" in resp.json().get("detail", "")

            # prompt 本身超出 max_model_len → 400
            too_long = "你好 " * 20000
            resp_len = await client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": too_long}],
                    "max_tokens": 16,
                },
            )
            assert resp_len.status_code == 400
            assert "超过 max_model_len" in resp_len.json().get("detail", "")

    asyncio.run(_run())


def test_max_tokens_clamped_to_context(shared_engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """max_tokens 超出剩余上下文时自动钳位，不返回 400。"""
    monkeypatch.setenv("AICODING_TRACE_DIR", str(tmp_path / "traces"))
    small_cfg = SchedulerConfig(
        block_size=16, num_blocks=8, max_num_batched_tokens=64,
        max_num_seqs=2, max_model_len=64,
    )
    engine = Engine(
        model=shared_engine.model, tokenizer=shared_engine.tokenizer,
        sched_cfg=small_cfg, device=shared_engine.device, seed=42,
    )
    small_app = create_app(engine)

    async def _run():
        transport = httpx.ASGITransport(app=small_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3-0.6b",
                    "messages": [{"role": "user", "content": "你好"}],
                    "max_tokens": 100000,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["choices"][0]["finish_reason"] in ("stop", "length")
            assert data["usage"]["completion_tokens"] <= 64
            assert data["usage"]["prompt_tokens"] + data["usage"]["completion_tokens"] <= 64

    try:
        asyncio.run(_run())
    finally:
        asyncio.run(small_app.state.async_engine.stop())


def test_concurrent_requests_and_block_invariants(app, shared_engine: Engine) -> None:
    """验证多请求并发时各序列正确生成，且完成后物理块守恒无泄漏。"""
    async def _run():
        transport = httpx.ASGITransport(app=app)
        bm = shared_engine.block_manager
        initial_free = bm.num_free_blocks

        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async def call(idx: int):
                return await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen3-0.6b",
                        "messages": [{"role": "user", "content": f"第{idx}个测试问题：写一句话。"}],
                        "max_tokens": 8,
                        "temperature": 0.0,
                        "stream": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )

            responses = await asyncio.gather(call(1), call(2), call(3))
            for r in responses:
                assert r.status_code == 200
                assert len(r.json()["choices"][0]["message"]["content"]) > 0

        # 验证并发请求结束后，所有物理块均已归还，无内存泄漏
        assert bm.check_invariants()
        assert bm.num_free_blocks == initial_free

    asyncio.run(_run())


def test_enable_thinking_and_reasoning_field(app) -> None:
    """验证 chat_template_kwargs.enable_thinking 生效，并拆分 reasoning_content。"""
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 关闭思考：模板预填 <think>\n\n</think>\n\n，正文直接给出答案
            off = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3-0.6b",
                    "messages": [{"role": "user", "content": "用一句话回答：1+1等于几？"}],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            assert off.status_code == 200
            off_msg = off.json()["choices"][0]["message"]
            assert "<think>" not in off_msg["content"]
            assert "reasoning_content" not in off_msg
            assert "2" in off_msg["content"]

            # 开启思考：reasoning_content 与 content 分离（96 tokens 内模型仍在 <think> 中）
            on = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3-0.6b",
                    "messages": [{"role": "user", "content": "用一句话回答：1+1等于几？"}],
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": True},
                },
            )
            assert on.status_code == 200
            on_msg = on.json()["choices"][0]["message"]
            assert "<think>" not in on_msg["content"]
            assert "<think>" not in on_msg.get("reasoning_content", "")
            assert on_msg.get("reasoning_content")

            # 流式开启思考：delta 中独立输出 reasoning_content
            stream = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3-0.6b",
                    "messages": [{"role": "user", "content": "用一句话回答：1+1等于几？"}],
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "stream": True,
                    "chat_template_kwargs": {"enable_thinking": True},
                },
            )
            assert stream.status_code == 200
            deltas = [
                json.loads(line[6:])["choices"][0]["delta"]
                for line in stream.text.splitlines()
                if line.startswith("data: ") and line.strip() != "data: [DONE]"
            ]
            reasoning = "".join(d.get("reasoning_content", "") for d in deltas)
            answer = "".join(d.get("content", "") for d in deltas)
            assert reasoning and "<think>" not in reasoning
            assert "<think>" not in answer

    asyncio.run(_run())


def test_stream_usage_option(app) -> None:
    """验证 stream_options.include_usage 输出 usage chunk。"""
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen3-0.6b",
                    "messages": [{"role": "user", "content": "你好"}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            assert resp.status_code == 200
            chunks = [
                json.loads(line[6:])
                for line in resp.text.splitlines()
                if line.startswith("data: ") and line.strip() != "data: [DONE]"
            ]
            usage_chunks = [c for c in chunks if c.get("usage")]
            assert len(usage_chunks) == 1
            assert usage_chunks[0]["usage"]["prompt_tokens"] > 0
            assert usage_chunks[0]["usage"]["completion_tokens"] > 0

    asyncio.run(_run())


def test_admin_metrics_reports_kv_cache_and_scheduler(app) -> None:
    """GET /admin/metrics 返回 PagedAttention 显存块水位与 Continuous Batching 队列指标。"""
    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/admin/metrics")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "ok" and data["model"] == "qwen3-0.6b"
            kv = data["kv_cache"]
            assert kv["num_blocks"] == 64 and kv["block_size"] == 16
            assert kv["used_blocks"] + kv["free_blocks"] == kv["num_blocks"]
            assert 0.0 <= kv["utilization"] <= 1.0
            sched = data["scheduler"]
            assert set(["running", "waiting", "max_num_seqs", "max_num_batched_tokens", "max_model_len"]) <= set(sched)
            req = data["requests"]
            assert set(["total", "completed", "active", "avg_ttft_ms", "tokens_per_s"]) <= set(req)

            # 发起一次流式请求后：TTFT 被统计进指标，块归还后 used 回落
            payload = {
                "model": "qwen3-0.6b",
                "messages": [{"role": "user", "content": "/no_think hi"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            async with client.stream("POST", "/v1/chat/completions", json=payload) as stream:
                assert stream.status_code == 200
                async for _ in stream.aiter_lines():
                    pass
            after = (await client.get("/admin/metrics")).json()
            assert after["requests"]["completed"] >= 1
            assert after["requests"]["avg_ttft_ms"] is not None
            assert after["kv_cache"]["used_blocks"] == 0

    asyncio.run(_run())
