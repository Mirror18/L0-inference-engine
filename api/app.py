"""FastAPI 服务：OpenAI 兼容 /v1/chat/completions、/v1/models 与 /healthz。"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from api.thinking import ThinkTagParser, split_think_tags, strip_think_tags_in_messages
from api.tool_calls import (
    ToolCallStreamParser,
    parse_tool_calls,
    to_stream_deltas,
)
from api.trace import (
    generate_span_id,
    generate_trace_id,
    record_llm_trace,
)
from config import SchedulerConfig
from engine.engine import Engine
from engine.scheduler import Request as SchedRequest, SamplingParams
from model.embedding import count_tokens, embed_texts, rerank
from model.loader import load_model
from model.tokenizer import TokenizerWrapper

logger = logging.getLogger("l0.api")


class ToolFunction(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    description: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)


class ToolSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: str = "function"
    function: ToolFunction


class ToolCallFunction(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = ""
    arguments: Any = ""


class ToolCallMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = ""
    type: str = "function"
    function: ToolCallFunction = Field(default_factory=ToolCallFunction)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: str
    content: Any = ""
    tool_calls: list[ToolCallMessage] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    reasoning_content: str | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = None
    messages: list[ChatMessage] = Field(default_factory=list)
    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = 0
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stream: bool = False
    stop: list[str] | str | None = None
    # OpenAI / Qwen 思考控制字段（Pi 的 qwen-chat-template / chat-template 格式会发送）
    stream_options: dict[str, Any] | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    enable_thinking: bool | None = None
    reasoning_effort: str | None = None
    # OpenAI 工具调用字段：tools / tool_choice（透传进 Qwen3 chat template）
    tools: list[ToolSpec] | None = None
    tool_choice: Any = None

    def resolve_enable_thinking(self) -> bool | None:
        """解析思考开关：None=模板默认（开启），False=关闭思考，True=开启思考。"""
        if self.enable_thinking is not None:
            return self.enable_thinking
        if self.chat_template_kwargs and "enable_thinking" in self.chat_template_kwargs:
            return bool(self.chat_template_kwargs["enable_thinking"])
        if self.reasoning_effort is not None:
            return self.reasoning_effort not in ("none", "off")
        return None


class EmbeddingsRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = None
    input: Any = ""
    encoding_format: str | None = None


class RerankRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = None
    query: str = ""
    documents: list[str] = Field(default_factory=list)
    top_n: int | None = None


class CountTokensRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = None
    input: Any = ""


class AsyncEngine:
    """包装 Engine，在 asyncio 单线程事件循环中驱动连续批处理与请求队列。"""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._queues: dict[str, asyncio.Queue[tuple[int | None, str | None]]] = {}
        self._requests: dict[str, SchedRequest] = {}
        self._new_req_event = asyncio.Event()
        self._step_task: asyncio.Task | None = None
        self._running = False
        self._started_at = time.time()
        # 轻量运行统计（供 /admin/metrics 实时观测）
        self.stats: dict[str, Any] = {
            "total_requests": 0,
            "completed_requests": 0,
            "failed_requests": 0,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "ttft_ms_sum": 0.0,
            "ttft_count": 0,
            "latency_ms_sum": 0.0,
        }

        # 挂载回调
        self.engine.on_token = self._handle_token
        self.engine.on_finish = self._handle_finish

    def _handle_token(self, req_id: str, token_id: int) -> None:
        q = self._queues.get(req_id)
        if q is not None:
            q.put_nowait((token_id, None))

    def _handle_finish(self, req: SchedRequest) -> None:
        self.stats["completed_requests"] += 1
        self.stats["prompt_tokens"] += req.prompt_len
        self.stats["output_tokens"] += len(req.output_token_ids)
        ttft = req.ttft
        if ttft is not None:
            self.stats["ttft_ms_sum"] += ttft * 1000.0
            self.stats["ttft_count"] += 1
        if req.finished_at is not None:
            self.stats["latency_ms_sum"] += (req.finished_at - req.created_at) * 1000.0
        q = self._queues.get(req.req_id)
        if q is not None:
            q.put_nowait((None, req.finish_reason or "stop"))

    def snapshot_metrics(self) -> dict[str, Any]:
        """采集分页 KV 显存块水位、调度队列与累计吞吐指标。"""
        bm = self.engine.block_manager
        sched = self.engine.scheduler
        used = bm.num_allocated_blocks
        total = bm.num_blocks
        stats = self.stats
        completed = int(stats["completed_requests"])
        ttft_count = int(stats["ttft_count"])
        avg_ttft_ms = round(stats["ttft_ms_sum"] / ttft_count, 2) if ttft_count else None
        avg_latency_ms = round(stats["latency_ms_sum"] / completed, 2) if completed else None
        elapsed_s = max(1e-6, time.time() - self._started_at)
        tokens_per_s = round(int(stats["output_tokens"]) / elapsed_s, 2)
        return {
            "kv_cache": {
                "num_blocks": total,
                "used_blocks": used,
                "free_blocks": bm.num_free_blocks,
                "block_size": bm.block_size,
                "utilization": round(used / total, 4) if total else 0.0,
            },
            "scheduler": {
                "running": len(sched.running),
                "waiting": len(sched.waiting),
                "max_num_seqs": self.engine.sched_cfg.max_num_seqs,
                "max_num_batched_tokens": self.engine.sched_cfg.max_num_batched_tokens,
                "max_model_len": self.engine.sched_cfg.max_model_len,
            },
            "requests": {
                "total": int(stats["total_requests"]),
                "completed": completed,
                "active": self.engine.num_requests,
                "prompt_tokens": int(stats["prompt_tokens"]),
                "output_tokens": int(stats["output_tokens"]),
                "avg_ttft_ms": avg_ttft_ms,
                "avg_latency_ms": avg_latency_ms,
                "tokens_per_s": tokens_per_s,
                "uptime_s": round(elapsed_s, 1),
            },
        }

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._step_task = asyncio.create_task(self._step_loop())

    async def stop(self) -> None:
        self._running = False
        self._new_req_event.set()
        if self._step_task is not None:
            self._step_task.cancel()
            try:
                await self._step_task
            except asyncio.CancelledError:
                pass
            self._step_task = None

    async def _step_loop(self) -> None:
        while self._running:
            if self.engine.num_requests == 0:
                await self._new_req_event.wait()
                self._new_req_event.clear()
                continue

            try:
                self.engine.step()
            except Exception as e:
                logger.exception("Engine step error: %s", e)
                # 向当前活跃队列广播错误终止信号
                for q in list(self._queues.values()):
                    q.put_nowait((None, "error"))

            # 让出执行权给事件循环，保证 HTTP/SSE 吞吐
            await asyncio.sleep(0)

    async def add_request(
        self,
        req_id: str,
        prompt_token_ids: list[int],
        params: SamplingParams,
    ) -> asyncio.Queue[tuple[int | None, str | None]]:
        if not self._running:
            await self.start()
        self.stats["total_requests"] += 1
        queue: asyncio.Queue[tuple[int | None, str | None]] = asyncio.Queue()
        self._queues[req_id] = queue
        req = self.engine.add_request(req_id, prompt_token_ids, params)
        self._requests[req_id] = req
        self._new_req_event.set()
        return queue

    def abort_request(self, req_id: str) -> None:
        self.engine.abort_request(req_id)
        self._queues.pop(req_id, None)
        self._requests.pop(req_id, None)

    def cleanup_request(self, req_id: str) -> None:
        self._queues.pop(req_id, None)
        self._requests.pop(req_id, None)

    def get_request(self, req_id: str) -> SchedRequest | None:
        return self._requests.get(req_id)


def content_to_text(content: Any) -> str:
    """把 OpenAI 消息 content（字符串 / 多段列表 / None）归一为字符串。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                texts.append(str(part.get("text", "")))
            elif isinstance(part, str):
                texts.append(part)
        return "".join(texts)
    return str(content)


def normalize_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    """规范化消息为 jinja2 chat template 可处理的字典（保留 tool_calls / tool_call_id）。"""
    result: list[dict[str, Any]] = []
    for msg in messages:
        item: dict[str, Any] = {
            "role": msg.role,
            "content": content_to_text(msg.content),
        }
        if msg.role == "assistant" and msg.tool_calls:
            item["tool_calls"] = [
                {
                    "id": tc.id or f"call_{idx}",
                    "type": tc.type or "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for idx, tc in enumerate(msg.tool_calls)
            ]
        if msg.role == "tool":
            if msg.tool_call_id:
                item["tool_call_id"] = msg.tool_call_id
            if msg.name:
                item["name"] = msg.name
        if msg.role == "assistant" and msg.reasoning_content:
            item["reasoning_content"] = msg.reasoning_content
        result.append(item)
    return result


def resolve_tools(req: ChatCompletionRequest) -> list[dict[str, Any]] | None:
    """按 tool_choice 计算要注入模板的 tools：none 不渲染；function 过滤到指定工具。

    "required" 仅透传 tools（不做解码期强制，Qwen3-0.6B MVP 取舍见 docs/explanation/tool-call-protocol.md）。
    """
    if not req.tools:
        return None
    choice = req.tool_choice
    if choice == "none":
        return None
    selected = req.tools
    if isinstance(choice, dict):
        fn = choice.get("function")
        wanted = fn.get("name") if isinstance(fn, dict) else None
        if isinstance(wanted, str) and wanted:
            selected = [t for t in req.tools if t.function.name == wanted]
    dumped = [t.model_dump(exclude_none=True) for t in selected]
    return dumped or None


def create_app(engine: Engine, *, model_id: str | None = None) -> FastAPI:
    """基于 Engine 实例构建 FastAPI 应用。`model_id` 为 `/v1/models` 对外暴露的模型名。"""
    served_model_id = (
        model_id
        or (Path(engine.tokenizer.model_dir).name.lower().replace("_", "-") if getattr(engine.tokenizer, "model_dir", "") else "")
        or "local-model"
    )
    async_engine = AsyncEngine(engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await async_engine.start()
        yield
        await async_engine.stop()

    app = FastAPI(title="L0 Inference Engine", version="0.1.0", lifespan=lifespan)
    _root = str(Path(__file__).resolve().parents[2])
    if _root not in sys.path: sys.path.insert(0, _root)
    from platform_bridge.log_config import install_fastapi_trace_middleware
    app = install_fastapi_trace_middleware(app, layer="L0", service="l0-inference")
    app.state.engine = engine
    app.state.async_engine = async_engine

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/admin/metrics")
    async def admin_metrics() -> dict[str, Any]:
        """控制面指标：PagedAttention 显存块水位、Continuous Batching 队列与累计吞吐。"""
        payload = async_engine.snapshot_metrics()
        payload["model"] = served_model_id
        payload["status"] = "ok"
        return payload

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": served_model_id,
                    "object": "model",
                    "created": 1700000000,
                    "owned_by": "l0",
                    "type": "chat",
                    # 模型能力元数据：供 L1 聚合与 L4 上下文预算使用
                    "context_length": engine.sched_cfg.max_model_len,
                    "max_output_tokens": engine.sched_cfg.max_model_len,
                },
                {
                    "id": f"{served_model_id}-embedding",
                    "object": "model",
                    "created": 1700000000,
                    "owned_by": "l0",
                    "type": "embedding",
                    "context_length": engine.sched_cfg.max_model_len,
                    "dimensions": engine.model_cfg.hidden_size,
                },
            ],
        }

    @app.post("/v1/embeddings")
    async def embeddings(req: EmbeddingsRequest, raw_request: Request) -> Response:
        """OpenAI 兼容 embeddings：复用已加载的 Qwen3 权重做 mean-pooling 句向量。"""
        raw_input = req.input
        if isinstance(raw_input, str):
            texts = [raw_input]
        elif isinstance(raw_input, list) and all(isinstance(x, str) for x in raw_input):
            texts = list(raw_input)
        else:
            raise HTTPException(status_code=400, detail="input 必须是字符串或字符串数组")
        if not texts:
            raise HTTPException(status_code=400, detail="input 不能为空")
        trace_id = raw_request.headers.get("x-trace-id") or generate_trace_id()
        t0 = time.perf_counter()
        try:
            vectors = embed_texts(engine, texts)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"embedding 失败: {exc}") from exc
        tokens = count_tokens(engine, texts)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        record_llm_trace(
            trace_id=trace_id,
            span_id=generate_span_id(),
            parent_id=raw_request.headers.get("x-parent-span-id"),
            model=req.model or f"{served_model_id}-embedding",
            input_tokens=tokens,
            output_tokens=0,
            latency_ms=latency_ms,
            status="ok",
            attrs={"endpoint": "embeddings", "batch": len(texts)},
        )
        return JSONResponse(
            content={
                "object": "list",
                "data": [
                    {"object": "embedding", "index": i, "embedding": vec}
                    for i, vec in enumerate(vectors)
                ],
                "model": req.model or f"{served_model_id}-embedding",
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
            },
            headers={"X-Trace-Id": trace_id},
        )

    @app.post("/v1/rerank")
    async def rerank_endpoint(req: RerankRequest, raw_request: Request) -> Response:
        """OpenAI 风格 rerank：返回 {results:[{index, relevance_score}]}。"""
        if not req.query or not req.documents:
            raise HTTPException(status_code=400, detail="query 与 documents 不能为空")
        trace_id = raw_request.headers.get("x-trace-id") or generate_trace_id()
        t0 = time.perf_counter()
        results = rerank(engine, req.query, req.documents, top_n=req.top_n)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        tokens = count_tokens(engine, [req.query, *req.documents])
        record_llm_trace(
            trace_id=trace_id,
            span_id=generate_span_id(),
            parent_id=raw_request.headers.get("x-parent-span-id"),
            model=req.model or f"{served_model_id}-rerank",
            input_tokens=tokens,
            output_tokens=0,
            latency_ms=latency_ms,
            status="ok",
            attrs={"endpoint": "rerank", "documents": len(req.documents)},
        )
        return JSONResponse(
            content={
                "model": req.model or f"{served_model_id}-rerank",
                "results": results,
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
            },
            headers={"X-Trace-Id": trace_id},
        )

    @app.post("/v1/count_tokens")
    async def count_tokens_endpoint(req: CountTokensRequest) -> dict[str, Any]:
        """按模型 tokenizer 口径返回 input_tokens，供调用方做上下文预算。"""
        raw_input = req.input
        if isinstance(raw_input, str):
            texts = [raw_input]
        elif isinstance(raw_input, list) and all(isinstance(x, str) for x in raw_input):
            texts = list(raw_input)
        else:
            raise HTTPException(status_code=400, detail="input 必须是字符串或字符串数组")
        return {"input_tokens": count_tokens(engine, texts), "model": req.model or served_model_id}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, raw_request: Request) -> Response:
        trace_id = raw_request.headers.get("x-trace-id") or generate_trace_id()
        parent_id = raw_request.headers.get("x-parent-span-id") or raw_request.headers.get("x-span-id")
        span_id = generate_span_id()
        t0 = time.perf_counter()

        if not req.messages:
            raise HTTPException(status_code=400, detail="messages 不能为空")

        norm_msgs = strip_think_tags_in_messages(normalize_messages(req.messages))
        enable_thinking = req.resolve_enable_thinking()
        tools = resolve_tools(req)
        try:
            prompt_text = engine.tokenizer.apply_chat_template(
                norm_msgs,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
                tools=tools,
            )
            prompt_token_ids = engine.tokenizer.encode(prompt_text)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"对话模板渲染失败: {e}")

        # 关闭思考时模板已预填 <think>\n\n</think>\n\n，无需再做标签解析；
        # 开启或未显式指定时模型会输出 <think>...</think>，需拆成 reasoning 字段。
        expect_think_tag = enable_thinking is not False
        parser = ThinkTagParser(expect_think_tag=expect_think_tag)

        max_tok = req.max_completion_tokens if req.max_completion_tokens is not None else req.max_tokens
        if max_tok is None:
            max_tok = 512
        max_tok = max(1, int(max_tok))

        prompt_len = len(prompt_token_ids)
        max_model_len = engine.sched_cfg.max_model_len
        if prompt_len >= max_model_len:
            raise HTTPException(
                status_code=400,
                detail=f"prompt ({prompt_len}) 超过 max_model_len ({max_model_len})",
            )
        # 输出预算不足时自动钳位 max_tokens（而不是拒绝整个请求），
        # 保证 Pi 等客户端在上下文接近上限时仍能继续对话。
        available = max_model_len - prompt_len
        if max_tok > available:
            max_tok = available

        params = SamplingParams(
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            max_tokens=max_tok,
        )

        req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created_ts = int(time.time())

        if req.stream:
            async def sse_stream() -> AsyncIterator[str]:
                output_tokens: list[int] = []
                prev_raw = ""
                finish_reason = "stop"
                err_msg: str | None = None
                tool_parser = ToolCallStreamParser()
                tool_calls: list[dict[str, Any]] = []
                queue = await async_engine.add_request(req_id, prompt_token_ids, params)

                def sse_chunk(delta_obj: dict[str, Any], finish: str | None = None) -> str:
                    payload = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": delta_obj, "finish_reason": finish}],
                    }
                    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

                def feed_content(content_delta: str) -> tuple[str, list[dict[str, Any]]]:
                    """把正文增量送入工具调用解析器；完整块转成带 index 的 delta.tool_calls。"""
                    if not content_delta:
                        return "", []
                    emitted_text, new_calls = tool_parser.feed(content_delta)
                    start_index = len(tool_calls)
                    tool_calls.extend(new_calls)
                    return emitted_text, to_stream_deltas(new_calls, start_index)

                def emit_delta(
                    reasoning_delta: str = "",
                    content_delta: str = "",
                    tool_delta: list[dict[str, Any]] | None = None,
                ) -> str:
                    delta_obj: dict[str, Any] = {}
                    if reasoning_delta:
                        delta_obj["reasoning_content"] = reasoning_delta
                    if content_delta:
                        delta_obj["content"] = content_delta
                    if tool_delta:
                        delta_obj["tool_calls"] = tool_delta
                    return sse_chunk(delta_obj) if delta_obj else ""

                try:
                    # 首包：空 delta + role
                    yield sse_chunk({"role": "assistant", "content": ""})

                    while True:
                        token_id, reason = await queue.get()
                        if token_id is not None:
                            output_tokens.append(token_id)
                            cur_text = engine.tokenizer.decode(output_tokens, skip_special_tokens=True)
                            # 多字节 UTF-8 字符跨 token 时，未完成部分会被解码为 U+FFFD；
                            # 暂缓输出尾部替换符，等后续 token 补齐后再发，避免流式乱码。
                            stable_text = cur_text.rstrip("\ufffd")
                            if stable_text.startswith(prev_raw):
                                raw_delta = stable_text[len(prev_raw):]
                                prev_raw = stable_text
                            else:
                                raw_delta = ""
                            if raw_delta:
                                r_delta, c_delta = parser.feed(raw_delta)
                                c_out, tool_delta = feed_content(c_delta)
                                chunk_str = emit_delta(
                                    reasoning_delta=r_delta,
                                    content_delta=c_out,
                                    tool_delta=tool_delta,
                                )
                                if chunk_str:
                                    yield chunk_str

                        if reason is not None:
                            finish_reason = reason
                            break

                    # 流结束：把暂缓的尾部（含可能的 U+FFFD / think / tool_call 标签）一次性补齐
                    final_text = engine.tokenizer.decode(output_tokens, skip_special_tokens=True)
                    if final_text.startswith(prev_raw) and len(final_text) > len(prev_raw):
                        r_tail, c_tail = parser.feed(final_text[len(prev_raw):])
                        prev_raw = final_text
                    else:
                        r_tail, c_tail = "", ""
                    r_flush, c_flush = parser.flush()
                    c_out1, tool_delta1 = feed_content(c_tail)
                    c_out2, tool_delta2 = feed_content(c_flush)
                    c_out3 = tool_parser.flush()
                    if tool_calls and finish_reason != "error":
                        finish_reason = "tool_calls"
                    chunk_str = emit_delta(
                        reasoning_delta=r_tail + r_flush,
                        content_delta=c_out1 + c_out2 + c_out3,
                        tool_delta=tool_delta1 + tool_delta2,
                    )
                    if chunk_str:
                        yield chunk_str

                    # 结束包
                    yield sse_chunk({}, finish=finish_reason)
                    include_usage = bool((req.stream_options or {}).get("include_usage"))
                    if include_usage:
                        usage_chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": req.model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": len(prompt_token_ids),
                                "completion_tokens": len(output_tokens),
                                "total_tokens": len(prompt_token_ids) + len(output_tokens),
                            },
                        }
                        yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"

                except asyncio.CancelledError:
                    err_msg = "Client cancelled"
                    async_engine.abort_request(req_id)
                    raise
                except Exception as e:
                    err_msg = str(e)
                    async_engine.abort_request(req_id)
                    raise
                finally:
                    sched_req = async_engine.get_request(req_id)
                    ttft = sched_req.ttft if sched_req else None
                    async_engine.cleanup_request(req_id)
                    latency = (time.perf_counter() - t0) * 1000.0
                    status = "ok" if err_msg is None else "error"
                    record_llm_trace(
                        trace_id=trace_id,
                        span_id=span_id,
                        parent_id=parent_id,
                        model=served_model_id,
                        input_tokens=len(prompt_token_ids),
                        output_tokens=len(output_tokens),
                        latency_ms=latency,
                        status=status,
                        error=err_msg,
                        attrs={
                            "stream": True,
                            "finish_reason": finish_reason,
                            "tool_calls": len(tool_calls),
                            "ttft_ms": round(ttft * 1000.0, 2) if ttft is not None else None,
                        },
                    )

            return StreamingResponse(
                sse_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Trace-Id": trace_id,
                },
            )

        # 非流式生成
        queue = await async_engine.add_request(req_id, prompt_token_ids, params)
        output_tokens: list[int] = []
        finish_reason = "stop"
        err_msg: str | None = None
        tool_calls: list[dict[str, Any]] = []
        content_text = ""
        reasoning_text = ""
        try:
            while True:
                token_id, reason = await queue.get()
                if token_id is not None:
                    output_tokens.append(token_id)
                if reason is not None:
                    finish_reason = reason
                    break
            final_text = engine.tokenizer.decode(output_tokens, skip_special_tokens=True)
            reasoning_text, answer_text = (
                split_think_tags(final_text)
                if expect_think_tag
                else ("", final_text)
            )
            content_text, tool_calls = parse_tool_calls(answer_text)
            if tool_calls and finish_reason != "error":
                finish_reason = "tool_calls"
        except asyncio.CancelledError:
            err_msg = "Client cancelled"
            async_engine.abort_request(req_id)
            raise
        except Exception as e:
            err_msg = str(e)
            async_engine.abort_request(req_id)
            raise HTTPException(status_code=500, detail=f"推理异常: {e}")
        finally:
            sched_req = async_engine.get_request(req_id)
            ttft = sched_req.ttft if sched_req else None
            async_engine.cleanup_request(req_id)
            latency = (time.perf_counter() - t0) * 1000.0
            status = "ok" if err_msg is None else "error"
            record_llm_trace(
                trace_id=trace_id,
                span_id=span_id,
                parent_id=parent_id,
                model=served_model_id,
                input_tokens=len(prompt_token_ids),
                output_tokens=len(output_tokens),
                latency_ms=latency,
                status=status,
                error=err_msg,
                attrs={
                    "stream": False,
                    "finish_reason": finish_reason,
                    "tool_calls": len(tool_calls),
                    "ttft_ms": round(ttft * 1000.0, 2) if ttft is not None else None,
                },
            )

        msg: dict[str, Any] = {
            "role": "assistant",
            "content": content_text,
        }
        if reasoning_text:
            msg["reasoning_content"] = reasoning_text
        if tool_calls:
            msg["tool_calls"] = tool_calls
        resp_data = {
            "id": req_id,
            "object": "chat.completion",
            "created": created_ts,
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": msg,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt_token_ids),
                "completion_tokens": len(output_tokens),
                "total_tokens": len(prompt_token_ids) + len(output_tokens),
            },
        }
        return JSONResponse(content=resp_data, headers={"X-Trace-Id": trace_id})

    return app


def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    model_dir: str | Path = "models/Qwen3-0.6B",
    device: str | None = None,
) -> None:
    """启动 L0 推理引擎 HTTP 服务。"""
    _root = str(Path(__file__).resolve().parents[2])
    if _root not in sys.path: sys.path.insert(0, _root)
    from platform_bridge.log_config import configure_logging
    configure_logging("L0", "l0-inference")
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] 正在从 {model_dir} 加载模型到 {dev}...")
    model = load_model(model_dir, device=dev)
    tokenizer = TokenizerWrapper.from_dir(model_dir)
    sched_cfg = SchedulerConfig.from_env()
    engine = Engine(model=model, tokenizer=tokenizer, sched_cfg=sched_cfg, device=dev)
    model_id = Path(model_dir).name.lower().replace("_", "-")
    app = create_app(engine, model_id=model_id)
    print(f"[INFO] L0 服务启动于 http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info",
                log_config=None)  # 沿用根 JSON Formatter（含 trace_id）
