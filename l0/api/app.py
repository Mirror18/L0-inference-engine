"""FastAPI 服务：OpenAI 兼容 /v1/chat/completions、/v1/models 与 /healthz。"""
from __future__ import annotations

import asyncio
import json
import logging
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

from l0.api.thinking import ThinkTagParser, split_think_tags, strip_think_tags_in_messages
from l0.api.trace import (
    generate_span_id,
    generate_trace_id,
    record_llm_trace,
)
from l0.config import SchedulerConfig
from l0.engine.engine import Engine
from l0.engine.scheduler import Request as SchedRequest, SamplingParams
from l0.model.loader import load_model
from l0.model.tokenizer import TokenizerWrapper

logger = logging.getLogger("l0.api")


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: str
    content: Any = ""


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str = "qwen3-0.6b"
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

    def resolve_enable_thinking(self) -> bool | None:
        """解析思考开关：None=模板默认（开启），False=关闭思考，True=开启思考。"""
        if self.enable_thinking is not None:
            return self.enable_thinking
        if self.chat_template_kwargs and "enable_thinking" in self.chat_template_kwargs:
            return bool(self.chat_template_kwargs["enable_thinking"])
        if self.reasoning_effort is not None:
            return self.reasoning_effort not in ("none", "off")
        return None


class AsyncEngine:
    """包装 Engine，在 asyncio 单线程事件循环中驱动连续批处理与请求队列。"""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._queues: dict[str, asyncio.Queue[tuple[int | None, str | None]]] = {}
        self._requests: dict[str, SchedRequest] = {}
        self._new_req_event = asyncio.Event()
        self._step_task: asyncio.Task | None = None
        self._running = False

        # 挂载回调
        self.engine.on_token = self._handle_token
        self.engine.on_finish = self._handle_finish

    def _handle_token(self, req_id: str, token_id: int) -> None:
        q = self._queues.get(req_id)
        if q is not None:
            q.put_nowait((token_id, None))

    def _handle_finish(self, req: SchedRequest) -> None:
        q = self._queues.get(req.req_id)
        if q is not None:
            q.put_nowait((None, req.finish_reason or "stop"))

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


def normalize_messages(messages: list[ChatMessage]) -> list[dict[str, str]]:
    """规范化消息列表为 jinja2 template 可处理的 role / content 字符串字典。"""
    result: list[dict[str, str]] = []
    for msg in messages:
        content = msg.content
        if isinstance(content, list):
            texts: list[str] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    texts.append(part.get("text", ""))
                elif isinstance(part, str):
                    texts.append(part)
            content_str = "".join(texts)
        elif isinstance(content, str):
            content_str = content
        else:
            content_str = str(content)
        result.append({"role": msg.role, "content": content_str})
    return result


def create_app(engine: Engine) -> FastAPI:
    """基于 Engine 实例构建 FastAPI 应用。"""
    async_engine = AsyncEngine(engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await async_engine.start()
        yield
        await async_engine.stop()

    app = FastAPI(title="L0 Inference Engine", version="0.1.0", lifespan=lifespan)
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

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": "qwen3-0.6b",
                    "object": "model",
                    "created": 1700000000,
                    "owned_by": "l0",
                }
            ],
        }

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
        try:
            prompt_text = engine.tokenizer.apply_chat_template(
                norm_msgs, add_generation_prompt=True, enable_thinking=enable_thinking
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
                reasoning_text = ""
                answer_text = ""
                prev_raw = ""
                finish_reason = "stop"
                err_msg: str | None = None
                queue = await async_engine.add_request(req_id, prompt_token_ids, params)
                try:
                    # 首包：空 delta + role
                    first_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": req.model,
                        "choices": [
                            {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
                        ],
                    }
                    yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"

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
                            r_delta, c_delta = parser.feed(raw_delta)
                            reasoning_text += r_delta
                            answer_text += c_delta
                            if r_delta or c_delta:
                                delta_obj: dict[str, Any] = {}
                                if r_delta:
                                    delta_obj["reasoning_content"] = r_delta
                                if c_delta:
                                    delta_obj["content"] = c_delta
                                chunk = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created_ts,
                                    "model": req.model,
                                    "choices": [
                                        {"index": 0, "delta": delta_obj, "finish_reason": None}
                                    ],
                                }
                                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

                        if reason is not None:
                            finish_reason = reason
                            break

                    # 流结束：把暂缓的尾部（含可能的 U+FFFD）一次性补齐
                    final_text = engine.tokenizer.decode(output_tokens, skip_special_tokens=True)
                    if final_text.startswith(prev_raw) and len(final_text) > len(prev_raw):
                        r_tail, c_tail = parser.feed(final_text[len(prev_raw):])
                        prev_raw = final_text
                    else:
                        r_tail, c_tail = "", ""
                    r_flush, c_flush = parser.flush()
                    r_delta = r_tail + r_flush
                    c_delta = c_tail + c_flush
                    if r_delta or c_delta:
                        delta_obj = {}
                        if r_delta:
                            delta_obj["reasoning_content"] = r_delta
                        if c_delta:
                            delta_obj["content"] = c_delta
                        chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

                    # 结束包
                    final_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": req.model,
                        "choices": [
                            {"index": 0, "delta": {}, "finish_reason": finish_reason}
                        ],
                    }
                    yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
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
                        model=req.model,
                        input_tokens=len(prompt_token_ids),
                        output_tokens=len(output_tokens),
                        latency_ms=latency,
                        status=status,
                        error=err_msg,
                        attrs={
                            "stream": True,
                            "finish_reason": finish_reason,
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
        try:
            while True:
                token_id, reason = await queue.get()
                if token_id is not None:
                    output_tokens.append(token_id)
                if reason is not None:
                    finish_reason = reason
                    break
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
                model=req.model,
                input_tokens=len(prompt_token_ids),
                output_tokens=len(output_tokens),
                latency_ms=latency,
                status=status,
                error=err_msg,
                attrs={
                    "stream": False,
                    "finish_reason": finish_reason,
                    "ttft_ms": round(ttft * 1000.0, 2) if ttft is not None else None,
                },
            )

        final_text = engine.tokenizer.decode(output_tokens, skip_special_tokens=True)
        reasoning_text, answer_text = (
            split_think_tags(final_text)
            if expect_think_tag
            else ("", final_text)
        )
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": answer_text,
        }
        if reasoning_text:
            msg["reasoning_content"] = reasoning_text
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
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] 正在从 {model_dir} 加载模型到 {dev}...")
    model = load_model(model_dir, device=dev)
    tokenizer = TokenizerWrapper.from_dir(model_dir)
    sched_cfg = SchedulerConfig.from_env()
    engine = Engine(model=model, tokenizer=tokenizer, sched_cfg=sched_cfg, device=dev)
    app = create_app(engine)
    print(f"[INFO] L0 服务启动于 http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
