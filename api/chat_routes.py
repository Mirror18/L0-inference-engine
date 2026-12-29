"""Chat Completions 端点（流式/非流式 + 思考解析 + 工具调用）。"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from api.engine_runtime import AsyncEngine
from api.schemas import (
    ChatCompletionRequest,
    content_to_text,
    normalize_messages,
    resolve_tools,
)
from api.thinking import ThinkTagParser, split_think_tags, strip_think_tags_in_messages
from api.tool_calls import ToolCallStreamParser, parse_tool_calls, to_stream_deltas
from api.trace import generate_span_id, generate_trace_id, record_llm_trace
from engine.engine import Engine
from engine.scheduler import SamplingParams


def register_chat_routes(
    app: FastAPI,
    *,
    engine: Engine,
    async_engine: AsyncEngine,
    served_model_id: str,
) -> None:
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
