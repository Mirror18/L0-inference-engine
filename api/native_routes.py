"""L0 控制面与原生端点：/healthz、/admin/metrics、/v1/models、embeddings、rerank、count_tokens。"""

from __future__ import annotations

import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from api.engine_runtime import AsyncEngine
from api.schemas import CountTokensRequest, EmbeddingsRequest, RerankRequest
from api.trace import generate_span_id, generate_trace_id, record_llm_trace
from engine.engine import Engine
from model.embedding import count_tokens, embed_texts, rerank


def register_native_routes(
    app: FastAPI,
    *,
    engine: Engine,
    async_engine: AsyncEngine,
    served_model_id: str,
) -> None:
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

