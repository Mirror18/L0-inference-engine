"""FastAPI 应用工厂：组装依赖、注册路由与生命周期（路由实现见 native_routes / chat_routes）。"""

from __future__ import annotations

import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.chat_routes import register_chat_routes
from api.engine_runtime import AsyncEngine
from api.native_routes import register_native_routes
from api.schemas import (
    ChatCompletionRequest,
    ChatMessage,
    CountTokensRequest,
    EmbeddingsRequest,
    RerankRequest,
    ToolCallFunction,
    ToolCallMessage,
    ToolFunction,
    ToolSpec,
    content_to_text,
    normalize_messages,
    resolve_tools,
)
from engine.engine import Engine
from model.loader import load_model

logger = logging.getLogger("l0.api")

__all__ = [
    "AsyncEngine",
    "ChatCompletionRequest",
    "ChatMessage",
    "CountTokensRequest",
    "EmbeddingsRequest",
    "RerankRequest",
    "ToolCallFunction",
    "ToolCallMessage",
    "ToolFunction",
    "ToolSpec",
    "content_to_text",
    "create_app",
    "normalize_messages",
    "resolve_tools",
    "run_server",
]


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


    register_native_routes(
        app, engine=engine, async_engine=async_engine, served_model_id=served_model_id
    )
    register_chat_routes(
        app, engine=engine, async_engine=async_engine, served_model_id=served_model_id
    )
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
