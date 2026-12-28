"""Trace 追踪模块：记录 L0 层的 llm 事件到 JSONL 文件。"""
from __future__ import annotations

import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def generate_trace_id() -> str:
    """生成一个符合格式的 trace_id。"""
    return f"tr_{uuid.uuid4().hex[:16]}"


def generate_span_id() -> str:
    """生成一个符合格式的 span_id。"""
    return f"sp_{uuid.uuid4().hex[:16]}"


def resolve_trace_path() -> Path:
    """根据 AICODING_TRACE_DIR 环境变量解析 trace.jsonl 路径。"""
    trace_dir_env = os.environ.get("AICODING_TRACE_DIR", "./traces")
    path = Path(trace_dir_env)
    if path.suffix == ".jsonl":
        return path
    return path / "trace.jsonl"


def append_trace_event(event: dict[str, Any], path: Path | None = None) -> None:
    """写一条 Trace 事件：db 模式直写 PG traces.spans，否则追加 JSONL。"""
    if os.environ.get("AICODING_TRACE_BACKEND", "file").lower() == "db":
        try:
            root = str(Path(__file__).resolve().parents[2])
            if root not in sys.path:
                sys.path.insert(0, root)
            from platform_bridge.trace_client import write_event
            write_event(event)
            return
        except Exception as exc:  # noqa: BLE001
            import sys as _sys
            print(f"[WARN] event=degrade component=trace_db reason=insert_failed fallback=none trace_id={event.get('trace_id')} error={exc}", file=_sys.stderr)
            return
    target = path or resolve_trace_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, ensure_ascii=False) + "\n"
        with open(target, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception as e:
        # Trace 写入失败不应中断正常业务流程
        print(f"[WARN] 写入 trace 失败: {e}", file=sys.stderr)


def record_llm_trace(
    *,
    trace_id: str,
    span_id: str,
    parent_id: str | None = None,
    model: str = "",
    input_tokens: int = 0,
    output_tokens: int = 0,
    latency_ms: float = 0.0,
    status: str = "ok",
    error: str | None = None,
    attrs: dict[str, Any] | None = None,
    now: datetime | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """构造并记录一条 L0 层的 llm Trace 事件。"""
    ts = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    event: dict[str, Any] = {
        "ts": ts,
        "trace_id": trace_id,
        "span_id": span_id,
        "parent_id": parent_id,
        "layer": "L0",
        "kind": "llm",
        "name": "chat_completion",
        "model": model or None,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": 0.0,
        "latency_ms": round(latency_ms, 2),
        "status": status,
        "error": error,
        "attrs": attrs or {},
    }
    append_trace_event(event, path=path)
    return event
