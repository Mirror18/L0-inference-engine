"""OpenAI 工具调用协议层：解析 Qwen3 <tool_call> 标签块为 tool_calls（非流式 + 流式）。"""
from __future__ import annotations

import json
import uuid
from typing import Any

OPEN_TAG = "<tool_call>"
CLOSE_TAG = "</tool_call>"


def _pending_suffix_prefix(text: str, prefix: str) -> int:
    """返回 text 末尾与 prefix 前缀重合的最大长度（不含完整 prefix）。"""
    limit = min(len(text), len(prefix) - 1)
    for length in range(limit, 0, -1):
        if text.endswith(prefix[:length]):
            return length
    return 0


def make_tool_call(name: str, arguments: Any) -> dict[str, Any]:
    """构造 OpenAI 格式的单个 tool_call；arguments 统一为 JSON 字符串。"""
    if isinstance(arguments, str):
        arguments_str = arguments
    else:
        arguments_str = json.dumps(arguments, ensure_ascii=False)
    return {
        "id": f"call_{uuid.uuid4().hex[:16]}",
        "type": "function",
        "function": {"name": name, "arguments": arguments_str},
    }


def parse_tool_call_body(raw: str) -> dict[str, Any] | None:
    """解析 <tool_call> 内部 JSON；非法 JSON 或缺少 name 返回 None。"""
    text = raw.strip()
    if not text:
        return None
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    arguments = data.get("arguments", {})
    return make_tool_call(name.strip(), arguments)


class ToolCallStreamParser:
    """流式解析 <tool_call>...</tool_call>：普通文本原样输出，完整调用块转成 tool_call。

    状态机：
      - content：查找 <tool_call>；暂存尾部可能是标签前缀的片段，避免把标签拆到内容里。
      - in_call：累积到 </tool_call>，解析 JSON 为 OpenAI tool_call。
    非法 JSON 块与流结束时未闭合的块都按原文作为 content 输出（不产生假调用）。
    """

    def __init__(self) -> None:
        self._state = "content"
        self._buf = ""

    def feed(self, text: str) -> tuple[str, list[dict[str, Any]]]:
        """输入增量文本，返回 (content_delta, 新完成的 tool_call 列表)。"""
        if not text:
            return "", []
        self._buf += text
        content_parts: list[str] = []
        calls: list[dict[str, Any]] = []
        while self._buf:
            if self._state == "content":
                idx = self._buf.find(OPEN_TAG)
                if idx >= 0:
                    content_parts.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(OPEN_TAG):]
                    self._state = "in_call"
                    continue
                keep = _pending_suffix_prefix(self._buf, OPEN_TAG)
                emit_len = len(self._buf) - keep
                if emit_len:
                    content_parts.append(self._buf[:emit_len])
                    self._buf = self._buf[emit_len:]
                break
            # in_call：等待闭合标签
            idx = self._buf.find(CLOSE_TAG)
            if idx < 0:
                break
            raw_block = self._buf[:idx]
            self._buf = self._buf[idx + len(CLOSE_TAG):]
            self._state = "content"
            call = parse_tool_call_body(raw_block)
            if call is None:
                content_parts.append(f"{OPEN_TAG}{raw_block}{CLOSE_TAG}")
            else:
                calls.append(call)
        return "".join(content_parts), calls

    def flush(self) -> str:
        """流结束：把未闭合的缓冲作为文本吐出（不产生假 tool_call）。"""
        leftover = self._buf
        self._buf = ""
        if self._state == "in_call" and leftover:
            leftover = f"{OPEN_TAG}{leftover}"
        self._state = "content"
        return leftover


def parse_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """非流式解析完整文本，返回 (剩余正文, tool_calls 列表)。"""
    parser = ToolCallStreamParser()
    content, calls = parser.feed(text)
    tail = parser.flush()
    return (content + tail).strip(), calls


def to_stream_deltas(calls: list[dict[str, Any]], start_index: int) -> list[dict[str, Any]]:
    """把完整 tool_call 转成 OpenAI SSE delta.tool_calls 列表（带 index）。"""
    deltas: list[dict[str, Any]] = []
    for offset, call in enumerate(calls):
        deltas.append(
            {
                "index": start_index + offset,
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"],
                },
            }
        )
    return deltas
