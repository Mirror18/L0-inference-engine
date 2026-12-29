"""请求/响应 Pydantic 模型与消息/工具归一化纯函数。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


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

