"""OpenAI 兼容协议层：拆分 Qwen3 <think>...</think> 推理块与正文。"""
from __future__ import annotations

OPEN_TAG = "<think>"
CLOSE_TAG = "</think>"


def _pending_suffix_prefix(text: str, prefix: str) -> int:
    """返回 text 末尾与 prefix 前缀重合的最大长度（不含完整 prefix）。"""
    limit = min(len(text), len(prefix) - 1)
    for length in range(limit, 0, -1):
        if text.endswith(prefix[:length]):
            return length
    return 0


class ThinkTagParser:
    """流式解析 <think>...</think>，把输出拆成 (reasoning_content, content)。

    状态机：prefix → thinking → content。允许标签跨多次 feed 的 token 边界。
    当输出不含 <think>（例如 enable_thinking=False 时模板已预填空思考块），
    全部文本作为 content 输出。
    """

    def __init__(self, expect_think_tag: bool = True) -> None:
        self._state = "prefix" if expect_think_tag else "content"
        self._buf = ""

    def feed(self, text: str) -> tuple[str, str]:
        """输入一段增量文本，返回 (reasoning_delta, content_delta)。"""
        if not text:
            return "", ""
        self._buf += text
        reasoning = ""
        content = ""
        while self._buf:
            if self._state == "prefix":
                if OPEN_TAG.startswith(self._buf):
                    break  # 可能是 <think> 的前缀，继续缓存
                if self._buf.startswith(OPEN_TAG):
                    self._buf = self._buf[len(OPEN_TAG):]
                    self._state = "thinking"
                    continue
                content += self._buf
                self._buf = ""
                self._state = "content"
                break
            if self._state == "thinking":
                idx = self._buf.find(CLOSE_TAG)
                if idx >= 0:
                    reasoning += self._buf[:idx]
                    self._buf = self._buf[idx + len(CLOSE_TAG):]
                    self._state = "content"
                    continue
                keep = _pending_suffix_prefix(self._buf, CLOSE_TAG)
                emit_len = len(self._buf) - keep
                if emit_len:
                    reasoning += self._buf[:emit_len]
                    self._buf = self._buf[emit_len:]
                break
            content += self._buf
            self._buf = ""
            break
        return reasoning, content

    def flush(self) -> tuple[str, str]:
        """流结束时输出剩余缓冲（标签未闭合时剩余部分归入 reasoning）。"""
        if not self._buf:
            return "", ""
        leftover = self._buf
        self._buf = ""
        if self._state == "thinking":
            return leftover, ""
        return "", leftover

    @property
    def state(self) -> str:
        return self._state


def split_think_tags(text: str) -> tuple[str, str]:
    """将完整输出文本拆为 (reasoning_content, content)。"""
    parser = ThinkTagParser(expect_think_tag=True)
    r, c = parser.feed(text)
    r2, c2 = parser.flush()
    return r + r2, c + c2


def strip_think_tags_in_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """剥离历史 assistant 正文中的 <think>...</think>，避免多轮回放污染模板。"""
    out: list[dict[str, str]] = []
    for msg in messages:
        if msg.get("role") == "assistant" and OPEN_TAG in msg.get("content", ""):
            _, clean = split_think_tags(msg["content"])
            out.append({**msg, "content": clean})
        else:
            out.append(msg)
    return out
