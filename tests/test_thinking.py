"""P6 验收测试：Qwen3 思考协议、思考强度开关与上下文边界。"""
from __future__ import annotations

import json

from l0.api.thinking import ThinkTagParser, split_think_tags


def test_split_think_tags_complete() -> None:
    """完整输出拆分为 reasoning_content 与正文。"""
    r, c = split_think_tags("<think>\n思考过程\n</think>\n\n最终答案")
    assert r == "\n思考过程\n"
    assert c == "\n\n最终答案"


def test_split_think_tags_without_open_tag() -> None:
    """无 <think> 标签（思考关闭）时全部作为正文。"""
    r, c = split_think_tags("地球绕太阳公转。")
    assert r == ""
    assert c == "地球绕太阳公转。"


def test_streaming_parser_across_token_boundaries() -> None:
    """标签跨多次增量边界时，reasoning 与 content 不串扰。"""
    parser = ThinkTagParser(expect_think_tag=True)
    pieces = ["<thi", "nk>\n推理", "内容<", "/thi", "nk>\n\n回答", "正文"]
    reasoning = ""
    content = ""
    for p in pieces:
        r, c = parser.feed(p)
        reasoning += r
        content += c
    r, c = parser.flush()
    assert reasoning + r == "\n推理内容"
    assert content + c == "\n\n回答正文"


def test_streaming_parser_unclosed_think_tag() -> None:
    """未闭合 <think> 时剩余文本归入 reasoning，正文为空。"""
    parser = ThinkTagParser()
    r1, c1 = parser.feed("<think>半截思考")
    r2, c2 = parser.flush()
    assert r1 + r2 == "半截思考"
    assert c1 + c2 == ""


def test_streaming_parser_thinking_disabled() -> None:
    """expect_think_tag=False 时文本全部作为正文直接输出。"""
    parser = ThinkTagParser(expect_think_tag=False)
    r, c = parser.feed("<think>\n\n</think>\n\n1+1=2")
    assert r == ""
    assert c == "<think>\n\n</think>\n\n1+1=2"
