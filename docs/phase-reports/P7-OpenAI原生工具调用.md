# L0 · P7 阶段报告：为 L2 补齐 OpenAI 原生工具调用

## 目标

L2 Agent loop 需要模型返回 `tool_calls`；按「每层最小 MVP、下层需要时补齐」原则，在 L0 API/模板层补齐工具调用协议，不动模型/引擎/调度。

## 做了什么

- `api/tool_calls.py`：`ToolCallStreamParser`（流式 `<tool_call>` 状态机）、`parse_tool_calls`（非流式复用）、`to_stream_deltas`、`make_tool_call`。
- `api/app.py`：新增 `tools` / `tool_choice` 字段；`ChatMessage` 支持 `tool_calls` / `tool_call_id` / `name` / `reasoning_content`；`normalize_messages` 保留工具字段；`resolve_tools` 处理 `tool_choice`；流式 `delta.tool_calls` 与非流式 `finish_reason="tool_calls"`；Trace `attrs.tool_calls` 计数。
- `tests/test_tool_calls.py` 15 项测试（FakeEngine + 真实 tokenizer，无 GPU 依赖）。
- 设计原理写入 `docs/explanation/tool-call-protocol.md`（原 `docs/design.md` §7）。

## 遇到的问题与解决

- 标签跨 token 边界被拆断：`ToolCallStreamParser` 暂存尾部可能是标签前缀的片段；非法 JSON / 缺 name / 未闭合块按正文回退，不产生假调用。
- 思考文本中误触发 `<tool_call>`：先经 `ThinkTagParser` 拆出 `reasoning_content`，再对正文解析工具调用。
- `tool_choice="required"` 强制：Qwen3-0.6B 无 grammar 约束解码，为避免引入 xgrammar/outlines 新依赖，`required` 仅作提示语义透传，严格强制由上层校验/重试补齐。

## 验收对照

| 验收项 | 结果 |
|---|---|
| 真实模型非流式工具调用 | ✅ `finish_reason="tool_calls"`、`add({"a":12,"b":7})` |
| 回填 `role="tool"` 结果 | ✅ `finish_reason="stop"`、答案 `19` |
| 流式 `delta.tool_calls` + `include_usage` | ✅ 与 `[DONE]` 正常终结 |
| 经 L1 网关透传 | ✅ 非流式/流式同名同参数 |
| 测试套件 | ✅ 56/56（28.08s） |
