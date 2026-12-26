# L0 · 使用 OpenAI 原生工具调用

> 目标：在 L0 `/v1/chat/completions` 上传入 `tools`，获取 `tool_calls`，并把工具执行结果回填到下一轮。
> L0 **只渲染与解析**工具调用，**不执行工具**；执行与权限由 L2 负责。协议原理见 [`../explanation/tool-call-protocol.md`](../explanation/tool-call-protocol.md)。

## 1. 发起带 tools 的请求

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3-0.6b",
    "chat_template_kwargs": {"enable_thinking": false},
    "temperature": 0,
    "max_tokens": 256,
    "tools": [{"type": "function", "function": {
      "name": "add",
      "description": "计算两个整数之和",
      "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}
    }}],
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Use the add tool to compute 12 + 7."}
    ]
  }'
```

期望：`finish_reason="tool_calls"`，`message.content=""`，
`message.tool_calls=[{"id":"call_...","type":"function","function":{"name":"add","arguments":"{\"a\": 12, \"b\": 7}"}}]`。

## 2. 回填工具结果

把 assistant 的 `tool_calls` 与 `role="tool"` 消息追加到 `messages` 后再调用：

```json
{"role": "assistant", "tool_calls": [{"id": "call_...", "type": "function", "function": {"name": "add", "arguments": "{\"a\": 12, \"b\": 7}"}}]},
{"role": "tool", "tool_call_id": "call_...", "name": "add", "content": "19"}
```

Qwen3 模板把 `role="tool"` 渲染为 `<tool_response>19</tool_response>`，模型据此给出正文答案，`finish_reason="stop"`。

## 3. `tool_choice` 行为

| 值 | 行为 |
|---|---|
| `"none"` | 不把 tools 注入模板，模型看不到工具定义 |
| `{"type":"function","function":{"name":"add"}}` | 仅注入同名工具 |
| `"auto"` / `"required"` | 注入全部工具；`required` **不做解码期强制**（无约束解码依赖），需严格强制时由上层校验/重试 |

## 4. 流式工具调用

设 `"stream": true` 即可得到 `delta.tool_calls`，每项含递增 `index`、`id`、`type`、`function{name, arguments}`，
结束包 `finish_reason="tool_calls"`；配合 `stream_options.include_usage=true` 仍会在末尾发送 usage chunk。

## 5. 容错边界

- 非法 JSON、缺 `name`、未闭合 `<tool_call>` 块：**不产生假调用**，原文回退到 `content`；
- 思考协议兼容：先经 `ThinkTagParser` 拆出 `reasoning_content`，再解析正文工具调用，
  思考文本中的 `<tool_call>` 不会被误解析；
- Trace `attrs.tool_calls` 记录解析出的工具调用数量。

完整字段见 [`../reference/api.md`](../reference/api.md)，实测数据见 `../../findings.md` §9。
