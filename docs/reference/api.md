# L0 推理引擎 · HTTP API 参考

> 事实清单，无解说；原理见 [`../explanation/`](../explanation/README.md) 或 `../../ARCHITECTURE.md`。
> 服务默认 `http://127.0.0.1:8000`，由 `python cli.py serve` 启动（`--host` / `--port` 可改）。

## 概览

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/healthz` | 存活探针 |
| `GET` | `/admin/metrics` | 控制面指标：分页 KV 显存块水位、调度队列（Running/Waiting）与 TTFT/吞吐统计 |
| `GET` | `/v1/models` | OpenAI 兼容模型列表 |
| `POST` | `/v1/chat/completions` | 对话补全（流式 SSE / 非流式 JSON，支持工具调用） |

CORS：`allow_origins=["*"]`，允许全部方法与请求头。

## `GET /healthz`

```json
{"status": "ok"}
```

## `GET /v1/models`

```json
{
  "object": "list",
  "data": [{"id": "qwen3-0.6b", "object": "model", "created": 1700000000, "owned_by": "l0"}]
}
```

## `GET /admin/metrics`

```json
{
  "status": "ok", "model": "qwen3-0.6b",
  "kv_cache": {"num_blocks": 256, "used_blocks": 3, "free_blocks": 253, "block_size": 16, "utilization": 0.0117},
  "scheduler": {"running": 1, "waiting": 0, "max_num_seqs": 8, "max_num_batched_tokens": 2048, "max_model_len": 4096},
  "requests": {"total": 10, "completed": 9, "active": 1, "prompt_tokens": 120, "output_tokens": 240,
               "avg_ttft_ms": 58.4, "avg_latency_ms": 512.3, "tokens_per_s": 12.5, "uptime_s": 19.2}
}
```

- `kv_cache` 直接读取 `BlockManager.num_allocated_blocks / num_free_blocks / num_blocks`，满足块守恒定律；
- `scheduler.running/waiting` 为 `Scheduler` 实时队列长度；
- `requests.avg_ttft_ms` 来自请求对象的 `first_token_at - created_at`（SSE 流式 Trace `attrs.ttft_ms` 同源），
  仅统计产生过首 token 的已完成请求。

## `POST /v1/chat/completions`

### 请求头

| 头 | 说明 |
|---|---|
| `Content-Type` | `application/json` |
| `X-Trace-Id` | 可选；沿用上游 trace id，未传则服务端生成 `tr_<16hex>`，响应头回传 |
| `X-Parent-Span-Id` / `X-Span-Id` | 可选；作为 Trace 事件 `parent_id` |

### 请求体字段（`ChatCompletionRequest`，`extra="ignore"`）

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `model` | string | `"qwen3-0.6b"` | 回显在响应中，不用于路由（单模型） |
| `messages` | list[ChatMessage] | `[]` | 不能为空；支持 `role` / `content`（字符串、文本段列表或 `null`）、`tool_calls`、`tool_call_id`、`name`、`reasoning_content` |
| `temperature` | float | `0.7` | 采样温度 |
| `top_p` | float | `1.0` | nucleus 采样 |
| `top_k` | int | `0` | `0` 表示不启用 |
| `max_tokens` / `max_completion_tokens` | int \| null | `null`→`512` | 输出预算；`max_completion_tokens` 优先；`>=1`，超出剩余上下文时自动钳位 |
| `stream` | bool | `false` | 是否 SSE 流式 |
| `stop` | list[str] \| str \| null | `null` | 停止串 |
| `stream_options.include_usage` | bool | `false` | 流式末尾追加 usage chunk |
| `chat_template_kwargs.enable_thinking` | bool | — | Qwen3 模板思考开关 |
| `enable_thinking` | bool \| null | `null` | 优先级高于 `chat_template_kwargs` |
| `reasoning_effort` | string \| null | `null` | `none`/`off` 视为关闭思考，其余视为开启；优先级最低 |
| `tools` | list[ToolSpec] \| null | `null` | OpenAI function 格式 `[{"type":"function","function":{name,description,parameters}}]` |
| `tool_choice` | any | `null` | `"none"` 不渲染工具；`{"type":"function","function":{"name":"x"}}` 仅注入指定工具；`"auto"` / `"required"` 注入全部（`required` 不做解码期强制） |

思考开关解析优先级：`enable_thinking` > `chat_template_kwargs.enable_thinking` > `reasoning_effort` > 模板默认（开启）。
`reasoning_content` 与 `content` 由 `api/thinking.py` 的 `ThinkTagParser` 拆分；工具调用由 `api/tool_calls.py` 解析，原理见 [`../explanation/tool-call-protocol.md`](../explanation/tool-call-protocol.md)。

### 非流式响应

```json
{
  "id": "chatcmpl-<16hex>",
  "object": "chat.completion",
  "created": 1700000000,
  "model": "qwen3-0.6b",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "",
      "reasoning_content": "...",
      "tool_calls": [{"id": "call_<16hex>", "type": "function", "function": {"name": "add", "arguments": "{\"a\": 12, \"b\": 7}"}}]
    },
    "finish_reason": "tool_calls"
  }],
  "usage": {"prompt_tokens": 187, "completion_tokens": 26, "total_tokens": 213}
}
```

`reasoning_content` 仅在有思考内容时出现；`tool_calls` 仅在有工具调用时出现；有工具调用时 `finish_reason` 覆盖为 `"tool_calls"`（否则为 `stop` / `length`）。响应头含 `X-Trace-Id`。

### 流式响应

`Content-Type: text/event-stream`，每行 `data: <json>\n\n`，以 `data: [DONE]\n\n` 终止。响应头含 `X-Trace-Id`、`Cache-Control: no-cache`、`Connection: keep-alive`。

- 首包：`choices[0].delta = {"role": "assistant", "content": ""}`，`finish_reason: null`；
- 增量包：`delta` 可含 `reasoning_content`、`content`、`tool_calls`（多项带递增 `index`、`id`、`type`、`function{name, arguments}`）；
- 结束包：`choices[0].delta = {}`，`finish_reason` 为 `stop` / `length` / `tool_calls` / `error`；
- 若 `stream_options.include_usage=true`，结束包后再发 `choices: []` 且带 `usage` 的 chunk；
- 多字节 UTF-8 跨 token 时暂缓尾部 U+FFFD，流结束一次性补齐。

### 错误响应

| 状态码 | 场景 | 示例 `detail` |
|---|---|---|
| `400` | `messages` 为空 | `"messages 不能为空"` |
| `400` | chat template 渲染失败 | `"对话模板渲染失败: ..."` |
| `400` | prompt 长度 ≥ `max_model_len`（默认 12288） | `"prompt (N) 超过 max_model_len (12288)"` |
| `500` | 非流式推理异常 | `"推理异常: ..."` |

FastAPI 标准错误体：`{"detail": "..."}`。流式路径内部异常会向活跃队列广播 `error` 终止信号。

## Trace 事件

每次 `/v1/chat/completions`（流式与非流式均记录）向 `$AICODING_TRACE_DIR/trace.jsonl` 追加一条 `layer="L0", kind="llm", name="chat_completion"` 事件；`attrs` 含 `stream`、`finish_reason`、`tool_calls`（计数）、`ttft_ms`。详见 [`storage.md`](storage.md)。
