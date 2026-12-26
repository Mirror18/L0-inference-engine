# L0 推理引擎 · 工具调用协议（P7，供 L2 使用）

> 原 `docs/design.md` §7。契约与约束见 `../../ARCHITECTURE.md` §6；接口字段见 `../reference/api.md`；实测见 `../../findings.md` §9。

---

## 1. 工具调用协议（P7 补齐，供 L2 使用）

**为什么在 L0 做**：L2 的 Agent loop 需要按模型返回的 `tool_calls` 执行 MCP 工具（BOUNDARY 验收）。
L0 的最小 MVP 只要求 `/v1/chat/completions` 流式/非流式；按「每层最小 MVP、下层需要时补齐」原则，
P7 在 API/模板层补齐 OpenAI 原生工具调用，**不动模型/引擎/调度**（不增加显存与推理热路径开销）。

**请求/消息映射**（`api/app.py`）：

- `ChatMessage` 在 `role` / `content` 之外保留 `tool_calls`（`id` / `type` / `function{name, arguments}`）、
  `tool_call_id`、`name`、`reasoning_content`；`content=None` 归一为 `""`（assistant 只发工具调用时的常见形态）；
- `normalize_messages` 输出给 Qwen3 chat template 的字典保留上述字段：
  assistant `tool_calls` 渲染为 `<tool_call>{"name": ..., "arguments": ...}</tool_call>`，
  `role="tool"` 渲染为 `<|im_start|>user` 包裹的 `<tool_response>...</tool_response>`（Qwen3 模板约定）；
- `tools` 以 OpenAI 格式 `[{"type":"function","function":{name,description,parameters}}]` 交给模板，
  模板在 system 段渲染 `# Tools` + `<tools>` JSON 列表 + `<tool_call>` 输出格式说明。

**`tool_choice` 语义（MVP 取舍）**：

- `"none"`：不把 tools 注入模板（模型看不到工具定义，不会产生工具调用）；
- `{"type":"function","function":{"name":"x"}}`：只注入该工具（按名称过滤）；
- `"auto"` / `"required"`：注入全部工具；**`required` 不做解码期强制**——Qwen3-0.6B 无 grammar 约束解码，
  L0 不引入 xgrammar/outlines 等新依赖（保持最小引擎）；`required` 仅作提示语义透传，
  需严格强制时由上层校验/重试补齐或后续在解码层引入约束解码。

**输出解析**（`api/tool_calls.py`）：

- 模型按模板输出 `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`，一个响应可含多个块；
- `ToolCallStreamParser` 状态机：`content`（查找 `<tool_call>`，暂存尾部可能是标签前缀的片段，避免拆标签）
  → `in_call`（累积到 `</tool_call>`，JSON 解析为 `make_tool_call`）→ 回到 `content`；
- 非流式 `parse_tool_calls` 复用同一状态机，返回（剩余正文, `tool_calls` 列表）；
- 每个 tool_call：`id = call_<16hex>`、`type = "function"`、`function.arguments` 为 JSON 字符串
  （对象自动 `json.dumps`，字符串原样保留）；多个调用返回 `index` 递增的 `delta.tool_calls`；
- 非法 JSON / 缺 name / 未闭合块：**不产生假调用**，原文回退到 `content`（不崩、不吞输出）；
- 非流式：有 tool_calls 时 `finish_reason` 覆盖为 `"tool_calls"`（否则保持 `stop`/`length`）；
  流式：`delta.tool_calls` 带 `index`/`id`/`type`/`function`，结束包 `finish_reason="tool_calls"`；
  `stream_options.include_usage` 的 usage chunk 保持原行为；Trace `attrs` 增加 `tool_calls` 计数；
- 思考协议兼容：先经 `ThinkTagParser` 拆出 `reasoning_content`，再对正文解析工具调用
  （思考文本里即使出现 `<tool_call>` 也不会被误解析）；`enable_thinking=false` 与默认开启都实测通过。

**边界**：L0 只返回 `tool_calls`，**不执行工具、不校验工具是否存在**（由 L2 的 MCP 工具表 + 权限策略负责）；
L2 把 `role="tool"` 结果回填到下一轮 messages，Qwen3 模板渲染 `<tool_response>`（实测闭环）。
