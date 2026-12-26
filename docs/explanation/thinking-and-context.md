# L0 推理引擎 · 思考协议与上下文边界

> 原 `docs/design.md` §6。约束与规范见 `../../ARCHITECTURE.md` 与 `../../CONVENTIONS.md`；实测数字见 `../../findings.md`。

---

## 1. 思考协议与上下文边界（P6 补齐）

**思考（thinking）协议**：Qwen3-0.6B 的 chat template 支持 `enable_thinking`：

- `enable_thinking=False` 时模板在 `add_generation_prompt` 处**预填** `<think>\n\n</think>\n\n`，
  模型直接生成正文；
- 未传或 `enable_thinking=True` 时模型生成 `<think>...` `</think>`，需在协议层与正文分离。

L0 API 层（`api/thinking.py`）用状态机 `ThinkTagParser` 做流式解析，把模型输出拆成
两路：`reasoning_content`（思考）与 `content`（正文）。标签允许跨 token 边界，
流结束时未闭合标签的剩余部分归入 `reasoning_content`。
请求字段 `chat_template_kwargs.enable_thinking`、`enable_thinking`、`reasoning_effort`
均可控制开关；历史 assistant 消息里的 `<think>…</think>` 会在渲染模板前剥离，避免多轮回放时
模型模仿标签格式。

**上下文边界**：Qwen3-0.6B 的 `max_position_embeddings=40960` 是模型结构上限，
但 L0 的 MVP KV 池容量是 `num_blocks(768) × block_size(16) = 12288` tokens，
因此对外声明的有效上下文必须取二者较小值 **12288**：

- `SchedulerConfig.max_model_len = 12288`；
- `api/app.py` 仅在 prompt 本身超过 `max_model_len` 时返回 400；
  `prompt + max_tokens` 超出剩余上下文时**自动钳位 max_tokens**（不再拒绝整个请求）；
- Pi 的 `models.json` 必须配 `contextWindow: 12288`，与引擎一致。

为什么不是 8192：Pi 的 `clampMaxTokensToContext` 固定预留 `CONTEXT_SAFETY_TOKENS = 4096`，
而带工具的 Pi 系统提示词约 2.7K tokens，8192 时 `8192 - 2700 - 4096 < 0`，
`max_tokens` 被钳位为 1，表现为「能连上但只吐 1 个 token」。12288 下可用输出约 1024 tokens。

**流式 UTF-8 边界**：多字节字符跨 token 时，`tokenizers` 对未完成字节会解码出 U+FFFD；
流式路径暂缓输出尾部替换符，等后续 token 补齐后再发，避免乱码。

---
