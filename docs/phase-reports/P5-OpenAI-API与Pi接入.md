# L0 · P5 阶段报告：OpenAI API、Trace 与 Pi 接入

## 目标

提供 OpenAI 兼容 `/v1/chat/completions`（流式/非流式）、`/v1/models`、`/healthz`，统一 Trace JSONL，并让 Pi 能选中 `local-engine` 对话。

## 做了什么

- `api/app.py`：FastAPI 服务、`AsyncEngine` 事件循环驱动、`ChatCompletionRequest`、SSE 流式与非流式响应、`X-Trace-Id` 透传。
- `api/trace.py`：`record_llm_trace` 追加 `$AICODING_TRACE_DIR/trace.jsonl`，字段遵守父仓库 `docs/integration.md`。
- `docs/pi-models.json.example`：Pi `local-engine` provider 配置示例，写入 `~/.pi/agent/models.json`。
- `tests/test_api.py` 等，累计 33 项测试。

## 遇到的问题与解决

- Pi 的 `clampMaxTokensToContext` 默认预留 `CONTEXT_SAFETY_TOKENS=4096`：初版 `contextWindow=4096` 导致带系统提示词时剩余预算为负、`max_tokens` 被钳位为 1；先上调到 32768，P6 再依据 KV 池精确收敛到 12288。

## 验收对照

| 验收项 | 结果 |
|---|---|
| `curl` 流式 + 非流式 | ✅ SSE 以 `[DONE]` 终结，非流式含 `usage` 与 `X-Trace-Id` |
| Trace JSONL 契约 | ✅ `layer=L0` / `kind=llm` / `parent_id` 等字段齐备 |
| Pi 选中 `local-engine` 对话 | ✅ `pi --list-models` 识别并成功流式输出 |
| 并发块守恒 | ✅ 3 请求后 `num_free_blocks == num_blocks` |
| 测试套件 | ✅ 33/33 |
