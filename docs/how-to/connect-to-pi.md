# L0 · 接入 Pi（local-engine）

> 目标：把运行中的 L0 服务配置成 Pi 的 `local-engine` provider，并验证思考档位与工具调用。

## 1. 启动 L0

```bash
cd /home/mirror/projects/dev/aicoding/L0-inference-engine
.venv/bin/python cli.py serve --host 127.0.0.1 --port 8000 --model models/Qwen3-0.6B
```

## 2. 写入 provider 配置

将 `docs/pi-models.json.example` 的 `providers["local-engine"]` 合并进 `~/.pi/agent/models.json`：

- `baseUrl`: `http://127.0.0.1:8000/v1`
- `api`: `openai-completions`
- `apiKey`: `sk-local`（L0 不校验 key）
- `models[0].id`: `qwen3-0.6b`
- `contextWindow`: `12288`（**必须与 `SchedulerConfig.max_model_len` 一致**）
- `maxTokens`: `1024`
- `reasoning`: `true`、`compat.thinkingFormat`: `qwen-chat-template`、`compat.supportsReasoningEffort`: `false`
- `thinkingLevelMap`: `off→off`，`minimal/low→low`，`medium/high/xhigh/max→medium/high`

上下文为何选 12288：Pi `clampMaxTokensToContext` 固定预留 `CONTEXT_SAFETY_TOKENS=4096`，
带工具的系统提示词约 2.7K tokens；8192 会使剩余输出预算为负并钳位为 1 token。
详见 [`../explanation/thinking-and-context.md`](../explanation/thinking-and-context.md)。

## 3. 验证

```bash
pi --list-models local-engine
# 期望：context 12.3K / max-out 1.0K / thinking yes
pi -p --provider local-engine --model qwen3-0.6b "用一句话回答：地球围绕什么公转？"
```

## 4. 串接 L1 网关

L1 可用 `base_url=http://127.0.0.1:8000/v1` 作为 OpenAI 兼容后端接入（见 `ARCHITECTURE.md` §6）。
L1 会透传 `tools` / `tool_calls` 与 `X-Trace-Id`；Trace 事件由各层分别追加。

字段细节见 [`../reference/api.md`](../reference/api.md)、[`../reference/config.md`](../reference/config.md)。
