# L0 推理引擎 · 从零启动与首次对话

> 目标：在本机启动 L0 引擎，验证 `/healthz`、非流式与流式补全，并用 Pi 接入。
> 前置：Python 3.12、CUDA GPU（RTX 4060 8G）、已下载 Qwen3-0.6B 到 `models/Qwen3-0.6B`。
> 原理见 [`../explanation/`](../explanation/README.md)，参数见 [`../reference/config.md`](../reference/config.md)。

## 1. 安装依赖并检查模型

```bash
cd /home/mirror/projects/dev/aicoding/L0-inference-engine
python -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python cli.py check
```

`check` 应输出 `tensors=311`、`chat_template=yes`、`cuda=True` 与 `[OK] P1 依赖与模型就绪`。

## 2. 启动服务

```bash
.venv/bin/python cli.py serve --host 127.0.0.1 --port 8000 --model models/Qwen3-0.6B
```

默认 KV 池 768 块 × 16 = 12288 tokens，有效上下文 12288（由环境变量可调）。

## 3. 非流式与流式请求

```bash
# 非流式
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-0.6b","messages":[{"role":"user","content":"用一句话回答：地球围绕什么公转？"}],"chat_template_kwargs":{"enable_thinking":false}}'

# 流式（含 usage）
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-0.6b","messages":[{"role":"user","content":"你好"}],"stream":true,"stream_options":{"include_usage":true}}'
```

流式输出为 SSE，以 `data: [DONE]` 结束。响应头含 `X-Trace-Id`，事件写入 `./traces/trace.jsonl`。

## 4. 接入 Pi

复制 `docs/pi-models.json.example` 中的 `local-engine` provider 到 `~/.pi/agent/models.json`：

```bash
pi --list-models local-engine
pi -p --provider local-engine --model qwen3-0.6b "用一句话回答：地球围绕什么公转？"
```

`contextWindow` 必须配为 `12288`（与 `SchedulerConfig.max_model_len` 一致）；低于该值时 Pi 的 4096 安全 token 预留会导致输出被钳位为 1 token，详见 [`../explanation/thinking-and-context.md`](../explanation/thinking-and-context.md)。

## 5. 运行测试

```bash
.venv/bin/python -m pytest -q        # 56 项测试
```

## 下一步

- 控制思考强度：[`../how-to/enable-thinking-control.md`](../how-to/enable-thinking-control.md)
- 使用工具调用：[`../how-to/use-tool-calling.md`](../how-to/use-tool-calling.md)
- HTTP 字段全表：[`../reference/api.md`](../reference/api.md)
