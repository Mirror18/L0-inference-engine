# L0 · P6 阶段报告：Benchmark、思考协议与上下文边界

## 目标

产出与 HuggingFace 同表对比的吞吐/TTFT/显存报告；接通思考协议与上下文边界，修复 Pi 400/1-token 与流式乱码问题；吞吐优化至 >1.5×。

## 做了什么

- `api/thinking.py`：`ThinkTagParser` 流式拆分 `reasoning_content` 与 `content`，支持 `enable_thinking` / `chat_template_kwargs.enable_thinking` / `reasoning_effort`，`strip_think_tags_in_messages` 防止多轮回放模仿标签。
- `config.py`：`max_model_len=12288`、`num_blocks=768`（KV 池 1376 MiB）；`api/app.py` 仅在 prompt 本身超限时报 400，`prompt+max_tokens` 超限时自动钳位；流式暂缓尾部 U+FFFD。
- `benchmark/run.py` + `benchmark/report.md`：批量 SDPA 4D mask 与扁平 KV gather 优化（单步 77.6 ms → 35.5 ms）。
- `docs/design.md` §6 补齐思考协议与上下文边界原理（现拆分至 [`../explanation/thinking-and-context.md`](../explanation/thinking-and-context.md)）。

## 遇到的问题与解决

| 问题 | 根因 | 解决 |
|---|---|---|
| 「没有思考强度」 | `ChatCompletionRequest` `extra="ignore"` 丢弃思考字段，`<think>` 原样进入 `content` | 新增 `api/thinking.py` 状态机与请求字段解析；Pi `thinkingLevelMap` 全档位映射 |
| 报 400 / 只吐 1 token | `prompt+max_tokens>max_model_len` 直接 400；`contextWindow=8192` 与 Pi 4096 预留冲突 | 自动钳位 `max_tokens`；上下文统一 12288（KV 池容量） |
| 流式乱码 | 多字节 UTF-8 跨 token 解码出 U+FFFD | 暂缓尾部替换符，流结束一次性补齐 |
| 吞吐仅 1.27–1.49× | 逐序列 MATH SDPA 24.7 ms/步 + KV gather 22.9 ms/步 | 批量 4D mask SDPA 6.8 ms/步 + `index_select` 扁平 gather → 3.16× |

## 验收对照

| 验收项 | 结果 |
|---|---|
| Benchmark 吞吐 vs HF | ✅ 101.18 vs 32.05 tok/s = **3.16×**（>1.5×），TTFT 44.16 ms，峰值显存 2564.48 MiB |
| Pi 思考档位 | ✅ `off` 仅正文，`medium`/`high` 含独立 thinking 块 |
| Pi 带工具对话 | ✅ `input_tokens=2713, output_tokens=181, finish_reason=stop` |
| 测试套件 | ✅ 41/41 |
