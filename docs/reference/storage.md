# L0 推理引擎 · 存储设计（无数据库）

> L0 **不使用任何数据库**：所有状态均为内存态或本地文件，无 SQLite / PostgreSQL / 向量库。

## 内存态

| 数据 | 位置 | 生命周期 |
|---|---|---|
| 模型权重（311 个 bf16 张量，约 1.4 GB） | GPU 显存，`model/loader.py` | 进程常驻 |
| 分页 KV 池（`num_blocks × block_size = 768 × 16` tokens，≈1376 MiB） | GPU 显存，`cache/block_manager.py` | 进程常驻；请求结束引用计数归零即回池 |
| 请求队列 / block table / `AsyncEngine` 队列 | 进程内存，`engine/scheduler.py`、`api/app.py` | 随请求创建与销毁，进程退出即丢失 |

无持久化会话、无断点恢复、无外部缓存服务（prefix caching 与抢占重算均在 MVP 外，见 `../../BOUNDARY.md`）。

## 落盘文件

| 路径 | 内容 | 写入方 | 保留策略 |
|---|---|---|---|
| `models/Qwen3-0.6B/` | 权重 `model.safetensors`、`config.json`、tokenizer 与 chat template | 下载（`.gitignore` 忽略） | 只读，人工维护 |
| `$AICODING_TRACE_DIR/trace.jsonl`（默认 `./traces/trace.jsonl`） | 每次 `/v1/chat/completions` 追加一条 `llm` 事件 JSONL（`layer="L0"`, `trace_id`, `span_id`, `parent_id`, `input_tokens`, `output_tokens`, `latency_ms`, `attrs{stream, finish_reason, tool_calls, ttft_ms}`） | `api/trace.py:append_trace_event` | **只追加不复写**；写入失败仅打印 `[WARN]`，不中断业务；`traces/` 被 `.gitignore` 忽略，按磁盘需要定期归档/清理，无自动轮转 |
| `benchmark/results.json` | 基准原始耗时、吞吐、TTFT、显存数据 | `benchmark/run.py --out` | 被 `.gitignore` 忽略；结论表固化在 `../benchmark/report.md` |

`AICODING_TRACE_DIR` 若指向以 `.jsonl` 结尾的路径则直接作为文件，否则在其下追加 `trace.jsonl`。Trace 字段契约见父仓库 `docs/integration.md`，HTTP 层行为见 [`api.md`](api.md)。

## 结论

L0 无数据库 schema，无需迁移框架与保留策略脚本；数据生命周期由进程与文件追加决定。
