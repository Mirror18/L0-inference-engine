# L0 推理引擎 · 项目综合审查报告

> 日期：2026-12-27。基于源码、源码测试、实测 `findings.md`、benchmark 与 git 历史做一致性审查。
> 范围：`L0-inference-engine` 全部 P0–P7 产物。

## 1. 定位与边界核对

| 项 | 结论 |
|---|---|
| 一句话目标 | 在 RTX 4060 8G 上从零实现 Qwen3-0.6B 推理引擎，提供 OpenAI 兼容 `/v1/chat/completions` |
| 禁止黑盒 | ✅ 无 vLLM / llama.cpp / Ollama；`transformers` 仅出现在 `tests/` 与 `benchmark/`；不用 flash_attn（SDPA + 自写 Triton KV 写入 kernel） |
| 层间契约 | ✅ 端口 8000，`/healthz` `/v1/models` `/v1/chat/completions`，`$AICODING_TRACE_DIR` JSONL，`X-Trace-Id` 透传 |
| 为上层按需补齐 | ✅ P7 原生 `tools` / `tool_choice` / `tool_calls`；L0 不执行工具 |

## 2. 架构与实现核对

`ARCHITECTURE.md` 分层依赖方向与源码一致：`cli.py → api/ → engine/ → {model/, cache/} → config.py`，
`model` 通过 `KVCacheProtocol` 反转依赖，不直接依赖 `cache`。

| 子系统 | 实现文件 | 状态 | 关键事实 |
|---|---|---|---|
| 配置 | `config.py` | ✅ | `ModelConfig` / `SchedulerConfig.from_env()` / `ServerConfig`，均 frozen dataclass |
| 模型 | `model/{loader,qwen3,tokenizer}.py` | ✅ | meta device + `assign=True` 加载，311 张量，HF logits diff=0.0 |
| 分页 KV | `cache/{block_manager,kv_write,paged_cache,batch_cache}.py` | ✅ | `block_size=16`、`num_blocks=768`（12288 tokens ≈1376 MiB）；块守恒 |
| 调度 | `engine/{scheduler,engine}.py` | ✅ | continuous batching + chunked prefill，无抢占 |
| API | `api/{app,trace,thinking,tool_calls}.py` | ✅ | 流式/非流式、思考拆分、工具调用解析与 Trace |

## 3. 存储与数据库核对

**L0 不使用数据库**（详见 [`reference/storage.md`](reference/storage.md)）：
KV 池与请求表在 GPU/进程内存，Trace 只追加 JSONL 至 `$AICODING_TRACE_DIR/trace.jsonl`，
benchmark 原始结果落 `benchmark/results.json`（gitignored），无迁移框架、无会话持久化。

## 4. 文档架构核对

已重组为 Diátaxis 四象限 + `phase-reports/` + 独立 `reference`（API/CLI/配置/存储）：

- `docs/explanation/`：`paged-kv-and-scheduling.md`、`thinking-and-context.md`、`tool-call-protocol.md`；
- `docs/reference/`：`api.md`、`cli.md`、`config.md`、`storage.md`；
- `docs/tutorials/quickstart.md`；`docs/how-to/` 3 篇；`docs/phase-reports/P0–P7` 8 篇；
- `docs/pi-models.json.example` 保留原位（路径被测试/接入脚本引用）。

导航入口 [`README.md`](README.md)，目录规范见 `ARCHITECTURE.md`「文档架构」节。

## 5. 实测指标与验收

| 指标 | 实测值（2026-12-26） |
|---|---|
| 数值对齐 | HF logits `max_abs_diff=0.0`，greedy 逐 token 一致 |
| 吞吐 | 101.18 tok/s vs HF 32.05 tok/s = **3.16×** |
| TTFT | 44.16 ms（批次内），HF 886–1066 ms |
| 峰值显存 | 2564.48 MiB（含 1376 MiB KV 池） |
| 有效上下文 | 12288（Pi `contextWindow` 同步 12288） |
| 测试套件 | 56/56 全绿（28.08s） |

## 6. 风险与遗留

1. bf16 cuBLAS `M=1`/`M=2` kernel 差异可导致批内与单请求长序列 greedy 分歧（GPU 确定性限制，已知并记录在 `findings.md` P4）。
2. `tool_choice="required"` 不做解码期强制；严格强制需上层校验/重试或引入约束解码。
3. 无抢占/重算、无 prefix caching，属 MVP 边界之外。
4. KV 池依赖环境变量手配，调大 `L0_NUM_BLOCKS` 时须同步 `L0_MAX_MODEL_LEN` 与 Pi `contextWindow`。

## 7. 结论

L0 代码架构与文档架构一致，数据库设计核查结论为「无需 DB」，P0–P7 验收全部达成。
