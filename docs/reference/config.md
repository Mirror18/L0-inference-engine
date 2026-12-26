# L0 推理引擎 · 配置参考

> 事实清单；配置类定义在 `config.py`，均为 `@dataclass(frozen=True)`，无配置文件。
> 原理与上下文口径推导见 [`../explanation/thinking-and-context.md`](../explanation/thinking-and-context.md)。

## `ModelConfig.from_dir(model_dir)`

从 `<model_dir>/config.json` 只读加载，字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `model_type` / `architectures` | str / list[str] | 模型类型与架构（Qwen3ForCausalLM） |
| `hidden_size` / `intermediate_size` | int | 1024 / 3072 |
| `num_hidden_layers` | int | 28 |
| `num_attention_heads` / `num_key_value_heads` / `head_dim` | int | 16 / 8 / 128 |
| `rms_norm_eps` / `rope_theta` | float | 1e-6 / 1e6 |
| `vocab_size` | int | 151936 |
| `bos_token_id` / `eos_token_id` | int | 151643 / 151645（`eos_token_id` 支持数组，取首项） |
| `tie_word_embeddings` | bool | true |
| `max_position_embeddings` | int | 40960（模型结构上限，**不是**有效上下文） |
| `torch_dtype` | str | 默认 `"bfloat16"` |

派生属性：`num_kv_heads`、`num_q_per_kv = num_attention_heads // num_key_value_heads`。

## `SchedulerConfig.from_env()`

| 环境变量 | 默认 | 字段 | 说明 |
|---|---:|---|---|
| `L0_BLOCK_SIZE` | `16` | `block_size` | 物理块 token 数 |
| `L0_NUM_BLOCKS` | `768` | `num_blocks` | 物理块总数；`768 × 16 = 12288` tokens，KV 池 ≈ 1376 MiB |
| `L0_MAX_BATCHED_TOKENS` | `2048` | `max_num_batched_tokens` | 单步 token 预算 |
| `L0_MAX_NUM_SEQS` | `16` | `max_num_seqs` | 单步最大并发序列数 |
| `L0_MAX_MODEL_LEN` | `12288` | `max_model_len` | 对外有效上下文上限；须 ≤ `num_blocks × block_size` |

所有变量经 `int(os.environ.get(name, default))` 读取，不设范围校验；改动块参数后须同步 Pi `models.json` 的 `contextWindow` 与 `SchedulerConfig.max_model_len`。

## `ServerConfig`

| 字段 | 默认 | 说明 |
|---|---|---|
| `host` | `"127.0.0.1"` | 监听地址 |
| `port` | `8000` | 监听端口 |
| `model_dir` | `"models/Qwen3-0.6B"` | 模型目录 |
| `served_model_name` | `"qwen3-0.6b"` | 对外模型名 |
| `trace_dir` | `os.environ.get("AICODING_TRACE_DIR", "./traces")` | Trace 目录/文件路径 |

实际 `python cli.py serve` 使用 CLI `--host` / `--port` / `--model`，并由 `SchedulerConfig.from_env()` 读取调度配置。

## 环境变量汇总

| 变量 | 用途 | 消费位置 |
|---|---|---|
| `AICODING_TRACE_DIR` | Trace JSONL 目录或完整 `.jsonl` 路径（默认 `./traces`） | `api/trace.py:resolve_trace_path`、`config.py:ServerConfig` |
| `L0_BLOCK_SIZE` | 分页块大小 | `config.py:SchedulerConfig.from_env` |
| `L0_NUM_BLOCKS` | KV 池块数 | 同上 |
| `L0_MAX_BATCHED_TOKENS` | 单步 token 预算 | 同上 |
| `L0_MAX_NUM_SEQS` | 单步序列上限 | 同上 |
| `L0_MAX_MODEL_LEN` | 有效上下文上限 | 同上 |

## Pi 接入配置

示例文件 `docs/pi-models.json.example`（保留在 `docs/` 根，被 `task_plan.md` 与测试/部署引用）：
`baseUrl=http://127.0.0.1:8000/v1`、`api="openai-completions"`、`contextWindow=12288`、`maxTokens=1024`、
`reasoning=true`、`compat.thinkingFormat="qwen-chat-template"`、`thinkingLevelMap` 全档位映射。
