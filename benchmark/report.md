# L0 推理引擎 · Benchmark 报告

> 生成日期：2026-12-26。所有数字均为本机实测，可复现。

## 复现命令

```bash
cd /home/mirror/projects/dev/aicoding/L0-inference-engine
.venv/bin/python benchmark/run.py \
  --model models/Qwen3-0.6B \
  --prompt-len 64 --new-tokens 32 --batch 4 \
  --out benchmark/results.json
```

`benchmark/run.py` 中 `l0` 段走自研引擎（continuous batching），
`hf` 段走 HuggingFace 原生 `generate()`（`attn_implementation="sdpa"`，无 continuous batching，逐请求串行）。

## 测试环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU（8G） |
| torch | 2.5.1+cu121 |
| dtype | bfloat16 |
| 模型 | Qwen3-0.6B（28 层，16 Q / 8 KV heads，head_dim 128） |
| prompt_len | 64 tokens × 4 条不同 prompt |
| new_tokens | 32（greedy，do_sample=False） |

## 原始数据（`benchmark/results.json`）

| 指标 | L0 引擎（SDPA + Triton KV） | HuggingFace（SDPA） | 对比 |
|---|---:|---:|---|
| 并发 batch | 4（continuous batching） | 4（逐请求串行） | — |
| total_seconds | 2.2971 s | 4.3920 s | 1.91× 更快 |
| output_tokens | 128 | 128 | 相同 |
| 吞吐（tok/s） | **55.72** | 29.14 | **1.91×** |
| TTFT（ms，各请求） | 106.84 / 106.83 / 106.83 / 106.83 | 914.57 / 1013.35 / 994.94 / 1468.55 | 批次内同步首 token，比 HF 串行低 ~9× |
| 峰值显存（MiB） | 2116.48 | 1156.86 | 1.83× |
| 块守恒 | `check_invariants() == True` | — | 无泄漏 |

> 峰值显存含引擎预分配的 512 个逻辑 block KV 池（约 917.5 MiB），
> HF 基线只计模型权重 + 当步激活，因此 L0 显存更高是「以显存换并发」的预期代价。

## 结论

1. **吞吐**：4 并发下 L0 引擎 55.72 tok/s，HF 串行 29.14 tok/s，**加速 1.91×**；
   满足 BOUNDARY 验收「并发 4 请求吞吐 > 串行基线 1.5×」。
2. **TTFT**：L0 把 4 条请求合进同一 batch 执行 prefill，4 个请求的首 token 几乎同时到达
   （均 ~107 ms）；HF 逐请求串行，单条 TTFT 约 0.9–1.5 s。
3. **显存**：L0 峰值 2116 MiB vs HF 1157 MiB；主要来自固定 512-block 分页 KV 池，
   换来连续批处理与无碎片扩展能力，8G 显存下仍有充足余量。
4. **正确性**：benchmark 全部使用 greedy，P2/P3 已对齐 HF greedy 输出逐 token 一致
   （见 `findings.md`）；本报告不含估算值，全部取自 `benchmark/results.json`。
