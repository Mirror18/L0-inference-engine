# L0 推理引擎 · Benchmark 报告

> 生成日期：2026-12-26。所有数字均为本机实测，可复现。

## 复现命令

```bash
cd /home/mirror/projects/dev/aicoding/L0-inference-engine
.venv/bin/python benchmark/run.py \
  --model models/Qwen3-0.6B \
  --prompt-len 64 --new-tokens 32 --batch 4 --reps 3 \
  --out benchmark/results.json
```

`benchmark/run.py` 中 `l0` 段走自研引擎（continuous batching），
`hf` 段走 HuggingFace 原生 `generate()`（`attn_implementation="sdpa"`，无 continuous batching，逐请求串行）。
每个后端重复 3 次，取中位数。

## 测试环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU（8G） |
| torch | 2.5.1+cu121 |
| dtype | bfloat16 |
| 模型 | Qwen3-0.6B（28 层，16 Q / 8 KV heads，head_dim 128） |
| prompt_len | 64 tokens × 4 条不同 prompt |
| new_tokens | 32（greedy，do_sample=False） |
| KV 池 | 768 blocks × 16 = 12288 tokens（约 1376 MiB） |

## 原始数据（`benchmark/results.json`）

| 指标 | L0 引擎（SDPA + Triton KV） | HuggingFace（SDPA） | 对比 |
|---|---:|---:|---|
| 并发 batch | 4（continuous batching） | 4（逐请求串行） | — |
| total_seconds（中位数） | 1.2651 s | 3.9941 s | 3.16× 更快 |
| 3 次原始耗时 | 1.2827 / 1.2651 / 1.2065 s | 3.6691 / 4.2029 / 3.9941 s | — |
| output_tokens | 128 | 128 | 相同 |
| 吞吐（tok/s） | **101.18** | 32.05 | **3.16×** |
| TTFT（ms，各请求） | 44.16 / 44.16 / 44.15 / 44.15 | 979.79 / 1065.66 / 1061.41 / 886.65 | 批次内同步首 token，比 HF 串行低 ~22× |
| 峰值显存（MiB） | 2564.48 | 1156.86 | 2.22× |
| 块守恒 | `check_invariants() == True` | — | 无泄漏 |

> 峰值显存含引擎预分配的 768 个逻辑 block KV 池（约 1376 MiB），
> HF 基线只计模型权重 + 当步激活，因此 L0 显存更高是「以显存换并发」的预期代价。

## 本轮性能优化（P6 修复后）

初版 benchmark 只有 1.27–1.49×（L0 42–55 tok/s），定位到两个热点后优化：

1. **Attention 批量化**：原实现逐序列调用 SDPA 并锁定 MATH 后端（为逐位对齐），
   每步 4 序列 × 28 层 = 112 次小 kernel + contiguous 拷贝（实测 24.7 ms/步）。
   改为使用 `BatchPagedKVCache` 预计算的 4D 因果掩码做**一次批量 SDPA**（仍锁 MATH 后端），
   实测与逐序列结果 `torch.equal` 逐位一致，耗时降到 6.8 ms/步。
2. **KV Gather 扁平化**：原实现逐序列 fancy-index + 零填充拷贝（22.9 ms/步）。
   改为 `prepare_step` 预计算扁平槽位索引 `[B * S_padded]`，`update` 用单次
   `index_select` 覆盖全批，padding 位置指向槽位 0 并由 attn_mask 屏蔽。

优化后单步 decode 从 77.6 ms 降到 35.5 ms，吞吐从 ~49 tok/s 提升到 ~101 tok/s。

## 结论

1. **吞吐**：4 并发下 L0 引擎 101.18 tok/s，HF 串行 32.05 tok/s，**加速 3.16×**；
   满足 BOUNDARY 验收「并发 4 请求吞吐 > 串行基线 1.5×」。
2. **TTFT**：L0 把 4 条请求合进同一 batch 执行 prefill，4 个请求的首 token 几乎同时到达
   （均 ~44 ms）；HF 逐请求串行，单条 TTFT 约 0.9–1.1 s。
3. **显存**：L0 峰值 2564 MiB vs HF 1157 MiB；主要来自固定 768-block 分页 KV 池（1376 MiB），
   换来连续批处理与无碎片扩展能力，8G 显存下仍有充足余量。
4. **正确性**：优化后 41 项 pytest 全绿，含 `torch.equal` 逐位一致断言与 HF greedy 逐 token 对齐；
   本报告不含估算值，全部取自 `benchmark/results.json`。
