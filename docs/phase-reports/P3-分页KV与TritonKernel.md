# L0 · P3 阶段报告：分页 KV Cache 与 Triton 写入 Kernel

## 目标

实现分页 KV 物理块管理、slot mapping、引用计数与自写 Triton KV 写入 kernel，替代连续 KV 拼接。

## 做了什么

- `cache/block_manager.py`：`allocate` / `append_slot` / `fork_sequence` / `free_sequence`、block table、引用计数与空闲池。
- `cache/kv_write.py`：Triton `store_kv_cache`，Grid `(num_tokens, num_kv_heads)`、`BLOCK_D=128` 合并访存、负槽位 early return、原生 strided 输入。
- `cache/paged_cache.py`：单序列分页 gather / 写入 / SDPA。
- `tests/test_cache.py` 14 项测试，含块守恒压力测试。

## 遇到的问题与解决

- 非连续槽位散射写入带宽浪费：自写 Triton kernel 直接按 `slot_mapping` 写入，无需 `.contiguous()`。
- 块泄漏风险：以 `num_free + num_allocated == num_blocks` 守恒断言覆盖 200 轮随机申请/分支/释放。

## 验收对照

| 验收项 | 结果 |
|---|---|
| Triton kernel vs torch 参考 | ✅ 5 组参数组合逐位一致（diff=0.0） |
| 块守恒 | ✅ 200 轮压力测试无泄漏 |
| 端到端 vs `SimpleKVCache` / HF | ✅ 15 tokens greedy 逐 token 一致，logits diff=0.0 |
| 测试套件 | ✅ `tests/test_cache.py` 14/14，累计 22/22 |
