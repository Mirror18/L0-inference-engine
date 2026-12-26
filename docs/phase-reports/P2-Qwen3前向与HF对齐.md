# L0 · P2 阶段报告：Qwen3 前向与权重加载

## 目标

纯 torch 实现 Qwen3-0.6B 前向与 safetensors 权重映射，数值与 HuggingFace 基线对齐。

## 做了什么

- `model/loader.py`：用 `with torch.device("meta")` 初始化，`safe_open(device="cuda")` + `load_state_dict(assign=True)` 直接载入显存，约 1.36s；`lm_head.weight` 显式绑定 `model.embed_tokens.weight` 节省约 297 MiB。
- `model/qwen3.py`：RMSNorm、RoPE（θ=1e6）、QK-Norm、GQA Attention、SwiGLU、tie embeddings、`KVCacheProtocol` 与 `SimpleKVCache`。
- `model/tokenizer.py`：BPE 分词、chat template、采样器（temperature/top_p/top_k）。
- `tests/test_model.py` 8 项测试。

## 遇到的问题与解决

- 显存拷贝开销：改用 meta device + `assign=True` 避免 CPU→GPU 中转副本。
- GQA 数值对齐：PyTorch 2.5 SDPA `enable_gqa=True` 与 HF `repeat_kv` 绝对一致（diff=0.0）。

## 验收对照

| 验收项 | 结果 |
|---|---|
| 单步前向 logits vs HF | ✅ `max_abs_diff = 0.000000e+00` |
| 自回归 greedy 20 tokens | ✅ 有/无缓存均逐 token 一致 |
| `pytest tests/test_model.py` | ✅ 8/8 全绿 |
