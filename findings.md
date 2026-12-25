# L0 勘察记录

## 环境事实（2026-12-25）

- Python 3.12.16（pyenv），`torch 2.5.1+cu121`（CUDA 可用）、`triton 3.1.0`、`numpy` 已装。
- GPU：RTX 4060 8G，驱动 566.36 / CUDA 12.7；当前 Xwayland 占用 ~2470MiB，可用 ~5.7G。
- 缺失依赖：`transformers`、`safetensors`、`tokenizers`、`fastapi`、`uvicorn`、`pydantic`、
  `httpx`、`pytest`、`huggingface_hub`、`sentencepiece`、`accelerate`。
- pip index 可用（transformers 最新 5.27.1）；HF 可达，`Qwen/Qwen3-0.6B/config.json` 可下载。
- `ollama` 不在本任务范围（按要求移除 Ollama 基线）；无本地模型缓存，无 `AICODING_TRACE_DIR` 环境变量。
- Pi `models.json` 已有 `litellm-paid`、`chinacpa` 等 provider，需新增 `local-engine`。

## Qwen3-0.6B config.json 关键参数

| 字段 | 值 |
|---|---|
| architectures | Qwen3ForCausalLM |
| hidden_size | 1024 |
| intermediate_size | 3072 |
| num_hidden_layers | 28 |
| num_attention_heads | 16 |
| num_key_value_heads | 8 |
| head_dim | 128 |
| rms_norm_eps | 1e-6 |
| rope_theta | 1e6 |
| tie_word_embeddings | true |
| vocab_size | 151936 |
| bos/eos_token_id | 151643 / 151645 |
| torch_dtype | bfloat16 |
| max_position_embeddings | 40960 |

## Git 状态

- 父仓库 `/home/mirror/projects/dev/aicoding` 已跟踪 `L0-inference-engine/BOUNDARY.md`。
- 子仓库 `L0-inference-engine/.git` 已 `git init -b main`，首个提交 `a33679a`。
- 父仓库 `git status` 保持 clean。

## P2 Qwen3 前向与 HF 对齐实测（2026-12-25）

- **权重映射与显存优化**：
  - safetensors 311 个权重键名与 HF `Qwen3ForCausalLM` 1:1 对应。
  - 通过 `with torch.device("meta"):` 初始化模型，`safe_open(device="cuda")` 直接载入目标显存，`load_state_dict(assign=True)` 无多余 CPU/GPU 内存拷贝，整模 ~1.4GB 载入用时仅 ~1.36s。
  - 将 `lm_head.weight` 显式绑定至 `model.embed_tokens.weight` 节省 ~297MB 显存。
- **计算逻辑关键点**：
  - QK-Norm：对 `[B, S, num_heads, head_dim]` 的最后一维 `head_dim=128` 应用 RMSNorm（参数为 `q_norm.weight` 和 `k_norm.weight` 各 128 维）。
  - RoPE：在 QK-Norm 之后应用，`inv_freq` θ=1e6。
  - GQA：PyTorch 2.5 SDPA 的 `enable_gqa=True` 与 HF 的 `repeat_kv` 逻辑数值绝对一致（diff=0.0）。
- **精度对齐结果**：
  - 单步前向输出 logits 与 HF `Qwen3ForCausalLM` 的最大绝对误差为 `0.000000e+00`（所有位置 top-1 token 完全吻合）。
  - 自回归 greedy 生成测试中：
    - 无缓存（全因果 attention 步进）：与 HF `generate(use_cache=False)` 20 tokens 100% 逐 token 相同。
    - 带缓存（SimpleKVCache 步进）：与 HF `generate(use_cache=True)` 20 tokens 100% 逐 token 相同。
  - `pytest tests/test_model.py` 8 项测试全绿（耗时 ~7.2s）。

