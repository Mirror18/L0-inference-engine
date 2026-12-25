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
