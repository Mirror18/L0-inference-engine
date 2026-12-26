# L0 · P0 阶段报告：子 git 与环境勘察

## 目标

建立独立子 git 仓库，确认 RTX 4060 8G 环境下的 torch / triton / CUDA / HF 连通性，确定最小 MVP 边界。

## 做了什么

- `git init -b main`（首个提交 `a33679a`），父仓库仅跟踪 `L0-inference-engine/BOUNDARY.md`。
- 勘察 Python / GPU / 依赖 / HuggingFace 可达性，形成 `findings.md` 首节环境事实。
- 确定模型 Qwen3-0.6B、不用 vLLM / llama.cpp / Ollama、不用 flash_attn（无 nvcc）。

## 遇到的问题与解决

- Xwayland 占用约 2470 MiB 显存，可用约 5.7G：据此把 KV 池限制在约 1.4 GiB 级别，避免 OOM。
- 缺失 `transformers` / `safetensors` 等依赖：列入 `requirements.txt`，由 P1 安装。

## 验收对照

| 验收项 | 结果 |
|---|---|
| 子仓库独立初始化 | ✅ `a33679a` |
| 环境事实入档 | ✅ `findings.md`（2026-12-25） |
| 父仓库 clean | ✅ |
