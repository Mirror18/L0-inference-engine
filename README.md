# L0 推理引擎

> 从零实现的最小 LLM 推理引擎（不依赖 vLLM / llama.cpp / Ollama 做推理），
> 在 RTX 4060 8G 上加载 Qwen3-0.6B，对外提供 OpenAI 兼容 `/v1/chat/completions`
> （流式/非流式 + 原生 `tools` / `tool_calls` 工具调用）。
> 范围与验收见 [`BOUNDARY.md`](BOUNDARY.md)。

## 快速开始

```bash
cd /home/mirror/projects/dev/aicoding/L0-inference-engine
.venv/bin/python cli.py check        # 检查依赖与模型文件
.venv/bin/python cli.py serve --host 127.0.0.1 --port 8000 --model models/Qwen3-0.6B
.venv/bin/python -m pytest -q        # 56 项测试
```

模型需先下载到 `models/Qwen3-0.6B`（目录被 `.gitignore` 忽略）；依赖见 `requirements.txt`。

## 目录结构

本子 git 仓库本身就是 L0 层，源码直接放在仓库根目录，不再套一层包目录：

```
L0-inference-engine/
├── cli.py               # 入口：python cli.py serve / check
├── config.py            # 只读配置（模型 / 调度 / 服务）
├── model/               # 权重加载、Qwen3 前向、tokenizer 与采样
├── cache/               # 分页 KV block manager、Triton 写入 kernel、批量 KV 适配
├── engine/              # continuous batching + chunked prefill 调度器、推理状态机
├── api/                 # FastAPI 服务、Trace 日志、思考协议与工具调用解析
├── tests/               # pytest 测试（按模块对应）
├── benchmark/           # 吞吐 / TTFT / 显存基准，对比 HuggingFace 基线
└── docs/                # Diátaxis 四象限 + phase-reports + 综合报告 + Pi 配置示例
```

## 文档导航

从 [`docs/README.md`](docs/README.md) 进入完整索引：
`BOUNDARY.md`（边界与验收）、`ARCHITECTURE.md`（架构与依赖方向）、
`CONVENTIONS.md`（代码/测试/提交规范）、`docs/project_report.md`（综合审查报告）、
`docs/explanation/`（分页 KV / 调度 / kernel / 思考协议 / 工具调用协议）、
`docs/reference/`（API / CLI / 配置 / 存储）、`docs/tutorials/quickstart.md`、
`docs/how-to/`、`docs/phase-reports/P0–P7`，以及 `benchmark/report.md`（基准结果）。
