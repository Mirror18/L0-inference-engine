# 进度记录

- [x] P0 子 git 初始化（`a33679a`）、环境勘察、执行计划落盘（`task_plan.md` / `findings.md`）
- [x] P1 依赖与 Qwen3-0.6B 下载（`.venv`、`requirements.txt`、`python cli.py check` 通过）
- [x] P2 Qwen3 前向实现与 HF 对齐（8 项测试全绿，logits 误差 0.0，自回归逐 token 一致）
- [x] P3 分页 KV Cache + Triton 写入 kernel（14 项测试全绿，Triton 逐位一致，端到端 logits 误差 0.0）
- [x] P4 continuous batching / chunked prefill / 采样（28 项测试全绿，4 并发吞吐 2.25×）
- [x] P5 OpenAI API + Trace + Pi 接入（33 项测试全绿，Pi local-engine 对话成功，Trace 规范落地）
- [x] P6 benchmark、文档、提交（41 项测试全绿，吞吐 3.16×，思考协议 / 上下文 12288 / 400 钳位 / 流式乱码修复）
- [x] P7 为 L2 补齐 OpenAI 原生工具调用（tools/tool_choice/tool_calls，流式+非流式；56 项测试全绿；真实 Qwen3-0.6B 与经 L1 网关实测通过）

- 架构审计修复：`/v1/models` 模型名改为由 `--model` 目录名推导（不再硬编码 `qwen3-0.6b`）；补测试保持默认兼容（56 passed）。
