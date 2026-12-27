# L0 文档索引（Diátaxis）

> 三层加载：`AGENTS` 级约束（`ARCHITECTURE.md` / `CONVENTIONS.md` / `BOUNDARY.md`）→ 本索引 → 四象限正文。
> 事实与实测数字见 `../findings.md`，配置变化就地更新，不另建真相源文件。

## 顶层约束与计划

| 文档 | 内容 |
|---|---|
| `../BOUNDARY.md` | 目标、最小 MVP 范围、验收标准、层间契约 |
| `../ARCHITECTURE.md` | 分层、依赖方向、模块接口、张量约定、目录规范与文档架构 |
| `../CONVENTIONS.md` | 代码 / 测试 / 文档 / 提交规范、阶段 DoD |
| `../task_plan.md` | 阶段计划、架构选型、执行命令、风险 |
| `../findings.md` | 实测事实与数字（P0–P7 环境、精度、缓存、调度、API、benchmark、工具调用） |
| `../progress.md` | 阶段勾选状态 |
| `project_report.md` | 项目综合审查报告（代码/文档/存储/验收一致性） |
| `../benchmark/report.md` | 吞吐 / TTFT / 显存与 HF 基线同表对比 |
| `../benchmark/run.py` | Benchmark 可复现脚本（L0 vs HF） |

## 教程（从零上手）：[`tutorials/`](tutorials/README.md)

- [`tutorials/quickstart.md`](tutorials/quickstart.md)：`check` → `serve` → curl 流式/非流式 → Pi 接入。

## 操作指南（完成具体任务）：[`how-to/`](how-to/README.md)

- [`how-to/connect-to-pi.md`](how-to/connect-to-pi.md)：配置 `local-engine` provider 与上下文口径。
- [`how-to/enable-thinking-control.md`](how-to/enable-thinking-control.md)：`enable_thinking` / `reasoning_effort` 开关。
- [`how-to/use-tool-calling.md`](how-to/use-tool-calling.md)：`tools` / `tool_choice` / 工具结果回填。

## 参考（事实清单）：[`reference/`](reference/README.md)

- [`reference/api.md`](reference/api.md)：`/healthz`、`/v1/models`、`/v1/chat/completions`、错误响应、Trace。
- [`reference/cli.md`](reference/cli.md)：`python cli.py check|serve` 参数与退出码。
- [`reference/config.md`](reference/config.md)：`ModelConfig` / `SchedulerConfig` / `ServerConfig` / 环境变量 / Pi 配置。
- [`reference/storage.md`](reference/storage.md)：无数据库；KV 池显存、Trace JSONL、benchmark 结果落盘与保留策略。

## 解释（原理与取舍）：[`explanation/`](explanation/README.md)

- [`explanation/paged-kv-and-scheduling.md`](explanation/paged-kv-and-scheduling.md)：分页 KV、BlockManager、Triton 写入 kernel、SDPA Gather、调度与 chunked prefill。
- [`explanation/thinking-and-context.md`](explanation/thinking-and-context.md)：思考协议与上下文边界 12288。
- [`explanation/tool-call-protocol.md`](explanation/tool-call-protocol.md)：工具调用协议 P7。
- [`explanation/testing-architecture.md`](explanation/testing-architecture.md)：测试设计、测试目录架构、数值对齐/API 测试分层与夹具。

## 阶段报告：[`phase-reports/`](phase-reports/README.md)

`P0` 子 git 与环境勘察 · `P1` 依赖与模型下载 · `P2` Qwen3 前向与 HF 对齐 · `P3` 分页 KV 与 Triton Kernel · `P4` 调度器与批处理 · `P5` OpenAI API 与 Pi 接入 · `P6` Benchmark 与思考协议 · `P7` OpenAI 原生工具调用。

## 保留在原位的示例文件

- `pi-models.json.example`：Pi `local-engine` provider 配置示例（路径被外部引用，保持原位）。
