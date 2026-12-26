# L0 文档索引

| 文档 | 内容 |
|---|---|
| `../BOUNDARY.md` | 目标、最小 MVP 范围、验收标准、层间契约 |
| `../ARCHITECTURE.md` | 分层、依赖方向、模块接口、张量约定、禁止黑盒约束 |
| `../CONVENTIONS.md` | 代码 / 测试 / 文档 / 提交规范、阶段 DoD |
| `../task_plan.md` | 阶段计划、目录规划、执行命令、风险 |
| `../findings.md` | 实测事实与数字（环境、P2 精度对齐、P3 缓存实测、P4/P5/P6 实测、P7 工具调用实测） |
| `../progress.md` | 阶段勾选状态 |
| `design.md` | 分页 KV Cache、Triton 写入 kernel、SDPA Gather、调度与 chunked prefill、思考协议与上下文边界、工具调用协议（P7） |
| `pi-models.json.example` | Pi `local-engine` provider 配置示例（P5，P6 更新 contextWindow=12288 / reasoning 配置） |
| `../benchmark/report.md` | 吞吐 / TTFT / 显存与 HF 基线同表对比（P6） |
| `../benchmark/run.py` | Benchmark 可复现脚本（L0 vs HF） |
