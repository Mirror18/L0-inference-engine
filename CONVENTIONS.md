# L0 推理引擎 · 代码、文档与提交规范

> 架构边界见 `ARCHITECTURE.md`；目标范围见 `BOUNDARY.md`。

> **平台边界（2026-12-28）**：本规范仅约束本层原生契约与实现；外部统一入口、平台鉴权与入参/出参规范化由
> `api-gateway` 承担，内部地址与配置由 Nacos 下发。本层可整体替换为 GitHub 同类项目，替换约束见
> [`docs/layer-replacement-guide.md`](../docs/layer-replacement-guide.md)。

## 1. 代码规范

- **Python 3.12**，UTF-8，4 空格缩进，单行 ≤ 100 字符；使用 `from __future__ import annotations`。
- **类型标注**：所有公开函数/方法必须有参数与返回值类型标注；内部临时变量可省略。
- **docstring**：每个模块首行一句中文说明职责；每个公开类/函数写清输入输出形状、dtype、副作用。
- **命名**：模块/函数 `snake_case`，类 `PascalCase`，常量 `UPPER_SNAKE`；私有实现前缀 `_`。
- **张量形状写在注释里**，用 `B`=batch、`S`=seq、`H`=heads、`D`=head_dim、`V`=vocab；
  例如 `# q: [B, S, num_heads, D], bf16`。
- **无隐式全局状态**：模型权重、缓存池、请求表都通过实例持有；`config` 只读。
- **依赖白名单**：源码目录（`api` / `cache` / `engine` / `model` / `config.py` / `cli.py`）下禁止 `import transformers`（仅 `tests/`、`benchmark/` 可用），
  禁止 `flash_attn` / `vllm` / `ctransformers` 等推理框架。
- **错误处理**：面向用户的错误（缺文件、非法参数）抛明确异常或返回 400；内部断言用 `assert`。

## 2. 测试规范

- 使用 `pytest`，`pytest.ini` 已设 `pythonpath = .`；从仓库根运行
  `.venv/bin/python -m pytest -q`。
- 测试文件 `tests/test_<模块名>.py`，与源码模块路径对应；fixture 尽量 `scope="module"`
  复用已加载模型，避免每次重载 1.5G 权重。
- **断言类型**（按优先级）：
  1. 与 HF 基线对比：`max_abs_diff` 阈值 + `argmax` 逐 token 相等；
  2. 与纯 PyTorch 参考实现逐元素对比（Triton kernel 用）；
  3. 状态守恒：块分配数 = 已用块数 + 空闲块数，引用计数归零才回池；
  4. 协议/形状/接口断言。
- **禁止**只断言"没抛异常"或"返回值非空"作为算法验收。
- 需要随机性的测试用固定 `torch.manual_seed`。

## 3. 文档规范

- 全部中文；`docs/README.md` 为 Diátaxis 四象限导航总入口，新增文档必须登记到总索引与对应象限的 `README.md`。
- 象限职责：`docs/tutorials/`（从零上手）、`docs/how-to/`（具体任务）、`docs/reference/`（可查事实清单：API / CLI / 配置 / 存储）、
  `docs/explanation/`（原理与取舍）、`docs/phase-reports/`（P0–P7 四段式阶段报告：目标 / 做了什么 / 问题与解决 / 验收对照）。
- `docs/project_report.md` 为综合审查报告；`docs/pi-models.json.example` 保持 `docs/` 原位（外部脚本引用）。
- `findings.md` **只记实测事实与数字**（带日期、命令、结果），不写推测；
  配置/环境变化就地更新，**不另建真相源文件**。
- `task_plan.md` 记阶段、验收标准、执行命令；`progress.md` 只勾阶段状态。
- `docs/explanation/paged-kv-and-scheduling.md` 等解释文档讲原理与取舍（为什么分页、为什么 SDPA + Triton 写 KV、
  为什么 chunked prefill），不放事实清单；配置与接口事实统一进 `docs/reference/`。
- `benchmark/report.md` 必须是可复现命令 + 原始数据表 + 结论，不得手写估算值。

## 4. Git 与提交规范

- 本目录是**独立子 git**（`main` 分支），与父仓库 `/home/mirror/projects/dev/aicoding` 分离；
  父仓库只跟踪 `L0-inference-engine/BOUNDARY.md`，其余由 `.gitignore` 排除。
-  Conventional Commits 风格：`feat(P3): ...` / `docs: ...` / `test: ...` / `fix: ...` / `chore: ...`。
- **按阶段提交**：每完成一个 P 阶段做一次提交，提交前必须
  1. `.venv/bin/python -m pytest -q` 全绿；
  2. `git status --short` 无意外产物（`.venv/`、`models/`、`traces/`、`__pycache__/` 均被忽略）。
- 不提交密钥、模型权重、benchmark 原始 JSON 大数据。

## 5. 阶段完成定义（DoD）

| 阶段 | 必须存在 | 必须通过的验证 |
|---|---|---|
| P1 | `.venv`、`requirements.txt`、`config.py`、`cli.py` | `python cli.py check` |
| P2 | `model/*`、`tests/test_model.py` | 8 项测试，HF 对齐 logits diff=0.0 |
| P3 | `cache/*`、`tests/test_cache.py` | Triton 写入 vs torch 参考逐元素一致；块守恒 |
| P4 | `engine/*`、`tests/test_scheduler.py` | chunked prefill 等价；4 并发吞吐 > 串行 1.5× |
| P5 | `api/*`、`docs/pi-models.json.example` | curl 流式 + 非流式；Pi `local-engine` 对话成功 |
| P6 | `benchmark/report.md`、`docs/explanation/paged-kv-and-scheduling.md`、`docs/explanation/thinking-and-context.md` | 吞吐/TTFT/显存同表对比 HF 基线 |
| P7 | `api/tool_calls.py`、`tests/test_tool_calls.py` | 56 项测试全绿；FakeEngine + 真实 tokenizer 覆盖非流式/流式 `tool_calls`、工具历史回填、`tool_choice`、非法 JSON 回退；真实 Qwen3-0.6B 实测返回 `tool_calls` 并在回填 `role="tool"` 结果后给出答案；经 L1 网关透传实测通过 |

## 6. 工作区初始化检查单

```bash
cd /home/mirror/projects/dev/aicoding/L0-inference-engine
git status                       # 子仓库 clean（阶段提交后）
cd .. && git status              # 父仓库 clean
.venv/bin/python cli.py check     # 依赖与模型齐备
.venv/bin/python -m pytest -q    # 全部测试通过
```
