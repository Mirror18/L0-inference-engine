# L0 推理引擎 · 测试设计文档

> 说明 L0 测试的目标、分层设计、测试文件目录架构与扩展规范。
> 运行入口：在 `L0-inference-engine/` 下执行 `.venv/bin/python -m pytest -q`（`pytest.ini` 已设 `pythonpath = .`）。

## 1. 设计目标与原则

1. **以数值对齐为核心**：L0 是自研推理引擎，正确性优先验证「与 HuggingFace/Transformers 基线输出一致」以及
   KV Cache / 分页调度 / Triton kernel 与 PyTorch 参考实现一致。
2. **按模块纵向切片**：一个源码子系统对应一个测试文件（模型、KV Cache、调度器、API、思考协议、工具调用），
   便于定位回归。
3. **真实模型 + 轻量替身结合**：
   - 模型前向、缓存、调度、API 使用真实加载的 `models/Qwen3-0.6B`（测试前需已准备模型权重）；
   - 工具调用协议的部分纯解析/模板测试使用轻量 `FakeEngine` + 真实 tokenizer；
   - 纯解析逻辑（think tag、tool-call 解析）不加载大模型。
4. **确定性**：固定 prompt、greedy 解码（`temperature=0` / 固定种子）对比 logits/token；
   随机化用例（BlockManager 随机分配释放）验证守恒不变量而非固定快照。
5. **无关系数据库依赖**：L0 不使用 SQLite/PostgreSQL；Trace 与 benchmark 结果写临时目录/文件，不污染仓库。

## 2. 测试分层

| 层级 | 目标 | 对应文件 | 依赖 |
|---|---|---|---|
| 单元测试 | 纯逻辑/不变量：块管理、think 标签解析、tool-call 解析与流式状态机 | `integration/test_cache.py`（BlockManager 部分）、`unit/test_thinking.py`、`integration/test_tool_calls.py`（纯解析部分） | 仅 Python/torch CPU |
| 数值/实现对齐测试 | 自研前向、KV Cache、Triton kernel、采样与 HF/PyTorch 基线对齐 | `integration/test_model.py`、`integration/test_cache.py`（store_kv_cache/PagedKVCache）、`integration/test_scheduler.py` | 模型权重、GPU/Triton（部分支持 CPU fallback） |
| 服务/接口测试 | FastAPI OpenAI 兼容入口、流式/非流式、并发、thinking 参数、原生工具调用 | `integration/test_api.py`、`integration/test_tool_calls.py`（API 部分） | 模型权重、httpx/ASGI |

## 3. 测试目录架构

```text
L0-inference-engine/
├── pytest.ini
└── tests/
    ├── __init__.py
    ├── unit/                          # 纯逻辑、无模型权重依赖
    │   └── test_thinking.py
    └── integration/                   # 真实模型/权重、GPU/Triton、API 集成
        ├── test_model.py
        ├── test_cache.py
        ├── test_scheduler.py
        ├── test_api.py
        └── test_tool_calls.py
```

> 目录按 `unit/`、`integration/`、`e2e/` 分层组织；公共夹具在 `tests/conftest.py`，替身在 `tests/stubs/` / `tests/fakes.py`，辅助脚本在 `tests/helpers/`。pytest 从 `tests/` 递归收集。

## 4. 夹具与环境约定

- 测试运行需要模型目录 `models/Qwen3-0.6B`（见 `docs/reference/config.md`）；
- 涉及 Triton kernel 的用例需要可用的 CUDA/Triton；CPU 回退用例单独覆盖 `store_kv_cache_torch` 路径；
- 所有临时文件（Trace / 输出）使用 pytest `tmp_path`，不在层目录下创建运行态目录。

## 5. 扩展规范

- 新增算子/kernel：在 `integration/test_cache.py` 增加与 PyTorch 参考实现的数值对齐测试（含边界 shape `b/h/s/d`）；
- 新增调度策略：在 `integration/test_scheduler.py` 先加状态演算单测，再用真实模型校验生成结果与逐条前向一致；
- 新增 API 字段/协议：在 `integration/test_api.py` 补契约测试；工具调用协议改动同步补 `integration/test_tool_calls.py` 纯解析与 API 两侧用例；
- 断言数值对齐时使用显式容差，禁止仅断言「不报错」。
