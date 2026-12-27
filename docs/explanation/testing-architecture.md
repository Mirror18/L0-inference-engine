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
| 单元测试 | 纯逻辑/不变量：块管理、think 标签解析、tool-call 解析与流式状态机 | `test_cache.py`（BlockManager 部分）、`test_thinking.py`、`test_tool_calls.py`（纯解析部分） | 仅 Python/torch CPU |
| 数值/实现对齐测试 | 自研前向、KV Cache、Triton kernel、采样与 HF/PyTorch 基线对齐 | `test_model.py`、`test_cache.py`（store_kv_cache/PagedKVCache）、`test_scheduler.py` | 模型权重、GPU/Triton（部分支持 CPU fallback） |
| 服务/接口测试 | FastAPI OpenAI 兼容入口、流式/非流式、并发、thinking 参数、原生工具调用 | `test_api.py`、`test_tool_calls.py`（API 部分） | 模型权重、httpx/ASGI |

## 3. 测试目录架构

```text
L0-inference-engine/
├── pytest.ini
└── tests/
    ├── test_model.py          # 权重绑定、tokenizer 对齐、前向 logits、greedy 生成（无缓存/有缓存）、采样
    ├── test_cache.py          # BlockManager 分配/释放/refcount/随机守恒、store_kv_cache Triton vs Torch、PagedKVCache 对齐
    ├── test_scheduler.py      # chunked prefill 状态、块预算准入、批量 prefill 对齐、continuous batching 吞吐、采样模式
    ├── test_api.py            # /healthz、/v1/models、非流式/流式 chat completions、参数校验、并发与块不变量、thinking/usage
    ├── test_thinking.py       # think 标签切分与跨 token 边界流式解析
    └── test_tool_calls.py     # tool-call 解析/流式解析/模板渲染/消息归一化 + API 原生工具调用端到端
```

### 文件职责

- **`test_model.py`**
  - 模块级 fixture 加载自研模型与 HF `AutoModelForCausalLM` / tokenizer（对比基线）；
  - 验证 weight tying、tokenizer 特殊 token 对齐、forward logits 对齐（容差断言）、
    greedy 生成（无 KV cache / 有 KV cache）与 HF 输出一致、`sample_token` 行为。
- **`test_cache.py`**
  - `BlockManager`：初始状态、分配/释放、容量增长边界、slot mapping、引用计数与 fork、OOM、随机分配释放守恒性质；
  - kernel：`store_kv_cache` Triton 实现与 PyTorch 实现逐元素对齐（参数化 shape），CPU fallback；
  - `PagedKVCache` 单序列与参考实现对齐。
- **`test_scheduler.py`**
  - `Scheduler` 状态演算（chunked prefill、block budget 准入、抢占/重算）；
  - batch prefill logits 与逐条前向对齐、continuous batching 吞吐下限、不同采样模式与 stop 条件。
- **`test_api.py`**
  - 使用 FastAPI app + 共享真实 `Engine` 的 module fixture；
  - 覆盖健康检查、模型列表、非流式/流式请求、参数校验、`max_tokens` 夹断到上下文、
    并发请求后 BlockManager 不变量、enable_thinking/reasoning 字段、流式 usage 选项；
  - Trace 输出指向 `tmp_path`。
- **`test_thinking.py`** / **`test_tool_calls.py`**
  - 纯解析逻辑 + tokenizer 模板 + 流式增量解析；API 部分覆盖非流式/流式工具调用、
    工具历史回填、畸形调用降级为文本、`tool_choice="none"` 隐藏工具。

## 4. 夹具与环境约定

- 测试运行需要模型目录 `models/Qwen3-0.6B`（见 `docs/reference/config.md`）；
- 涉及 Triton kernel 的用例需要可用的 CUDA/Triton；CPU 回退用例单独覆盖 `store_kv_cache_torch` 路径；
- 所有临时文件（Trace / 输出）使用 pytest `tmp_path`，不在层目录下创建运行态目录。

## 5. 扩展规范

- 新增算子/kernel：在 `test_cache.py` 增加与 PyTorch 参考实现的数值对齐测试（含边界 shape `b/h/s/d`）；
- 新增调度策略：在 `test_scheduler.py` 先加状态演算单测，再用真实模型校验生成结果与逐条前向一致；
- 新增 API 字段/协议：在 `test_api.py` 补契约测试；工具调用协议改动同步补 `test_tool_calls.py` 纯解析与 API 两侧用例；
- 断言数值对齐时使用显式容差，禁止仅断言「不报错」。
