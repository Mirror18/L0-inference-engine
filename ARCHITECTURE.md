# L0 推理引擎 · 架构约定

> 本文是**代码与模块结构的约束**，不是实现说明。目标：`BOUNDARY.md`。
> 任何新增模块必须能对应到下表的一格，并遵守依赖方向与可验证原则。

## 1. 分层与依赖方向

```
cli.py            CLI 入口（serve / check）
        │
        ▼
api/                   HTTP 协议层 + Trace                    [P5]
        │
        ▼
engine/                调度器 + 推理状态机                     [P4]
        ├──────────────▶ model/     Qwen3 前向 / 加载 / 分词 / 采样  [P2 ✅]
        └──────────────▶ cache/     分页 KV + Triton 写入          [P3]
        │
        ▼
config.py              只读配置（共享层，无上游依赖）            [P1 ✅]
```

**依赖只能向下，禁止反向和跨层：**
- `api` 只调 `engine`，不直接碰 `model` / `cache` / torch 前向。
- `engine` 调 `model` 和 `cache`，不碰 HTTP。
- `model` **不依赖** `cache`：通过 `model.qwen3.KVCacheProtocol` 反转依赖，
  任何满足 `update(k, v, layer_idx) -> (K, V)` 的对象都可注入。
- `cache` 不依赖 `model`：只接受 `[B, H, S, D]` 张量。
- `config` 不 import 任何其它源码模块。

## 2. 模块职责与公开接口

| 模块 | 文件 | 公开接口 | 状态 |
|---|---|---|---|
| 配置 | `config.py` | `ModelConfig.from_dir` / `SchedulerConfig.from_env` / `ServerConfig` | ✅ P1 |
| 入口 | `cli.py` | `main()` → `check` / `serve` | ✅ P1（`serve` ✅ P5） |
| 权重加载 | `model/loader.py` | `load_model(model_dir, device, dtype) -> Qwen3ForCausalLM` | ✅ P2 |
| 模型 | `model/qwen3.py` | `Qwen3ForCausalLM.forward(input_ids, position_ids?, kv_cache?, is_causal?) -> logits`；`KVCacheProtocol`；`SimpleKVCache` | ✅ P2 |
| 分词/模板/采样 | `model/tokenizer.py` | `TokenizerWrapper.from_dir` / `apply_chat_template` / `encode` / `decode`；`sample_token(logits, temperature, top_p, top_k)` | ✅ P2 |
| 块管理 | `cache/block_manager.py` | `BlockManager`：物理块池、block table、slot mapping、引用计数回收 | ✅ P3 |
| 分页 KV（单序列） | `cache/paged_cache.py` | `PagedKVCache`：单序列分页 gather / 写入 / SDPA | ✅ P3 |
| 分页 KV（批量） | `cache/batch_cache.py` | `BatchPagedKVCache`：continuous batching / chunked prefill 批量适配，4D mask 一次批量 SDPA | ✅ P4 |
| KV 写入 kernel | `cache/kv_write.py` | Triton `store_kv_cache(k, v, slot_mapping, k_cache, v_cache)` | ✅ P3 |
| 调度 | `engine/scheduler.py` | `Request` 状态机、`Scheduler` 输出每步 `BatchSpec` | ✅ P4 |
| 引擎 | `engine/engine.py` | `Engine.step()`：forward → 写 KV → 采样 → 状态更新 | ✅ P4 |
| Trace | `api/trace.py` | `emit(event)` 追加 JSONL 到 `$AICODING_TRACE_DIR` | ✅ P5 |
| 思考协议 | `api/thinking.py` | `ThinkTagParser`（流式 ` thinking...` 拆分）、`split_think_tags`、`strip_think_tags_in_messages` | ✅ P6 |
| 工具调用协议 | `api/tool_calls.py` | `ToolCallStreamParser`（流式 `<tool_call>` 解析）、`parse_tool_calls`（非流式）、`to_stream_deltas`、`make_tool_call` | ✅ P7 |
| API | `api/app.py` | `GET /healthz`、`GET /v1/models`、`POST /v1/chat/completions`（流式/非流式，支持 OpenAI `tools` / `tool_choice` / `tool_calls`）、`run_server` | ✅ P5·P7 |

## 3. 张量与数值约定

- **dtype**：权重与线性层激活 `bfloat16`；RMSNorm 方差、softmax、采样概率统计在 `float32` 计算后转回。
- **布局**：模型内部统一 `[B, S, H, D]`；调用 SDPA 前 transpose 为 `[B, H, S, D]`，输出 transpose 回来。
- **位置编码**：prefill 用 `position_ids = arange(start, start + chunk)`；decode 用当前绝对位置单点，不得从 0 重启。
- **分页 KV**（P3 定稿）：按 layer 存放物理块池，每块 `[block_size, num_kv_heads, head_dim]`；
  `slot_mapping` 把每个 token 映射到 `block_id * block_size + offset`。
- **正确性基线**：任何改动后，与 HF `Qwen3ForCausalLM` 在相同输入下
  `max_abs_diff(logits) < 1e-3`，且 greedy 逐 token 序列完全一致。当前实测 `0.0`。

## 4. 禁止黑盒（硬约束）

1. **不引入现成推理框架**：vLLM / llama.cpp / Ollama 一律不出现。
2. **`transformers` 只允许出现在 `tests/` 和 `benchmark/`**；源码目录（`api` / `cache` / `engine` / `model` / `config.py` / `cli.py`）下任何文件 import 它即视为违规。
3. **不用 flash_attn**（环境无 nvcc）：attention 用 PyTorch SDPA，自写 Triton kernel 只做 KV cache 写入。
4. **每个新模块必须配一个可单跑的断言测试**：形状、数值逐元素对比或状态守恒，不接受"跑起来没报错"。
5. **不硬编码**模型路径、端口、显存配置：走 `config.py` / 环境变量 / CLI 参数。
6. **不写空壳函数**：未实现的阶段只用 `__init__.py` 占位并注明阶段，不创建会被误调用的假实现。
7. **实测数字入档**：每阶段把可复现的测量值写入 `findings.md`，不写"大概/应该/可能"。

## 5. 目录规范与文档架构

```
L0-inference-engine/
├── BOUNDARY.md          # 目标、MVP 范围、验收标准、层间契约（父仓库也跟踪）
├── ARCHITECTURE.md      # 本文件：架构与依赖约束
├── CONVENTIONS.md       # 代码 / 文档 / 测试 / 提交规范
├── README.md            # 项目概览与文档导航
├── task_plan.md         # 阶段计划、执行命令、风险
├── findings.md          # 实测事实与数字（带日期）
├── progress.md          # 阶段勾选
├── requirements.txt     # 依赖清单（区分热路径 / 基线）
├── pytest.ini           # pythonpath = .
├── .gitignore           # 忽略 .venv / models / 缓存
├── cli.py               # 入口（serve / check）
├── config.py            # 只读配置（环境变量 / CLI）
├── model/               # ✅ P2：loader.py / qwen3.py / tokenizer.py
├── cache/               # ✅ P3-P4：block_manager.py / kv_write.py / paged_cache.py / batch_cache.py
├── engine/              # ✅ P4：scheduler.py / engine.py
├── api/                 # ✅ P5-P7：app.py / trace.py / thinking.py / tool_calls.py
├── tests/               # pytest 测试，test_<模块>.py
├── benchmark/           # P6：run.py + report.md + results.json（gitignored）
└── docs/                # Diátaxis 四象限 + phase-reports
    ├── README.md                       # 文档导航总入口
    ├── project_report.md               # 综合审查报告
    ├── pi-models.json.example          # P5：Pi 接入示例（保持原位）
    ├── tutorials/quickstart.md         # 从零上手
    ├── how-to/                         # connect-to-pi / enable-thinking-control / use-tool-calling
    ├── reference/                      # api / cli / config / storage（事实清单）
    ├── explanation/                    # paged-kv-and-scheduling / thinking-and-context / tool-call-protocol
    └── phase-reports/                  # P0–P7 四段式阶段报告
```

**文档架构约定（Diátaxis 四象限）**：
- `docs/tutorials/` 教新手走通一条路；`docs/how-to/` 让人完成具体任务；
- `docs/reference/` 只放可查的事实清单（API / CLI / 配置 / 存储，带日期口径）；
- `docs/explanation/` 讲原理与取舍（分页 KV / 思考协议 / 工具调用协议）；
- `docs/phase-reports/` 按阶段记录目标、实现、问题与验收对照；
- `findings.md` 是唯一实测事实源，配置变化就地更新；
- 新增文档必须登记到 `docs/README.md` 及对应象限的 `README.md`。

## 6. 与外层契约的关系

- 端口 `8000`；`GET /healthz`、`GET /v1/models`、`POST /v1/chat/completions`；
  启动 `python cli.py serve --host 127.0.0.1 --port 8000 --model <path>`。
- 事件写入 `$AICODING_TRACE_DIR`（默认 `./traces/`），字段与 `X-Trace-Id` 传递遵守父仓库 `docs/integration.md`。
- 被 L1 以 `base_url=http://127.0.0.1:8000/v1` 作为 OpenAI 兼容后端接入。
- `POST /v1/chat/completions` 支持 OpenAI 原生工具调用（P7，L2 需要时补齐）：
  请求字段 `tools` / `tool_choice`；消息支持 assistant `tool_calls` 与 `role="tool"`（`tool_call_id` / `name`）；
  响应返回 `tool_calls`（流式 `delta.tool_calls`，带 `index`/`id`/`type`/`function`），有工具调用时
  `finish_reason="tool_calls"`。`tool_choice`：`none` 不渲染工具；对象 `{type:"function", function:{name}}`
  过滤为指定工具；`auto` / `required` 渲染全部工具（`required` 不做解码期强制，MVP 取舍见 `docs/explanation/tool-call-protocol.md`）。
- L0 只按 Qwen3 chat template 渲染工具定义并返回 `tool_calls`，**不执行工具**；工具执行与 `role="tool"` 结果回填由 L2 负责。
