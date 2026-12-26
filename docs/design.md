# L0 推理引擎 · 核心架构与设计文档

> 本文档阐明 L0 引擎中分页 KV Cache、Triton KV 写入 Kernel 及 Attention 交互的设计原理、内存模型与工程取舍。
> 约束与规范见 `../ARCHITECTURE.md` 与 `../CONVENTIONS.md`。

---

## 1. 为什么需要分页 KV Cache (Paged KV Cache)

在传统的自回归大模型推理中，KV Cache 往往为每个请求预先分配一段最大序列长度（如 4096）的连续物理显存，或者在每一步 decode 时通过 `torch.cat` 进行动态张量拼接：

1. **显存碎片化严重**：静态预分配会因为请求的实际长度远小于最大长度（如请求只有 200 tokens，却预分配了 4096 tokens 的空间）导致超过 80% 的显存被闲置，无法支持高并发并发批处理。
2. **动态拼接开销巨大**：每步执行 `torch.cat` 会频繁触发 GPU 显存分配与释放，引发显存碎片，且单步拷贝开销随上下文长度线性增加。
3. **分页方案的优势**：
   - 借鉴操作系统虚拟内存分页思想，将 KV Cache 切分为固定大小的物理块（Block）。
   - 序列在逻辑上保持连续，物理上离散存储在全局物理池中。
   - 按需分配：新 token 到达且跨越当前块时才申请新块，显存利用率逼近 100%。

---

## 2. 显存分页架构与 BlockManager

### 2.1 物理块参数与显存容量估算

针对 `Qwen3-0.6B` 模型：
- 隐藏层数 `num_hidden_layers = 28`
- KV 头数 `num_key_value_heads = 8`
- 头维度 `head_dim = 128`
- 数据类型 `bfloat16`（2 字节）
- 物理块大小 `block_size = 16` tokens

单个物理块在单层的显存占用为：
$$\text{BlockSize} \times \text{KV\_Heads} \times \text{HeadDim} \times 2 \text{ bytes} = 16 \times 8 \times 128 \times 2 = 32 \text{ KiB}$$

单个物理块在全模 28 层（K 与 V 各一份）的总显存占用：
$$32 \text{ KiB} \times 2 \times 28 = 1.792 \text{ MiB}$$

在默认调度配置 `num_blocks = 768`（可容纳 $768 \times 16 = 12288$ 个 tokens）下：
$$\text{Total KV Cache VRAM} = 768 \times 1.792 \text{ MiB} \approx 1376 \text{ MiB}$$

加上 Qwen3-0.6B 权重占用约 1.2 GiB，引擎总常驻显存仅约 2.1 GiB，在 8G 显存（可用约 5.5 GiB）的设备上留有充裕的并发与激活显存空间。

### 2.2 逻辑块表（Block Table）与槽位映射（Slot Mapping）

- **Block Table**：对于序列 `seq_id`，其块表维护逻辑块索引到全局物理块索引的映射：
  $$\text{BlockTable}[\text{seq\_id}] = [P_0, P_1, P_2, \dots]$$
- **Slot Mapping**：对序列中的任意绝对 token 位置 $pos$：
  - 逻辑块索引：$b_{idx} = \lfloor pos / \text{block\_size} \rfloor$
  - 块内偏移：$offset = pos \pmod{\text{block\_size}}$
  - 全局物理槽位：
    $$\text{slot} = \text{BlockTable}[b_{idx}] \times \text{block\_size} + offset$$
  - `slot_mapping` 作为一维张量直接输入底层写入 Kernel。

### 2.3 引用计数与块守恒（Block Conservation）

`BlockManager` 负责物理块生命周期：
- 维护 `free_blocks` 队列与每个 `Block` 的 `ref_count`。
- **申请**：新序列到达时分配 $\lceil \text{num\_tokens} / \text{block\_size} \rceil$ 个块，`ref_count = 1`。
- **生长**：自回归每步调用 `append_slot`，当且仅当 `current_len % block_size == 0` 时申请新物理块。
- **分支（Fork / CoW）**：支持序列克隆（增加对应块的 `ref_count`），为 Beam Search 或多轮推演提供基础。
- **释放**：序列结束时将所有块的 `ref_count` 减 1，引用归零者立即归还空闲池。
- **块守恒定律**：在任意时刻严格保证：
  $$\text{num\_free\_blocks} + \text{num\_allocated\_blocks} \equiv \text{num\_blocks}$$

---

## 3. 自写 Triton KV Cache 写入 Kernel

### 3.1 为什么自写写入 Kernel

在注意力前向传播中，新投影得到的键值张量为 `[B, H, S, D]`，需要分散写入物理池的不连续槽位中。若使用原生 PyTorch 索引赋值：
- 必须构建大量切片与索引张量；
- 对非连续显存的散射写入会造成显存带宽浪费；
- 难以高效支持带 padding 的分块预填充（chunked prefill）。

自写 Triton Kernel（`cache.kv_write.store_kv_cache`）实现了端到端零多余拷贝的高性能散射写入。

### 3.2 线程网格与内存分块设计

```
Token 维度 (N = B * S)  ──▶ Grid Dim 0 (token_idx)
KV Head 维度 (H = 8)    ──▶ Grid Dim 1 (head_idx)
Head Dim (D = 128)      ──▶ BLOCK_D 向量化读写 (一维连续 Load / Store)
```

- **网格维度**：`(num_tokens, num_kv_heads)`，总共有 $N \times H$ 个实例并发启动。
- **向量化合并访存**：因为最后一维 `head_dim = 128` 是 2 的幂且物理连续，单次通过 `tl.load` 和 `tl.store` 执行 128 个 `bfloat16`（256 字节）合并访存，最大化挖掘显存带宽吞吐。
- **负槽位掩码（Negative Slot Skip）**：若 `slot < 0`（如填充 token 或不需缓存的 token），内核直接退出，避免在 Python 层做动态形状整理。
- **通用 Strides 支持**：直接传入输入输出张量的真实 stride，原生兼容 4D `[B, H, S, D]` 与 3D `[N, H, D]`，无需在调用前执行 `.contiguous()`。

---

## 4. Attention 计算与 SDPA Gather 机制

### 4.1 PyTorch SDPA 适配

根据 `BOUNDARY.md` 与无 `nvcc` 环境约束，L0 引擎不依赖 `flash_attn` 编译扩展，采用 PyTorch 2.5 原生的 `F.scaled_dot_product_attention`（通过 `enable_gqa=True` 驱动 Grouped-Query Attention）。

### 4.2 Block Gather 流程

在每层注意力计算中：
1. **写入**：调用 `store_kv_cache` 将当前步生成的 $K, V$ 写入该层的物理缓存池；
2. **收集（Gather）**：利用请求的 `block_table`，通过索引操作 `k_cache[block_table]` 提取全部相关物理块；
3. **展平与截断**：将提取的块展平为连续视图并截断至实际有效长度 `total_len`；
4. **重构布局**：转置并增加维度为 `[1, num_kv_heads, total_len, head_dim]`；
5. **计算**：直接传入 SDPA 参与注意力计算。

### 4.3 权衡与演进分析

| 维度 | SDPA Gather（当前 MVP） | Triton PagedAttention（后续规划） |
|---|---|---|
| 显存局部性 | 需临时聚集为连续张量 | 直接在分散块上分块迭代 Softmax |
| 算子成熟度 | 依赖 PyTorch C++ 底层优化（Flash/Math） | 自行管理 SRAM shared memory 与在线归一化 |
| 适用范围 | 开发周期短、100% 对齐基线、无编译依赖 | 极限吞吐、超长上下文显存更优 |

实测表明，在 Qwen3-0.6B（head_dim 128、8 KV heads）下，Gather 操作单次耗时在微秒级别，对吞吐几乎无负面影响，完美满足 MVP 边界要求。

---

## 5. 调度与 Chunked Prefill（P4 落地，P6 文档补齐）

引擎采用**单进程步进式循环**（`engine/engine.py:Engine.step`），每步依次完成
`scheduler.schedule()` → 拼接 `input_ids`/`position_ids` → `BatchPagedKVCache.prepare_step`
→ 一次 `Qwen3ForCausalLM.forward` → 分请求采样 → `scheduler.apply_step` → 终止检查与块回收。

调度器（`engine/scheduler.py`）每步的优先级与预算约束：

1. **未完成 prefill 的请求优先**：保持在 `waiting` 队首，按 FIFO 用剩余的
   `max_num_batched_tokens` 做 chunked prefill 直到 prefill 完成。分片跨步时
   `computed_len` 推进，`position_ids` 从 `computed_len` 续接，**不会从 0 重启**。
2. **running decode 每步 1 token**：受 `max_num_seqs` 与 token 预算约束；
   每个序列在 `BlockManager.grow` 之前都会 `can_grow` 预检，块不足时**暂停该序列**（MVP 无抢占/重算）。
3. **新请求按 FIFO 接纳**：同样受 token 预算、序列数配额与物理块余量三重约束；
   块不足时暂停接纳后续请求，避免已接纳请求被饿死。

为什么用 chunked prefill：长 prompt 的 prefill 会独占一整步的算力与显存峰值，
chunked prefill 把一次大 prefill 拆到多个调度步里与 decode 交错执行，
既控制了单步激活峰值（8G 显存的关键约束），也让已接纳的 decode 请求不会长时间停顿。

**无抢占的取舍**：BOUNDARY 明确把抢占与重算列为 MVP 之外。
在 8G 显存的 Qwen3-0.6B 场景下，`block_size=16`、`num_blocks=768`（12288 tokens KV 池）
配合 `max_num_seqs=16` 已足够覆盖目标并发；块不足时暂停接纳而不是抢占重算，
实现简单且行为可预测。

---

## 6. 思考协议与上下文边界（P6 补齐）

**思考（thinking）协议**：Qwen3-0.6B 的 chat template 支持 `enable_thinking`：

- `enable_thinking=False` 时模板在 `add_generation_prompt` 处**预填** `<think>\n\n</think>\n\n`，
  模型直接生成正文；
- 未传或 `enable_thinking=True` 时模型生成 `<think>...` `</think>`，需在协议层与正文分离。

L0 API 层（`api/thinking.py`）用状态机 `ThinkTagParser` 做流式解析，把模型输出拆成
两路：`reasoning_content`（思考）与 `content`（正文）。标签允许跨 token 边界，
流结束时未闭合标签的剩余部分归入 `reasoning_content`。
请求字段 `chat_template_kwargs.enable_thinking`、`enable_thinking`、`reasoning_effort`
均可控制开关；历史 assistant 消息里的 `<think>…</think>` 会在渲染模板前剥离，避免多轮回放时
模型模仿标签格式。

**上下文边界**：Qwen3-0.6B 的 `max_position_embeddings=40960` 是模型结构上限，
但 L0 的 MVP KV 池容量是 `num_blocks(768) × block_size(16) = 12288` tokens，
因此对外声明的有效上下文必须取二者较小值 **12288**：

- `SchedulerConfig.max_model_len = 12288`；
- `api/app.py` 仅在 prompt 本身超过 `max_model_len` 时返回 400；
  `prompt + max_tokens` 超出剩余上下文时**自动钳位 max_tokens**（不再拒绝整个请求）；
- Pi 的 `models.json` 必须配 `contextWindow: 12288`，与引擎一致。

为什么不是 8192：Pi 的 `clampMaxTokensToContext` 固定预留 `CONTEXT_SAFETY_TOKENS = 4096`，
而带工具的 Pi 系统提示词约 2.7K tokens，8192 时 `8192 - 2700 - 4096 < 0`，
`max_tokens` 被钳位为 1，表现为「能连上但只吐 1 个 token」。12288 下可用输出约 1024 tokens。

**流式 UTF-8 边界**：多字节字符跨 token 时，`tokenizers` 对未完成字节会解码出 U+FFFD；
流式路径暂缓输出尾部替换符，等后续 token 补齐后再发，避免乱码。

---

## 7. 工具调用协议（P7 补齐，供 L2 使用）

**为什么在 L0 做**：L2 的 Agent loop 需要按模型返回的 `tool_calls` 执行 MCP 工具（BOUNDARY 验收）。
L0 的最小 MVP 只要求 `/v1/chat/completions` 流式/非流式；按「每层最小 MVP、下层需要时补齐」原则，
P7 在 API/模板层补齐 OpenAI 原生工具调用，**不动模型/引擎/调度**（不增加显存与推理热路径开销）。

**请求/消息映射**（`api/app.py`）：

- `ChatMessage` 在 `role` / `content` 之外保留 `tool_calls`（`id` / `type` / `function{name, arguments}`）、
  `tool_call_id`、`name`、`reasoning_content`；`content=None` 归一为 `""`（assistant 只发工具调用时的常见形态）；
- `normalize_messages` 输出给 Qwen3 chat template 的字典保留上述字段：
  assistant `tool_calls` 渲染为 `<tool_call>{"name": ..., "arguments": ...}</tool_call>`，
  `role="tool"` 渲染为 `<|im_start|>user` 包裹的 `<tool_response>...</tool_response>`（Qwen3 模板约定）；
- `tools` 以 OpenAI 格式 `[{"type":"function","function":{name,description,parameters}}]` 交给模板，
  模板在 system 段渲染 `# Tools` + `<tools>` JSON 列表 + `<tool_call>` 输出格式说明。

**`tool_choice` 语义（MVP 取舍）**：

- `"none"`：不把 tools 注入模板（模型看不到工具定义，不会产生工具调用）；
- `{"type":"function","function":{"name":"x"}}`：只注入该工具（按名称过滤）；
- `"auto"` / `"required"`：注入全部工具；**`required` 不做解码期强制**——Qwen3-0.6B 无 grammar 约束解码，
  L0 不引入 xgrammar/outlines 等新依赖（保持最小引擎）；`required` 仅作提示语义透传，
  需严格强制时由上层校验/重试补齐或后续在解码层引入约束解码。

**输出解析**（`api/tool_calls.py`）：

- 模型按模板输出 `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`，一个响应可含多个块；
- `ToolCallStreamParser` 状态机：`content`（查找 `<tool_call>`，暂存尾部可能是标签前缀的片段，避免拆标签）
  → `in_call`（累积到 `</tool_call>`，JSON 解析为 `make_tool_call`）→ 回到 `content`；
- 非流式 `parse_tool_calls` 复用同一状态机，返回（剩余正文, `tool_calls` 列表）；
- 每个 tool_call：`id = call_<16hex>`、`type = "function"`、`function.arguments` 为 JSON 字符串
  （对象自动 `json.dumps`，字符串原样保留）；多个调用返回 `index` 递增的 `delta.tool_calls`；
- 非法 JSON / 缺 name / 未闭合块：**不产生假调用**，原文回退到 `content`（不崩、不吞输出）；
- 非流式：有 tool_calls 时 `finish_reason` 覆盖为 `"tool_calls"`（否则保持 `stop`/`length`）；
  流式：`delta.tool_calls` 带 `index`/`id`/`type`/`function`，结束包 `finish_reason="tool_calls"`；
  `stream_options.include_usage` 的 usage chunk 保持原行为；Trace `attrs` 增加 `tool_calls` 计数；
- 思考协议兼容：先经 `ThinkTagParser` 拆出 `reasoning_content`，再对正文解析工具调用
  （思考文本里即使出现 `<tool_call>` 也不会被误解析）；`enable_thinking=false` 与默认开启都实测通过。

**边界**：L0 只返回 `tool_calls`，**不执行工具、不校验工具是否存在**（由 L2 的 MCP 工具表 + 权限策略负责）；
L2 把 `role="tool"` 结果回填到下一轮 messages，Qwen3 模板渲染 `<tool_response>`（实测闭环）。
