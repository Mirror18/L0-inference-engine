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

在默认调度配置 `num_blocks = 512`（可容纳 $512 \times 16 = 8192$ 个 tokens）下：
$$\text{Total KV Cache VRAM} = 512 \times 1.792 \text{ MiB} \approx 917.5 \text{ MiB}$$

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

自写 Triton Kernel（`l0.cache.kv_write.store_kv_cache`）实现了端到端零多余拷贝的高性能散射写入。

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
