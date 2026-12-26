"""分页 KV Cache 批量适配器（支持 continuous batching 与 chunked prefill）。"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from l0.cache.block_manager import BlockManager
from l0.cache.kv_write import store_kv_cache
from l0.config import ModelConfig, SchedulerConfig


class BatchPagedKVCache:
    """批处理分页 KV Cache，满足 l0.model.qwen3.KVCacheProtocol 接口。

    与单序列 PagedKVCache 的区别：
    1. 接受一批序列片段（每个序列可能是 chunked prefill 的一段，或 1 个 decode token）；
    2. 每个片段按其 block_table 从物理池 gather 出历史 K/V，右对齐 padding 至本步最大历史长度；
    3. 用 4D 布尔 attn_mask 屏蔽 padding 位置与未来位置，驱动一次批量 SDPA（enable_gqa=True）；
    4. 用 Triton kernel 一次性散射写入本步所有新 K/V。

    张量布局约定：
        k / v 输入: [B, num_kv_heads, S_chunk, head_dim]（S_chunk 为本步各片段的最大长度）
        slot_mapping: [B * S_chunk]，负数 slot 为 padding，由 kernel 跳过
        返回: (k_full, v_full) 均为 [B, num_kv_heads, S_padded, head_dim]
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        block_manager: BlockManager | None = None,
    ) -> None:
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = torch.device(device)
        self.dtype = dtype
        self.block_manager = (
            block_manager
            if block_manager is not None
            else BlockManager(num_blocks=num_blocks, block_size=block_size)
        )

        # 每层物理块池: [num_blocks, block_size, num_kv_heads, head_dim]
        self.k_cache: list[torch.Tensor] = [
            torch.zeros(
                num_blocks, block_size, num_kv_heads, head_dim,
                device=self.device, dtype=self.dtype,
            )
            for _ in range(num_layers)
        ]
        self.v_cache: list[torch.Tensor] = [
            torch.zeros_like(t) for t in self.k_cache
        ]

        # 当前 step 上下文（由 prepare_step 设置）
        self._slot_mapping: torch.Tensor | None = None
        self._attn_mask: torch.Tensor | None = None
        self._flat_indices: torch.Tensor | None = None
        self._block_tables: list[list[int]] = []
        self._total_lens: list[int] = []
        self._start_positions: list[int] = []
        self._chunk_lens: list[int] = []
        self._s_padded: int = 0
        self._num_seq: int = 0

    @classmethod
    def from_config(
        cls,
        model_cfg: ModelConfig,
        sched_cfg: SchedulerConfig,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> BatchPagedKVCache:
        """由模型配置与调度配置构建批处理分页缓存。"""
        return cls(
            num_layers=model_cfg.num_hidden_layers,
            num_blocks=sched_cfg.num_blocks,
            block_size=sched_cfg.block_size,
            num_kv_heads=model_cfg.num_key_value_heads,
            head_dim=model_cfg.head_dim,
            device=device,
            dtype=dtype,
        )

    def prepare_step(
        self,
        seq_ids: list[str | int],
        start_positions: list[int],
        chunk_lens: list[int],
    ) -> None:
        """为当前调度步配置批上下文并预计算 slot_mapping 与 4D 因果掩码。

        参数:
            seq_ids: 本步序列标识列表，长度 B
            start_positions: 各片段在本序列中的绝对起始位置
            chunk_lens: 各片段的 token 数（decode 步恒为 1，prefill 可为任意分块）
        """
        assert len(seq_ids) == len(start_positions) == len(chunk_lens)
        assert len(seq_ids) > 0
        self._num_seq = len(seq_ids)
        self._block_tables = [self.block_manager.get_block_table(sid) for sid in seq_ids]
        self._start_positions = list(start_positions)
        self._chunk_lens = list(chunk_lens)
        self._total_lens = [st + ln for st, ln in zip(start_positions, chunk_lens)]

        s_chunk = max(chunk_lens)
        s_padded = max(self._total_lens)
        self._s_padded = s_padded
        self.device = torch.device(self.device)

        # 计算 slot_mapping [B * s_chunk]，padding 位填 -1
        slots: list[int] = []
        for table, st, ln in zip(self._block_tables, start_positions, chunk_lens):
            assert (st + ln - 1) // self.block_size < len(table), (
                f"位置 {st + ln - 1} 超出序列已分配块范围"
            )
            for pos in range(st, st + ln):
                slots.append(table[pos // self.block_size] * self.block_size + pos % self.block_size)
            slots.extend([-1] * (s_chunk - ln))
        self._slot_mapping = torch.tensor(slots, dtype=torch.long, device=self.device)

        # 构造 4D 因果掩码 [B, 1, s_chunk, s_padded]:
        # 对序列 i，其片段中的第 q 个 token (绝对位置 st+q) 可看到绝对位置 <= st+q 的所有历史 token
        # 以及 padding 位置；屏蔽未来位置和其它序列的 padding。
        mask = torch.zeros(
            self._num_seq, 1, s_chunk, s_padded, dtype=torch.bool, device=self.device
        )
        for i, (st, ln, total) in enumerate(
            zip(start_positions, chunk_lens, self._total_lens)
        ):
            # 因果下三角: key 位置 k <= st + q
            causal = torch.arange(s_padded, device=self.device)[None, :] <= (
                st + torch.arange(s_chunk, device=self.device)[:, None]
            )
            valid = torch.arange(s_padded, device=self.device)[None, :] < total
            mask[i, 0, :ln] = causal[:ln] & valid
            # 无效的 query 行（padding token）置全 True，避免 SDPA 出现全 -inf 的 NaN
            mask[i, 0, ln:] = True
        self._attn_mask = mask

        # 预计算 gather 用的扁平槽位索引 [B * S_padded]：
        # 每个 (seq, pos) 直接映射到物理槽位，padding 位置指向槽位 0（由 attn_mask 屏蔽）。
        flat_indices: list[int] = []
        for table, total in zip(self._block_tables, self._total_lens):
            for pos in range(s_padded):
                if pos < total:
                    flat_indices.append(
                        table[pos // self.block_size] * self.block_size + pos % self.block_size
                    )
                else:
                    flat_indices.append(0)
        self._flat_indices = torch.tensor(flat_indices, dtype=torch.long, device=self.device)

    def update(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """KVCacheProtocol 接口：Triton 散射写入并按 block_table 聚合批 K/V。

        输入:
            k: [B, num_kv_heads, S_chunk, head_dim]
            v: [B, num_kv_heads, S_chunk, head_dim]
        返回:
            (k_full, v_full): [B, num_kv_heads, S_padded, head_dim]
        """
        if self._slot_mapping is None or self._attn_mask is None:
            raise RuntimeError("调用 update 前必须先通过 prepare_step 配置批上下文")

        # 1. Triton 一次性散射写入本层所有新 K/V（负数 slot 由 kernel 跳过）
        store_kv_cache(
            k=k,
            v=v,
            slot_mapping=self._slot_mapping,
            k_cache=self.k_cache[layer_idx],
            v_cache=self.v_cache[layer_idx],
        )

        # 2. 按预计算的扁平槽位索引一次性 gather 历史 K/V → [B, H, S_padded, D]
        #    index_select 单次 kernel 覆盖全部序列，避免逐序列 fancy-index 与零填充拷贝。
        assert self._flat_indices is not None
        flat_k = self.k_cache[layer_idx].view(-1, self.num_kv_heads, self.head_dim)
        flat_v = self.v_cache[layer_idx].view(-1, self.num_kv_heads, self.head_dim)
        shape = (self._num_seq, self._s_padded, self.num_kv_heads, self.head_dim)
        k_full = flat_k.index_select(0, self._flat_indices).view(shape).transpose(1, 2)
        v_full = flat_v.index_select(0, self._flat_indices).view(shape).transpose(1, 2)
        return k_full, v_full

    def get_attn_mask(self) -> torch.Tensor:
        """返回当前步 4D 布尔因果掩码 [B, 1, S_chunk, S_padded]。"""
        if self._attn_mask is None:
            raise RuntimeError("调用 get_attn_mask 前必须先通过 prepare_step 配置批上下文")
        return self._attn_mask

    def get_chunk_specs(self) -> list[tuple[int, int]]:
        """返回每个片段的 (start_pos, total_len)，供逐序列 SDPA 使用。"""
        return list(zip(self._start_positions, self._total_lens))

    def clear(self) -> None:
        """重置管理器与物理池状态。"""
        self.block_manager.clear()
        self._slot_mapping = None
        self._attn_mask = None
        self._flat_indices = None
        self._block_tables = []
        self._total_lens = []
        self._start_positions = []
        self._chunk_lens = []
        self._s_padded = 0
        self._num_seq = 0
        for layer_idx in range(self.num_layers):
            self.k_cache[layer_idx].zero_()
            self.v_cache[layer_idx].zero_()
