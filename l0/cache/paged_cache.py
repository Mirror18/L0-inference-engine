"""分页 KV Cache 协议适配器（PagedKVCache，满足 KVCacheProtocol 依赖反转）。"""
from __future__ import annotations

import torch

from l0.cache.block_manager import BlockManager
from l0.cache.kv_write import store_kv_cache
from l0.config import ModelConfig, SchedulerConfig


class PagedKVCache:
    """分页 KV Cache 实现，满足 l0.model.qwen3.KVCacheProtocol 接口。

    负责：
    1. 在 GPU 上按 layer 持有物理块池张量；
    2. 在 attention 的每层 forward 中通过 Triton kernel 将新 K/V 散射写入 physical blocks；
    3. 根据当前请求的 block table 将离散块聚合成 SDPA 所需的因果历史张量 [B, H, S_total, D]。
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

        # 为每一层预分配物理池张量: [num_blocks, block_size, num_kv_heads, head_dim]
        self.k_cache: list[torch.Tensor] = [
            torch.zeros(
                num_blocks,
                block_size,
                num_kv_heads,
                head_dim,
                device=self.device,
                dtype=self.dtype,
            )
            for _ in range(num_layers)
        ]
        self.v_cache: list[torch.Tensor] = [
            torch.zeros(
                num_blocks,
                block_size,
                num_kv_heads,
                head_dim,
                device=self.device,
                dtype=self.dtype,
            )
            for _ in range(num_layers)
        ]

        # 当前 step 的调度上下文（在 model.forward 前由 prepare_step 设置）
        self._current_block_table: list[int] | None = None
        self._current_slot_mapping: torch.Tensor | None = None
        self._current_total_len: int = 0
        self._current_seq_id: str | int | None = None

    @classmethod
    def from_config(
        cls,
        model_cfg: ModelConfig,
        sched_cfg: SchedulerConfig,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> PagedKVCache:
        """根据模型配置与调度配置快速构建分页缓存实例。"""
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
        seq_id: str | int,
        start_pos: int,
        num_tokens: int,
    ) -> None:
        """为单序列前向步配置上下文（自动从 block_manager 提取 block table 与 slot mapping）。"""
        self._current_seq_id = seq_id
        self._current_block_table = self.block_manager.get_block_table(seq_id)
        self._current_total_len = start_pos + num_tokens
        self._current_slot_mapping = self.block_manager.get_slot_mapping(
            seq_id=seq_id,
            start_pos=start_pos,
            num_tokens=num_tokens,
            device=self.device,
        )

    def prepare(
        self,
        block_table: list[int],
        slot_mapping: torch.Tensor,
        total_len: int,
    ) -> None:
        """显式注入上下文（用于自定义或测试环境）。"""
        self._current_block_table = block_table
        self._current_slot_mapping = slot_mapping.to(self.device)
        self._current_total_len = total_len

    def update(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """KVCacheProtocol 接口实现：写入当前层的 K/V 并返回聚合好的历史因果全量张量。

        输入:
            k: [B, num_kv_heads, S, head_dim]
            v: [B, num_kv_heads, S, head_dim]
            layer_idx: 当前 Transformer 层索引 (0 .. num_layers-1)

        返回:
            (k_full, v_full): [B, num_kv_heads, total_len, head_dim]
        """
        if self._current_block_table is None or self._current_slot_mapping is None:
            raise RuntimeError("调用 kv_cache.update 前必须先通过 prepare 或 prepare_step 配置上下文")

        # 1. 使用 Triton kernel 散射写入物理缓存池
        store_kv_cache(
            k=k,
            v=v,
            slot_mapping=self._current_slot_mapping,
            k_cache=self.k_cache[layer_idx],
            v_cache=self.v_cache[layer_idx],
        )

        # 2. 按 block table 收集当前序列历史所有物理块并聚合为连续张量
        k_blocks = self.k_cache[layer_idx][self._current_block_table]  # [M, block_size, H, D]
        v_blocks = self.v_cache[layer_idx][self._current_block_table]

        k_gathered = k_blocks.view(-1, self.num_kv_heads, self.head_dim)[: self._current_total_len]
        v_gathered = v_blocks.view(-1, self.num_kv_heads, self.head_dim)[: self._current_total_len]

        # 转换回 PyTorch SDPA 所需布局: [1, num_kv_heads, total_len, head_dim]
        k_full = k_gathered.transpose(0, 1).unsqueeze(0)
        v_full = v_gathered.transpose(0, 1).unsqueeze(0)

        return k_full, v_full

    def clear(self) -> None:
        """清空物理池与管理器状态。"""
        self.block_manager.clear()
        self._current_block_table = None
        self._current_slot_mapping = None
        self._current_total_len = 0
        self._current_seq_id = None
        for layer_idx in range(self.num_layers):
            self.k_cache[layer_idx].zero_()
            self.v_cache[layer_idx].zero_()
