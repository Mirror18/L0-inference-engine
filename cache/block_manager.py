"""分页 KV Cache 物理块管理器（BlockManager、Block、BlockTable、引用计数与生命周期管理）。"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Block:
    """物理块数据结构，记录块索引与当前引用计数。"""

    block_id: int
    ref_count: int = 0


class BlockManager:
    """分页 KV Cache 物理块管理器。

    职责：
    1. 管理统一的物理块池（总块数 num_blocks，每块大小 block_size）；
    2. 维护每个活跃序列的逻辑块到物理块映射（block table）；
    3. 为新 token 或分块 prefill 计算 slot_mapping；
    4. 采用引用计数机制跟踪物理块共享与回收，保证块守恒定律（已用 + 空闲 == 总块数）。
    """

    def __init__(self, num_blocks: int, block_size: int = 16) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks 必须为正整数，收到 {num_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size 必须为正整数，收到 {block_size}")

        self.num_blocks = num_blocks
        self.block_size = block_size
        self.blocks: list[Block] = [Block(block_id=i) for i in range(num_blocks)]
        # 空闲队列：存放当前引用计数为 0 的块 ID
        self.free_blocks: list[int] = list(range(num_blocks))
        # 序列逻辑表映射：seq_id -> [physical_block_id_0, physical_block_id_1, ...]
        self.block_tables: dict[str | int, list[int]] = {}

    @property
    def num_free_blocks(self) -> int:
        """当前可用空闲物理块数。"""
        return len(self.free_blocks)

    @property
    def num_allocated_blocks(self) -> int:
        """当前已被占用的物理块数。"""
        return self.num_blocks - len(self.free_blocks)

    def check_invariants(self) -> bool:
        """检查块守恒定律与状态一致性断言。

        断言项：
        1. 空闲块数 + 引用计数 > 0 的块数 == 总块数；
        2. 所有空闲块的 ref_count 必须为 0；
        3. 所有非空闲块的 ref_count 必须 > 0。
        """
        free_set = set(self.free_blocks)
        if len(free_set) != len(self.free_blocks):
            return False  # 空闲列表存在重复块

        allocated_count = sum(1 for b in self.blocks if b.ref_count > 0)
        if len(self.free_blocks) + allocated_count != self.num_blocks:
            return False

        for bid in self.free_blocks:
            if self.blocks[bid].ref_count != 0:
                return False

        for b in self.blocks:
            if b.block_id not in free_set and b.ref_count <= 0:
                return False

        return True

    def can_allocate(self, num_tokens: int) -> bool:
        """检查是否有足够的空闲物理块分配给长度为 num_tokens 的序列。"""
        return len(self.free_blocks) >= self.required_blocks(num_tokens)

    def required_blocks(self, num_tokens: int) -> int:
        """计算容纳 num_tokens 个 token 所需的物理块数。"""
        return (num_tokens + self.block_size - 1) // self.block_size if num_tokens > 0 else 0

    def can_grow(self, seq_id: str | int, num_tokens: int) -> bool:
        """检查序列（已有或新建）能否增长到容纳 num_tokens 个 token。"""
        if seq_id not in self.block_tables:
            return self.can_allocate(num_tokens)
        missing = self.required_blocks(num_tokens) - len(self.block_tables[seq_id])
        return missing <= 0 or len(self.free_blocks) >= missing

    def grow(self, seq_id: str | int, num_tokens: int) -> list[int]:
        """确保序列的 block table 可容纳 num_tokens 个 token，按需追加物理块。"""
        if seq_id not in self.block_tables:
            return self.allocate(seq_id, num_tokens)
        missing = self.required_blocks(num_tokens) - len(self.block_tables[seq_id])
        if missing <= 0:
            return list(self.block_tables[seq_id])
        if len(self.free_blocks) < missing:
            raise MemoryError(
                f"显存物理块不足: 需追加 {missing} 块，当前剩余 {len(self.free_blocks)} 块"
            )
        table = self.block_tables[seq_id]
        for _ in range(missing):
            bid = self.free_blocks.pop(0)
            self.blocks[bid].ref_count = 1
            table.append(bid)
        return list(table)

    def allocate(self, seq_id: str | int, num_tokens: int) -> list[int]:
        """为新序列分配所需的全部物理块，初始化其 block table。

        参数:
            seq_id: 序列唯一标识（字符串或整数）
            num_tokens: 初始 token 数量

        返回:
            分配得到的物理块 ID 列表
        """
        if seq_id in self.block_tables:
            raise ValueError(f"序列 {seq_id} 的 block table 已存在，不能重复分配")

        needed = (num_tokens + self.block_size - 1) // self.block_size if num_tokens > 0 else 0
        if len(self.free_blocks) < needed:
            raise MemoryError(
                f"显存物理块不足: 需求 {needed} 块，当前剩余 {len(self.free_blocks)} 块"
            )

        table: list[int] = []
        for _ in range(needed):
            bid = self.free_blocks.pop(0)
            self.blocks[bid].ref_count = 1
            table.append(bid)

        self.block_tables[seq_id] = table
        return list(table)

    def can_append_slot(self, seq_id: str | int, current_len: int) -> bool:
        """检查序列在追加第 (current_len + 1) 个 token 时是否需要且能够分配新块。"""
        if current_len % self.block_size == 0:
            return len(self.free_blocks) >= 1
        return True

    def append_slot(self, seq_id: str | int, current_len: int) -> tuple[int, int]:
        """为序列的解码步追加 1 个 token 槽位。

        如果当前块已满（current_len % block_size == 0），则申请 1 个新物理块压入 block table。
        返回 (physical_block_id, block_offset)。
        """
        if seq_id not in self.block_tables:
            raise KeyError(f"未登记的序列标识: {seq_id}")

        table = self.block_tables[seq_id]
        if current_len % self.block_size == 0:
            if not self.free_blocks:
                raise MemoryError("物理块耗尽，无法在自回归步中申请新物理块")
            bid = self.free_blocks.pop(0)
            self.blocks[bid].ref_count = 1
            table.append(bid)
            offset = 0
            return bid, offset

        bid = table[-1]
        offset = current_len % self.block_size
        return bid, offset

    def free_sequence(self, seq_id: str | int) -> None:
        """释放序列占用的物理块引用，当引用计数归零时归还给空闲池。"""
        if seq_id not in self.block_tables:
            raise KeyError(f"尝试释放不存在的序列: {seq_id}")

        table = self.block_tables.pop(seq_id)
        for bid in table:
            block = self.blocks[bid]
            block.ref_count -= 1
            if block.ref_count < 0:
                raise RuntimeError(f"物理块 {bid} 发生引用计数下溢: {block.ref_count}")
            if block.ref_count == 0:
                self.free_blocks.append(bid)

    def fork_sequence(self, src_seq_id: str | int, dst_seq_id: str | int) -> list[int]:
        """派生分支序列（CoW 引用计数复制），共享所有物理块并增加其引用计数。"""
        if src_seq_id not in self.block_tables:
            raise KeyError(f"源序列 {src_seq_id} 不存在")
        if dst_seq_id in self.block_tables:
            raise ValueError(f"目标序列 {dst_seq_id} 已存在")

        src_table = self.block_tables[src_seq_id]
        for bid in src_table:
            self.blocks[bid].ref_count += 1

        self.block_tables[dst_seq_id] = list(src_table)
        return list(src_table)

    def get_block_table(self, seq_id: str | int) -> list[int]:
        """获取指定序列的当前物理块 ID 映射列表。"""
        if seq_id not in self.block_tables:
            raise KeyError(f"序列 {seq_id} 不在活跃列表中")
        return list(self.block_tables[seq_id])

    def get_slot_mapping(
        self,
        seq_id: str | int,
        start_pos: int,
        num_tokens: int,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """计算指定 token 范围对应的物理槽位索引 slot_mapping。

        slot = physical_block_id * block_size + offset
        """
        table = self.block_tables[seq_id]
        slots: list[int] = []
        for pos in range(start_pos, start_pos + num_tokens):
            b_idx = pos // self.block_size
            b_off = pos % self.block_size
            if b_idx >= len(table):
                raise IndexError(
                    f"位置 pos={pos} 超出序列 {seq_id} 当前已分配块范围 (最大块索引 {len(table)-1})"
                )
            slots.append(table[b_idx] * self.block_size + b_off)

        return torch.tensor(slots, dtype=torch.long, device=device)

    def get_batched_slot_mapping(
        self,
        seq_specs: list[tuple[str | int, int, int]],
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """为批处理中的多个序列片段统一计算拼接后的 slot_mapping。

        seq_specs 为 [(seq_id, start_pos, num_tokens), ...] 的列表。
        """
        all_slots: list[int] = []
        for seq_id, start_pos, num_tokens in seq_specs:
            table = self.block_tables[seq_id]
            for pos in range(start_pos, start_pos + num_tokens):
                b_idx = pos // self.block_size
                b_off = pos % self.block_size
                all_slots.append(table[b_idx] * self.block_size + b_off)

        return torch.tensor(all_slots, dtype=torch.long, device=device)

    def clear(self) -> None:
        """重置管理器状态，清空全部 block table 并复位物理块池。"""
        self.block_tables.clear()
        for b in self.blocks:
            b.ref_count = 0
        self.free_blocks = list(range(self.num_blocks))
