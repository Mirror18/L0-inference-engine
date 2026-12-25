"""分页 KV Cache 与 Triton 写入 kernel 验收测试。"""
from __future__ import annotations

import random
import pytest
import torch

from l0.cache.block_manager import BlockManager
from l0.cache.kv_write import store_kv_cache, store_kv_cache_torch
from l0.cache.paged_cache import PagedKVCache
from l0.config import ModelConfig, SchedulerConfig
from l0.model.loader import load_model
from l0.model.qwen3 import SimpleKVCache


def test_block_manager_initial_state() -> None:
    """测试 BlockManager 初始状态与不变量。"""
    bm = BlockManager(num_blocks=32, block_size=16)
    assert bm.num_blocks == 32
    assert bm.block_size == 16
    assert bm.num_free_blocks == 32
    assert bm.num_allocated_blocks == 0
    assert bm.check_invariants()


def test_block_manager_allocation_and_free() -> None:
    """测试物理块分配、块表构建、块守恒与释放回收。"""
    bm = BlockManager(num_blocks=10, block_size=16)

    # 35 个 token 需要 ceil(35/16) = 3 个物理块
    table = bm.allocate("req_1", num_tokens=35)
    assert len(table) == 3
    assert bm.num_free_blocks == 7
    assert bm.num_allocated_blocks == 3
    assert bm.check_invariants()
    assert bm.get_block_table("req_1") == table

    # 重复分配同一 seq_id 应当报错
    with pytest.raises(ValueError):
        bm.allocate("req_1", num_tokens=10)

    # 释放请求
    bm.free_sequence("req_1")
    assert bm.num_free_blocks == 10
    assert bm.num_allocated_blocks == 0
    assert bm.check_invariants()

    # 释放不存在的请求应当报错
    with pytest.raises(KeyError):
        bm.free_sequence("req_1")


def test_block_manager_growth_and_boundaries() -> None:
    """测试自回归解码中 append_slot 跨越块边界时的动态分配。"""
    bm = BlockManager(num_blocks=10, block_size=16)
    table = bm.allocate("req_grow", num_tokens=16)
    assert len(table) == 1
    first_block = table[0]

    # pos 16: 当前有 16 个 token，恰好处于块边界 (16 % 16 == 0)，必须分配新物理块
    bid, off = bm.append_slot("req_grow", current_len=16)
    assert off == 0
    assert bid != first_block
    new_table = bm.get_block_table("req_grow")
    assert len(new_table) == 2
    assert new_table[1] == bid
    assert bm.num_allocated_blocks == 2

    # pos 17: 不需要分配新块，复用第 2 块
    bid2, off2 = bm.append_slot("req_grow", current_len=17)
    assert bid2 == bid
    assert off2 == 1
    assert len(bm.get_block_table("req_grow")) == 2
    assert bm.num_allocated_blocks == 2
    assert bm.check_invariants()


def test_block_manager_slot_mapping() -> None:
    """测试 slot_mapping 计算公式与连续/跨块索引正确性。"""
    bm = BlockManager(num_blocks=10, block_size=16)
    table = bm.allocate("req_slots", num_tokens=35)
    b0, b1, b2 = table

    # 检查单 token slot 计算
    slots = bm.get_slot_mapping("req_slots", start_pos=0, num_tokens=35)
    assert slots.shape == (35,)
    assert slots[0].item() == b0 * 16 + 0
    assert slots[15].item() == b0 * 16 + 15
    assert slots[16].item() == b1 * 16 + 0
    assert slots[31].item() == b1 * 16 + 15
    assert slots[32].item() == b2 * 16 + 0
    assert slots[34].item() == b2 * 16 + 2

    # 单步 decode slot mapping
    decode_slot = bm.get_slot_mapping("req_slots", start_pos=34, num_tokens=1)
    assert decode_slot.shape == (1,)
    assert decode_slot[0].item() == b2 * 16 + 2

    # 超出已分配范围报错
    with pytest.raises(IndexError):
        bm.get_slot_mapping("req_slots", start_pos=48, num_tokens=1)


def test_block_manager_refcount_and_fork() -> None:
    """测试引用计数管理与 fork_sequence 分支共享。"""
    bm = BlockManager(num_blocks=10, block_size=16)
    t1 = bm.allocate("parent", num_tokens=32)  # 2 blocks
    b0, b1 = t1
    assert bm.blocks[b0].ref_count == 1
    assert bm.blocks[b1].ref_count == 1

    # Fork 出 child 序列，引用计数翻倍
    t2 = bm.fork_sequence("parent", "child")
    assert t1 == t2
    assert bm.blocks[b0].ref_count == 2
    assert bm.blocks[b1].ref_count == 2
    assert bm.num_allocated_blocks == 2

    # 释放 parent，child 依然持有，物理块不归还
    bm.free_sequence("parent")
    assert bm.blocks[b0].ref_count == 1
    assert bm.blocks[b1].ref_count == 1
    assert bm.num_allocated_blocks == 2
    assert bm.check_invariants()

    # 释放 child，引用计数归零，物理块彻底回收
    bm.free_sequence("child")
    assert bm.blocks[b0].ref_count == 0
    assert bm.blocks[b1].ref_count == 0
    assert bm.num_allocated_blocks == 0
    assert bm.num_free_blocks == 10
    assert bm.check_invariants()


def test_block_manager_out_of_memory() -> None:
    """测试物理块耗尽保护与 can_allocate 检查。"""
    bm = BlockManager(num_blocks=4, block_size=16)
    assert bm.can_allocate(64)  # 4 blocks
    assert not bm.can_allocate(65)  # 5 blocks

    bm.allocate("full", num_tokens=64)
    assert bm.num_free_blocks == 0
    assert not bm.can_allocate(1)

    with pytest.raises(MemoryError):
        bm.allocate("oom", num_tokens=1)

    with pytest.raises(MemoryError):
        bm.append_slot("full", current_len=64)


def test_block_manager_randomized_conservation() -> None:
    """在复杂随机申请、生长、fork、释放工作负载下严格验证块守恒定律。"""
    random.seed(42)
    num_blocks = 50
    block_size = 16
    bm = BlockManager(num_blocks=num_blocks, block_size=block_size)

    active_seqs: dict[str, int] = {}
    seq_counter = 0

    for _ in range(200):
        op = random.choice(["alloc", "grow", "fork", "free"])
        if op == "alloc":
            tokens = random.randint(1, 48)
            needed = (tokens + block_size - 1) // block_size
            if bm.num_free_blocks >= needed:
                s_id = f"seq_{seq_counter}"
                seq_counter += 1
                bm.allocate(s_id, tokens)
                active_seqs[s_id] = tokens
        elif op == "grow" and active_seqs:
            s_id = random.choice(list(active_seqs.keys()))
            cur_len = active_seqs[s_id]
            if cur_len % block_size != 0 or bm.num_free_blocks >= 1:
                bm.append_slot(s_id, cur_len)
                active_seqs[s_id] = cur_len + 1
        elif op == "fork" and active_seqs:
            src_id = random.choice(list(active_seqs.keys()))
            dst_id = f"seq_{seq_counter}"
            seq_counter += 1
            bm.fork_sequence(src_id, dst_id)
            active_seqs[dst_id] = active_seqs[src_id]
        elif op == "free" and active_seqs:
            s_id = random.choice(list(active_seqs.keys()))
            bm.free_sequence(s_id)
            del active_seqs[s_id]

        assert bm.check_invariants()
        assert bm.num_free_blocks + bm.num_allocated_blocks == num_blocks

    # 全部清理后应恢复完全空闲
    for s_id in list(active_seqs.keys()):
        bm.free_sequence(s_id)

    assert bm.num_free_blocks == num_blocks
    assert bm.num_allocated_blocks == 0
    assert bm.check_invariants()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernel 需要 CUDA 环境")
@pytest.mark.parametrize(
    "b,h,s,d",
    [
        (1, 8, 1, 128),   # 单序列 decode
        (4, 8, 1, 128),   # batch decode
        (1, 8, 16, 128),  # 整块 prefill
        (1, 8, 35, 128),  # 跨块 prefill
        (2, 8, 19, 128),  # batch prefill
    ],
)
def test_store_kv_cache_triton_vs_torch_alignment(b: int, h: int, s: int, d: int) -> None:
    """验证 Triton store_kv_cache 与 PyTorch 参考实现在不同形状下逐元素绝对一致。"""
    torch.manual_seed(1234)
    num_blocks = 20
    block_size = 16
    num_slots = num_blocks * block_size
    num_tokens = b * s

    k = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16)

    # 构造不重复且乱序的 slot_mapping，末尾掺入负数 slot 测试 padding 忽略
    perm = torch.randperm(num_slots, device="cuda")
    slot_mapping = perm[:num_tokens].clone()
    if num_tokens > 1:
        slot_mapping[num_tokens // 2] = -1

    k_cache_triton = torch.zeros(num_blocks, block_size, h, d, device="cuda", dtype=torch.bfloat16)
    v_cache_triton = torch.zeros(num_blocks, block_size, h, d, device="cuda", dtype=torch.bfloat16)

    k_cache_torch = torch.zeros_like(k_cache_triton)
    v_cache_torch = torch.zeros_like(v_cache_triton)

    # 执行 PyTorch 参考实现
    store_kv_cache_torch(k, v, slot_mapping, k_cache_torch, v_cache_torch)

    # 执行 Triton kernel
    store_kv_cache(k, v, slot_mapping, k_cache_triton, v_cache_triton, use_triton=True)
    torch.cuda.synchronize()

    # 逐位绝对对齐断言
    assert torch.equal(k_cache_triton, k_cache_torch)
    assert torch.equal(v_cache_triton, v_cache_torch)


def test_store_kv_cache_cpu_fallback() -> None:
    """测试 store_kv_cache 在 CPU 上能无缝回退执行并与 PyTorch 行为一致。"""
    b, h, s, d = 2, 4, 8, 64
    k = torch.randn(b, h, s, d, dtype=torch.float32)
    v = torch.randn(b, h, s, d, dtype=torch.float32)
    slot_mapping = torch.arange(b * s, dtype=torch.long)

    k_cache = torch.zeros(4, 16, h, d, dtype=torch.float32)
    v_cache = torch.zeros(4, 16, h, d, dtype=torch.float32)
    k_cache_ref = torch.zeros_like(k_cache)
    v_cache_ref = torch.zeros_like(v_cache)

    store_kv_cache_torch(k, v, slot_mapping, k_cache_ref, v_cache_ref)
    store_kv_cache(k, v, slot_mapping, k_cache, v_cache)

    assert torch.equal(k_cache, k_cache_ref)
    assert torch.equal(v_cache, v_cache_ref)


@pytest.fixture(scope="module")
def qwen3_model() -> torch.nn.Module:
    """模块级复用已加载的 Qwen3-0.6B 模型。"""
    return load_model("models/Qwen3-0.6B", device="cuda", dtype=torch.bfloat16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
def test_paged_kv_cache_single_sequence_alignment(qwen3_model: torch.nn.Module) -> None:
    """端到端全模测试：对比 PagedKVCache（Triton 写入 + Gather）与 SimpleKVCache 的 logits 与自回归输出。"""
    model = qwen3_model
    cfg = model.config
    sched_cfg = SchedulerConfig(block_size=16, num_blocks=64)

    prompt = torch.tensor(
        [[151644, 872, 198, 108386, 151645, 198, 151644, 77091, 198]], device="cuda"
    )
    s_len = prompt.shape[1]

    # 1. 运行 SimpleKVCache 基线
    cache_simple = SimpleKVCache(num_layers=cfg.num_hidden_layers)
    logits_simple = model(prompt, kv_cache=cache_simple)
    next_token_simple = logits_simple[:, -1, :].argmax(dim=-1, keepdim=True)

    tokens_simple = [next_token_simple.item()]
    curr_simple = next_token_simple
    for step in range(15):
        pos = torch.tensor([[s_len + step]], device="cuda")
        logits = model(curr_simple, position_ids=pos, kv_cache=cache_simple)
        curr_simple = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tokens_simple.append(curr_simple.item())

    # 2. 运行 PagedKVCache (Triton kernel 驱动)
    bm = BlockManager(num_blocks=sched_cfg.num_blocks, block_size=sched_cfg.block_size)
    cache_paged = PagedKVCache(
        num_layers=cfg.num_hidden_layers,
        num_blocks=sched_cfg.num_blocks,
        block_size=sched_cfg.block_size,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        device="cuda",
        dtype=torch.bfloat16,
        block_manager=bm,
    )

    # Prefill 分配与准备
    seq_id = "test_seq"
    bm.allocate(seq_id, num_tokens=s_len)
    cache_paged.prepare_step(seq_id=seq_id, start_pos=0, num_tokens=s_len)

    logits_paged = model(prompt, kv_cache=cache_paged)

    # Prefill logits 绝对误差必须为 0.0
    diff = (logits_paged - logits_simple).abs().max().item()
    assert diff == 0.0, f"Prefill logits 最大绝对误差为 {diff}，期望 0.0"

    next_token_paged = logits_paged[:, -1, :].argmax(dim=-1, keepdim=True)
    assert next_token_paged.item() == next_token_simple.item()

    # 自回归生成 15 步，动态调用 append_slot 和 prepare_step
    tokens_paged = [next_token_paged.item()]
    curr_paged = next_token_paged
    for step in range(15):
        current_len = s_len + step
        pos = torch.tensor([[current_len]], device="cuda")
        bm.append_slot(seq_id, current_len=current_len)
        cache_paged.prepare_step(seq_id=seq_id, start_pos=current_len, num_tokens=1)

        logits = model(curr_paged, position_ids=pos, kv_cache=cache_paged)
        curr_paged = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tokens_paged.append(curr_paged.item())

    # 自回归序列逐 token 100% 对齐
    assert tokens_paged == tokens_simple, (
        f"PagedKVCache 生成序列 {tokens_paged} 与 SimpleKVCache 基线 {tokens_simple} 不一致"
    )

    # 释放并验证物理块回收无泄漏
    bm.free_sequence(seq_id)
    assert bm.num_free_blocks == sched_cfg.num_blocks
    assert bm.num_allocated_blocks == 0
    assert bm.check_invariants()
