"""Triton KV Cache 写入 kernel 与 PyTorch 参考实现。"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _store_kv_kernel(
    k_ptr,
    v_ptr,
    slot_mapping_ptr,
    k_cache_ptr,
    v_cache_ptr,
    stride_kb: int,
    stride_kh: int,
    stride_ks: int,
    stride_kd: int,
    stride_vb: int,
    stride_vh: int,
    stride_vs: int,
    stride_vd: int,
    stride_cs: int,
    stride_ch: int,
    stride_cd: int,
    num_tokens: int,
    seq_len: int,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    """Triton 内核：将单步或分块算出的 K 和 V 散射写入分页缓存池对应 slot。

    Grid: (num_tokens, num_kv_heads)
    每个实例负责处理 1 个 token 的 1 个 head 的全部 head_dim 维向量写入。
    """
    token_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    if token_idx >= num_tokens:
        return

    slot = tl.load(slot_mapping_ptr + token_idx)
    # 负数 slot 表示 padding 或无需缓存，直接跳过
    if slot < 0:
        return

    b = token_idx // seq_len
    s = token_idx % seq_len

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_DIM

    k_off = b * stride_kb + head_idx * stride_kh + s * stride_ks + offs_d * stride_kd
    v_off = b * stride_vb + head_idx * stride_vh + s * stride_vs + offs_d * stride_vd

    k_val = tl.load(k_ptr + k_off, mask=mask_d)
    v_val = tl.load(v_ptr + v_off, mask=mask_d)

    c_off = slot * stride_cs + head_idx * stride_ch + offs_d * stride_cd
    tl.store(k_cache_ptr + c_off, k_val, mask=mask_d)
    tl.store(v_cache_ptr + c_off, v_val, mask=mask_d)


def store_kv_cache_torch(
    k: torch.Tensor,
    v: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> None:
    """纯 PyTorch 写入参考实现，用于正确性逐元素对照与 CPU 回退。

    输入参数:
        k: 新计算的 key，形状 [B, num_kv_heads, S, head_dim] 或 [N, num_kv_heads, head_dim]
        v: 新计算的 value，形状 [B, num_kv_heads, S, head_dim] 或 [N, num_kv_heads, head_dim]
        slot_mapping: 每个 token 对应的物理槽位索引，一维长为 N (= B * S)，负数槽位跳过
        k_cache: 目标 key 缓存池，[num_blocks, block_size, H, D] 或 [num_slots, H, D]
        v_cache: 目标 value 缓存池，[num_blocks, block_size, H, D] 或 [num_slots, H, D]
    """
    if k.dim() == 4:
        # [B, H, S, D] -> [B, S, H, D] -> [N, H, D]
        k_flat = k.transpose(1, 2).reshape(-1, k.shape[1], k.shape[3])
        v_flat = v.transpose(1, 2).reshape(-1, v.shape[1], v.shape[3])
    elif k.dim() == 3:
        k_flat = k
        v_flat = v
    else:
        raise ValueError(f"k/v 必须为 3D 或 4D 张量，收到 {k.dim()}D")

    k_cache_flat = k_cache.view(-1, k_flat.shape[1], k_flat.shape[2])
    v_cache_flat = v_cache.view(-1, v_flat.shape[1], v_flat.shape[2])

    slots = slot_mapping.view(-1)
    mask = slots >= 0
    valid_slots = slots[mask]
    if valid_slots.numel() > 0:
        k_cache_flat[valid_slots] = k_flat[mask]
        v_cache_flat[valid_slots] = v_flat[mask]


def store_kv_cache(
    k: torch.Tensor,
    v: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    use_triton: bool | None = None,
) -> None:
    """将新计算的 K 与 V 写入分页 KV 缓存池中。

    当运行在 CUDA 且未显式关闭 Triton 时，执行自写 Triton kernel；
    在 CPU 或指定 use_triton=False 时回退至 PyTorch 纯参考实现。

    参数形状:
        k: [B, num_kv_heads, S, head_dim] 或 [N, num_kv_heads, head_dim]
        v: 与 k 相同
        slot_mapping: [N]，其中 N = B * S
        k_cache: [num_blocks, block_size, H, D] 或 [num_slots, H, D]
        v_cache: 与 k_cache 相同
    """
    if use_triton is None:
        use_triton = k.is_cuda

    if not use_triton or not k.is_cuda:
        store_kv_cache_torch(k, v, slot_mapping, k_cache, v_cache)
        return

    if k.dim() == 4:
        b, h, s, d = k.shape
        num_tokens = b * s
        seq_len = s
        stride_kb, stride_kh, stride_ks, stride_kd = k.stride()
        stride_vb, stride_vh, stride_vs, stride_vd = v.stride()
    elif k.dim() == 3:
        num_tokens, h, d = k.shape
        b = num_tokens
        seq_len = 1
        stride_kb = k.stride(0)
        stride_kh = k.stride(1)
        stride_ks = 0
        stride_kd = k.stride(2)
        stride_vb = v.stride(0)
        stride_vh = v.stride(1)
        stride_vs = 0
        stride_vd = v.stride(2)
    else:
        raise ValueError(f"k/v 必须为 3D 或 4D 张量，收到 {k.dim()}D")

    # 规范化 k_cache / v_cache 为 3D view [num_slots, H, D] 的 stride
    k_cache_3d = k_cache.view(-1, h, d)
    v_cache_3d = v_cache.view(-1, h, d)
    stride_cs, stride_ch, stride_cd = k_cache_3d.stride()

    slot_mapping_flat = slot_mapping.view(-1)
    if slot_mapping_flat.numel() != num_tokens:
        raise ValueError(
            f"slot_mapping 元素数 ({slot_mapping_flat.numel()}) 与 token 总数 ({num_tokens}) 不匹配"
        )

    block_d = triton.next_power_of_2(d)
    grid = (num_tokens, h)

    _store_kv_kernel[grid](
        k,
        v,
        slot_mapping_flat,
        k_cache_3d,
        v_cache_3d,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_cs,
        stride_ch,
        stride_cd,
        num_tokens,
        seq_len,
        HEAD_DIM=d,
        BLOCK_D=block_d,
    )
