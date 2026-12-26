"""Qwen3 纯 PyTorch 模型实现（RMSNorm、RoPE、QK-Norm、SwiGLU、GQA SDPA）。"""
from __future__ import annotations

from typing import Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from l0.config import ModelConfig


class RMSNorm(nn.Module):
    """均方根层归一化（RMSNorm），计算时在 float32 下求方差，再投影回原 dtype。"""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_f32 = x.float()
        variance = x_f32.pow(2).mean(-1, keepdim=True)
        x_norm = x_f32 * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x_norm.to(input_dtype)

    def extra_repr(self) -> str:
        return f"hidden_size={self.weight.shape[0]}, eps={self.variance_epsilon}"


class RotaryEmbedding(nn.Module):
    """标准 Rotary Position Embedding (RoPE)。"""

    def __init__(self, head_dim: int, rope_theta: float) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self._inv_freq: torch.Tensor | None = None

    def _get_inv_freq(self, device: torch.device) -> torch.Tensor:
        if self._inv_freq is None or self._inv_freq.device != device:
            self._inv_freq = 1.0 / (
                self.rope_theta ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim)
            )
        return self._inv_freq

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """计算 (cos, sin)，形状为 [batch_size, seq_len, head_dim]。"""
        inv_freq = self._get_inv_freq(position_ids.device)
        inv_freq_expanded = inv_freq[None, :, None].expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """将张量最后一维分为前半部和后半部，旋转：[-x2, x1]。"""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对 query 和 key 应用 RoPE。

    q: [batch_size, num_heads, seq_len, head_dim]
    k: [batch_size, num_kv_heads, seq_len, head_dim]
    cos, sin: [batch_size, seq_len, head_dim] -> unsqueeze(1) 广播
    """
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class KVCacheProtocol(Protocol):
    """KV 缓存接口协议。"""

    def update(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class SimpleKVCache:
    """简单的张量级 KV 缓存，用于单序列或测试基线。"""

    def __init__(self, num_layers: int) -> None:
        self.num_layers = num_layers
        self.k: list[torch.Tensor | None] = [None] * num_layers
        self.v: list[torch.Tensor | None] = [None] * num_layers

    def update(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k[layer_idx] is None:
            self.k[layer_idx] = k
            self.v[layer_idx] = v
        else:
            self.k[layer_idx] = torch.cat([self.k[layer_idx], k], dim=2)
            self.v[layer_idx] = torch.cat([self.v[layer_idx], v], dim=2)
        return self.k[layer_idx], self.v[layer_idx]

    def clear(self) -> None:
        self.k = [None] * self.num_layers
        self.v = [None] * self.num_layers


class Qwen3Attention(nn.Module):
    """Qwen3 Grouped-Query Attention (GQA) 带 QK-Norm。"""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCacheProtocol | None = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        b, s, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(b, s, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(b, s, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(b, s, self.num_kv_heads, self.head_dim)

        # QK-Norm: 对每个 head 的 head_dim 维进行 RMSNorm
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        # 旋转位置编码
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        attn_mask: torch.Tensor | None = None
        chunk_specs: list[tuple[int, int]] | None = None
        if kv_cache is not None:
            k, v = kv_cache.update(k, v, self.layer_idx)
            # 批处理分页缓存提供每个片段的 (start_pos, total_len)
            get_specs = getattr(kv_cache, "get_chunk_specs", None)
            if get_specs is not None:
                chunk_specs = get_specs()
            if s == 1:
                is_causal = False

        # PyTorch SDPA 支持 GQA
        if chunk_specs is not None:
            get_mask = getattr(kv_cache, "get_attn_mask", None)
            batch_mask = get_mask() if get_mask is not None else None
            if batch_mask is not None:
                # 批量路径：用 BatchPagedKVCache 预计算的 4D 因果掩码一次 SDPA 覆盖全批，
                # 锁定 MATH 后端保证与逐序列结果逐位一致（实测 torch.equal）。
                with sdpa_kernel(SDPBackend.MATH):
                    attn_out = F.scaled_dot_product_attention(
                        q, k, v, attn_mask=batch_mask, is_causal=False, enable_gqa=True
                    )
            else:
                # 逐序列回退路径（无批掩码的缓存实现）
                outs: list[torch.Tensor] = []
                for i, (start_pos, total_len) in enumerate(chunk_specs):
                    qi = q[i : i + 1].contiguous()
                    ki = k[i : i + 1, :, :total_len].contiguous()
                    vi = v[i : i + 1, :, :total_len].contiguous()
                    with sdpa_kernel(SDPBackend.MATH):
                        if start_pos == 0 and qi.shape[2] == total_len:
                            out_i = F.scaled_dot_product_attention(
                                qi, ki, vi, is_causal=True, enable_gqa=True
                            )
                        elif qi.shape[2] == 1:
                            out_i = F.scaled_dot_product_attention(
                                qi, ki, vi, is_causal=False, enable_gqa=True
                            )
                        else:
                            q_len = qi.shape[2]
                            causal = torch.arange(total_len, device=q.device)[None, :] <= (
                                start_pos + torch.arange(q_len, device=q.device)[:, None]
                            )
                            mask_i = causal.view(1, 1, q_len, total_len)
                            out_i = F.scaled_dot_product_attention(
                                qi, ki, vi,
                                attn_mask=mask_i, is_causal=False, enable_gqa=True,
                            )
                    outs.append(out_i)
                attn_out = torch.cat(outs, dim=0)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, s, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class Qwen3MLP(nn.Module):
    """SwiGLU 门控多层感知机：down_proj(SiLU(gate_proj(x)) * up_proj(x))。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3DecoderLayer(nn.Module):
    """Qwen3 解码层：Pre-RMSNorm + GQA + 残差，Pre-RMSNorm + SwiGLU + 残差。"""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = Qwen3Attention(cfg, layer_idx=layer_idx)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = Qwen3MLP(cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCacheProtocol | None = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, cos, sin, kv_cache=kv_cache, is_causal=is_causal)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class Qwen3Model(nn.Module):
    """Qwen3 基础模型主体（Embedding + 28 DecoderLayers + Final RMSNorm）。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(cfg, layer_idx=i) for i in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        kv_cache: KVCacheProtocol | None = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        b, s = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(s, device=input_ids.device).unsqueeze(0).expand(b, -1)

        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(position_ids, hidden_states.dtype)

        for layer in self.layers:
            hidden_states = layer(hidden_states, cos, sin, kv_cache=kv_cache, is_causal=is_causal)

        return self.norm(hidden_states)


class Qwen3ForCausalLM(nn.Module):
    """Qwen3 因果语言模型（带 lm_head 与权重共享支持）。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.config = cfg
        self.model = Qwen3Model(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        kv_cache: KVCacheProtocol | None = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        """前向计算，返回 logits [batch_size, seq_len, vocab_size]。"""
        hidden_states = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            kv_cache=kv_cache,
            is_causal=is_causal,
        )
        return self.lm_head(hidden_states)
