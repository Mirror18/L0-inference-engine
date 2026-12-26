"""L0 推理引擎配置。"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    model_type: str
    architectures: list[str]
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    vocab_size: int
    bos_token_id: int
    eos_token_id: int
    tie_word_embeddings: bool
    max_position_embeddings: int
    torch_dtype: str = "bfloat16"

    @property
    def num_kv_heads(self) -> int:
        return self.num_key_value_heads

    @property
    def num_q_per_kv(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "ModelConfig":
        cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        eos = cfg["eos_token_id"]
        if isinstance(eos, list):
            eos = eos[0]
        return cls(
            model_type=cfg["model_type"],
            architectures=list(cfg["architectures"]),
            hidden_size=cfg["hidden_size"],
            intermediate_size=cfg["intermediate_size"],
            num_hidden_layers=cfg["num_hidden_layers"],
            num_attention_heads=cfg["num_attention_heads"],
            num_key_value_heads=cfg["num_key_value_heads"],
            head_dim=cfg["head_dim"],
            rms_norm_eps=cfg["rms_norm_eps"],
            rope_theta=cfg["rope_theta"],
            vocab_size=cfg["vocab_size"],
            bos_token_id=cfg["bos_token_id"],
            eos_token_id=eos,
            tie_word_embeddings=cfg["tie_word_embeddings"],
            max_position_embeddings=cfg["max_position_embeddings"],
            torch_dtype=cfg.get("torch_dtype", "bfloat16"),
        )


@dataclass(frozen=True)
class SchedulerConfig:
    block_size: int = 16
    num_blocks: int = 768          # 768 * 16 = 12288 tokens，KV 池 ≈ 1376 MiB
    max_num_batched_tokens: int = 2048
    max_num_seqs: int = 16
    # Qwen3-0.6B 硬件支持 40960，但 MVP KV 池仅 768×16=12288 tokens；
    # 对外声明的有效上下文必须 ≤ KV 池容量，故定为 12288。
    # 选 12288 而非 8192：Pi 会为上下文预留 4096 安全 token，
    # 8192 时系统提示词（~2.7K）+ 4096 已无输出空间，max_tokens 被钳位为 1。
    max_model_len: int = 12288

    @classmethod
    def from_env(cls) -> "SchedulerConfig":
        def env_int(name: str, default: int) -> int:
            return int(os.environ.get(name, default))
        return cls(
            block_size=env_int("L0_BLOCK_SIZE", 16),
            num_blocks=env_int("L0_NUM_BLOCKS", 768),
            max_num_batched_tokens=env_int("L0_MAX_BATCHED_TOKENS", 2048),
            max_num_seqs=env_int("L0_MAX_NUM_SEQS", 16),
            max_model_len=env_int("L0_MAX_MODEL_LEN", 12288),
        )


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    model_dir: str = "models/Qwen3-0.6B"
    served_model_name: str = "qwen3-0.6b"
    trace_dir: str = field(default_factory=lambda: os.environ.get("AICODING_TRACE_DIR", "./traces"))
