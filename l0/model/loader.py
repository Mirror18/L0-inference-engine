"""safetensors 权重加载与参数映射。"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from l0.config import ModelConfig
from l0.model.qwen3 import Qwen3ForCausalLM


def load_model(
    model_dir: str | Path,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Qwen3ForCausalLM:
    """从本地目录加载 Qwen3 模型与权重。

    1. 解析 config.json 生成 ModelConfig；
    2. 在 meta 设备上构建 Qwen3ForCausalLM，无冗余显存分配；
    3. 通过 safe_open 直接流式读取权重至目标设备；
    4. 用 load_state_dict(assign=True) 接管张量；
    5. 若 tie_word_embeddings 为真，将 lm_head.weight 绑定回 embed_tokens.weight，节省 ~300MB 显存；
    6. 切换为 eval() 模式并返回。
    """
    path = Path(model_dir)
    cfg = ModelConfig.from_dir(path)

    if isinstance(device, str):
        device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    elif isinstance(device, torch.device):
        if device.type == "cuda" and not torch.cuda.is_available():
            device = torch.device("cpu")

    # 找到 safetensors 文件
    index_file = path / "model.safetensors.index.json"
    if index_file.is_file():
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        weight_files = sorted(set(path / fn for fn in index_data["weight_map"].values()))
    else:
        single_file = path / "model.safetensors"
        if not single_file.is_file():
            # 搜索所有 .safetensors
            weight_files = sorted(path.glob("*.safetensors"))
            if not weight_files:
                raise FileNotFoundError(f"未在 {path} 中找到 safetensors 权重文件")
        else:
            weight_files = [single_file]

    # 在 meta 设备上轻量构建模型结构
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)

    # 读取权重并转移至目标设备
    device_str = device.type if device.index is None else f"{device.type}:{device.index}"
    state_dict: dict[str, torch.Tensor] = {}
    for wf in weight_files:
        with safe_open(str(wf), framework="pt", device=device_str) as f:
            for k in f.keys():
                tensor = f.get_tensor(k)
                if tensor.dtype != dtype and tensor.is_floating_point():
                    tensor = tensor.to(dtype=dtype)
                state_dict[k] = tensor

    # 分配并绑定参数
    model.load_state_dict(state_dict, assign=True)

    # 权重共享绑定（防止 state_dict 分配了两份拷贝）
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight

    model.eval()
    return model
