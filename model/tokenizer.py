"""BPE Tokenizer、Chat Template 与采样器。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jinja2
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer


class TokenizerWrapper:
    """包装 tokenizers 库与 jinja2 chat template。"""

    def __init__(
        self,
        tokenizer: Tokenizer,
        chat_template: str | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        stop_token_ids: set[int] | None = None,
        model_dir: str | Path | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.model_dir = str(model_dir) if model_dir is not None else ""
        self.chat_template_str = chat_template
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id or 151645
        self.pad_token_id = pad_token_id or 151643
        self.stop_token_ids = stop_token_ids or {151645, 151643}

        self._jinja_env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
        self._compiled_template = (
            self._jinja_env.from_string(chat_template) if chat_template else None
        )

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> TokenizerWrapper:
        path = Path(model_dir)
        tok_file = path / "tokenizer.json"
        if not tok_file.is_file():
            raise FileNotFoundError(f"缺少 tokenizer.json: {tok_file}")
        tokenizer = Tokenizer.from_file(str(tok_file))

        cfg_file = path / "tokenizer_config.json"
        tok_cfg: dict[str, Any] = {}
        if cfg_file.is_file():
            tok_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

        chat_template = tok_cfg.get("chat_template")
        bos_id = tok_cfg.get("bos_token_id")
        eos_id = tok_cfg.get("eos_token_id")
        pad_id = tok_cfg.get("pad_token_id")

        if isinstance(eos_id, list):
            eos_id = eos_id[0]

        stop_ids = {151645, 151643}
        if eos_id is not None:
            stop_ids.add(eos_id)

        return cls(
            tokenizer=tokenizer,
            chat_template=chat_template,
            bos_token_id=bos_id,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            stop_token_ids=stop_ids,
            model_dir=path,
        )

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str:
        """渲染对话模板。"""
        if self._compiled_template is None:
            raise ValueError("当前模型未配置 chat_template")
        return self._compiled_template.render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            bos_token=self.tokenizer.id_to_token(self.bos_token_id) if self.bos_token_id else "",
            eos_token=self.tokenizer.id_to_token(self.eos_token_id) if self.eos_token_id else "",
            **kwargs,
        )

    def encode(self, text: str) -> list[int]:
        """将字符串编码为 token ID 列表。"""
        return self.tokenizer.encode(text).ids

    def decode(self, token_ids: list[int] | torch.Tensor, skip_special_tokens: bool = False) -> str:
        """将 token ID 解码为字符串。"""
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()


def sample_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
) -> torch.Tensor:
    """从 logits [batch_size, vocab_size] 进行采样。

    支持 greedy、temperature、top-k、top-p。
    返回张量形状为 [batch_size, 1]。
    """
    if logits.ndim == 1:
        logits = logits.unsqueeze(0)

    # 贪心采样
    if temperature <= 1e-5 or top_k == 1:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits / temperature

    # top-k 截断
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        top_k_vals, _ = torch.topk(logits, k, dim=-1)
        min_val = top_k_vals[:, -1:]
        logits = torch.where(logits < min_val, torch.full_like(logits, float("-inf")), logits)

    # top-p (nucleus) 截断
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # 移除累积概率超过 top_p 的 token（右移 1 位保留首个 token）
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
        sorted_indices_to_remove[:, 0] = False

        # 映射回原索引
        indices_to_remove = torch.zeros_like(logits, dtype=torch.bool).scatter_(
            dim=1, index=sorted_indices, src=sorted_indices_to_remove
        )
        logits = torch.where(indices_to_remove, torch.full_like(logits, float("-inf")), logits)

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
