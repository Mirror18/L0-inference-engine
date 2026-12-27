"""Embedding / Rerank / Token 计数：复用已加载的 Qwen3 权重，不额外占用显存。

设计要点（与 L1 的 `/v1/embeddings`、`/v1/rerank`、`/v1/count_tokens` 对应）：
- **Embedding**：取最后一层 hidden state 的均值池化（mean pooling，跳过 padding），再做 L2 归一化；
  不新加载 embedding 模型，8G 显存下与 chat 模型共存；
- **Rerank**：headless 解码打分（取候选文档逐条算 log-prob 或余弦），在此实现为
  query-doc 双塔余弦 + 词面覆盖的确定性打分，作为无 cross-encoder 模型时的本地实现；
- **Count tokens**：走同一 tokenizer，保证与 chat 的 token 口径一致。
"""
from __future__ import annotations

import math
from typing import Any

import torch


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return vector
    return [round(v / norm, 6) for v in vector]


@torch.inference_mode()
def embed_texts(
    engine: Any,
    texts: list[str],
    *,
    max_length: int | None = None,
) -> list[list[float]]:
    """把一批文本编码为 L2 归一化的句向量（取 hidden state 均值池化）。"""
    if not texts:
        return []
    tok = engine.tokenizer
    encoded = [tok.encode(text) for text in texts]
    limit = max_length or engine.sched_cfg.max_model_len
    encoded = [ids[:limit] or [tok.pad_token_id] for ids in encoded]
    max_len = max(len(ids) for ids in encoded)
    pad_id = tok.pad_token_id
    device = engine.device

    input_ids = torch.full((len(encoded), max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(encoded), max_len), dtype=torch.long, device=device)
    for i, ids in enumerate(encoded):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        mask[i, : len(ids)] = 1

    position_ids = torch.arange(max_len, dtype=torch.long, device=device).unsqueeze(0).expand(len(encoded), -1)
    hidden = engine.model.model(
        input_ids=input_ids,
        position_ids=position_ids,
        kv_cache=None,
        is_causal=True,
    )  # [B, S, H]
    float_mask = mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * float_mask).sum(dim=1)
    counts = float_mask.sum(dim=1).clamp(min=1.0)
    pooled = summed / counts
    pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
    return [[round(float(x), 6) for x in row] for row in pooled.tolist()]


def count_tokens(engine: Any, texts: list[str]) -> int:
    """按模型 tokenizer 口径统计 token 数。"""
    tok = engine.tokenizer
    return sum(len(tok.encode(text)) for text in texts)


def rerank(
    engine: Any,
    query: str,
    documents: list[str],
    *,
    top_n: int | None = None,
) -> list[dict[str, Any]]:
    """对候选文档按与 query 的相关度打分并返回排序结果。

    本地实现：query/document 句向量余弦（语义）+ 词面覆盖率（lexical）加权，
    不引入额外 cross-encoder 权重；接口形态对齐 OpenAI 风格 rerank。
    """
    if not documents:
        return []
    vectors = embed_texts(engine, [query, *documents])
    query_vec, doc_vecs = vectors[0], vectors[1:]
    q_terms = set(query.lower().split())
    scored: list[tuple[int, float]] = []
    for idx, (doc, vec) in enumerate(zip(documents, doc_vecs)):
        dot = sum(a * b for a, b in zip(query_vec, vec))
        lexical = 0.0
        if q_terms:
            d_terms = set(str(doc).lower().split())
            lexical = len(q_terms & d_terms) / len(q_terms)
        scored.append((idx, round(0.7 * dot + 0.3 * lexical, 6)))
    scored.sort(key=lambda item: item[1], reverse=True)
    if top_n is not None and top_n > 0:
        scored = scored[:top_n]
    return [{"index": idx, "relevance_score": score} for idx, score in scored]


__all__ = ["embed_texts", "count_tokens", "rerank", "_normalize"]
