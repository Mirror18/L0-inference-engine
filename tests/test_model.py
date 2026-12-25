"""P2 验收测试：Qwen3 模型前向、权重加载与 HF 对齐测试。"""
from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from l0.model import SimpleKVCache, TokenizerWrapper, load_model, sample_token

MODEL_DIR = "models/Qwen3-0.6B"


@pytest.fixture(scope="module")
def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def our_model(device: str):
    return load_model(MODEL_DIR, device=device, dtype=torch.bfloat16)


@pytest.fixture(scope="module")
def hf_model(device: str):
    return AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16,
    ).to(device).eval()


@pytest.fixture(scope="module")
def our_tokenizer():
    return TokenizerWrapper.from_dir(MODEL_DIR)


@pytest.fixture(scope="module")
def hf_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_DIR)


def test_weight_tying(our_model):
    """验证 tie_word_embeddings 参数共享生效，避免双份显存分配。"""
    assert our_model.config.tie_word_embeddings
    assert our_model.lm_head.weight.data_ptr() == our_model.model.embed_tokens.weight.data_ptr()


def test_tokenizer_alignment(our_tokenizer, hf_tokenizer):
    """验证 TokenizerWrapper 编解码及 Chat Template 与 HF AutoTokenizer 一致。"""
    # 编解码测试
    text = "你好，世界！Hello, Qwen3!"
    our_ids = our_tokenizer.encode(text)
    hf_ids = hf_tokenizer.encode(text)
    assert our_ids == hf_ids

    our_decoded = our_tokenizer.decode(our_ids)
    hf_decoded = hf_tokenizer.decode(hf_ids)
    assert our_decoded == hf_decoded

    # Chat Template 测试
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "How are you today?"},
    ]
    our_prompt = our_tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    hf_prompt = hf_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert our_prompt == hf_prompt

    # Tokenized chat prompt 一致
    assert our_tokenizer.encode(our_prompt) == hf_tokenizer.encode(hf_prompt)


@pytest.mark.parametrize(
    "prompt",
    [
        "你好，请介绍一下你自己。",
        "The quick brown fox jumps over the lazy dog.",
        "1 + 1 = 2, 2 + 2 = 4, 3 + 3 =",
    ],
)
def test_forward_logits_alignment(our_model, hf_model, our_tokenizer, device: str, prompt: str):
    """单步前向测试：输出 logits 逐元素误差在 bf16 容差内，top-1 预测完全一致。"""
    input_ids = torch.tensor([our_tokenizer.encode(prompt)], device=device)

    with torch.no_grad():
        our_logits = our_model(input_ids)
        hf_logits = hf_model(input_ids).logits

    # 形状一致
    assert our_logits.shape == hf_logits.shape

    # 绝对误差可解释（bf16 级别，实测最大误差为 0 或极小浮点抖动）
    diff = (our_logits - hf_logits).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    assert max_diff < 1e-3, f"Logits 最大绝对误差过大: {max_diff}"
    assert mean_diff < 1e-4, f"Logits 平均绝对误差过大: {mean_diff}"

    # 所有位置的 argmax token 完全一致
    our_tokens = our_logits.argmax(dim=-1)
    hf_tokens = hf_logits.argmax(dim=-1)
    assert torch.equal(our_tokens, hf_tokens), "逐位置 top-1 token 不一致"


def test_greedy_generation_nocache_alignment(our_model, hf_model, our_tokenizer, device: str):
    """无缓存贪心生成对比：在相同 prompt 下连续自回归 20 tokens，与 HF 逐 token 一致。"""
    prompt = "你好，请介绍一下你自己。"
    input_ids = torch.tensor([our_tokenizer.encode(prompt)], device=device)

    # HF generate(use_cache=False)
    with torch.no_grad():
        hf_out = hf_model.generate(input_ids, max_new_tokens=20, do_sample=False, use_cache=False)

    # Our model 自回归步进
    our_ids = input_ids.clone()
    with torch.no_grad():
        for _ in range(20):
            logits = our_model(our_ids)
            next_token = sample_token(logits[:, -1, :], temperature=0.0)
            our_ids = torch.cat([our_ids, next_token], dim=-1)

    assert torch.equal(our_ids, hf_out), "无缓存贪心自回归输出与 HF 不一致"


def test_greedy_generation_cached_alignment(our_model, hf_model, our_tokenizer, device: str):
    """带缓存贪心生成对比：SimpleKVCache 自回归步进与 HF generate(use_cache=True) 逐 token 一致。"""
    prompt = "你好，请介绍一下你自己。"
    input_ids = torch.tensor([our_tokenizer.encode(prompt)], device=device)

    # HF generate(use_cache=True)
    with torch.no_grad():
        hf_out = hf_model.generate(input_ids, max_new_tokens=20, do_sample=False, use_cache=True)

    # Our model 带 KV cache 自回归步进
    cache = SimpleKVCache(our_model.config.num_hidden_layers)
    our_ids = input_ids.clone()

    with torch.no_grad():
        # Prefill 阶段
        logits = our_model(our_ids, kv_cache=cache, is_causal=True)
        next_token = sample_token(logits[:, -1, :], temperature=0.0)
        our_ids = torch.cat([our_ids, next_token], dim=-1)

        # Decode 阶段
        curr_pos = our_ids.shape[1] - 1
        for _ in range(19):
            pos_ids = torch.tensor([[curr_pos]], device=device)
            logits = our_model(next_token, position_ids=pos_ids, kv_cache=cache, is_causal=False)
            next_token = sample_token(logits[:, -1, :], temperature=0.0)
            our_ids = torch.cat([our_ids, next_token], dim=-1)
            curr_pos += 1

    assert torch.equal(our_ids, hf_out), "带缓存贪心自回归输出与 HF 不一致"


def test_sample_token():
    """测试采样器逻辑（greedy, top_k, top_p）。"""
    # 构造确定性 logits: index 42 具有最大值
    logits = torch.randn(2, 100)
    logits[0, 42] = 100.0
    logits[1, 99] = 100.0

    # Greedy 采样
    out_greedy = sample_token(logits, temperature=0.0)
    assert out_greedy[0, 0].item() == 42
    assert out_greedy[1, 0].item() == 99

    # top_k=1 相当于 greedy
    out_top1 = sample_token(logits, temperature=0.8, top_k=1)
    assert out_top1[0, 0].item() == 42
    assert out_top1[1, 0].item() == 99

    # top_k > 0 采样值在词表中合法
    out_topk = sample_token(logits, temperature=0.7, top_k=10)
    assert 0 <= out_topk[0, 0].item() < 100
    assert 0 <= out_topk[1, 0].item() < 100

    # top_p 采样值在词表中合法
    out_topp = sample_token(logits, temperature=0.7, top_p=0.9)
    assert 0 <= out_topp[0, 0].item() < 100
    assert 0 <= out_topp[1, 0].item() < 100
