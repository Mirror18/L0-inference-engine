"""P6 Benchmark：L0 引擎 vs HuggingFace 原生实现的吞吐 / TTFT / 显存同表对比。

用法：
    .venv/bin/python benchmark/run.py --model models/Qwen3-0.6B --prompt-len 64 --new-tokens 32 --batch 4
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from l0.config import SchedulerConfig
from l0.engine.engine import Engine
from l0.engine.scheduler import SamplingParams
from l0.model.loader import load_model
from l0.model.tokenizer import TokenizerWrapper


@dataclass
class BenchResult:
    backend: str
    batch: int
    prompt_len: int
    new_tokens: int
    total_seconds: float
    output_tokens: int
    throughput_tok_s: float
    ttft_ms: list[float]
    peak_vram_mib: float
    correctness_note: str = ""


def _vram_mib() -> float:
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def _reset_vram() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def make_prompts(tokenizer: TokenizerWrapper, prompt_len: int, batch: int) -> list[list[int]]:
    """构造确定性的不同 prompt（长度均为 prompt_len）。"""
    base = tokenizer.encode("benchmark prompt prefix " * 40)
    out: list[list[int]] = []
    for i in range(batch):
        suffix = tokenizer.encode(f" sample {i} ")
        ids = (base + suffix * 10)[:prompt_len]
        ids[-1] = 100 + i
        out.append(ids)
    return out


def run_l0(
    model_dir: str,
    prompts: list[list[int]],
    new_tokens: int,
    warmup: bool = True,
) -> BenchResult:
    """用 L0 Engine 跑 continuous batching 基准。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _reset_vram()
    model = load_model(model_dir, device=device, dtype=torch.bfloat16)
    tok = TokenizerWrapper.from_dir(model_dir)
    cfg = SchedulerConfig()  # 默认：768 blocks × 16 = 12288 tokens 上下文
    engine = Engine(model=model, tokenizer=tok, sched_cfg=cfg, device=device, seed=42)

    if warmup:
        warm_req = engine.add_request(
            "warmup", prompts[0][:16], SamplingParams(temperature=0.0, max_tokens=4)
        )
        while warm_req.status != "finished":
            engine.step()
        engine.scheduler.finished.clear()

    _reset_vram()
    params = SamplingParams(temperature=0.0, max_tokens=new_tokens)
    for i, ids in enumerate(prompts):
        engine.add_request(f"b{i}", ids, params)

    t0 = time.perf_counter()
    while engine.num_requests > 0:
        engine.step()
    elapsed = time.perf_counter() - t0
    peak = _vram_mib()
    finished = [r for r in engine.scheduler.finished if r.req_id.startswith("b")]
    ttfts = [round((r.ttft or 0.0) * 1000.0, 2) for r in finished]
    total_out = sum(len(r.output_token_ids) for r in finished)
    assert engine.block_manager.check_invariants()
    del engine, model
    _reset_vram()
    return BenchResult(
        backend="L0 (SDPA + Triton KV)",
        batch=len(prompts),
        prompt_len=len(prompts[0]),
        new_tokens=new_tokens,
        total_seconds=round(elapsed, 4),
        output_tokens=total_out,
        throughput_tok_s=round(total_out / elapsed, 2),
        ttft_ms=ttfts,
        peak_vram_mib=round(peak, 2),
    )


@torch.inference_mode()
def run_hf(
    model_dir: str,
    prompts: list[list[int]],
    new_tokens: int,
    warmup: bool = True,
) -> BenchResult:
    """用 HuggingFace 原生 generate 跑同批基准（逐请求串行，作为基线）。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _reset_vram()
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    tok = AutoTokenizer.from_pretrained(model_dir)

    if warmup:
        model.generate(
            torch.tensor([prompts[0][:16]], device=device),
            max_new_tokens=4, do_sample=False,
        )
    _reset_vram()
    ttfts: list[float] = []
    total_out = 0
    t0 = time.perf_counter()
    for ids in prompts:
        inp = torch.tensor([ids], device=device)
        t_req = time.perf_counter()
        out = model.generate(
            inp, max_new_tokens=new_tokens, do_sample=False,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
        ttfts.append(round((time.perf_counter() - t_req) * 1000.0, 2))
        total_out += out.shape[1] - inp.shape[1]
    elapsed = time.perf_counter() - t0
    peak = _vram_mib()
    del model
    _reset_vram()
    return BenchResult(
        backend="HuggingFace (SDPA)",
        batch=len(prompts),
        prompt_len=len(prompts[0]),
        new_tokens=new_tokens,
        total_seconds=round(elapsed, 4),
        output_tokens=total_out,
        throughput_tok_s=round(total_out / elapsed, 2),
        ttft_ms=ttfts,
        peak_vram_mib=round(peak, 2),
        correctness_note="单请求串行（HF generate 无 continuous batching）",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3-0.6B")
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--reps", type=int, default=3, help="每后端重复次数，取中位数")
    ap.add_argument("--out", default="benchmark/results.json")
    args = ap.parse_args()

    tok = TokenizerWrapper.from_dir(args.model)
    prompts = make_prompts(tok, args.prompt_len, args.batch)

    def _median(runs: list[BenchResult]) -> BenchResult:
        ordered = sorted(runs, key=lambda r: r.total_seconds)
        return ordered[len(ordered) // 2]

    l0_runs = [run_l0(args.model, prompts, args.new_tokens) for _ in range(args.reps)]
    hf_runs = [run_hf(args.model, prompts, args.new_tokens) for _ in range(args.reps)]
    l0 = _median(l0_runs)
    hf = _median(hf_runs)

    results = {
        "env": {
            "torch": torch.__version__,
            "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "dtype": "bfloat16",
            "prompt_len": args.prompt_len,
            "new_tokens": args.new_tokens,
            "batch": args.batch,
            "reps": args.reps,
        },
        "l0": asdict(l0),
        "hf": asdict(hf),
        "l0_all_seconds": [r.total_seconds for r in l0_runs],
        "hf_all_seconds": [r.total_seconds for r in hf_runs],
        "speedup": round(hf.total_seconds / l0.total_seconds, 2),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
