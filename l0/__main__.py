"""L0 推理引擎包入口：python -m l0 serve / check。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def cmd_check(args: argparse.Namespace) -> int:
    from safetensors import safe_open
    from tokenizers import Tokenizer

    from l0.config import ModelConfig

    model_dir = Path(args.model)
    cfg = ModelConfig.from_dir(model_dir)
    weights = model_dir / "model.safetensors"
    if not weights.is_file():
        print(f"[FAIL] 缺少权重文件: {weights}", file=sys.stderr)
        return 1
    with safe_open(weights, framework="pt", device="cpu") as f:
        n_tensors = len(f.keys())
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok_cfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))

    import torch
    import triton

    ok = (
        cfg.model_type == "qwen3"
        and n_tensors == 311
        and tok.get_vocab_size() <= cfg.vocab_size
        and bool(tok_cfg.get("chat_template"))
        and torch.cuda.is_available()
    )
    print(f"model_type={cfg.model_type} layers={cfg.num_hidden_layers} "
          f"q_heads={cfg.num_attention_heads} kv_heads={cfg.num_key_value_heads} "
          f"head_dim={cfg.head_dim} vocab={cfg.vocab_size}")
    print(f"tensors={n_tensors} tokenizer_vocab={tok.get_vocab_size()} "
          f"chat_template={'yes' if tok_cfg.get('chat_template') else 'no'}")
    print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} triton={triton.__version__}")
    print("[OK] P1 依赖与模型就绪" if ok else "[FAIL] 检查未通过", file=sys.stderr if not ok else sys.stdout)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m l0")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="检查依赖与模型文件")
    p_check.add_argument("--model", default="models/Qwen3-0.6B")
    p_check.set_defaults(func=cmd_check)

    p_serve = sub.add_parser("serve", help="启动 OpenAI 兼容服务")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--model", required=True)
    p_serve.set_defaults(func=lambda a: _serve(a))

    args = parser.parse_args(argv)
    return args.func(args)


def _serve(args: argparse.Namespace) -> int:
    from l0.api.app import run_server
    run_server(host=args.host, port=args.port, model_dir=args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
