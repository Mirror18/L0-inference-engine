# L0 推理引擎 · 执行计划

> 目标见 `BOUNDARY.md`；层间契约见父仓库 `docs/integration.md`。
> 状态：**P7 完成**，56 项测试全绿；benchmark 吞吐 3.16×（101.18 vs 32.05 tok/s）；
> 思考协议（reasoning_content 拆分 / enable_thinking 开关）、上下文边界（12288）与 400 钳位已修复并接入 Pi；
> P7 为 L2 补齐 OpenAI 原生工具调用（`tools` / `tool_choice` / `tool_calls`，流式 + 非流式）。

## 架构选型

- 引擎核心只依赖 `torch / triton / safetensors / tokenizers / fastapi / uvicorn`；
  `transformers` 仅用于 HF 正确性基线与 benchmark，不进推理热路径。
- 模型：Qwen3-0.6B（28 层、hidden 1024、16 Q heads / 8 KV heads、head_dim 128、
  RMSNorm + QK-Norm + RoPE θ=1e6 + SwiGLU、tie_word_embeddings、bf16）。
- KV Cache：按 block 分页（block_size=16），每 block 存 `[block_size, 8, 128]` K/V；
  block table 逻辑块→物理块映射，引用计数回收。
- Attention：PyTorch SDPA（按 block table gather 成连续张量，GQA 用 `enable_gqa`）；
  自写 Triton kernel 负责把新算出的 K/V 按 `slot_mapping` 散射写入分页缓存。
- 调度：single-process 步进循环，continuous batching + chunked prefill，
  每步 token 预算（`max_num_batched_tokens`）+ 序列数上限（`max_num_seqs`）；
  没有抢占/重算（MVP 外），块不足时暂停接纳新请求。

## 目录结构（规划）

```
L0-inference-engine/
├── BOUNDARY.md
├── task_plan.md  findings.md  progress.md
├── cli.py                   # python cli.py serve / check
├── config.py                # 模型/调度/服务配置（环境变量）
├── model/
│   ├── loader.py            # safetensors 权重加载 + 权重名映射
│   ├── qwen3.py             # RMSNorm/RoPE/QK-Norm/Attention/MLP/ForCausalLM
│   └── tokenizer.py         # tokenizers BPE + chat template + 采样器
├── cache/
│   ├── block_manager.py     # 分页池、block table、refcount、free list
│   ├── kv_write.py          # Triton KV 写入 kernel
│   ├── paged_cache.py       # 单序列分页 KV
│   └── batch_cache.py       # 批量分页 KV 适配
├── engine/
│   ├── scheduler.py         # continuous batching + chunked prefill
│   └── engine.py            # 单步 forward + 采样 + 请求状态机
├── api/
│   ├── app.py               # FastAPI /healthz /v1/models /v1/chat/completions
│   ├── trace.py             # $AICODING_TRACE_DIR JSONL + X-Trace-Id
│   ├── thinking.py          # 思考协议拆分 / enable_thinking
│   └── tool_calls.py        # P7：<tool_call> 解析（流式/非流式）+ tool_calls 生成
├── docs/
│   ├── README.md            # Diátaxis 导航总入口
│   ├── project_report.md    # 综合审查报告
│   ├── pi-models.json.example  # Pi 接入示例（保持原位）
│   ├── tutorials/quickstart.md
│   ├── how-to/
│   ├── reference/           # api / cli / config / storage
│   ├── explanation/         # paged-kv-and-scheduling / thinking-and-context / tool-call-protocol
│   └── phase-reports/       # P0–P7
├── benchmark/
│   ├── run.py               # 吞吐 / TTFT / 显存 + HF 基线对比
│   └── report.md
└── tests/
```

## 阶段与验收

| 阶段 | 内容 | 执行要点 | 验收 |
|---|---|---|---|
| P0 | 子 git + 环境勘察 | `git init -b main`；检查 GPU/torch/triton/依赖/HF 连通性 | ✅ 子仓库 `a33679a`，RTX 4060 8G、torch 2.5.1+cu121、triton 3.1.0、HF 可达 |
| P1 | 依赖与模型下载 | `.venv`（`--system-site-packages`）装 `safetensors tokenizers fastapi uvicorn jinja2 httpx pytest huggingface_hub transformers`；下载 `Qwen/Qwen3-0.6B` 到 `models/`（gitignored） | ✅ 311 个权重张量、tokenizer + chat template 齐备；`python cli.py check` 通过 |
| P2 | Qwen3 前向 + 权重加载 | 纯 torch 实现，safetensors 映射到参数；RoPE/QK-Norm/SwiGLU/tie embeddings | ✅ 纯 torch 实现（RMSNorm/RoPE/QK-Norm/SwiGLU/tie embeddings）；logits 与 HF 最大误差 0.000000e+00，自回归 greedy 输出逐 token 一致；8/8 pytest 全绿 |
| P3 | 分页 KV + Triton 写入 kernel | `block_manager.py` + `kv_write.py`；先单序列 prefill/decode 跑通 | ✅ Triton 写入结果与 torch 索引写入逐位一致；块守恒无泄漏；端到端 logits 误差 0.0，逐 token 一致 |
| P4 | 调度器 + 采样 | continuous batching + chunked prefill；temperature/top_p/top_k/greedy | ✅ 28 项测试全绿；chunked prefill 等价；4 并发吞吐 2.25×（>1.5×） |
| P5 | OpenAI API + Trace + Pi 接入 | FastAPI 流式 SSE / 非流式，`/v1/models`、`/healthz`；写 `models.json` 的 `local-engine` provider | ✅ 33 项测试全绿；curl 流式/非流式正常；Pi 选中 `local-engine` 对话成功；Trace 规范落地 |
| P6 | Benchmark + 文档 + 提交 | HF 同表对比（吞吐、TTFT、显存）；`docs/explanation/paged-kv-and-scheduling.md`、`docs/explanation/thinking-and-context.md`、`benchmark/report.md`；思考协议与上下文边界修复；分阶段 git commit | ✅ 41 项测试全绿；吞吐 3.16×；TTFT/显存同表；Pi thinking off/medium/high 实测通过；`git status` 干净 |
| P7 | 为 L2 按需补齐 OpenAI 原生工具调用 | `api/tool_calls.py`（流式/非流式 `<tool_call>` 解析）；`api/app.py` 支持 `tools` / `tool_choice`、assistant `tool_calls` 与 `role=tool` 消息模板渲染、流式 `delta.tool_calls` 与 `finish_reason=tool_calls`；`tests/test_tool_calls.py`；文档同步 | ✅ 56 项测试全绿（新增 15 项 FakeEngine + 真实 tokenizer，无 GPU 依赖）；真实 Qwen3-0.6B 非流式/流式工具调用与 tool 结果回填实测通过；经 L1 网关透传实测通过 |

## 风险与对策

1. **无 nvcc / flash_attn**：按 BOUNDARY 用 SDPA + Triton；Triton kernel 只做 KV 写入，避免 attention kernel 的编译风险。
2. **显存 8G 且已被 Xwayland 占 ~2.5G**：0.6B bf16 权重 ~1.2G，KV 预算按剩余显存动态设定，避免 OOM。
3. **SDPA gather 开销**：MVP 接受，benchmark 中如实记录，作为后续写 Triton attention kernel 的动机。
4. **父仓库已跟踪 `BOUNDARY.md`**：子 git 接管后父仓库不再重复提交 L0 目录内容，保持父仓库 clean。
5. **按需补齐（P7 工具调用）**：最小 MVP 原不含 tools；L2 需要原生 `tool_calls`，在 L0 API/模板层补齐，
   不动模型/引擎/调度。`tool_choice="required"` 不做解码期强制（不引入 grammar 约束解码依赖）；
   非法/截断的 `<tool_call>` 输出按正文回退，不产生假调用；后续严格强制可在解码层追加约束解码。

## 执行命令速查

```bash
cd /home/mirror/projects/dev/aicoding/L0-inference-engine
python -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python cli.py check
.venv/bin/python cli.py serve --host 127.0.0.1 --port 8000 --model models/Qwen3-0.6B
curl -N http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-0.6b","messages":[{"role":"user","content":"你好"}],"stream":true}'
```
