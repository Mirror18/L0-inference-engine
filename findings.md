# L0 勘察记录

## 环境事实（2026-12-25）

- Python 3.12.16（pyenv），`torch 2.5.1+cu121`（CUDA 可用）、`triton 3.1.0`、`numpy` 已装。
- GPU：RTX 4060 8G，驱动 566.36 / CUDA 12.7；当前 Xwayland 占用 ~2470MiB，可用 ~5.7G。
- 缺失依赖：`transformers`、`safetensors`、`tokenizers`、`fastapi`、`uvicorn`、`pydantic`、
  `httpx`、`pytest`、`huggingface_hub`、`sentencepiece`、`accelerate`。
- pip index 可用（transformers 最新 5.27.1）；HF 可达，`Qwen/Qwen3-0.6B/config.json` 可下载。
- `ollama` 不在本任务范围（按要求移除 Ollama 基线）；无本地模型缓存，无 `AICODING_TRACE_DIR` 环境变量。
- Pi `models.json` 已有 `litellm-paid`、`chinacpa` 等 provider，需新增 `local-engine`。

## Qwen3-0.6B config.json 关键参数

| 字段 | 值 |
|---|---|
| architectures | Qwen3ForCausalLM |
| hidden_size | 1024 |
| intermediate_size | 3072 |
| num_hidden_layers | 28 |
| num_attention_heads | 16 |
| num_key_value_heads | 8 |
| head_dim | 128 |
| rms_norm_eps | 1e-6 |
| rope_theta | 1e6 |
| tie_word_embeddings | true |
| vocab_size | 151936 |
| bos/eos_token_id | 151643 / 151645 |
| torch_dtype | bfloat16 |
| max_position_embeddings | 40960 |

## Git 状态

- 父仓库 `/home/mirror/projects/dev/aicoding` 已跟踪 `L0-inference-engine/BOUNDARY.md`。
- 子仓库 `L0-inference-engine/.git` 已 `git init -b main`，首个提交 `a33679a`。
- 父仓库 `git status` 保持 clean。

## P2 Qwen3 前向与 HF 对齐实测（2026-12-25）

- **权重映射与显存优化**：
  - safetensors 311 个权重键名与 HF `Qwen3ForCausalLM` 1:1 对应。
  - 通过 `with torch.device("meta"):` 初始化模型，`safe_open(device="cuda")` 直接载入目标显存，`load_state_dict(assign=True)` 无多余 CPU/GPU 内存拷贝，整模 ~1.4GB 载入用时仅 ~1.36s。
  - 将 `lm_head.weight` 显式绑定至 `model.embed_tokens.weight` 节省 ~297MB 显存。
- **计算逻辑关键点**：
  - QK-Norm：对 `[B, S, num_heads, head_dim]` 的最后一维 `head_dim=128` 应用 RMSNorm（参数为 `q_norm.weight` 和 `k_norm.weight` 各 128 维）。
  - RoPE：在 QK-Norm 之后应用，`inv_freq` θ=1e6。
  - GQA：PyTorch 2.5 SDPA 的 `enable_gqa=True` 与 HF 的 `repeat_kv` 逻辑数值绝对一致（diff=0.0）。
- **精度对齐结果**：
  - 单步前向输出 logits 与 HF `Qwen3ForCausalLM` 的最大绝对误差为 `0.000000e+00`（所有位置 top-1 token 完全吻合）。
  - 自回归 greedy 生成测试中：
    - 无缓存（全因果 attention 步进）：与 HF `generate(use_cache=False)` 20 tokens 100% 逐 token 相同。
    - 带缓存（SimpleKVCache 步进）：与 HF `generate(use_cache=True)` 20 tokens 100% 逐 token 相同。
  - `pytest tests/test_model.py` 8 项测试全绿（耗时 ~7.2s）。

## P3 分页 KV Cache 与 Triton Kernel 实测（2026-12-26）

- **Triton KV 写入 Kernel (`cache.kv_write.store_kv_cache`)**：
  - 核心逻辑：Grid `(num_tokens, num_kv_heads)`，分块向量大小 `BLOCK_D=128`；每个实例负责 1 个 token 的单个 head 的 128 维特征写入，单次 `tl.load` 和 `tl.store` 读写 256 字节（128 个 bfloat16），实现合并内存访存。
  - 负数槽位支持：若 `slot < 0`（padding / 无需缓存）在 Kernel 内部直接 early return 跳过。
  - Strided 访存：支持任意维度与布局的输入（原生支持 4D `[B, H, S, D]` 与 3D `[N, H, D]`），无需在调用前创建 `.contiguous()` 副本。
  - 正确性对齐：在 `B∈{1, 2, 4}`、`S∈{1, 16, 19, 35}`、乱序槽位及负数掩码等 5 组参数组合下，与 PyTorch 纯参考实现对比 `k_cache` 与 `v_cache`，最大绝对误差为 `0.000000e+00`（`torch.equal` 逐位完全一致）。
- **物理块管理器 (`cache.block_manager.BlockManager`)**：
  - 引用计数与块表映射：以 `block_size=16` 分页管理，支持 `allocate`、`append_slot`、`fork_sequence` 与 `free_sequence`。
  - 块守恒定律验证：在 200 轮高频随机申请、块边界跨越生长、分支共享和释放的压力测试下，每一步均满足 `num_free + num_allocated == num_blocks`（全绿无泄漏）。
- **端到端全模对齐实测 (`PagedKVCache` vs `SimpleKVCache`)**：
  - Prefill 步：输入 prompt (9 tokens)，通过 `PagedKVCache` 计算的 logits 与 `SimpleKVCache` 绝对误差为 `0.000000e+00`。
  - Decode 步：自回归 greedy 生成 15 tokens，通过动态 `append_slot` 与 `prepare_step`，生成的 token 序列 `[151667, 198, 99692, 3837, 20002, ...]` 与 `SimpleKVCache`（以及 HF 基线）100% 逐 token 完全吻合。
  - 测试套件：`pytest tests/test_cache.py` 14 项测试全绿，全工程累计 22 项测试全绿（耗时 ~8.6s）。

## P4 调度器与批处理实测（2026-12-26）

- **模块落盘**：`engine/scheduler.py`（Request 状态机、continuous batching、chunked prefill）、
  `engine/engine.py`（单步 forward → Triton 写 KV → 分请求采样 → 状态推进）、
  `cache/batch_cache.py`（批分页 KV 适配器）、`tests/test_scheduler.py`（7 项测试）。
- **调度策略**：未完成 prefill 的请求按 FIFO 优先推进至完成；随后 running decode 每步 1 token；
  剩余 token 预算与序列数配额接纳新请求；所有块分配经 `BlockManager.can_grow` 预检，
  块不足时暂停接纳（MVP 无抢占）。
- **吞吐实测**（Qwen3-0.6B bf16，4 个不同 prompt，各生成 24 token，预热后计时，
  `SchedulerConfig(block_size=16, num_blocks=256, max_num_batched_tokens=256, max_num_seqs=8)`）：
  - 串行：4.372 s，22.0 tok/s；4 并发批处理：1.942 s，49.4 tok/s；**加速比 2.25×**（验收 >1.5×）。
  - TTFT（串行）：692.3 / 48.7 / 57.0 / 49.8 ms；TTFT（批处理）：47.1 / 96.6 / 96.5 / 96.5 ms。
  - 块守恒：`check_invariants() == True`，`num_free_blocks == 256`（无泄漏）。
- **数值行为说明（实测）**：
  - 同一批 K/V 矩阵下，批内单行与单独单行前向 logits 逐位一致（`torch.equal`）；
  - 无缓存单序列前向与分页缓存前向在逐序列 SDPA + MATH 后端下 `max_abs_diff = 0.0`；
  - bf16 cuBLAS 对 `M=1` 与 `M=2` 的 GEMM 选择不同 kernel，同一输入行可能产生 ~0.002 的差异
    （fp32 下差 0），经 28 层累积后，在 top-2 logit 接近并列时可能导致长序列 greedy 分歧。
    这是 GPU bf16 kernel 级确定性限制，非调度逻辑错误；HF 自身 batched generate 亦存在同类行为。
- **测试套件**：`pytest -q` 28 项全绿（耗时 ~17.3s）。

## 6. P5 OpenAI API、Trace 与 Pi 接入实测（2026-12-26）

- **接口契约实测**：
  - `GET /healthz` → `200 {"status":"ok"}`；
  - `GET /v1/models` → `200 {"object":"list","data":[{"id":"qwen3-0.6b","object":"model","created":1700000000,"owned_by":"l0"}]}`；
  - `POST /v1/chat/completions`（非流式）：返回完整 JSON，含 `choices[0].message`、`finish_reason`、`usage`（prompt/completion/total tokens）以及响应头 `X-Trace-Id`；
  - `POST /v1/chat/completions`（流式）：返回 `text/event-stream`，首包给出 `role: assistant`，逐 token 产出增量 `delta.content`，尾包给出 `finish_reason`，并以 `data: [DONE]` 规范终结。
- **Trace JSONL 契约实测**：
  - 写入 `$AICODING_TRACE_DIR/trace.jsonl`，字段与 `docs/integration.md` 完全一致：
    `layer="L0"`, `kind="llm"`, `name="chat_completion"`, `cost_usd=0.0`, `input_tokens`, `output_tokens`, `latency_ms`, `trace_id`, `span_id`, `parent_id`；
  - 请求头透传 `X-Trace-Id`（如传入则沿用，未传则生成 `tr_...`）；
  - `attrs` 包含 `stream`、`finish_reason`、`ttft_ms`。
- **Pi 端到端接入实测**：
  - 配置 `~/.pi/agent/models.json` 增加 `local-engine` provider；
  - `pi --list-models local-engine` 正确识别 `qwen3-0.6b`；
  - 实测命令：
    `pi -p --no-tools --provider local-engine --model qwen3-0.6b "请用一句话回答：地球围绕什么公转？"`
    成功流式交互并输出：`<think>...</think>\n\n地球绕太阳公转。`；
  - **重要机制发现**：Pi 内部 `clampMaxTokensToContext` 默认保留 `CONTEXT_SAFETY_TOKENS = 4096`，若 `models.json` 中 `contextWindow` 仅配置 4096，在带系统提示词（~1890 tokens）请求时剩余空间计算为负，导致输出 token 上限被钳位为 1。将 `models.json` 与 `pi-models.json.example` 的 `contextWindow` 配为 `32768`（Qwen3-0.6B 硬件支持 40960），解除钳位。
- **物理块守恒**：
  - 并发 3 请求完成后，`eng.block_manager.num_free_blocks == num_blocks`，无任何泄漏。
- **测试套件**：33 项 pytest 全绿（耗时 ~20.5s）。

## 7. P6 Benchmark、思考协议与上下文边界修复（2026-12-26）

- **已定位的三个引擎侧问题（用户反馈「无法用 / 没有思考强度 / 上下文没确定」）**：
  1. **思考协议未接通**：`ChatCompletionRequest` 用 `extra="ignore"` 丢弃了
     `chat_template_kwargs` / `enable_thinking` / `reasoning_effort`，模板始终按默认
     `enable_thinking=true` 渲染，且模型输出的 `<think>...</think>` 被原样塞进 `content` 返回，
     Pi 只能当正文显示（表现为「没有思考强度」）。修复：新增 `api/thinking.py`
     流式状态机 `ThinkTagParser`，把输出拆为 `reasoning_content` 与 `content`；
     支持 `chat_template_kwargs.enable_thinking`、`enable_thinking`、`reasoning_effort`；
     历史 assistant 正文中的 think 标签在渲染模板前剥离；`stream_options.include_usage`
     输出 usage chunk。
  2. **上下文口径矛盾**：`max_position_embeddings=40960`（模型结构上限）≠ 本引擎可用上下文：
     MVP KV 池 = `num_blocks(512) × block_size(16) = 8192` tokens，且
     `SchedulerConfig.max_model_len=8192` 超限返回 400，而 `models.json` 曾写 `contextWindow=32768`。
     修复：`contextWindow` 统一为 **8192**（`models.json` 与 `pi-models.json.example`），
     并在 `config.py` 注明推导来源；`gpu_memory_utilization` 是未使用字段，已移除。
  3. **Pi 端能力标注失实**：原 `reasoning: false`、无 `thinkingLevelMap`、无 `compat`，
     `pi --list-models` 显示 thinking=no。修复为 `reasoning: true`，
     `compat.thinkingFormat="qwen-chat-template"`、`supportsReasoningEffort: false`，
     `thinkingLevelMap` 全档位显式映射（`off: "off"` 可将 `enable_thinking` 置 false）。
- **Pi 实测（local-engine / qwen3-0.6b）**：
  - `pi --list-models local-engine` → `context 8.2K / max-out 1.0K / thinking yes`；
  - `--thinking off` → `thinkingLevel=off`，仅 `text` 块「地球绕太阳公转。」；
  - `--thinking medium` / `high` → `thinkingLevel=medium/high`，输出含独立 `thinking` 块 + `text` 块；
  - 模型本身仍会输出思考段落（Qwen3 默认行为），是否展示由 Pi 的 thinking level 决定。
- **Benchmark（`benchmark/run.py`，prompt 64 × 4，new_tokens 32，greedy，bf16，RTX 4060 8G）**：
  - L0（SDPA + Triton KV，continuous batching）：2.2971 s，**55.72 tok/s**，
    TTFT 106.84/106.83/106.83/106.83 ms，峰值显存 2116.48 MiB，块守恒通过；
  - HF（SDPA，逐请求串行）：4.3920 s，29.14 tok/s，
    TTFT 914.57/1013.35/994.94/1468.55 ms，峰值显存 1156.86 MiB；
  - **吞吐加速 1.91×**（验收 >1.5×），显存多 ~960 MiB 来自固定 512-block KV 池（~917.5 MiB）。
  - 原始数据 `benchmark/results.json`（gitignored），结论表在 `benchmark/report.md`。
- **测试套件**：40 项 pytest 全绿（新增 `tests/test_thinking.py` 5 项 +
  `tests/test_api.py` 2 项思考协议/usage 测试）。

## 8. P6 修复：400 错误、上下文 12288、流式乱码与吞吐优化（2026-12-26）

- **用户反馈「会报 400，上下文可以小但现在不能用」的根因与修复**：
  1. **400 根因**：`prompt + max_tokens > max_model_len` 直接返回 400。
     Pi 带工具时系统提示词约 2713 tokens，而 Pi 的 `clampMaxTokensToContext`
     固定预留 4096 安全 token；`contextWindow=8192` 时 `8192-2713-4096 < 0`，
     Pi 把 `max_tokens` 钳位为 1（trace 实测 `output_tokens=1, finish_reason=length`），
     或客户端显式传大 `max_tokens` 时直接 400。
     修复：`api/app.py` 仅在 prompt 本身 ≥ `max_model_len` 时返回 400；
     `prompt + max_tokens` 超限时**自动钳位 max_tokens** 到剩余预算。
  2. **上下文提升到 12288**：`num_blocks` 512→768（KV 池 1376 MiB），
     `max_model_len` 8192→12288，`models.json` / `pi-models.json.example` 同步 12288。
     Pi 实测：`pi --list-models local-engine` → `context 12.3K / max-out 1.0K / thinking yes`；
     带工具对话 `input_tokens=2713, output_tokens=181, finish_reason=stop`，不再 400、不再 1 token。
  3. **流式 UTF-8 乱码**：多字节字符跨 token 时 `tokenizers` 对未完成字节解码出 U+FFFD，
     原 `cur_text[len(prev):]` 会把替换符发出去（实测输出出现 `�作区`）。
     修复：流式路径暂缓输出尾部 U+FFFD，等后续 token 补齐；流结束时一次性补齐。
- **性能优化（benchmark 从 1.27–1.49× 提升到 3.16×）**：
  - 热点定位：单步 decode 77.6 ms，其中逐序列 MATH SDPA 24.7 ms/步、KV gather 22.9 ms/步。
  - Attention 批量化：用 `BatchPagedKVCache` 预计算的 4D 因果掩码做一次批量 SDPA（仍锁 MATH 后端），
    与逐序列结果 `torch.equal` 逐位一致，6.8 ms/步。
  - KV gather 扁平化：`prepare_step` 预计算扁平槽位索引 `[B*S_padded]`，
    `update` 用单次 `index_select` 覆盖全批，padding 指向槽位 0 由 attn_mask 屏蔽。
  - 优化后单步 35.5 ms，吞吐 ~101 tok/s。
- **Benchmark 复测（prompt 64×4，new_tokens 32，greedy，3 次取中位数）**：
  - L0：1.2651 s，**101.18 tok/s**，TTFT 44.16 ms，峰值显存 2564.48 MiB；
  - HF：3.9941 s，32.05 tok/s，TTFT 886–1066 ms，峰值显存 1156.86 MiB；
  - **加速 3.16×**（验收 >1.5×）；3 次原始耗时 L0 1.28/1.27/1.21 s，HF 3.67/4.20/3.99 s。
- **测试套件**：41 项 pytest 全绿（新增 `test_max_tokens_clamped_to_context`）。

## 9. P7 工具调用（为 L2 补齐，2026-12-26）

- **背景（P0 时点实测）**：L2 规划时发现 L0 的 `ChatMessage` 只有 `role`/`content`，
  `ChatCompletionRequest` 无 `tools` 字段，`/v1/chat/completions` 忽略 `tools`、不产生 `tool_calls`。
  按「每层最小 MVP、下层需要时补齐」原则在 L0 API/模板层补齐（不动模型/引擎/调度）。
- **模板事实**：`models/Qwen3-0.6B/tokenizer_config.json` 的 `chat_template`（4,168 字符）原生支持：
  - `tools` 变量 → 渲染 `# Tools` + `<tools>` JSON 列表 + `<tool_call></tool_call>` 输出格式说明；
  - `message.tool_calls`（`function{name, arguments}`）→ 渲染 `<tool_call>{"name": ..., "arguments": ...}</tool_call>`；
  - `role="tool"` → 渲染 `<|im_start|>user\n<tool_response>...</tool_response><|im_end|>`。
  - 实测：`TokenizerWrapper.apply_chat_template(msgs, tools=[...], enable_thinking=False)` 输出含 `# Tools`、
    `"name": "add"`、`<tool_call>`、`<tool_response>`（对应单测 `test_template_renders_tools_and_tool_history`）。
- **实现**：新增 `api/tool_calls.py`（`ToolCallStreamParser` / `parse_tool_calls` / `to_stream_deltas`）；
  `api/app.py` 新增 `tools` / `tool_choice` 字段，`ChatMessage` 新增 `tool_calls` / `tool_call_id` / `name` /
  `reasoning_content`，`normalize_messages` 保留工具字段，`resolve_tools` 处理 `tool_choice`：
  `none` 不渲染、function 对象按名称过滤、`auto`/`required` 渲染全部（`required` 不做解码期强制）；
  非流式/流式都先经 `ThinkTagParser` 拆思考，再解析正文 `<tool_call>` 块；Trace `attrs` 增加 `tool_calls` 计数。
- **真实模型实测（重启后 L0 `cli.py serve --port 8000`，Qwen3-0.6B，`temperature=0`）**：
  - 非流式带 `tools`（`add` 工具，`messages=[system, user: "Use the add tool to compute 12 + 7."]`，
    `max_tokens=256`，`chat_template_kwargs.enable_thinking=false`）：HTTP 200，`finish_reason="tool_calls"`，
    `message.content=""`，`tool_calls=[{"id":"call_...","type":"function","function":
    {"name":"add","arguments":"{\"a\": 12, \"b\": 7}"}}]`，usage `prompt_tokens=187 / completion_tokens=26`。
  - 回填工具结果：追加 assistant `tool_calls` + `role="tool"`（`content="19"`）后，`finish_reason="stop"`，
    `content="The result of adding 12 and 7 is 19."`，usage `228 / 16 / 244`。
  - 流式带 `tools`（`stream=true`、`stream_options.include_usage=true`）：4 个 chunk + `[DONE]`，
    `delta.tool_calls=[{index:0, id:"call_...", type:"function", function:{name:"add", arguments:"{\"a\": 12, \"b\": 7}"}}]`，
    结束包 `finish_reason="tool_calls"`，usage chunk `prompt 187 / completion 26`。
  - 开启思考（默认 `enable_thinking`，`max_tokens=512`）：`reasoning_content` 391 字符 + 同一 `tool_calls`，
    `finish_reason="tool_calls"`，usage `183 / 126 / 309`。
  - 经 L1 网关（`:8100`，后端 `l0-local`）非流式与流式均透传成功：
    `finish_reason="tool_calls"`、`tool_calls` 同名同参数；L1 Trace 记录 `backend="l0-local"`（`trace_id=tr_l1_tools_*`）。
    （测试用 L1 Key 已吊销。）
- **测试套件**：`56 passed, 6 warnings in 28.08s`（原 41 + 新增 `tests/test_tool_calls.py` 15 项，
  FakeEngine + 真实 tokenizer，无 GPU 依赖；覆盖非流式/流式 tool_calls、多调用、工具历史回填、
  `tool_choice` 的 none/function 过滤、非法 JSON 与截断块回退正文、模板渲染与 Trace attrs）。
