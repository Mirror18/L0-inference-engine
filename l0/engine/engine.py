"""L0 推理引擎：单步 forward、采样与请求状态推进。"""
from __future__ import annotations

from time import perf_counter

import torch

from l0.cache.batch_cache import BatchPagedKVCache
from l0.cache.block_manager import BlockManager
from l0.config import ModelConfig, SchedulerConfig
from l0.engine.scheduler import BatchSpec, Request, SamplingParams, Scheduler
from l0.model.qwen3 import Qwen3ForCausalLM
from l0.model.tokenizer import TokenizerWrapper, sample_token


class Engine:
    """单进程推理引擎：持有模型、分页缓存、调度器与分词器，按 step 驱动多请求生成。

    每层依赖方向：engine -> model / cache / config，不接触 HTTP。
    """

    def __init__(
        self,
        model: Qwen3ForCausalLM,
        tokenizer: TokenizerWrapper,
        sched_cfg: SchedulerConfig | None = None,
        device: str | torch.device = "cuda",
        seed: int | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model = model
        self.tokenizer = tokenizer
        self.sched_cfg = sched_cfg or SchedulerConfig.from_env()
        self.model_cfg: ModelConfig = model.config

        self.block_manager = BlockManager(
            num_blocks=self.sched_cfg.num_blocks,
            block_size=self.sched_cfg.block_size,
        )
        self.kv_cache = BatchPagedKVCache(
            num_layers=self.model_cfg.num_hidden_layers,
            num_blocks=self.sched_cfg.num_blocks,
            block_size=self.sched_cfg.block_size,
            num_kv_heads=self.model_cfg.num_key_value_heads,
            head_dim=self.model_cfg.head_dim,
            device=self.device,
            dtype=next(model.parameters()).dtype,
            block_manager=self.block_manager,
        )
        self.scheduler = Scheduler(self.sched_cfg, self.block_manager)
        self._generator = torch.Generator(device=self.device)
        if seed is not None:
            self._generator.manual_seed(seed)
        self.on_token: callable[[str, int], None] | None = None
        self.on_finish: callable[[Request], None] | None = None

    @property
    def num_requests(self) -> int:
        return len(self.scheduler.running) + len(self.scheduler.waiting)

    def add_request(
        self,
        req_id: str,
        prompt_token_ids: list[int],
        params: SamplingParams | None = None,
        eos_token_id: int | None = None,
    ) -> Request:
        """登记新请求（token 级接口，供 API 层与测试直接调用）。"""
        if len(prompt_token_ids) + (params.max_tokens if params else 64) > self.sched_cfg.max_model_len:
            raise ValueError("prompt + max_tokens 超过 max_model_len")
        req = Request(
            req_id=req_id,
            prompt_token_ids=list(prompt_token_ids),
            sampling_params=params or SamplingParams(),
            eos_token_id=eos_token_id if eos_token_id is not None else self.model_cfg.eos_token_id,
        )
        self.scheduler.add_request(req)
        return req

    @torch.inference_mode()
    def step(self, now: float | None = None) -> BatchSpec:
        """执行一个调度步：schedule -> 拼接 forward -> Triton 写 KV -> 分请求采样 -> 状态更新。

        返回本步实际执行的 BatchSpec；无待处理请求时返回空 BatchSpec。
        """
        spec = self.scheduler.schedule()
        if not spec.items:
            return spec

        # 1. 拼接本步所有片段，右填充至 s_chunk；记录每个片段的真实长度与位置
        b = len(spec.items)
        s_chunk = max(len(it.input_ids) for it in spec.items)
        pad_id = self.tokenizer.pad_token_id
        input_ids = torch.full(
            (b, s_chunk), pad_id, dtype=torch.long, device=self.device
        )
        position_ids = torch.zeros((b, s_chunk), dtype=torch.long, device=self.device)
        sample_rows: list[int] = []
        sample_req_ids: list[str] = []
        for i, item in enumerate(spec.items):
            ln = len(item.input_ids)
            input_ids[i, :ln] = torch.tensor(item.input_ids, dtype=torch.long, device=self.device)
            position_ids[i, :ln] = torch.arange(
                item.start_pos, item.start_pos + ln, dtype=torch.long, device=self.device
            )
            if item.sample:
                sample_rows.append(i)
                sample_req_ids.append(item.req_id)

        # 2. 配置批分页缓存（slot_mapping + 4D 因果掩码），一次前向覆盖全部片段
        self.kv_cache.prepare_step(
            seq_ids=[it.req_id for it in spec.items],
            start_positions=[it.start_pos for it in spec.items],
            chunk_lens=[len(it.input_ids) for it in spec.items],
        )

        logits = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            kv_cache=self.kv_cache,
            is_causal=False,
        )
        # 取每个片段最后一个有效 token 的 logits 用于采样
        sample_logits = logits[
            sample_rows, [len(spec.items[i].input_ids) - 1 for i in sample_rows], :
        ]  # [B_sample, V]

        # 3. 按请求各自的采样参数生成 token
        sampled: dict[str, int] = {}
        for row, req_id in enumerate(sample_req_ids):
            req = self.scheduler.running.get(req_id) or next(
                r for r in self.scheduler.waiting if r.req_id == req_id
            )
            p: SamplingParams = req.sampling_params
            tok = sample_token(
                sample_logits[row : row + 1],
                temperature=p.temperature,
                top_p=p.top_p,
                top_k=p.top_k,
            )
            sampled[req_id] = int(tok.item())

        ts = perf_counter() if now is None else now
        self.scheduler.apply_step(spec, sampled, now=ts)

        for req_id, tok_id in sampled.items():
            if self.on_token is not None:
                self.on_token(req_id, tok_id)

        # 4. 检查终止条件并释放物理块
        for req_id in sample_req_ids:
            req = self.scheduler.running.get(req_id)
            if req is None:
                continue
            fin_reason: str | None = None
            if req.num_new_tokens >= req.sampling_params.max_tokens:
                fin_reason = "length"
            elif (not req.sampling_params.ignore_eos) and req.output_token_ids[-1] in self.tokenizer.stop_token_ids:
                fin_reason = "stop"
            elif req.output_token_ids[-1] == self.model_cfg.eos_token_id:
                fin_reason = "stop"

            if fin_reason is not None:
                self.scheduler.finish_request(req_id, fin_reason, now=ts)
                if self.on_finish is not None:
                    self.on_finish(req)

        return spec

    def abort_request(self, req_id: str) -> Request | None:
        """中止未完成的请求并释放其物理块。"""
        return self.scheduler.abort_request(req_id)

    def generate(
        self,
        req_id: str,
        prompt_token_ids: list[int],
        params: SamplingParams | None = None,
        on_token=None,
    ) -> Request:
        """阻塞式生成直至请求结束，可选 on_token(req_id, token_id) 回调用于流式输出。"""
        req = self.add_request(req_id, prompt_token_ids, params)
        last_count = 0
        while req.status != "finished":
            spec = self.step()
            if not spec.items:
                raise RuntimeError("调度器无可执行项但请求尚未结束")
            if on_token is not None and len(req.output_token_ids) > last_count:
                for tid in req.output_token_ids[last_count:]:
                    on_token(req_id, tid)
                last_count = len(req.output_token_ids)
        return req
