"""Continuous batching + chunked prefill 调度器（请求状态机与每步 BatchSpec）。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING

from l0.config import SchedulerConfig

if TYPE_CHECKING:
    from l0.cache.block_manager import BlockManager


@dataclass(frozen=True)
class SamplingParams:
    """单请求采样参数。temperature <= 0 表示 greedy；top_k=0 表示不截断。"""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    max_tokens: int = 64
    ignore_eos: bool = False


@dataclass
class Request:
    """请求状态机：waiting -> running -> finished。

    computed_len 表示已写入 KV Cache 的 token 数（prompt 前缀或已解码长度）。
    采样出的新 token 在下一步作为 decode 输入，因此不在当前 computed_len 内。
    """

    req_id: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams = field(default_factory=SamplingParams)
    status: str = "waiting"
    computed_len: int = 0
    output_token_ids: list[int] = field(default_factory=list)
    eos_token_id: int | None = None
    created_at: float = field(default_factory=perf_counter)
    first_token_at: float | None = None
    finished_at: float | None = None
    finish_reason: str | None = None

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_new_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def is_prefill_done(self) -> bool:
        return self.computed_len >= self.prompt_len

    @property
    def ttft(self) -> float | None:
        """首 token 延迟（秒）。"""
        if self.first_token_at is None:
            return None
        return self.first_token_at - self.created_at


@dataclass(frozen=True)
class StepItem:
    """当前步中单个序列的 forward 片段描述。"""

    req_id: str
    input_ids: list[int]
    start_pos: int
    is_prefill: bool
    sample: bool


@dataclass(frozen=True)
class BatchSpec:
    """当前步的批处理执行规格。"""

    items: list[StepItem]

    @property
    def num_tokens(self) -> int:
        return sum(len(it.input_ids) for it in self.items)


class Scheduler:
    """单进程步进调度器：decode 优先 + FIFO 接纳 + chunked prefill。

    每步逻辑：
    1. 先为 running 中的 decode 请求各安排 1 个 token（保证已接纳请求的进展）；
    2. 再用剩余 token 预算与序列数配额，按 FIFO 接纳 waiting 请求并分片 prefill；
    3. 所有块分配经 BlockManager.can_grow 预检，块不足时暂停接纳新请求（MVP 无抢占）。
    """

    def __init__(self, cfg: SchedulerConfig, block_manager: BlockManager) -> None:
        self.cfg = cfg
        self.block_manager = block_manager
        self.waiting: deque[Request] = deque()
        self.running: dict[str, Request] = {}
        self.finished: list[Request] = []

    @property
    def has_pending(self) -> bool:
        return bool(self.waiting or self.running)

    def add_request(self, request: Request) -> None:
        """将新请求加入等待队列。"""
        if not request.prompt_token_ids:
            raise ValueError("prompt_token_ids 不能为空")
        if request.req_id in self.running or any(r.req_id == request.req_id for r in self.waiting):
            raise ValueError(f"请求 {request.req_id} 已存在")
        self.waiting.append(request)

    def schedule(self) -> BatchSpec:
        """生成本步 BatchSpec，并对选中的序列预分配物理块。"""
        items: list[StepItem] = []
        budget = self.cfg.max_num_batched_tokens
        max_seqs = self.cfg.max_num_seqs
        bm = self.block_manager

        # prefill 未完成的请求优先（保持在 waiting 队首），按 FIFO 推进至完成，
        # 避免与后续请求交错 prefill 造成额外分片与上下文切换。
        pending_prefill = [r for r in self.waiting if r.computed_len > 0]
        if pending_prefill and len(items) < max_seqs and budget > 0:
            req = pending_prefill[0]
            remaining = req.prompt_len - req.computed_len
            max_chunk = min(remaining, budget)
            while max_chunk > 0 and not bm.can_grow(req.req_id, req.computed_len + max_chunk + 1):
                max_chunk -= 1
            if max_chunk > 0:
                bm.grow(req.req_id, req.computed_len + max_chunk + 1)
                done = req.computed_len + max_chunk >= req.prompt_len
                items.append(
                    StepItem(
                        req_id=req.req_id,
                        input_ids=req.prompt_token_ids[req.computed_len : req.computed_len + max_chunk],
                        start_pos=req.computed_len,
                        is_prefill=True,
                        sample=done,
                    )
                )
                budget -= max_chunk
                if done:
                    req.status = "running"
                    self.running[req.req_id] = req
                    self.waiting.remove(req)
                else:
                    # 保留在 waiting 队首，下一步继续分片
                    self.waiting.remove(req)
                    self.waiting.appendleft(req)

        # 1. 已完成 prefill 的 running 请求（decode 阶段）优先，每步 1 token
        for req in list(self.running.values()):
            if len(items) >= max_seqs or budget < 1:
                break
            if not req.output_token_ids:
                continue  # prefill 刚完成，等待 apply_step 写入首个采样 token
            pos = req.computed_len
            if not bm.can_grow(req.req_id, pos + 2):
                # 无抢占：不足以为本 token 及下一步预留物理块时，本步暂停该序列
                continue
            bm.grow(req.req_id, pos + 2)
            token_id = req.output_token_ids[-1]
            items.append(
                StepItem(
                    req_id=req.req_id,
                    input_ids=[token_id],
                    start_pos=pos,
                    is_prefill=False,
                    sample=True,
                )
            )
            budget -= 1

        # 2. 新 waiting 请求按 FIFO 做 chunked prefill
        while self.waiting and len(items) < max_seqs and budget > 0:
            req = self.waiting[0]
            remaining = req.prompt_len - req.computed_len
            if remaining <= 0:
                self.waiting.popleft()
                continue

            # 预留 1 个 token 的余量，避免接纳后下一步 decode 立刻无块可用
            max_chunk = min(remaining, budget, max(1, bm.num_free_blocks * bm.block_size - 1))
            allocated = False
            while max_chunk > 0:
                end_pos = req.computed_len + max_chunk
                if bm.can_grow(req.req_id, end_pos + 1):
                    allocated = True
                    break
                max_chunk -= 1
            if not allocated:
                break  # 块不足，暂停接纳后续请求

            bm.grow(req.req_id, req.computed_len + max_chunk + 1)
            chunk = req.prompt_token_ids[req.computed_len : req.computed_len + max_chunk]
            items.append(
                StepItem(
                    req_id=req.req_id,
                    input_ids=chunk,
                    start_pos=req.computed_len,
                    is_prefill=True,
                    sample=(req.computed_len + max_chunk >= req.prompt_len),
                )
            )
            budget -= max_chunk
            if not items[-1].sample:
                # 仅完成了一段 prefill：保留在 waiting 队首，下一步继续分片
                req.status = "waiting"
                self.waiting.rotate(-1)
            else:
                req.status = "running"
                self.running[req.req_id] = req
                self.waiting.popleft()

        return BatchSpec(items=items)

    def apply_step(
        self,
        spec: BatchSpec,
        sampled: dict[str, int],
        now: float | None = None,
    ) -> list[Request]:
        """根据采样结果推进请求状态，返回本步产生新 token 的请求列表。

        调用方须保证 spec 中的 KV 已写入缓存，sampled 为每个 sample=True 的项给出新 token。
        """
        ts = perf_counter() if now is None else now
        waiting_by_id = {r.req_id: r for r in self.waiting}
        produced: list[Request] = []
        for item in spec.items:
            req = self.running.get(item.req_id) or waiting_by_id[item.req_id]
            req.computed_len += len(item.input_ids)
            if not item.sample:
                continue
            token_id = sampled[item.req_id]
            req.output_token_ids.append(token_id)
            if req.first_token_at is None:
                req.first_token_at = ts
            produced.append(req)
        return produced

    def finish_request(self, req_id: str, reason: str, now: float | None = None) -> Request:
        """结束请求、释放物理块并移入 finished 列表。"""
        if req_id not in self.running:
            raise KeyError(f"请求 {req_id} 不在 running 状态")
        req = self.running.pop(req_id)
        req.status = "finished"
        req.finish_reason = reason
        req.finished_at = perf_counter() if now is None else now
        self.block_manager.free_sequence(req_id)
        self.finished.append(req)
        return req

    def abort_request(self, req_id: str, now: float | None = None) -> Request | None:
        """中止未完成的请求（waiting 或 running）并释放物理块。"""
        if req_id in self.running:
            return self.finish_request(req_id, "abort", now=now)
        for req in list(self.waiting):
            if req.req_id == req_id:
                self.waiting.remove(req)
                req.status = "finished"
                req.finish_reason = "abort"
                req.finished_at = perf_counter() if now is None else now
                self.block_manager.free_sequence(req_id)
                self.finished.append(req)
                return req
        return None
