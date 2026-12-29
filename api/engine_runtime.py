"""异步推理引擎包装：在 asyncio 事件循环中驱动 Engine 连续批处理与请求队列。"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from engine.engine import Engine
from engine.scheduler import Request as SchedRequest, SamplingParams


class AsyncEngine:
    """包装 Engine，在 asyncio 单线程事件循环中驱动连续批处理与请求队列。"""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._queues: dict[str, asyncio.Queue[tuple[int | None, str | None]]] = {}
        self._requests: dict[str, SchedRequest] = {}
        self._new_req_event = asyncio.Event()
        self._step_task: asyncio.Task | None = None
        self._running = False
        self._started_at = time.time()
        # 轻量运行统计（供 /admin/metrics 实时观测）
        self.stats: dict[str, Any] = {
            "total_requests": 0,
            "completed_requests": 0,
            "failed_requests": 0,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "ttft_ms_sum": 0.0,
            "ttft_count": 0,
            "latency_ms_sum": 0.0,
        }

        # 挂载回调
        self.engine.on_token = self._handle_token
        self.engine.on_finish = self._handle_finish

    def _handle_token(self, req_id: str, token_id: int) -> None:
        q = self._queues.get(req_id)
        if q is not None:
            q.put_nowait((token_id, None))

    def _handle_finish(self, req: SchedRequest) -> None:
        self.stats["completed_requests"] += 1
        self.stats["prompt_tokens"] += req.prompt_len
        self.stats["output_tokens"] += len(req.output_token_ids)
        ttft = req.ttft
        if ttft is not None:
            self.stats["ttft_ms_sum"] += ttft * 1000.0
            self.stats["ttft_count"] += 1
        if req.finished_at is not None:
            self.stats["latency_ms_sum"] += (req.finished_at - req.created_at) * 1000.0
        q = self._queues.get(req.req_id)
        if q is not None:
            q.put_nowait((None, req.finish_reason or "stop"))

    def snapshot_metrics(self) -> dict[str, Any]:
        """采集分页 KV 显存块水位、调度队列与累计吞吐指标。"""
        bm = self.engine.block_manager
        sched = self.engine.scheduler
        used = bm.num_allocated_blocks
        total = bm.num_blocks
        stats = self.stats
        completed = int(stats["completed_requests"])
        ttft_count = int(stats["ttft_count"])
        avg_ttft_ms = round(stats["ttft_ms_sum"] / ttft_count, 2) if ttft_count else None
        avg_latency_ms = round(stats["latency_ms_sum"] / completed, 2) if completed else None
        elapsed_s = max(1e-6, time.time() - self._started_at)
        tokens_per_s = round(int(stats["output_tokens"]) / elapsed_s, 2)
        return {
            "kv_cache": {
                "num_blocks": total,
                "used_blocks": used,
                "free_blocks": bm.num_free_blocks,
                "block_size": bm.block_size,
                "utilization": round(used / total, 4) if total else 0.0,
            },
            "scheduler": {
                "running": len(sched.running),
                "waiting": len(sched.waiting),
                "max_num_seqs": self.engine.sched_cfg.max_num_seqs,
                "max_num_batched_tokens": self.engine.sched_cfg.max_num_batched_tokens,
                "max_model_len": self.engine.sched_cfg.max_model_len,
            },
            "requests": {
                "total": int(stats["total_requests"]),
                "completed": completed,
                "active": self.engine.num_requests,
                "prompt_tokens": int(stats["prompt_tokens"]),
                "output_tokens": int(stats["output_tokens"]),
                "avg_ttft_ms": avg_ttft_ms,
                "avg_latency_ms": avg_latency_ms,
                "tokens_per_s": tokens_per_s,
                "uptime_s": round(elapsed_s, 1),
            },
        }

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._step_task = asyncio.create_task(self._step_loop())

    async def stop(self) -> None:
        self._running = False
        self._new_req_event.set()
        if self._step_task is not None:
            self._step_task.cancel()
            try:
                await self._step_task
            except asyncio.CancelledError:
                pass
            self._step_task = None

    async def _step_loop(self) -> None:
        while self._running:
            if self.engine.num_requests == 0:
                await self._new_req_event.wait()
                self._new_req_event.clear()
                continue

            try:
                self.engine.step()
            except Exception as e:
                logger.exception("Engine step error: %s", e)
                # 向当前活跃队列广播错误终止信号
                for q in list(self._queues.values()):
                    q.put_nowait((None, "error"))

            # 让出执行权给事件循环，保证 HTTP/SSE 吞吐
            await asyncio.sleep(0)

    async def add_request(
        self,
        req_id: str,
        prompt_token_ids: list[int],
        params: SamplingParams,
    ) -> asyncio.Queue[tuple[int | None, str | None]]:
        if not self._running:
            await self.start()
        self.stats["total_requests"] += 1
        queue: asyncio.Queue[tuple[int | None, str | None]] = asyncio.Queue()
        self._queues[req_id] = queue
        req = self.engine.add_request(req_id, prompt_token_ids, params)
        self._requests[req_id] = req
        self._new_req_event.set()
        return queue

    def abort_request(self, req_id: str) -> None:
        self.engine.abort_request(req_id)
        self._queues.pop(req_id, None)
        self._requests.pop(req_id, None)

    def cleanup_request(self, req_id: str) -> None:
        self._queues.pop(req_id, None)
        self._requests.pop(req_id, None)

    def get_request(self, req_id: str) -> SchedRequest | None:
        return self._requests.get(req_id)
