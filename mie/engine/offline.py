"""가상 시계로 실제 모델 step을 반복하는 오프라인 트레이스 재생."""

from __future__ import annotations

import math
import statistics
import time
from numbers import Real

import torch
import torch.nn.functional as F

from mie.engine.request import FINISHED, Request
from mie.kv.block_allocator import NoFreeBlocksError
from mie.kv.block_table import BlockTable
from mie.kv.contiguous import ContiguousKVCache
from mie.kv.paged_cache import PagedKVCache
from mie.model.attention import attention_cached, attention_paged
from mie.model.layers import apply_rope, rope_cos_sin
from sim.kv_cache import kv_bytes_per_token
from sim.paged_kv import fragmentation_stats

__all__ = ["replay_offline"]


def _dtype_name(dtype: torch.dtype) -> str:
    names = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}
    if dtype not in names:
        raise ValueError(f"지원하지 않는 모델 dtype이다: {dtype}")
    return names[dtype]


def _per_token(model) -> Real:
    cfg = model.cfg
    return kv_bytes_per_token(
        layers=cfg.num_hidden_layers,
        kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dtype=_dtype_name(model.dtype),
    )


def _positive_real(value, name: str) -> Real:
    if isinstance(value, bool) or not isinstance(value, Real) \
            or not math.isfinite(float(value)) or value <= 0:
        raise ValueError(f"{name}는 양의 유한한 숫자여야 한다: {value!r}")
    return value


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)
    return float(ordered[rank - 1])


def _required_blocks(request: Request, block_size: int) -> int:
    length = len(request.prompt_ids) + request.output_len
    return (length + block_size - 1) // block_size


class _OfflineEngine:
    """요청별 캐시를 유지하며 한 iteration의 새 토큰을 선택적 배치로 계산한다."""

    def __init__(self, model, *, kv: str, block_size: int, num_blocks: int | None):
        self.model = model
        self.cfg = model.cfg
        self.kv = kv
        self.block_size = block_size
        self.caches: dict[int, ContiguousKVCache | PagedKVCache] = {}
        self._pool: PagedKVCache | None = None
        self._allocator = None
        if kv == "paged":
            if type(num_blocks) is not int or num_blocks < 1:
                raise ValueError(f"num_blocks는 1 이상의 int여야 한다: {num_blocks!r}")
            self._pool = PagedKVCache(
                self.cfg, block_size, num_blocks, model.dtype, device=model.device,
            )
            self._allocator = self._pool.allocator

    @property
    def num_blocks(self) -> int | None:
        return None if self._pool is None else self._pool.num_blocks

    def _new_cache(self, request: Request):
        if self.kv == "contiguous":
            return ContiguousKVCache(
                self.cfg, batch=1, dtype=self.model.dtype, impl="prealloc",
                max_seq=len(request.prompt_ids) + request.output_len,
                device=self.model.device,
            )
        table = BlockTable(self._allocator, self.block_size)
        return PagedKVCache.from_pool(self._pool, table, start_len=0)

    def release(self, request_id: int) -> None:
        cache = self.caches.pop(request_id, None)
        if cache is not None and hasattr(cache, "free"):
            cache.free()

    def _segments(self, requests: list[Request]):
        segments = []
        for request in requests:
            cache = self.caches.get(request.id)
            if cache is not None:
                expected_len = len(request.prompt_ids) + len(request.generated) - 1
                if not request.generated or cache.seq_len != expected_len:
                    # 선점 후 캐시가 비었거나 부분 계산이 남은 경우에는 처음부터 다시 넣는다.
                    self.release(request.id)
                    cache = None
            if cache is None:
                cache = self._new_cache(request)
                self.caches[request.id] = cache
                tokens = list(request.prompt_ids) + list(request.generated)
                start = 0
            else:
                tokens = [request.generated[-1]]
                start = cache.seq_len
            if not tokens:
                raise ValueError(f"요청 {request.id}에 입력 토큰이 없다")
            segments.append((request.id, tokens, start, cache))
        return segments

    @staticmethod
    def _logits(output) -> torch.Tensor:
        if hasattr(output, "logits"):
            result = output.logits
        elif isinstance(output, (tuple, list)):
            result = output[0]
        else:
            result = output
        if result.ndim == 3:
            if result.shape[0] != 1:
                raise ValueError("오프라인 캐시 step은 배치 1 출력을 기대한다")
            result = result[0]
        if result.ndim == 1:
            result = result.unsqueeze(0)
        if result.ndim != 2:
            raise ValueError(f"모델 출력이 [seq, vocab] 형태가 아니다: {tuple(result.shape)}")
        return result

    def _single_request_logits(self, segments) -> dict[int, torch.Tensor]:
        result = {}
        for request_id, tokens, start, cache in segments:
            ids = torch.tensor([tokens], dtype=torch.long, device=self.model.device)
            output = self.model(ids, cache=cache, start_pos=start)
            result[request_id] = self._logits(output)
        return result

    @torch.no_grad()
    def step_logits(self, requests: list[Request]) -> dict[int, torch.Tensor]:
        if not requests:
            return {}
        segments = self._segments(requests)
        required = ("blocks", "embed_weight", "final_norm", "lm_head_weight")
        if not all(hasattr(self.model, name) for name in required):
            return self._single_request_logits(segments)

        model = self.model
        cfg = self.cfg
        device = model.device
        flat_ids: list[int] = []
        positions: list[torch.Tensor] = []
        for _request_id, tokens, start, _cache in segments:
            flat_ids.extend(tokens)
            positions.append(torch.arange(start, start + len(tokens), device=device))
        ids = torch.tensor(flat_ids, dtype=torch.long, device=device)
        position = torch.cat(positions, dim=0)
        x = model.embed_weight[ids]
        cos, sin = rope_cos_sin(position, cfg.head_dim, cfg.rope_theta, dtype=x.dtype)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

        for layer, block in enumerate(model.blocks):
            total = x.shape[0]
            hidden = block.input_norm(x)
            q = F.linear(hidden, block.q_weight).view(
                total, cfg.num_attention_heads, cfg.head_dim
            )
            k = F.linear(hidden, block.k_weight).view(
                total, cfg.num_key_value_heads, cfg.head_dim
            )
            v = F.linear(hidden, block.v_weight).view(
                total, cfg.num_key_value_heads, cfg.head_dim
            )
            if cfg.qk_norm:
                q = block.q_norm(q)
                k = block.k_norm(k)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

            attention_parts = []
            offset = 0
            for _request_id, tokens, start, cache in segments:
                length = len(tokens)
                q_segment = q[offset:offset + length].permute(1, 0, 2).unsqueeze(0)
                k_segment = k[offset:offset + length].permute(1, 0, 2).unsqueeze(0)
                v_segment = v[offset:offset + length].permute(1, 0, 2).unsqueeze(0)
                cache.append(layer, k_segment, v_segment)
                if self.kv == "paged":
                    attention = attention_paged(
                        q_segment, cache.k_pool[layer], cache.v_pool[layer],
                        block_table=cache.block_table, q_start=start,
                    )
                else:
                    keys, values = cache.view(layer)
                    attention = attention_cached(q_segment, keys, values, q_start=start)
                attention_parts.append(
                    attention[0].permute(1, 0, 2).reshape(
                        length, cfg.num_attention_heads * cfg.head_dim
                    )
                )
                offset += length
            attention_flat = torch.cat(attention_parts, dim=0)
            x = x + F.linear(attention_flat, block.o_weight)
            x = x + block.mlp(block.post_norm(x))

        x = model.final_norm(x)
        logits = F.linear(x, model.lm_head_weight)
        result: dict[int, torch.Tensor] = {}
        offset = 0
        for request_id, tokens, _start, _cache in segments:
            length = len(tokens)
            result[request_id] = logits[offset:offset + length]
            offset += length
        return result

    def step(self, requests: list[Request]) -> dict[int, int]:
        logits = self.step_logits(requests)
        chosen: dict[int, int] = {}
        for request in requests:
            if len(request.generated) >= request.output_len:
                raise ValueError(f"이미 완료된 요청을 실행할 수 없다: {request.id}")
            token = int(torch.argmax(logits[request.id][-1]).item())
            request.generated.append(token)
            chosen[request.id] = token
            if len(request.generated) >= request.output_len:
                request.status = FINISHED
                self.release(request.id)
        return chosen


def _pool_size(
    requests: list[Request],
    *,
    kv: str,
    block_size: int,
    budget,
    budget_kind: str,
    per_token: Real | None,
    num_blocks: int | None,
) -> int | None:
    if kv != "paged":
        return None
    if num_blocks is not None:
        if type(num_blocks) is not int or num_blocks < 1:
            raise ValueError(f"num_blocks는 1 이상의 int여야 한다: {num_blocks!r}")
        return num_blocks
    if budget_kind == "bytes":
        block_bytes = block_size * per_token
        size = int(budget // block_bytes)
    elif budget_kind == "tokens":
        size = int(budget // block_size)
    else:
        size = sum(_required_blocks(request, block_size) for request in requests)
    if size < 1:
        raise ValueError("KV 예산이 블록 하나도 담을 수 없다")
    return size


def replay_offline(
    model,
    requests,
    scheduler,
    *,
    step_cost_ns: Real | None = None,
    kv: str | None = None,
    block_size: int | None = None,
    kv_budget: Real | None = None,
    num_blocks: int | None = None,
) -> dict:
    """요청을 가상 시계에 맞춰 넣고 실제 greedy model step을 반복한다.

    반환값은 ``requests`` 행 목록과 ``summary`` 딕셔너리다. ``step_cost_ns``를
    주면 실제 측정 대신 고정된 iteration 비용으로 가상 시계를 진행한다.
    """
    requests = list(requests)
    if not requests:
        raise ValueError("재생할 요청이 비어 있다")
    if any(not isinstance(request, Request) for request in requests):
        raise TypeError("requests는 Request 목록이어야 한다")
    if len({request.id for request in requests}) != len(requests):
        raise ValueError("재생 요청 id가 중복이다")
    if step_cost_ns is not None:
        _positive_real(step_cost_ns, "step_cost_ns")
    selected_kv = scheduler.kv if kv is None else kv
    if selected_kv not in ("contiguous", "paged"):
        raise ValueError(f"kv는 contiguous 또는 paged여야 한다: {selected_kv!r}")
    selected_block_size = scheduler.block_size if block_size is None else block_size
    if type(selected_block_size) is not int or selected_block_size < 1:
        raise ValueError(f"block_size는 1 이상의 int여야 한다: {selected_block_size!r}")
    scheduler.kv = selected_kv
    scheduler.block_size = selected_block_size
    model_per_token = _per_token(model)

    # 예산이 바이트인지 토큰인지 명시적으로 구분해 풀 크기를 정한다.
    if kv_budget is not None:
        _positive_real(kv_budget, "kv_budget")
        scheduler.kv_budget = kv_budget
        scheduler.kv_bytes_per_token = model_per_token
        budget = kv_budget
        budget_kind = "bytes"
        pool_per_token = model_per_token
    elif scheduler.kv_budget is not None:
        _positive_real(scheduler.kv_budget, "kv_budget")
        budget = scheduler.kv_budget
        if scheduler.kv_bytes_per_token is None:
            budget_kind = "tokens"
            pool_per_token = None
        else:
            _positive_real(scheduler.kv_bytes_per_token, "kv_bytes_per_token")
            budget_kind = "bytes"
            pool_per_token = scheduler.kv_bytes_per_token
    else:
        if scheduler.kv_bytes_per_token is not None:
            raise ValueError("kv_bytes_per_token에는 kv_budget이 필요하다")
        budget = None
        budget_kind = "none"
        pool_per_token = None

    pool_num_blocks = _pool_size(
        requests, kv=selected_kv, block_size=selected_block_size,
        budget=budget, budget_kind=budget_kind, per_token=pool_per_token,
        num_blocks=num_blocks,
    )
    engine = _OfflineEngine(
        model, kv=selected_kv, block_size=selected_block_size,
        num_blocks=pool_num_blocks,
    )
    if selected_kv == "paged":
        for request in requests:
            if _required_blocks(request, selected_block_size) > engine.num_blocks:
                raise ValueError(
                    f"요청 {request.id}가 필요로 하는 블록 수를 풀이 담을 수 없다"
                )

    # 자동 압박 선점도 캐시를 해제하도록 콜백을 연결한다. 기존 콜백은 유지한다.
    previous_on_preempt = scheduler._on_preempt

    def on_preempt(request: Request) -> None:
        engine.release(request.id)
        if previous_on_preempt is not None:
            previous_on_preempt(request)

    scheduler._on_preempt = on_preempt

    existing = list(scheduler.waiting) + list(scheduler.running)
    existing_ids = {request.id for request in existing}
    unknown = existing_ids - {request.id for request in requests}
    if unknown:
        raise ValueError(f"스케줄러에 재생 목록에 없는 요청이 있다: {sorted(unknown)}")
    pending = sorted(
        (request for request in requests if request.id not in existing_ids),
        key=lambda request: (request.arrival, request.id),
    )
    origin = min(request.arrival for request in requests)
    clock = origin
    index = 0
    logs: dict[int, dict] = {}
    step_timings: list[dict] = []
    iterations = 0
    batch_sizes: list[int] = []
    deferred: set[int] = set()
    failed_batches: set[tuple[int, ...]] = set()

    try:
        while index < len(pending) or scheduler.waiting or scheduler.running:
            if not scheduler.running:
                deferred.clear()
            if not scheduler.waiting and not scheduler.running and index < len(pending):
                clock = max(clock, pending[index].arrival)
            while index < len(pending) and pending[index].arrival <= clock + 1e-12:
                scheduler.submit(pending[index])
                index += 1
            batch = scheduler.schedule(skip=frozenset(deferred))
            if not batch and deferred and not scheduler.running:
                deferred.clear()
                batch = scheduler.schedule()
            if not batch:
                if index < len(pending):
                    clock = max(clock, pending[index].arrival)
                    continue
                if scheduler.waiting or scheduler.running:
                    raise ValueError("KV 예산이 부족해 요청을 끝낼 수 없다")
                break

            start = clock
            for request in batch:
                if request.id not in logs:
                    logs[request.id] = {
                        "id": request.id,
                        "arrival": request.arrival,
                        "start": start,
                        "first_token": None,
                        "finish": None,
                    }
            signature = tuple(request.id for request in batch)
            try:
                if step_cost_ns is None:
                    started_ns = time.perf_counter_ns()
                    engine.step(batch)
                    duration = max((time.perf_counter_ns() - started_ns) / 1e9, 1e-9)
                else:
                    engine.step(batch)
                    duration = float(step_cost_ns) / 1e9
            except NoFreeBlocksError as error:
                # 부분 캐시는 모두 비우고 가장 최근 요청부터 재계산한다.
                for request in batch:
                    engine.release(request.id)
                preempted = scheduler.preempt_latest()
                if preempted is None or signature in failed_batches:
                    raise ValueError("KV 예산이 부족해 요청을 끝낼 수 없다") from error
                failed_batches.add(signature)
                deferred.add(preempted.id)
                continue
            failed_batches.clear()
            step_timings.append({
                "duration_s": duration,
                "positions": {
                    request.id: len(request.generated) for request in batch
                },
            })
            clock = start + max(duration, 1e-9)
            iterations += 1
            batch_sizes.append(len(batch))
            finished = False
            for request in batch:
                entry = logs[request.id]
                if entry["first_token"] is None and request.generated:
                    entry["first_token"] = clock
                if request.status == FINISHED:
                    entry["finish"] = clock
                    finished = True
            if finished:
                deferred.clear()
    finally:
        scheduler._on_preempt = previous_on_preempt

    rows = []
    for request in sorted(requests, key=lambda item: item.id):
        entry = logs.get(request.id)
        if entry is None or entry["finish"] is None or entry["first_token"] is None:
            raise ValueError(f"요청 {request.id}가 끝나지 않았다")
        rows.append({
            "id": request.id,
            "arrival": entry["arrival"],
            "start": entry["start"],
            "first_token": entry["first_token"],
            "finish": entry["finish"],
            "e2e": entry["finish"] - entry["arrival"],
            "ttft": entry["first_token"] - entry["arrival"],
            "tokens": len(request.generated),
        })

    e2e = [row["e2e"] for row in rows]
    ttft = [row["ttft"] for row in rows]
    last_finish = max(row["finish"] for row in rows)
    elapsed = last_finish - origin
    if elapsed <= 0:
        raise ValueError(f"측정 시간이 0 이하다: {elapsed}")
    final_lengths = [len(request.prompt_ids) + len(request.generated) for request in requests]
    waste = fragmentation_stats(
        final_lengths, selected_block_size,
        max_lengths=final_lengths, current_lengths=final_lengths,
    )
    summary = {
        "n": len(rows),
        "time_s": elapsed,
        "throughput_req_s": len(rows) / elapsed,
        "p50_e2e_s": float(statistics.median(e2e)),
        "p95_e2e_s": _p95(e2e),
        "p95_ttft_s": _p95(ttft),
        "utilization": sum(batch_sizes) / (iterations * scheduler.max_batch),
        "iterations": iterations,
        "max_concurrency": max(batch_sizes),
        "preemptions": scheduler.preemptions,
        "reserved": waste["reserved"],
        "internal": waste["internal"],
        "external": waste["external"],
        "paged_internal": waste["paged_internal"] if selected_kv == "paged" else 0,
        "kv": selected_kv,
    }
    return {"requests": rows, "summary": summary, "step_timings": step_timings}
