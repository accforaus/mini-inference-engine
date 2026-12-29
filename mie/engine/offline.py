"""가상 시계로 실제 모델 step을 반복하는 오프라인 트레이스 재생."""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass, field
from numbers import Real

import torch
import torch.nn.functional as F

from mie.engine.request import FINISHED, Request
from mie.engine.scheduler import ChunkedPrefillPolicy, PrefillJob
from mie.kv.block_allocator import NoFreeBlocksError
from mie.kv.block_table import BlockTable
from mie.kv.contiguous import ContiguousKVCache
from mie.kv.paged_cache import PagedKVCache
from mie.kv.prefix_cache import PrefillPlan, PrefixCache
from mie.model.attention import attention_cached, attention_naive, attention_paged
from mie.model.layers import apply_rope, rope_cos_sin
from sim.kv_cache import kv_bytes_per_token
from sim.paged_kv import (
    fragmentation_stats,
    time_weighted_fragmentation_stats,
)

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


def _required_blocks(
    request: Request, block_size: int, slot_tokens: int | None = None,
) -> int:
    if slot_tokens is not None:
        raise ValueError("paged KV 캐시에는 slot_tokens를 사용할 수 없다")
    length = len(request.prompt_ids) + request.output_len
    return (length + block_size - 1) // block_size


@dataclass
class _ReplayState:
    """조각 prefill과 prefix 등록에 필요한 요청 하나의 실행 상태다."""

    request: Request
    cache: PagedKVCache
    plan: PrefillPlan | None
    prefill_done: int
    prefill_target: int
    decoding: bool = False
    registered: bool = False
    registered_blocks: int = 0
    registered_ids: list[int] = field(default_factory=list)


class _OfflineEngine:
    """요청별 캐시를 유지하며 한 iteration의 새 토큰을 선택적 배치로 계산한다."""

    def __init__(
        self, model, *, kv: str, block_size: int, num_blocks: int | None,
        slot_tokens: int | None = None, prefix_cache: bool = False,
        token_budget: int | None = None,
    ):
        self.model = model
        self.cfg = model.cfg
        self.kv = kv
        self.block_size = block_size
        if kv not in ("contiguous", "paged", "none"):
            raise ValueError(f"kv는 contiguous, paged 또는 none이어야 한다: {kv!r}")
        if kv == "paged" and slot_tokens is not None:
            raise ValueError("paged KV 캐시에는 slot_tokens를 사용할 수 없다")
        if slot_tokens is not None and (type(slot_tokens) is not int or slot_tokens < 1):
            raise ValueError(f"slot_tokens는 1 이상의 int여야 한다: {slot_tokens!r}")
        if not isinstance(prefix_cache, bool):
            raise TypeError(f"prefix_cache는 bool이어야 한다: {prefix_cache!r}")
        if token_budget is not None and (
            type(token_budget) is not int or token_budget < 1
        ):
            raise ValueError(f"token_budget은 1 이상의 int이거나 None이어야 한다: {token_budget!r}")
        if (prefix_cache or token_budget is not None) and kv != "paged":
            raise ValueError("prefix_cache와 token_budget은 paged KV 캐시에서만 사용할 수 있다")
        self.slot_tokens = slot_tokens
        self.prefix_cache = prefix_cache
        self.token_budget = token_budget
        self.caches: dict[int, ContiguousKVCache | PagedKVCache] = {}
        self.states: dict[int, _ReplayState] = {}
        self._pool: PagedKVCache | None = None
        self._allocator = None
        self._prefix: PrefixCache | None = None
        self._hit_tokens_by_request: dict[int, int] = {}
        self.prefill_chunks = 0
        self.last_processed: list[int] | None = None
        self.last_segments = None
        self.last_actions = None
        if kv == "paged":
            if type(num_blocks) is not int or num_blocks < 1:
                raise ValueError(f"num_blocks는 1 이상의 int여야 한다: {num_blocks!r}")
            self._pool = PagedKVCache(
                self.cfg, block_size, num_blocks, model.dtype, device=model.device,
            )
            self._allocator = self._pool.allocator
            if prefix_cache:
                self._prefix = PrefixCache(num_blocks, block_size)
                # PrefixCache와 요청 캐시는 같은 물리 블록 할당기를 써야 한다.
                self._prefix.allocator = self._allocator

    @property
    def num_blocks(self) -> int | None:
        return None if self._pool is None else self._pool.num_blocks

    def _new_cache(self, request: Request):
        final_length = len(request.prompt_ids) + request.output_len
        if self.kv == "paged" and self.slot_tokens is not None:
            raise ValueError("paged KV 캐시에는 slot_tokens를 사용할 수 없다")
        if self.slot_tokens is not None and final_length > self.slot_tokens:
            raise ValueError(
                f"요청 {request.id}의 최종 길이 {final_length}가 "
                f"slot_tokens {self.slot_tokens}보다 크다"
            )
        if self.kv == "contiguous":
            max_seq = final_length if self.slot_tokens is None else self.slot_tokens
            return ContiguousKVCache(
                self.cfg, batch=1, dtype=self.model.dtype, impl="prealloc",
                max_seq=max_seq, device=self.model.device,
            )
        table = BlockTable(self._allocator, self.block_size)
        return PagedKVCache.from_pool(self._pool, table, start_len=0)

    @property
    def prefix_hit_tokens(self) -> int:
        return sum(self._hit_tokens_by_request.values())

    def _snapshot_allocator(self):
        if self._allocator is None:
            return None
        return (
            self._allocator.refcounts,
            self._allocator.free_blocks,
            tuple(self._allocator._in_free),
        )

    def _restore_allocator(self, snapshot) -> None:
        if snapshot is None:
            return
        refcounts, free_blocks, in_free = snapshot
        self._allocator._refcount[:] = refcounts
        self._allocator._free.clear()
        self._allocator._free.extend(free_blocks)
        self._allocator._in_free[:] = in_free

    def prepare(self, request: Request) -> None:
        """새로 입장한 요청의 블록 표와 prefill 시작 위치를 만든다."""
        if self.kv != "paged":
            return
        state = self.states.get(request.id)
        if state is not None and state.cache is not None:
            return
        if request.id in self.caches or request.id in self.states:
            self.release(request.id)

        required = _required_blocks(request, self.block_size, slot_tokens=self.slot_tokens)
        # 재개한 요청은 이미 뽑은 생성 토큰의 K/V까지 다시 채워 다음 로짓을 얻는다.
        target = len(request.prompt_ids) + len(request.generated)
        allocator_snapshot = self._snapshot_allocator()
        prefix_snapshot = None
        if self._prefix is not None:
            prefix_snapshot = (
                dict(self._prefix._hash_to_block),
                dict(self._prefix._block_hash),
            )
        try:
            if self._prefix is None:
                plan = None
                initial = 0
                table = BlockTable(self._allocator, self.block_size)
                table.ensure_capacity(required)
                table.set_length(initial)
            else:
                plan = self._prefix.lookup_and_allocate(request.prompt_ids)
                extra_count = max(0, required - len(plan.block_ids))
                extras = self._prefix.allocate_extra(extra_count) if extra_count else []
                table = BlockTable(self._allocator, self.block_size)
                for bid in plan.block_ids + extras:
                    table._append_owned(bid)
                # 전체가 적중해도 마지막 프롬프트 토큰은 로짓을 위해 다시 계산한다.
                initial = min(plan.start_pos, len(request.prompt_ids) - 1)
                table.set_length(initial)
            cache = PagedKVCache.from_pool(self._pool, table, start_len=initial)
        except Exception:
            self._restore_allocator(allocator_snapshot)
            if prefix_snapshot is not None:
                self._prefix._hash_to_block = prefix_snapshot[0]
                self._prefix._block_hash = prefix_snapshot[1]
            raise

        registered_blocks = 0
        registered_ids: list[int] = []
        if plan is not None:
            # 이미 적중한 블록은 캐시에 등록돼 있다. 전체 적중으로 마지막
            # 토큰을 다시 계산하는 경우에는 그 블록을 다시 등록할 수 있게 남긴다.
            registered_blocks = min(len(plan.hashes), initial // self.block_size)
            registered_ids = list(cache.block_table[:registered_blocks])
        self.states[request.id] = _ReplayState(
            request=request,
            cache=cache,
            plan=plan,
            prefill_done=initial,
            prefill_target=target,
            registered=plan is not None and registered_blocks >= len(plan.hashes),
            registered_blocks=registered_blocks,
            registered_ids=registered_ids,
        )
        self.caches[request.id] = cache
        if plan is not None and request.id not in self._hit_tokens_by_request:
            # 같은 요청을 선점 후 재개해도 적중률에는 한 번만 계산한다.
            self._hit_tokens_by_request[request.id] = (
                len(plan.hit_block_ids) * self.block_size
            )

    def release(self, request_id: int) -> None:
        state = self.states.pop(request_id, None)
        cache = self.caches.pop(request_id, None)
        if cache is None and state is not None:
            cache = state.cache
        if cache is not None and hasattr(cache, "free"):
            cache.free()

    def _segments(self, requests: list[Request]):
        if self.kv == "none":
            segments = []
            for request in requests:
                tokens = list(request.prompt_ids) + list(request.generated)
                if not tokens:
                    raise ValueError(f"요청 {request.id}에 입력 토큰이 없다")
                segments.append((request.id, tokens, 0, None))
            return segments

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
        pinned = self._shared_write_pins(segments)
        try:
            result = {}
            for request_id, tokens, start, cache in segments:
                ids = torch.tensor([tokens], dtype=torch.long, device=self.model.device)
                output = self.model(ids, cache=cache, start_pos=start)
                result[request_id] = self._logits(output)
            return result
        finally:
            for allocator, bid in reversed(pinned):
                allocator.release(bid)

    def _fused_forward_supported(self) -> bool:
        return all(
            hasattr(self.model, name)
            for name in ("blocks", "embed_weight", "final_norm", "lm_head_weight")
        )

    def _shared_write_pins(self, segments) -> list[tuple[object, int]]:
        """forward 전에 여러 요청이 쓰는 블록에 임시 참조를 건다.

        한 요청이 CoW하면 원래 블록의 참조가 줄고, 같은 forward의 다음 요청은
        공유였던 사실을 잃는다. 임시 참조를 유지하면 각 요청이 원래 블록을
        각각 복사한 뒤 writes를 수행할 수 있다.
        """
        if self.kv != "paged":
            return []
        candidates: dict[int, object] = {}
        for _request_id, tokens, start, cache in segments:
            allocator = getattr(cache, "allocator", None) if cache is not None else None
            if allocator is None or not tokens:
                continue
            first = start // self.block_size
            last = (start + len(tokens) - 1) // self.block_size
            table = cache.block_table
            for index in range(first, last + 1):
                if index < len(table):
                    candidates.setdefault(table[index], allocator)
        pinned: list[tuple[object, int]] = []
        try:
            for bid, allocator in candidates.items():
                if allocator.refcount(bid) <= 1:
                    continue
                allocator.use(bid)
                pinned.append((allocator, bid))
            return pinned
        except Exception:
            for allocator, bid in reversed(pinned):
                allocator.release(bid)
            raise

    def _forward_segments(self, segments) -> dict[int, torch.Tensor]:
        if not self._fused_forward_supported():
            return self._forward_segments_impl(segments)
        pinned = self._shared_write_pins(segments)
        try:
            return self._forward_segments_impl(segments)
        finally:
            for allocator, bid in reversed(pinned):
                allocator.release(bid)

    @torch.no_grad()
    def _forward_segments_impl(self, segments) -> dict[int, torch.Tensor]:
        """한 번의 fused forward로 여러 요청 조각의 로짓을 계산한다."""
        if not self._fused_forward_supported():
            if len(segments) > 1:
                raise ValueError(
                    "multiple segments require a model with fused forward support"
                )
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
                if self.kv == "none":
                    attention = attention_naive(q_segment, k_segment, v_segment, causal=True)
                else:
                    keys, values = cache.append(layer, k_segment, v_segment)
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

    @torch.no_grad()
    def step_logits(self, requests: list[Request]) -> dict[int, torch.Tensor]:
        if not requests:
            self.last_processed = []
            self.last_segments = []
            return {}
        segments = self._segments(requests)
        self.last_processed = [request.id for request in requests]
        self.last_segments = segments
        if not self._fused_forward_supported():
            return self._single_request_logits(segments)
        return self._forward_segments(segments)

    def _advanced_actions(self, requests: list[Request]):
        ordered = sorted(requests, key=lambda request: (request.arrival, request.id))
        decode_ids: list[int] = []
        prefill_requests: list[Request] = []
        for request in ordered:
            state = self.states.get(request.id)
            if state is None:
                # 아직 실행되지 않은 요청은 이곳에서 lookup하지 않는다.
                prefill_requests.append(request)
                continue
            remaining = 0 if state.decoding else max(
                0, state.prefill_target - state.prefill_done
            )
            if not state.decoding and remaining == 0:
                if not request.generated:
                    raise ValueError(f"요청 {request.id}에 prefill할 토큰이 없다")
                state.decoding = True
            if state.decoding:
                decode_ids.append(request.id)
            else:
                prefill_requests.append(request)

        budget = self.token_budget
        if budget is not None and budget < 1:
            raise ValueError("활성 요청에 배분할 토큰 예산이 없다")
        actions: list[tuple[int, int]] = []
        remaining_budget = budget
        if remaining_budget is None:
            actions.extend((request_id, 0) for request_id in decode_ids)
        else:
            for request_id in decode_ids[:remaining_budget]:
                actions.append((request_id, 0))
            remaining_budget -= len(actions)

        # ChunkedPrefillPolicy와 같은 decode 우선·prefill FIFO 순서를 유지한다.
        # 예산에 들어오는 prefill 요청만 prepare하므로, 미실행 요청의 prefix
        # lookup과 블록 할당이 앞당겨지지 않는다.
        for request in prefill_requests:
            if remaining_budget is not None and remaining_budget <= 0:
                break
            state = self.states.get(request.id)
            if state is None:
                self.prepare(request)
                state = self.states[request.id]
            remaining = max(0, state.prefill_target - state.prefill_done)
            if remaining == 0:
                if not request.generated:
                    raise ValueError(f"요청 {request.id}에 prefill할 토큰이 없다")
                state.decoding = True
                if remaining_budget is None or remaining_budget >= 1:
                    actions.append((request.id, 0))
                    if remaining_budget is not None:
                        remaining_budget -= 1
                continue
            count = remaining if remaining_budget is None else min(
                remaining, remaining_budget
            )
            if count <= 0:
                break
            actions.append((request.id, count))
            if remaining_budget is not None:
                remaining_budget -= count
        return actions

    def _register_prefix(self, state: _ReplayState) -> None:
        """forward가 끝난 뒤 계산이 끝난 가득 찬 블록만 등록한다."""
        plan = state.plan
        if self._prefix is None or plan is None:
            return
        current_ids = state.cache.block_table
        if state.prefill_done >= len(state.request.prompt_ids):
            target = len(plan.hashes)
        else:
            target = min(len(plan.hashes), state.prefill_done // self.block_size)
        if len(current_ids) < target:
            raise ValueError("prefix 등록에 필요한 블록 표가 부족하다")
        while len(state.registered_ids) < state.registered_blocks:
            state.registered_ids.append(current_ids[len(state.registered_ids)])

        # CoW로 블록 ID가 바뀔 수 있으므로 이미 등록한 앞부분도 현재 ID와 비교한다.
        for index in range(target):
            bid = current_ids[index]
            if (
                index < state.registered_blocks
                and index < len(state.registered_ids)
                and state.registered_ids[index] == bid
            ):
                continue
            current_plan = PrefillPlan(
                hit_block_ids=[],
                new_block_ids=[bid],
                block_ids=[bid],
                hashes=[plan.hashes[index]],
                last_hash=plan.hashes[index],
                start_pos=index * self.block_size,
            )
            self._prefix.register(current_plan)
            if index < len(state.registered_ids):
                state.registered_ids[index] = bid
            else:
                state.registered_ids.append(bid)
            state.registered_blocks = max(state.registered_blocks, index + 1)
        state.registered = target >= len(plan.hashes)

    @torch.no_grad()
    def step_advanced(self, requests: list[Request]) -> dict[int, int]:
        """한 forward에 decode를 먼저 넣고 남은 예산으로 prefill을 실행한다."""
        if not requests:
            self.last_processed = []
            self.last_segments = []
            self.last_actions = []
            return {}
        if any(len(request.generated) >= request.output_len for request in requests):
            raise ValueError("이미 완료된 요청을 실행할 수 없다")
        active = list(requests)
        actions = self._advanced_actions(active)
        self.last_actions = list(actions)
        by_id = {request.id: request for request in active}
        segments = []
        for request_id, count in actions:
            request = by_id[request_id]
            state = self.states[request_id]
            if count == 0:
                if not request.generated:
                    raise ValueError(f"요청 {request_id}에 decode 입력 토큰이 없다")
                tokens = [request.generated[-1]]
                start = state.cache.seq_len
            else:
                start = state.prefill_done
                end = start + count
                if end > state.prefill_target:
                    raise ValueError(f"요청 {request_id}의 prefill 예산이 대상을 넘는다")
                tokens = []
                for position in range(start, end):
                    if position < len(request.prompt_ids):
                        tokens.append(request.prompt_ids[position])
                    else:
                        generated_index = position - len(request.prompt_ids)
                        if generated_index >= len(request.generated):
                            raise ValueError(f"요청 {request_id}에 생성 토큰 입력이 없다")
                        tokens.append(request.generated[generated_index])
            if start != state.cache.seq_len:
                raise ValueError(
                    f"요청 {request_id}의 캐시 길이 {state.cache.seq_len}과 "
                    f"입력 위치 {start}가 다르다"
                )
            segments.append((request_id, tokens, start, state.cache))

        self.last_processed = [request_id for request_id, _count in actions]
        self.last_segments = segments
        # actions가 비어 있으면 forward도 하지 않고, 정상적인 예산에서는 하나 이상이다.
        if not segments:
            logits = {}
        elif self._fused_forward_supported():
            logits = self._forward_segments(segments)
        else:
            logits = self._single_request_logits(segments)
        chosen: dict[int, int] = {}

        def emit(request: Request) -> None:
            token = int(torch.argmax(logits[request.id][-1]).item())
            request.generated.append(token)
            chosen[request.id] = token
            if len(request.generated) >= request.output_len:
                request.status = FINISHED
                self.release(request.id)

        for request_id, count in actions:
            request = by_id[request_id]
            state = self.states.get(request_id)
            if state is None:
                continue
            if count == 0:
                emit(request)
                continue
            state.prefill_done += count
            if state.cache.seq_len != state.prefill_done:
                raise ValueError(f"요청 {request_id}의 prefill 길이가 일치하지 않는다")
            self.prefill_chunks += 1
            if self._prefix is not None and state.plan is not None:
                # forward가 끝난 뒤 현재 조각까지 계산된 가득 찬 블록을 등록한다.
                self._register_prefix(state)
            if state.prefill_done >= state.prefill_target:
                # 이 요청의 prefill이 끝나지 않은 다른 요청은 emit하지 않는다.
                state.decoding = True
                emit(request)
        return chosen

    def step(self, requests: list[Request]) -> dict[int, int]:
        if self.prefix_cache or self.token_budget is not None:
            return self.step_advanced(requests)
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
    slot_tokens: int | None = None,
) -> int | None:
    if kv == "paged" and slot_tokens is not None:
        raise ValueError("paged KV 캐시에는 slot_tokens를 사용할 수 없다")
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
        size = sum(
            _required_blocks(request, block_size, slot_tokens=slot_tokens)
            for request in requests
        )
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
    slot_tokens: int | None = None,
    summary_contract: str = "legacy",
    prefix_cache: bool = False,
    token_budget: int | None = None,
    schedule_step_ns: Real | None = None,
) -> dict:
    """요청을 가상 시계에 맞춰 넣고 실제 greedy model step을 반복한다.

    반환값은 ``requests`` 행 목록과 ``summary`` 딕셔너리다. ``step_cost_ns``를
    주면 실제 측정 대신 고정된 iteration 비용으로 가상 시계를 진행한다.
    ``schedule_step_ns``를 주면 도착과 배치 계획의 시계만 단계마다 이 값만큼
    진행하고, ``step_timings``의 ``duration_s``는 실제 측정값을 유지한다.
    """
    requests = list(requests)
    if summary_contract not in ("legacy", "ch09"):
        raise ValueError(f"summary_contract는 legacy 또는 ch09여야 한다: {summary_contract!r}")
    if not requests:
        raise ValueError("재생할 요청이 비어 있다")
    if any(not isinstance(request, Request) for request in requests):
        raise TypeError("requests는 Request 목록이어야 한다")
    if len({request.id for request in requests}) != len(requests):
        raise ValueError("재생 요청 id가 중복이다")
    if step_cost_ns is not None:
        _positive_real(step_cost_ns, "step_cost_ns")
    if step_cost_ns is not None and schedule_step_ns is not None:
        raise ValueError("step_cost_ns와 schedule_step_ns는 함께 쓸 수 없다")
    if schedule_step_ns is not None:
        _positive_real(schedule_step_ns, "schedule_step_ns")
    scheduler_kv = getattr(scheduler, "kv", "contiguous")
    if kv is not None and scheduler_kv != kv and not (
        kv == "none" and scheduler_kv == "contiguous"
    ):
        raise ValueError(
            f"replay kv {kv!r}와 scheduler kv {scheduler_kv!r}가 다르다"
        )
    selected_kv = scheduler_kv if kv is None else kv
    if selected_kv not in ("contiguous", "paged", "none"):
        raise ValueError(f"kv는 contiguous, paged 또는 none이어야 한다: {selected_kv!r}")
    if not isinstance(prefix_cache, bool):
        raise TypeError(f"prefix_cache는 bool이어야 한다: {prefix_cache!r}")
    if token_budget is not None and (
        type(token_budget) is not int or token_budget < 1
    ):
        raise ValueError(f"token_budget은 1 이상의 int이거나 None이어야 한다: {token_budget!r}")
    if (prefix_cache or token_budget is not None) and selected_kv != "paged":
        raise ValueError("prefix_cache와 token_budget은 paged KV 캐시에서만 사용할 수 있다")
    if getattr(scheduler, "admission", "final") == "current" and selected_kv != "paged":
        raise ValueError("admission='current'은 paged KV 캐시에서만 사용할 수 있다")
    scheduler_block_size = getattr(scheduler, "block_size", 16)
    if block_size is not None and scheduler_block_size != block_size:
        raise ValueError(
            f"replay block_size {block_size!r}와 scheduler block_size "
            f"{scheduler_block_size!r}가 다르다"
        )
    selected_block_size = scheduler_block_size if block_size is None else block_size
    if type(selected_block_size) is not int or selected_block_size < 1:
        raise ValueError(f"block_size는 1 이상의 int여야 한다: {selected_block_size!r}")
    scheduler_slot = getattr(scheduler, "slot_tokens", None)
    if selected_kv == "paged" and (slot_tokens is not None or scheduler_slot is not None):
        raise ValueError("paged KV 캐시에는 slot_tokens를 사용할 수 없다")
    if slot_tokens is None:
        selected_slot_tokens = scheduler_slot
    elif scheduler_slot is not None and slot_tokens != scheduler_slot:
        raise ValueError(
            f"replay slot_tokens {slot_tokens}와 scheduler slot_tokens "
            f"{scheduler_slot}가 다르다"
        )
    else:
        selected_slot_tokens = slot_tokens
    if selected_slot_tokens is not None:
        if type(selected_slot_tokens) is not int or selected_slot_tokens < 1:
            raise ValueError(
                f"slot_tokens는 1 이상의 int여야 한다: {selected_slot_tokens!r}"
            )
        scheduler.slot_tokens = selected_slot_tokens
        for request in requests:
            final_length = len(request.prompt_ids) + request.output_len
            if final_length > selected_slot_tokens:
                raise ValueError(
                    f"요청 {request.id}의 최종 길이 {final_length}가 "
                    f"slot_tokens {selected_slot_tokens}보다 크다"
                )
    if selected_kv != "none":
        scheduler.kv = selected_kv
    # nocache는 엔진만 끄고 scheduler는 기존 contiguous 입장 규칙을 유지한다.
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
        num_blocks=num_blocks, slot_tokens=selected_slot_tokens,
    )
    engine_kwargs = {
        "kv": selected_kv, "block_size": selected_block_size,
        "num_blocks": pool_num_blocks,
    }
    if selected_slot_tokens is not None:
        engine_kwargs["slot_tokens"] = selected_slot_tokens
    if prefix_cache:
        engine_kwargs["prefix_cache"] = True
    if token_budget is not None:
        engine_kwargs["token_budget"] = token_budget
    engine = _OfflineEngine(model, **engine_kwargs)
    if selected_kv == "paged":
        for request in requests:
            if _required_blocks(
                request, selected_block_size, slot_tokens=selected_slot_tokens,
            ) > engine.num_blocks:
                raise ValueError(
                    f"요청 {request.id}가 필요로 하는 블록 수를 풀이 담을 수 없다"
                )

    # 자동 압박 선점도 캐시를 해제하도록 콜백을 연결한다. 기존 콜백은 유지한다.
    previous_on_preempt = scheduler._on_preempt

    def on_preempt(request: Request) -> None:
        had_cache = request.id in getattr(engine, "caches", {})
        engine.release(request.id)
        if had_cache:
            scheduler.recomputed_tokens = getattr(scheduler, "recomputed_tokens", 0) + (
                len(request.prompt_ids) + len(request.generated)
            )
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
    waste_samples: list[dict] = []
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
            waste_sample = None
            prefill_by_id = {
                request.id: len(request.generated) == 0 for request in batch
            }
            current_lengths_by_id = {
                request.id: len(request.prompt_ids) + len(request.generated)
                for request in batch
            }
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
                    if request.id in engine.caches:
                        scheduler.recomputed_tokens = getattr(
                            scheduler, "recomputed_tokens", 0,
                        ) + len(request.prompt_ids) + len(request.generated)
                    engine.release(request.id)
                preempted = scheduler.preempt_latest()
                if preempted is None or signature in failed_batches:
                    raise ValueError("KV 예산이 부족해 요청을 끝낼 수 없다") from error
                failed_batches.add(signature)
                deferred.add(preempted.id)
                continue
            failed_batches.clear()
            segments = getattr(engine, "last_segments", None)
            if segments is None:
                active_batch = batch
            else:
                active_ids = {segment[0] for segment in segments}
                active_batch = [
                    request for request in batch if request.id in active_ids
                ]
            if not active_batch:
                raise ValueError("실행된 forward 세그먼트가 없다")
            if summary_contract == "ch09":
                final_lengths = [
                    len(request.prompt_ids) + request.output_len
                    for request in active_batch
                ]
                waste_sample = {
                    "final_lengths": final_lengths,
                    "max_lengths": [
                        selected_slot_tokens if selected_slot_tokens is not None else length
                        for length in final_lengths
                    ],
                    "current_lengths": [
                        current_lengths_by_id[request.id] for request in active_batch
                    ],
                    "duration_s": duration,
                }
                waste_samples.append(waste_sample)
            prefill = [prefill_by_id[request.id] for request in active_batch]
            if all(prefill):
                kind = "prefill"
            elif any(prefill):
                kind = "mixed"
            else:
                kind = "decode"
            step_timings.append({
                "duration_s": duration,
                "kind": kind,
                "positions": {
                    request.id: len(request.generated) for request in active_batch
                },
            })
            if schedule_step_ns is None:
                clock = start + max(duration, 1e-9)
            else:
                clock = start + float(schedule_step_ns) / 1e9
            iterations += 1
            batch_sizes.append(len(active_batch))
            finished = False
            for request in active_batch:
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
    if summary_contract == "ch09":
        waste = time_weighted_fragmentation_stats(waste_samples, selected_block_size)
        if selected_kv != "paged":
            waste["paged_internal_avg"] = 0
            waste["paged_internal_max"] = 0
        if getattr(scheduler, "admission", "final") == "current":
            # current 입장에는 최종 길이 예약이 없으므로 reserved 열을 0으로 정의한다.
            waste["reserved_avg"] = 0
            waste["reserved_max"] = 0
    else:
        final_lengths = [
            len(request.prompt_ids) + len(request.generated) for request in requests
        ]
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
        "blocked_by_budget": getattr(scheduler, "blocked_by_budget", 0),
        "blocked_by_batch": getattr(scheduler, "blocked_by_batch", 0),
        "preemptions": scheduler.preemptions,
    }
    if summary_contract == "ch09":
        summary["recomputed_tokens"] = getattr(scheduler, "recomputed_tokens", 0)
    if summary_contract == "ch09":
        summary.update({
            "reserved_avg": waste["reserved_avg"],
            "reserved_max": waste["reserved_max"],
            "internal_avg": waste["internal_avg"],
            "internal_max": waste["internal_max"],
            "external": waste["external"],
            "paged_internal_avg": waste["paged_internal_avg"],
            "paged_internal_max": waste["paged_internal_max"],
        })
    else:
        summary.update({
            "reserved": waste["reserved"],
            "internal": waste["internal"],
            "external": waste["external"],
            "paged_internal": waste["paged_internal"] if selected_kv == "paged" else 0,
        })
    summary["kv"] = selected_kv
    if prefix_cache or token_budget is not None:
        prompt_tokens = sum(len(request.prompt_ids) for request in requests)
        summary["prefix_hit_rate"] = (
            getattr(engine, "prefix_hit_tokens", 0) / prompt_tokens
            if prefix_cache and prompt_tokens else None
        )
        summary["prefill_chunks"] = (
            getattr(engine, "prefill_chunks", 0) if token_budget is not None else None
        )
    return {
        "requests": rows,
        "summary": summary,
        "step_timings": step_timings,
        "prefix_hit_tokens_by_request": dict(
            getattr(engine, "_hit_tokens_by_request", {})
        ),
    }
