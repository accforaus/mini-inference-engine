"""기능 플래그로 앞 장 생성 루프를 묶는 통합 엔진.

기본 생성은 기존 선택적 배치 루프를 유지한다. 캐시 없는 판은 전체 문맥을 다시
계산하고, paged 판은 기존 오프라인 엔진을 재사용한다. prefix cache와 chunked
prefill은 ch10의 요청 상태와 policies를 같은 Engine API로 연결한다.
"""

from dataclasses import dataclass
import time

import torch
import torch.nn.functional as F

from mie.engine.request import FINISHED, Request
from mie.kv.contiguous import ContiguousKVCache
from mie.model.attention import attention_cached
from mie.model.layers import apply_rope, rope_cos_sin

DEFAULT_BLOCK_SIZE = 16
DEFAULT_NUM_BLOCKS = 2048
DEFAULT_TOKEN_BUDGET = 256

__all__ = ["Engine", "EngineConfig"]


@dataclass
class EngineConfig:
    """생성 경로를 선택하는 플래그와 paged 캐시 설정."""

    kv_cache: bool = True
    continuous: bool = True
    paged: bool = False
    prefix_cache: bool = False
    chunked_prefill: bool = False
    token_budget: int | None = DEFAULT_TOKEN_BUDGET
    block_size: int = DEFAULT_BLOCK_SIZE
    num_blocks: int = DEFAULT_NUM_BLOCKS

    def __post_init__(self):
        for name in ("kv_cache", "continuous", "paged", "prefix_cache", "chunked_prefill"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name}는 bool이어야 한다")
        if self.token_budget is not None and (
            type(self.token_budget) is not int or self.token_budget < 1
        ):
            raise ValueError(f"token_budget은 1 이상의 정수여야 한다: {self.token_budget!r}")
        if type(self.block_size) is not int or self.block_size < 1:
            raise ValueError(f"block_size는 1 이상의 정수여야 한다: {self.block_size!r}")
        if type(self.num_blocks) is not int or self.num_blocks < 1:
            raise ValueError(f"num_blocks는 1 이상의 정수여야 한다: {self.num_blocks!r}")


class Engine:
    def __init__(self, model, config: EngineConfig | None = None):
        self.model = model
        self.cfg = model.cfg
        self.config = config if config is not None else EngineConfig()
        self.caches: dict[int, object] = {}
        self.last_prefix_hits = 0
        self.last_kv_usage = 0.0
        self._paged_engine = None
        self._special_pool = None
        self._special_prefix = None
        self._special_plain_allocator = None

    @property
    def _uses_paged(self) -> bool:
        # prefix·chunked는 paged 저장소를 필요로 하므로 paged를 암묵적으로 활성화한다.
        return self.config.kv_cache and (
            self.config.paged or self.config.prefix_cache or self.config.chunked_prefill
        )

    def _get_paged_engine(self):
        if self._paged_engine is None:
            from mie.engine.offline import _OfflineEngine

            self._paged_engine = _OfflineEngine(
                self.model,
                kv="paged",
                block_size=self.config.block_size,
                num_blocks=self.config.num_blocks,
            )
            self.caches = self._paged_engine.caches
        return self._paged_engine

    def release(self, request_id: int) -> None:
        if self._paged_engine is not None:
            self._paged_engine.release(request_id)
            return
        self.caches.pop(request_id, None)

    def _segments(self, requests):
        """연속 캐시 판에서 (id, 넣을 토큰, 시작 위치, 캐시)를 만든다."""
        segs = []
        for r in requests:
            cache = self.caches.get(r.id)
            if cache is None:
                cache = ContiguousKVCache(
                    self.cfg, batch=1, dtype=self.model.dtype, impl="prealloc",
                    max_seq=len(r.prompt_ids) + r.output_len,
                    device=self.model.device,
                )
                self.caches[r.id] = cache
                tokens = list(r.prompt_ids)
                start = 0
            else:
                if not r.generated:
                    raise ValueError(f"캐시는 있는데 생성 토큰이 없다: 요청 {r.id}")
                tokens = [r.generated[-1]]
                start = cache.seq_len
            segs.append((r.id, tokens, start, cache))
        return segs

    def _nocache_logits(self, requests) -> dict[int, torch.Tensor]:
        result = {}
        for request in requests:
            ids = list(request.prompt_ids) + list(request.generated)
            if not ids:
                raise ValueError(f"요청 {request.id}에 입력 토큰이 없다")
            output = self.model(torch.tensor([ids], dtype=torch.long, device=self.model.device))
            if hasattr(output, "logits"):
                logits = output.logits
            elif isinstance(output, (tuple, list)):
                logits = output[0]
            else:
                logits = output
            if logits.ndim == 3:
                if logits.shape[0] != 1:
                    raise ValueError("캐시 없는 step은 배치 1 출력을 기대한다")
                logits = logits[0]
            elif logits.ndim == 1:
                logits = logits.unsqueeze(0)
            if logits.ndim != 2:
                raise ValueError(f"모델 출력이 [seq, vocab] 형태가 아니다: {tuple(logits.shape)}")
            result[request.id] = logits
        return result

    @torch.no_grad()
    def step_logits(self, requests) -> dict[int, torch.Tensor]:
        """요청 묶음을 한 iteration으로 돌려 요청별 로짓 [L, V]을 돌려준다."""
        if not requests:
            return {}
        if not self.config.continuous and len(requests) > 1:
            result = {}
            for request in requests:
                result.update(self.step_logits([request]))
            return result
        if not self.config.kv_cache:
            return self._nocache_logits(requests)
        if self._uses_paged:
            return self._get_paged_engine().step_logits(requests)

        model = self.model
        cfg = self.cfg
        segs = self._segments(requests)
        dev = model.device

        flat_ids: list[int] = []
        positions: list[torch.Tensor] = []
        for _rid, tokens, start, _cache in segs:
            flat_ids.extend(tokens)
            positions.append(torch.arange(start, start + len(tokens), device=dev))
        ids = torch.tensor(flat_ids, dtype=torch.long, device=dev)
        pos = torch.cat(positions, dim=0)

        x = model.embed_weight[ids]  # [T, H]
        cos, sin = rope_cos_sin(pos, cfg.head_dim, cfg.rope_theta, dtype=x.dtype)
        cos = cos.unsqueeze(1)  # [T, 1, d]
        sin = sin.unsqueeze(1)

        for layer, block in enumerate(model.blocks):
            total = x.shape[0]
            h = block.input_norm(x)
            q = F.linear(h, block.q_weight).view(total, cfg.num_attention_heads, cfg.head_dim)
            k = F.linear(h, block.k_weight).view(total, cfg.num_key_value_heads, cfg.head_dim)
            v = F.linear(h, block.v_weight).view(total, cfg.num_key_value_heads, cfg.head_dim)
            if cfg.qk_norm:
                q = block.q_norm(q)
                k = block.k_norm(k)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

            attn_parts = []
            offset = 0
            for _rid, tokens, start, cache in segs:
                length = len(tokens)
                q_seg = q[offset:offset + length].permute(1, 0, 2).unsqueeze(0)
                k_seg = k[offset:offset + length].permute(1, 0, 2).unsqueeze(0)
                v_seg = v[offset:offset + length].permute(1, 0, 2).unsqueeze(0)
                k_all, v_all = cache.append(layer, k_seg, v_seg)
                attn = attention_cached(q_seg, k_all, v_all, q_start=start)
                attn_parts.append(
                    attn[0].permute(1, 0, 2).reshape(length, cfg.num_attention_heads * cfg.head_dim)
                )
                offset += length
            attn_flat = torch.cat(attn_parts, dim=0)
            x = x + F.linear(attn_flat, block.o_weight)
            x = x + block.mlp(block.post_norm(x))

        x = model.final_norm(x)
        logits = F.linear(x, model.lm_head_weight)
        out: dict[int, torch.Tensor] = {}
        offset = 0
        for rid, tokens, _start, _cache in segs:
            length = len(tokens)
            out[rid] = logits[offset:offset + length]
            offset += length
        return out

    def step(self, requests) -> dict[int, int]:
        """한 iteration을 돌려 greedy 토큰 하나씩 붙이고 완료 요청 캐시를 놓는다."""
        logits = self.step_logits(requests)
        chosen: dict[int, int] = {}
        for r in requests:
            token = int(torch.argmax(logits[r.id][-1]).item())
            r.generated.append(token)
            chosen[r.id] = token
            if len(r.generated) >= r.output_len:
                r.status = FINISHED
                self.release(r.id)
        return chosen

    def generate(self, prompt_ids, output_len, *, on_first_token=None, on_token=None) -> list[int]:
        """하나의 요청을 greedy로 생성하고 생성된 토큰 id 목록을 돌려준다."""
        prompt_ids = list(prompt_ids)
        request = Request(0, 0.0, prompt_ids, output_len)
        self.last_prefix_hits = 0
        self.last_kv_usage = 0.0
        first = False

        def emit(token):
            nonlocal first
            if not first and on_first_token is not None:
                on_first_token()
                first = True
            if on_token is not None:
                on_token(token)

        if self.config.kv_cache and (
            self.config.prefix_cache or self.config.chunked_prefill
        ):
            return self._generate_paged_special(prompt_ids, output_len, emit)

        while request.status != FINISHED:
            before = len(request.generated)
            self.step([request])
            for index in range(before, len(request.generated)):
                if self.config.kv_cache:
                    max_seq = len(prompt_ids) + output_len
                    self.last_kv_usage = min(1.0, (len(prompt_ids) + index) / max_seq)
                emit(request.generated[index])
        return list(request.generated)

    def _special_state(self):
        """ch10의 paged 저장소와 prefix 할당기를 Engine 수명 동안 유지한다."""
        if self._special_pool is None:
            from mie.engine import paged_serve as paged_serve
            from mie.kv.block_allocator import BlockAllocator
            from mie.kv.prefix_cache import PrefixCache

            self._special_pool = paged_serve.PagedKVCache(
                self.cfg,
                block_size=self.config.block_size,
                num_blocks=self.config.num_blocks,
                dtype=self.model.dtype,
                device=self.model.device,
            )
            if self.config.prefix_cache:
                self._special_prefix = PrefixCache(
                    num_blocks=self.config.num_blocks,
                    block_size=self.config.block_size,
                )
                self._special_plain_allocator = None
            else:
                self._special_prefix = None
                self._special_plain_allocator = BlockAllocator(
                    self.config.num_blocks, self.config.block_size
                )
        return self._special_pool, self._special_prefix, self._special_plain_allocator

    def _generate_paged_special(self, prompt_ids, output_len, emit) -> list[int]:
        """ch10의 prefill·decode 함수를 재사용해 prefix 적중을 Engine에 유지한다."""
        from mie.engine import paged_serve as paged_serve
        from mie.engine.scheduler import ChunkedPrefillPolicy, PrefillJob

        pool, pcache, plain_allocator = self._special_state()
        state = paged_serve._Request(0, {
            "id": 0,
            "prompt_ids": prompt_ids,
            "output_len": output_len,
        })
        paged_serve._prepare(state, pool, pcache, plain_allocator)
        max_seq = len(prompt_ids) + output_len

        def emit_new(before):
            for index in range(before, len(state.emitted)):
                self.last_kv_usage = min(1.0, (len(prompt_ids) + index) / max_seq)
                emit(state.emitted[index])

        try:
            if not self.config.chunked_prefill:
                before = len(state.emitted)
                paged_serve._prefill_step(
                    state, self.model, len(state.prompt) - state.prefill_done,
                    time.perf_counter(), pcache,
                )
                emit_new(before)
                while state.phase == "decode" and len(state.emitted) < output_len:
                    before = len(state.emitted)
                    paged_serve._decode_step(state, self.model, time.perf_counter())
                    emit_new(before)
            else:
                budget = self.config.token_budget
                if budget is None:
                    budget = DEFAULT_TOKEN_BUDGET
                policy = ChunkedPrefillPolicy(budget)
                alive = [state]
                while alive:
                    jobs = [PrefillJob(
                        id=0,
                        decoding=state.phase == "decode",
                        prefill_remaining=max(0, len(state.prompt) - state.prefill_done),
                    )]
                    actions = policy.schedule(jobs)
                    if not actions:
                        raise RuntimeError("chunked prefill이 다음 단계를 만들지 못했다")
                    for request_id, count in actions:
                        if request_id != 0 or state.phase == "done":
                            continue
                        before = len(state.emitted)
                        if count == 0:
                            paged_serve._decode_step(state, self.model, time.perf_counter())
                        else:
                            paged_serve._prefill_step(
                                state, self.model, count, time.perf_counter(), pcache,
                            )
                        emit_new(before)
                        if len(state.emitted) >= output_len:
                            state.phase = "done"
                    alive = [state] if state.phase != "done" else []

            result = paged_serve._result(state)
            self.last_prefix_hits = result.hit_blocks
            return list(state.emitted)
        finally:
            paged_serve._release(state, pcache, plain_allocator)
