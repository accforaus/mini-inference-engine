"""ch10 paged KV 캐시와 오프라인 서빙.

PagedKVCache는 KV를 블록 단위로 나눈 저장소다: 레이어별 [num_blocks, block_size, H_kv, d].
append·view 규약은 mie.kv.contiguous.ContiguousKVCache와 같다(k, v는 [B, H_kv, s_new, d],
뷰는 [B, H_kv, S, d]). 블록 테이블은 한 요청이 쓰는 블록 목록이고, 한 저장소를
여러 요청이 from_pool로 나눈다(요청마다 블록 테이블과 길이를 갖고 저장소는 공유).

serve_offline은 트레이스를 오프라인으로 재생한다. greedy(온도 0)이고 출력 길이는
트레이스의 output_len 그대로다(eos로 멈추지 않는다). chunked_prefill이 켜지면
ChunkedPrefillPolicy가 단계마다 decode를 먼저 하고 남은 예산에 prefill 조각을 넣는다.
prefix_cache가 켜지면 PrefixCache의 적중 블록을 그대로 쓰고 start_pos부터 prefill한다.
"""

import time
from dataclasses import dataclass, field

import torch

from mie.config import ModelConfig
from mie.engine.offline import _OfflineEngine
from mie.engine.request import FINISHED, Request, RUNNING
from mie.engine.scheduler import ChunkedPrefillPolicy, PrefillJob
from mie.kv.block_allocator import BlockAllocator
from mie.kv.prefix_cache import PrefixCache
from mie.sampling import greedy

__all__ = [
    "DEFAULT_BLOCK_SIZE",
    "DEFAULT_NUM_BLOCKS",
    "PagedKVCache",
    "RequestResult",
    "percentile",
    "serve_offline",
]

DEFAULT_BLOCK_SIZE = 16
DEFAULT_NUM_BLOCKS = 2048


def percentile(values: list[float], q: int) -> float:
    """nearest-rank 분위수. 정수식만 쓴다(mie.stats._p95_nearest_rank과 같은 규칙)."""
    if not values:
        raise ValueError("표본이 비어 있다")
    ordered = sorted(values)
    r = max(1, -(-q * len(ordered) // 100))
    return ordered[r - 1]


class PagedKVCache:
    """블록 단위 KV 캐시. append·view 규약은 ContiguousKVCache와 같다(배치는 1)."""

    def __init__(self, cfg: ModelConfig, *, block_size: int, num_blocks: int,
                 dtype: torch.dtype, device: str | torch.device = "cpu", batch: int = 1):
        if block_size < 1:
            raise ValueError(f"block_size는 1 이상이어야 한다: {block_size}")
        if num_blocks < 1:
            raise ValueError(f"num_blocks는 1 이상이어야 한다: {num_blocks}")
        if batch != 1:
            raise ValueError(f"paged 캐시는 배치 1만 지원한다(받은 것: {batch})")
        self.cfg = cfg
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.dtype = dtype
        self.batch = batch
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            # "cuda"는 할당하면 cuda:0에 잡히는데 장치 비교는 cuda != cuda:0이다.
            dev = torch.device("cuda", torch.cuda.current_device())
        self._device = dev
        shape = (num_blocks, block_size, cfg.num_key_value_heads, cfg.head_dim)
        self._k = [torch.empty(shape, dtype=dtype, device=dev)
                   for _ in range(cfg.num_hidden_layers)]
        self._v = [torch.empty(shape, dtype=dtype, device=dev)
                   for _ in range(cfg.num_hidden_layers)]
        self._table: list[int] = []
        self._len = 0
        self._allocator = None
        self._pcache = None
        self._owner = None

    @classmethod
    def from_pool(cls, pool: "PagedKVCache", block_table: list[int],
                  start_len: int = 0) -> "PagedKVCache":
        """다른 캐시의 저장소를 공유하고 자기 블록 테이블·길이를 갖는 요청 뷰를 만든다."""
        obj = cls.__new__(cls)
        obj.cfg = pool.cfg
        obj.block_size = pool.block_size
        obj.num_blocks = pool.num_blocks
        obj.dtype = pool.dtype
        obj.batch = pool.batch
        obj._device = pool._device
        obj._k = pool._k
        obj._v = pool._v
        obj._allocator = getattr(pool, "_allocator", None)
        obj._pcache = getattr(pool, "_pcache", None)
        obj._owner = None
        obj.set_block_table(block_table, start_len=start_len)
        return obj

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def seq_len(self) -> int:
        """저장된 토큰 수."""
        return self._len

    def set_block_table(self, block_ids: list[int], *, start_len: int = 0) -> None:
        for bid in block_ids:
            if not 0 <= bid < self.num_blocks:
                raise ValueError(f"블록 id가 범위를 벗어났다: {bid}")
        if len(set(block_ids)) != len(block_ids):
            raise ValueError(f"블록 테이블에 중복이 있다: {block_ids}")
        if start_len < 0:
            raise ValueError(f"start_len은 0 이상이어야 한다: {start_len}")
        if start_len > len(block_ids) * self.block_size:
            raise ValueError("start_len이 블록 테이블 용량을 넘는다")
        self._table = list(block_ids)
        self._len = start_len

    def _cow_if_needed(self, index: int) -> None:
        if self._allocator is None:
            return
        bid = self._table[index]
        if self._allocator.refcount(bid) <= 1:
            return
        if self._pcache is not None:
            new_bid = self._pcache.allocate_extra(1)[0]
        else:
            new_bid = self._allocator.allocate()
        try:
            for layer in range(self.cfg.num_hidden_layers):
                self._k[layer][new_bid].copy_(self._k[layer][bid])
                self._v[layer][new_bid].copy_(self._v[layer][bid])
            self._table[index] = new_bid
            owner = self._owner
            if owner is not None:
                owner.owned[index] = new_bid
                plan = owner.plan
                if plan is not None and index < len(plan.block_ids):
                    plan.block_ids[index] = new_bid
                    if index < len(plan.hit_block_ids):
                        plan.hit_block_ids[index] = new_bid
            self._allocator.release(bid)
        except Exception:
            if self._allocator.refcount(new_bid) > 0 and new_bid not in self._table:
                self._allocator.release(new_bid)
            raise

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """k, v: [B, H_kv, s_new, d]. 지금까지의 K, V 뷰 [B, H_kv, S, d]를 돌려준다.

        입력은 대상 풀과 겹치지 않아야 한다.
        """
        if not 0 <= layer < self.cfg.num_hidden_layers:
            raise ValueError(f"layer가 범위를 벗어났다: {layer}")
        if k.shape != v.shape:
            raise ValueError(f"k·v 모양 불일치: {k.shape} vs {v.shape}")
        if len(k.shape) != 4 or k.shape[0] != self.batch \
                or k.shape[1] != self.cfg.num_key_value_heads or k.shape[3] != self.cfg.head_dim:
            raise ValueError(f"k 모양이 [B, H_kv, s_new, d] 규약과 다르다: {tuple(k.shape)}")
        if k.dtype != self.dtype:
            raise ValueError(f"k dtype 불일치: {k.dtype} vs {self.dtype}")
        if v.dtype != self.dtype:
            raise ValueError(f"v dtype 불일치: {v.dtype} vs {self.dtype}")
        if k.device != self._device or v.device != self._device:
            raise ValueError(f"k·v device 불일치: {k.device}·{v.device} vs {self._device}")
        s_new = k.shape[2]
        if layer == 0:
            start = self._len
            self._len = start + s_new
        else:
            start = self._len - s_new
            if start < 0:
                raise ValueError("레이어 0보다 앞 레이어에 먼저 append했다")
        end = start + s_new
        need = (end + self.block_size - 1) // self.block_size
        if need > len(self._table):
            raise ValueError(
                f"블록 테이블 부족: 필요한 블록 {need}개, 테이블 {len(self._table)}개")
        if end > start:
            first_block = start // self.block_size
            last_block = (end - 1) // self.block_size
            for b in range(first_block, last_block + 1):
                self._cow_if_needed(b)
                bid = self._table[b]
                block_start = b * self.block_size
                segment_start = max(start, block_start)
                segment_end = min(end, block_start + self.block_size)
                offset = segment_start - block_start
                length = segment_end - segment_start
                source_start = segment_start - start
                source_end = source_start + length
                self._k[layer][bid, offset:offset + length].copy_(
                    k[0, :, source_start:source_end].transpose(0, 1)
                )
                self._v[layer][bid, offset:offset + length].copy_(
                    v[0, :, source_start:source_end].transpose(0, 1)
                )
        return self.view(layer)

    def view(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """현재까지의 K, V 뷰 [B, H_kv, S, d]. 블록 테이블 순서대로 모은다."""
        if not 0 <= layer < self.cfg.num_hidden_layers:
            raise ValueError(f"layer가 범위를 벗어났다: {layer}")
        n_blocks = (self._len + self.block_size - 1) // self.block_size
        table = self._table[:n_blocks]
        kv_shape = (self.cfg.num_key_value_heads, self.cfg.head_dim)
        k_all = self._k[layer][table].reshape(-1, *kv_shape)
        v_all = self._v[layer][table].reshape(-1, *kv_shape)
        k_view = k_all.transpose(0, 1).unsqueeze(0)[:, :, :self._len]
        v_view = v_all.transpose(0, 1).unsqueeze(0)[:, :, :self._len]
        return k_view, v_view


@dataclass
class RequestResult:
    """요청 하나의 결과.

    - ttft_s: 기존 모드에서는 재생 시작(t0)부터, round-robin 모드에서는
      요청 arrival부터 첫 토큰까지(대기 시간 포함).
    - itl_s: 인접한 출력 토큰 사이의 간격 목록(output_len-1개).
    - hit_blocks: prefix cache 적중 블록 수(cache 없으면 0).
    - prefill_tokens_between: 연속한 두 출력 토큰 사이에 다른 요청이 처리한
      prefill 토큰 수. round-robin 비교 모드에서 ITL 표본과 같은 길이다.
    - wait_s: round-robin 비교 모드에서 arrival부터 prefill 시작 시각(start)까지의
      대기 시간. prefill_s는 start부터 첫 토큰(first_token)까지의 시간이다.
    """

    id: int
    prompt_len: int
    output_ids: list[int]
    ttft_s: float
    itl_s: list[float]
    hit_blocks: int
    long: bool
    prefill_tokens_between: list[int] = field(default_factory=list)
    wait_s: float | None = None
    prefill_s: float | None = None


class _Request:
    """서빙 중 요청 상태 하나."""

    def __init__(self, idx: int, row: dict):
        self.idx = idx
        self.id = row.get("id", idx)
        self.prompt = [int(t) for t in row["prompt_ids"]]
        if not self.prompt:
            raise ValueError(f"요청 {self.id}의 프롬프트가 비어 있다")
        self.output_len = int(row["output_len"])
        if self.output_len < 1:
            raise ValueError(f"요청 {self.id}의 output_len이 1 미만이다: {self.output_len}")
        self.long = bool(row.get("long", False))
        self.phase = "prefill"
        self.prefill_from = 0     # prefill 시작 위치(적중 블록 수·전체 적중 보정에 따라 정한다)
        self.prefill_done = 0
        self.emitted: list[int] = []
        self.ts: list[float] = []
        self.rcache: PagedKVCache | None = None
        self.plan = None          # PrefixCache 계획(prefix 모드)
        self.hit_blocks = 0
        self.owned: list[int] = []  # 이 요청이 할당한 블록(해제할 목록)
        self.prefill_tokens_between: list[int] = []
        self.pending_prefill_tokens = 0
        self.arrival_time: float | None = None
        self.start_time: float | None = None


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _prepare(st: _Request, pool: PagedKVCache, pcache: PrefixCache | None,
             plain_alloc: BlockAllocator | None) -> None:
    """블록을 할당하고 요청 캐시 뷰를 만든다."""
    # 쓰는 위치 수는 prefill + decode 입력 = prompt + output_len - 1이고,
    # total은 그보다 1블록 큰 여유 분을 포함한 할당 기준이다.
    total = len(st.prompt) + st.output_len
    if pcache is not None:
        plan = pcache.lookup_and_allocate(st.prompt)
        st.plan = plan
        st.hit_blocks = len(plan.hit_block_ids)
        n_extra = max(0, _ceil_div(total, pool.block_size) - len(plan.block_ids))
        extras = pcache.allocate_extra(n_extra) if n_extra > 0 else []
        table = list(plan.block_ids) + extras
        st.owned = list(table)
        # 전체 적중(시작 위치가 프롬프트 끝)이면 마지막 토큰 하나를 다시 계산해
        # 로짓을 얻는다(KV는 같은 값으로 다시 쓰인다).
        st.prefill_from = min(plan.start_pos, len(st.prompt) - 1)
    else:
        assert plain_alloc is not None
        n = _ceil_div(total, pool.block_size)
        table = [plain_alloc.allocate() for _ in range(n)]
        st.owned = list(table)
        st.prefill_from = 0
    st.rcache = PagedKVCache.from_pool(pool, table, start_len=st.prefill_from)
    st.rcache._allocator = pcache.allocator if pcache is not None else plain_alloc
    st.rcache._pcache = pcache
    st.rcache._owner = st
    st.prefill_done = st.prefill_from


def _release(st: _Request, pcache: PrefixCache | None, plain_alloc: BlockAllocator | None) -> None:
    if pcache is not None and st.plan is not None:
        # extras까지 포함한 블록 표를 뒤에서부터 반환한다.
        for bid in reversed(st.owned[len(st.plan.block_ids):]):
            pcache.allocator.release(bid)
        pcache.release(st.plan)
    elif plain_alloc is not None:
        for bid in st.owned:
            plain_alloc.release(bid)


def _forward(st: _Request, model, ids: list[int], start_pos: int) -> torch.Tensor:
    tensor = torch.tensor([ids], dtype=torch.long, device=st.rcache.device)
    with torch.no_grad():
        return model(tensor, cache=st.rcache, start_pos=start_pos)


def _prefill_step(st: _Request, model, n: int, t0: float,
                  pcache: PrefixCache | None = None, *, clock=None) -> None:
    """prefill 토큰 n개를 돌린다. 마지막 조각이면 첫 토큰을 낸다(TTFT 시각).

    prefill이 끝나면 prefix cache에 해시를 등록한다(다음 요청이 적중할 수 있게).
    ``clock``은 비교 모드에서만 주입한다.
    """
    end = st.prefill_done + n
    logits = _forward(st, model, st.prompt[st.prefill_done:end], st.prefill_done)
    st.prefill_done = end
    if st.prefill_done >= len(st.prompt):
        if pcache is not None and st.plan is not None \
                and len(st.plan.hit_block_ids) < len(st.plan.hashes):
            pcache.register(st.plan)
        st.emitted.append(greedy(logits[0, -1]))
        now = time.perf_counter() if clock is None else clock()
        st.ts.append(now - t0)
        st.phase = "decode"


def _decode_step(st: _Request, model, t0: float, *, clock=None) -> None:
    logits = _forward(st, model, [st.emitted[-1]], st.rcache.seq_len)
    st.emitted.append(greedy(logits[0, -1]))
    now = time.perf_counter() if clock is None else clock()
    st.ts.append(now - t0)
    if len(st.emitted) >= st.output_len:
        st.phase = "done"


def _result(st: _Request) -> RequestResult:
    itl = [b - a for a, b in zip(st.ts, st.ts[1:])]
    wait_s = None
    prefill_s = None
    if st.arrival_time is not None and st.start_time is not None:
        wait_s = st.start_time - st.arrival_time
        if st.ts:
            prefill_s = st.ts[0] - wait_s
    return RequestResult(
        id=st.id,
        prompt_len=len(st.prompt),
        output_ids=list(st.emitted),
        ttft_s=st.ts[0],
        itl_s=itl,
        hit_blocks=st.hit_blocks,
        long=st.long,
        prefill_tokens_between=list(st.prefill_tokens_between),
        wait_s=wait_s,
        prefill_s=prefill_s,
    )


def _policy_actions(order: list[int], states: list[_Request],
                    token_budget: int | None) -> list[tuple[int, int]]:
    """기존 decode 우선·prefill FIFO 정책으로 한 단계를 만든다."""
    jobs = [
        PrefillJob(
            id=states[rid].idx,
            decoding=states[rid].phase == "decode",
            prefill_remaining=max(0, len(states[rid].prompt) - states[rid].prefill_done),
        )
        for rid in order
        if states[rid].phase != "done"
    ]
    if token_budget is None:
        token_budget = sum(
            1 if job.decoding else job.prefill_remaining for job in jobs
        )
    return ChunkedPrefillPolicy(token_budget).schedule(jobs)


def _pin_shared_write_blocks(states: list[_Request], actions: list[tuple[int, int]],
                             block_size: int) -> list[tuple[object, int]]:
    candidates: dict[int, object] = {}
    for rid, n in actions:
        st = states[rid]
        if st.phase == "done" or st.rcache is None or st.rcache._allocator is None:
            continue
        if n == 0:
            if not st.emitted:
                continue
            start = st.rcache.seq_len
            count = 1
        else:
            start = st.prefill_done
            count = n
        first = start // block_size
        last = (start + count - 1) // block_size
        for index in range(first, last + 1):
            if index < len(st.rcache._table):
                candidates.setdefault(st.rcache._table[index], st.rcache._allocator)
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


def _record_prefill_between(states: list[_Request], *, prefill_rid: int, n: int) -> None:
    """다른 요청의 prefill 후, 아직 다음 출력 토큰을 받지 못한 요청에 누적한다."""
    for st in states:
        if st.idx != prefill_rid and st.emitted and st.phase != "done":
            st.pending_prefill_tokens += n


def _wait_for_arrival(clock, target: float) -> float:
    """도착 시각까지 시계를 진행시키고 현재 시각을 돌려준다."""
    while True:
        now = float(clock())
        if now + 1e-12 >= target:
            return now
        if clock is time.perf_counter:
            time.sleep(target - now)
            continue
        advance = getattr(clock, "advance", None)
        if advance is not None:
            advance(target - now)
            continue
        # advance 메서드가 없는 가짜 콜백은 호출할 때마다 시각이 진행해야 한다.
        next_now = float(clock())
        if next_now > now:
            continue
        raise ValueError("도착 시각까지 주입한 시계가 진행하지 않는다")


def _emit_request_diagnostic(diagnostic, st: _Request, arrival: float,
                             starts: dict[int, float], token_budget: int | None,
                             status: str, emitted: set[int]) -> None:
    if st.idx in emitted:
        return
    start = starts.get(st.idx)
    first_token = arrival + st.ts[0] if st.ts else None
    event = {
        "event": "request",
        "id": st.id,
        "arrival": arrival,
        "start": start,
        "first_token": first_token,
        "wait_s": None if start is None else start - arrival,
        "prefill_s": (
            None if start is None or first_token is None
            else first_token - start
        ),
        "status": status,
        "token_budget": token_budget,
    }
    emitted.add(st.idx)
    diagnostic(event)


def _serve_round_robin(model, cfg: ModelConfig, rows: list[dict], *,
                       prefix_cache: bool, token_budget: int | None,
                       dtype: torch.dtype, device: str | torch.device,
                       block_size: int, num_blocks: int, clock,
                       max_batch: int | None = None,
                       diagnostic=None) -> list[RequestResult]:
    """비교용 round-robin 재생. 도착과 입장은 예산과 무관하게 같은 순서다."""
    pool = PagedKVCache(cfg, block_size=block_size, num_blocks=num_blocks,
                        dtype=dtype, device=device, batch=1)
    pcache = PrefixCache(num_blocks=num_blocks, block_size=block_size) if prefix_cache else None
    plain_alloc = None if prefix_cache else BlockAllocator(num_blocks, block_size)
    states = [_Request(i, row) for i, row in enumerate(rows)]
    arrivals = [float(row.get("arrival", 0.0)) for row in rows]
    origin = float(clock())
    arrival_times = [origin + arrival for arrival in arrivals]
    pending = sorted(range(len(states)), key=lambda i: (arrivals[i], i))
    next_pending = 0
    active: list[int] = []

    diagnostic_starts: dict[int, float] = {}
    diagnostic_emitted: set[int] = set()

    try:
        while next_pending < len(states) or active:
            now = float(clock())
            while next_pending < len(states) \
                    and arrival_times[pending[next_pending]] <= now + 1e-12:
                rid = pending[next_pending]
                next_pending += 1
                states[rid].arrival_time = arrival_times[rid]
                if max_batch is None:
                    _prepare(states[rid], pool, pcache, plain_alloc)
                active.append(rid)
            if not active:
                if next_pending < len(states):
                    _wait_for_arrival(clock, arrival_times[pending[next_pending]])
                    continue
                break

            order = list(active) if max_batch is None else list(active[:max_batch])
            actions = _policy_actions(order, states, token_budget)
            if not actions:
                raise RuntimeError("비교 라운드에 실행할 요청이 없다")
            done: set[int] = set()
            pinned = _pin_shared_write_blocks(states, actions, block_size)
            try:
                for rid, n in actions:
                    st = states[rid]
                    if st.phase == "done":
                        continue
                    if n == 0:
                        st.prefill_tokens_between.append(st.pending_prefill_tokens)
                        st.pending_prefill_tokens = 0
                        _decode_step(st, model, arrival_times[rid], clock=clock)
                    else:
                        if st.start_time is None:
                            st.start_time = float(clock())
                        if diagnostic is not None and rid not in diagnostic_starts:
                            diagnostic_starts[rid] = st.start_time
                        if max_batch is not None and st.rcache is None:
                            # 정책이 실제로 선택한 prefill 전에만 해시·조회를 한다.
                            _prepare(st, pool, pcache, plain_alloc)
                        _prefill_step(st, model, n, arrival_times[rid], pcache, clock=clock)
                        _record_prefill_between(states, prefill_rid=rid, n=n)
                    if len(st.emitted) >= st.output_len:
                        st.phase = "done"
                    if st.phase == "done":
                        _release(st, pcache, plain_alloc)
                        done.add(rid)
                        if diagnostic is not None:
                            _emit_request_diagnostic(
                                diagnostic, st, arrival_times[rid], diagnostic_starts,
                                token_budget, "complete", diagnostic_emitted,
                            )
            finally:
                for allocator, bid in reversed(pinned):
                    allocator.release(bid)

            active = [rid for rid in active if rid not in done]
    finally:
        if diagnostic is not None:
            end = float(clock())
            for rid, arrival in enumerate(arrival_times):
                if arrival <= end + 1e-12:
                    _emit_request_diagnostic(
                        diagnostic, states[rid], arrival, diagnostic_starts,
                        token_budget, "incomplete", diagnostic_emitted,
                    )

    return [_result(st) for st in states]


def _fused_forward_supported(model) -> bool:
    """기존 Transformer가 한 번에 여러 요청 조각을 계산할 수 있는지 확인한다."""
    return all(
        hasattr(model, name)
        for name in ("blocks", "embed_weight", "final_norm", "lm_head_weight")
    )


def _serve_fused_round_robin(model, cfg: ModelConfig, rows: list[dict], *,
                             prefix_cache: bool, token_budget: int | None,
                             dtype: torch.dtype, device: str | torch.device,
                             block_size: int, num_blocks: int, clock,
                             max_batch: int | None = None,
                             diagnostic=None) -> list[RequestResult]:
    """도착·시계·결과 기록은 유지하고 모델 실행만 offline 엔진으로 묶는다.

    요청은 도착해도 바로 prefix lookup하지 않는다. `_OfflineEngine`이 실제
    실행 목록을 고른 뒤 첫 execution에서만 블록을 준비한다.
    """
    del cfg, dtype, device  # 엔진이 모델의 cfg·dtype·device를 사용한다.
    states = [_Request(i, row) for i, row in enumerate(rows)]
    requests = [
        Request(
            st.id, float(rows[st.idx].get("arrival", 0.0)),
            list(st.prompt), st.output_len,
        )
        for st in states
    ]
    by_id = {request.id: request for request in requests}
    if len(by_id) != len(requests):
        raise ValueError("재생 요청 id가 중복이다")
    index_by_id = {st.id: st.idx for st in states}
    engine = _OfflineEngine(
        model, kv="paged", block_size=block_size, num_blocks=num_blocks,
        prefix_cache=prefix_cache, token_budget=token_budget,
    )
    arrivals = [float(row.get("arrival", 0.0)) for row in rows]
    origin = float(clock())
    arrival_times = [origin + arrival for arrival in arrivals]
    pending = sorted(range(len(states)), key=lambda i: (arrivals[i], i))
    next_pending = 0
    active: list[int] = []
    diagnostic_starts: dict[int, float] = {}
    diagnostic_emitted: set[int] = set()

    try:
        while next_pending < len(states) or active:
            now = float(clock())
            while next_pending < len(states) \
                    and arrival_times[pending[next_pending]] <= now + 1e-12:
                rid = pending[next_pending]
                next_pending += 1
                states[rid].arrival_time = arrival_times[rid]
                active.append(rid)
            if not active:
                if next_pending < len(states):
                    _wait_for_arrival(clock, arrival_times[pending[next_pending]])
                    continue
                break

            execution = active if max_batch is None else active[:max_batch]
            started = float(clock())
            # 융합 forward는 모든 조각을 계산한 뒤에야 토큰을 낸다. 따라서
            # 이번 round 시작 때 decode 중이던 요청만 다른 prefill을 누적한다.
            pre_round_decoding = {
                rid for rid in active
                if states[rid].emitted and states[rid].phase != "done"
            }
            chosen = engine.step_advanced([requests[rid] for rid in execution])
            finished = float(clock())
            actions = list(engine.last_actions or [])
            if not actions:
                raise RuntimeError("융합 재생 round에 실행할 요청이 없다")

            for request_id, count in actions:
                if count > 0:
                    prefill_rid = index_by_id[request_id]
                    for rid in pre_round_decoding:
                        if rid != prefill_rid:
                            states[rid].pending_prefill_tokens += count

            # 모델 호출이 끝난 뒤 actions 순서대로 기존 결과 기록을 갱신한다.
            for request_id, count in actions:
                rid = index_by_id[request_id]
                st = states[rid]
                if count == 0:
                    st.prefill_tokens_between.append(st.pending_prefill_tokens)
                    st.pending_prefill_tokens = 0
                elif st.start_time is None:
                    st.start_time = started
                    if diagnostic is not None:
                        diagnostic_starts[rid] = started
                if request_id in chosen:
                    st.emitted = list(requests[rid].generated)
                    st.ts.append(finished - arrival_times[rid])
                    st.phase = (
                        "done" if len(st.emitted) >= st.output_len else "decode"
                    )
                if st.phase == "done" and diagnostic is not None:
                    _emit_request_diagnostic(
                        diagnostic, st, arrival_times[rid], diagnostic_starts,
                        token_budget, "complete", diagnostic_emitted,
                    )

            # 실행되지 않은 요청과 전처리 상태도 엔진에서 읽어 맞춘다.
            for rid in active:
                request = requests[rid]
                st = states[rid]
                st.emitted = list(request.generated)
                state = engine.states.get(request.id)
                if state is not None:
                    st.prefill_done = state.prefill_done
                    if state.plan is not None:
                        st.plan = state.plan
                        st.hit_blocks = len(state.plan.hit_block_ids)
                elif request.id in engine._hit_tokens_by_request:
                    st.hit_blocks = (
                        engine._hit_tokens_by_request[request.id] // block_size
                    )
                if len(st.emitted) >= st.output_len:
                    st.phase = "done"
                elif st.emitted:
                    st.phase = "decode"
                else:
                    st.phase = "prefill"
            active = [rid for rid in active if states[rid].phase != "done"]
    finally:
        if diagnostic is not None:
            end = float(clock())
            for rid, arrival in enumerate(arrival_times):
                if arrival <= end + 1e-12:
                    _emit_request_diagnostic(
                        diagnostic, states[rid], arrival, diagnostic_starts,
                        token_budget, "incomplete", diagnostic_emitted,
                    )

    return [_result(st) for st in states]


def serve_offline(model, cfg: ModelConfig, trace, *,
                  prefix_cache: bool = False, chunked_prefill: bool = False,
                  token_budget: int | None = None, dtype: torch.dtype | None = None,
                  device: str | torch.device = "cpu",
                  block_size: int = DEFAULT_BLOCK_SIZE,
                  num_blocks: int = DEFAULT_NUM_BLOCKS,
                  round_robin: bool = False, clock=None,
                  max_batch: int | None = None,
                  diagnostic=None) -> list[RequestResult]:
    """트레이스(dict 또는 row 목록)를 오프라인 재생하고 요청별 결과를 돌려준다.

    - prefix_cache=True: PrefixCache를 써서 적중 블록을 재사용한다.
    - chunked_prefill=True: token_budget 단계당 예산으로 decode 우선·prefill FIFO.
    - round_robin=True: 비교 전용 라운드 스케줄러를 쓴다. token_budget=None은
      prefill을 한 단계에 통째 처리하는 무제한 기준이고, 유한 예산은 조각 prefill이다.
    - max_batch는 round_robin 재생에서 동시에 실행할 요청 수의 상한이다. 1이면
      앞 요청이 끝난 뒤 다음 도착 요청을 시작한다.
    - clock은 round_robin=True에서만 주입하는 시계 콜백이다.
    - diagnostic은 round_robin=True에서만 요청 시각과 상태를 콜백에 알린다.
    - 기존 모드의 ttft_s는 재생 시작부터, round_robin 모드의 ttft_s는 요청 arrival부터 잰다.
    """
    rows = trace["rows"] if isinstance(trace, dict) else list(trace)
    if not rows:
        raise ValueError("트레이스에 요청이 없다")
    if diagnostic is not None and not round_robin:
        raise ValueError("diagnostic은 round_robin=True와 함께만 쓸 수 있다")
    if max_batch is not None:
        if type(max_batch) is not int or max_batch < 1:
            raise ValueError(f"max_batch는 1 이상의 정수이거나 None이어야 한다: {max_batch!r}")
        if not round_robin:
            raise ValueError("max_batch는 round_robin=True와 함께만 쓸 수 있다")
    if round_robin:
        if token_budget is not None and (type(token_budget) is not int or token_budget < 1):
            raise ValueError(f"token_budget은 1 이상의 정수이거나 None이어야 한다: {token_budget!r}")
        if dtype is None:
            dtype = model.dtype
        selected_clock = time.perf_counter if clock is None else clock
        if _fused_forward_supported(model):
            return _serve_fused_round_robin(
                model, cfg, rows, prefix_cache=prefix_cache, token_budget=token_budget,
                dtype=dtype, device=device, block_size=block_size, num_blocks=num_blocks,
                clock=selected_clock, max_batch=max_batch, diagnostic=diagnostic,
            )
        return _serve_round_robin(
            model, cfg, rows, prefix_cache=prefix_cache, token_budget=token_budget,
            dtype=dtype, device=device, block_size=block_size, num_blocks=num_blocks,
            clock=selected_clock, max_batch=max_batch, diagnostic=diagnostic,
        )
    if chunked_prefill and token_budget is None:
        raise ValueError("chunked_prefill에는 token_budget이 필요하다")
    if not chunked_prefill and token_budget is not None:
        raise ValueError("token_budget은 chunked_prefill과 함께만 쓴다")
    if clock is not None:
        raise ValueError("clock은 round_robin=True와 함께만 쓸 수 있다")
    if dtype is None:
        dtype = model.dtype
    pool = PagedKVCache(cfg, block_size=block_size, num_blocks=num_blocks,
                        dtype=dtype, device=device, batch=1)
    pcache = PrefixCache(num_blocks=num_blocks, block_size=block_size) if prefix_cache else None
    plain_alloc = None if prefix_cache else BlockAllocator(num_blocks, block_size)

    states = [_Request(i, row) for i, row in enumerate(rows)]
    t0 = time.perf_counter()

    if not chunked_prefill:
        # 요청마다 한 번에: prefill 통째로 → decode 반복.
        for st in states:
            _prepare(st, pool, pcache, plain_alloc)
            _prefill_step(st, model, len(st.prompt) - st.prefill_done, t0, pcache)
            while st.phase == "decode" and len(st.emitted) < st.output_len:
                _decode_step(st, model, t0)
            _release(st, pcache, plain_alloc)
        return [_result(st) for st in states]

    # 조각 prefill: 한 단계에 decode를 먼저 하고 남은 예산에 prefill 조각을 넣는다.
    policy = ChunkedPrefillPolicy(token_budget)
    for st in states:
        _prepare(st, pool, pcache, plain_alloc)
    alive = list(states)
    while alive:
        jobs = [PrefillJob(id=st.idx, decoding=st.phase == "decode",
                           prefill_remaining=max(0, len(st.prompt) - st.prefill_done))
                for st in alive]
        actions = policy.schedule(jobs)
        for rid, n in actions:
            st = states[rid]
            if st.phase == "done":
                continue
            if n == 0:
                _decode_step(st, model, t0)
            else:
                _prefill_step(st, model, n, t0, pcache)
            if st.phase == "done":
                _release(st, pcache, plain_alloc)
        alive = [st for st in states if st.phase != "done"]
    return [_result(st) for st in states]