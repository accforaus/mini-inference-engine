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
from dataclasses import dataclass

import torch

from mie.config import ModelConfig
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

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """k, v: [B, H_kv, s_new, d]. 지금까지의 K, V 뷰 [B, H_kv, S, d]를 돌려준다."""
        if not 0 <= layer < self.cfg.num_hidden_layers:
            raise ValueError(f"layer가 범위를 벗어났다: {layer}")
        if k.shape != v.shape:
            raise ValueError(f"k·v 모양 불일치: {k.shape} vs {v.shape}")
        if len(k.shape) != 4 or k.shape[0] != self.batch \
                or k.shape[1] != self.cfg.num_key_value_heads or k.shape[3] != self.cfg.head_dim:
            raise ValueError(f"k 모양이 [B, H_kv, s_new, d] 규약과 다르다: {tuple(k.shape)}")
        if k.dtype != self.dtype:
            raise ValueError(f"k dtype 불일치: {k.dtype} vs {self.dtype}")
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
        for pos in range(start, end):
            b, off = pos // self.block_size, pos % self.block_size
            bid = self._table[b]
            self._k[layer][bid, off] = k[0, :, pos - start]
            self._v[layer][bid, off] = v[0, :, pos - start]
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

    - ttft_s: 재생 시작(t0)부터 첫 토큰까지(앞 요청을 기다린 시간 포함).
    - itl_s: 인접한 출력 토큰 사이의 간격 목록(output_len-1개).
    - hit_blocks: prefix cache 적중 블록 수(cache 없으면 0).
    """

    id: int
    prompt_len: int
    output_ids: list[int]
    ttft_s: float
    itl_s: list[float]
    hit_blocks: int
    long: bool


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
        self.owned: list[int] = []  # 이 요청이 할당한 블록(해제할 목록)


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
    st.prefill_done = st.prefill_from


def _release(st: _Request, pcache: PrefixCache | None, plain_alloc: BlockAllocator | None) -> None:
    if pcache is not None and st.plan is not None:
        pcache.release(st.plan)
        for bid in st.owned[len(st.plan.block_ids):]:
            pcache.allocator.release(bid)
    elif plain_alloc is not None:
        for bid in st.owned:
            plain_alloc.release(bid)


def _forward(st: _Request, model, ids: list[int], start_pos: int) -> torch.Tensor:
    tensor = torch.tensor([ids], dtype=torch.long, device=st.rcache.device)
    with torch.no_grad():
        return model(tensor, cache=st.rcache, start_pos=start_pos)


def _prefill_step(st: _Request, model, n: int, t0: float,
                  pcache: PrefixCache | None = None) -> None:
    """prefill 토큰 n개를 돌린다. 마지막 조각이면 첫 토큰을 낸다(TTFT 시각).

    prefill이 끝나면 prefix cache에 해시를 등록한다(다음 요청이 적중할 수 있게).
    """
    end = st.prefill_done + n
    logits = _forward(st, model, st.prompt[st.prefill_done:end], st.prefill_done)
    st.prefill_done = end
    if st.prefill_done >= len(st.prompt):
        if pcache is not None and st.plan is not None:
            pcache.register(st.plan)
        st.emitted.append(greedy(logits[0, -1]))
        st.ts.append(time.perf_counter() - t0)
        st.phase = "decode"


def _decode_step(st: _Request, model, t0: float) -> None:
    logits = _forward(st, model, [st.emitted[-1]], st.rcache.seq_len)
    st.emitted.append(greedy(logits[0, -1]))
    st.ts.append(time.perf_counter() - t0)
    if len(st.emitted) >= st.output_len:
        st.phase = "done"


def _result(st: _Request) -> RequestResult:
    itl = [b - a for a, b in zip(st.ts, st.ts[1:])]
    return RequestResult(
        id=st.id,
        prompt_len=len(st.prompt),
        output_ids=list(st.emitted),
        ttft_s=st.ts[0],
        itl_s=itl,
        hit_blocks=len(st.plan.hit_block_ids) if st.plan is not None else 0,
        long=st.long,
    )


def serve_offline(model, cfg: ModelConfig, trace, *,
                  prefix_cache: bool = False, chunked_prefill: bool = False,
                  token_budget: int | None = None, dtype: torch.dtype | None = None,
                  device: str | torch.device = "cpu",
                  block_size: int = DEFAULT_BLOCK_SIZE,
                  num_blocks: int = DEFAULT_NUM_BLOCKS) -> list[RequestResult]:
    """트레이스(dict 또는 row 목록)를 오프라인 재생하고 요청별 결과를 돌려준다.

    - prefix_cache=True: PrefixCache를 써서 적중 블록을 재사용한다.
    - chunked_prefill=True: token_budget 단계당 예산으로 decode 우선·prefill FIFO.
    - ttft_s는 재생 시작부터 첫 토큰까지(앞 요청을 기다린 시간 포함).
    """
    rows = trace["rows"] if isinstance(trace, dict) else list(trace)
    if not rows:
        raise ValueError("트레이스에 요청이 없다")
    if chunked_prefill and token_budget is None:
        raise ValueError("chunked_prefill에는 token_budget이 필요하다")
    if not chunked_prefill and token_budget is not None:
        raise ValueError("token_budget은 chunked_prefill과 함께만 쓴다")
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