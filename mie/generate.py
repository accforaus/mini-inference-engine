"""캐시 없는 생성 루프와 ch04 캐시 생성.

ch01의 순전파는 HF 모델로 대신한다(ch02에서 엔진 순전파로 교체한다).
시계는 time.perf_counter_ns()다: 단계 앞뒤에서 읽은 두 정수의 차이고,
cuda면 읽기 직전에 torch.cuda.synchronize()를 부른다.

ch04(메모 6.2절): prefill()/decode_step() 분리, mode("none"·"cat"·"prealloc"),
run_interleaved()(번갈아 실행), teacher_forced_logits().
"""

import time
from dataclasses import dataclass, field
from typing import Callable

import torch
from torch import Tensor

from mie.kv.contiguous import ContiguousKVCache, Mode
from mie.sampling import SamplingConfig, sample
from sim.prng import Mulberry32

__all__ = [
    "CPU_THREADS",
    "ForwardFn",
    "GenerateResult",
    "generate",
    "prefill",
    "decode_step",
    "run_interleaved",
    "teacher_forced_logits",
]

CPU_THREADS = 4  # CPU 스레드 수 고정. 지연 레코드 실측과 같은 조건이다.

ForwardFn = Callable[[Tensor], Tensor]     # ids[1, S] -> logits[1, S, V]


@dataclass
class GenerateResult:
    prompt_ids: list[int]
    new_ids: list[int]
    prefill_ns: int                        # 프롬프트 처리 + 첫 토큰(위치 P) 시간
    step_ns: list[int]                     # decode 단계만. step_ns[i]는 위치 P+1+i 토큰의 시간
    kv_report: list[tuple[int, int]] = field(default_factory=list)
    # cache 판에서 report_seqs의 길이에 도달할 때마다 (seq, nbytes). 공식값은 넣지 않는다.


def _sync_if_cuda(device) -> None:
    """cuda 장치면 시계를 읽기 직전에 부르는 동기화다(ch03 하네스의 sync와 같다)."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def prefill(model, ids: Tensor, cache: ContiguousKVCache) -> Tensor:
    """프롬프트 전체를 한 번에 넣는다. 배치 1은 `[1, S, V]`, 배치 B는 `[B, S, V]`를 돌려준다.

    K, V는 cache에 붙는다. 입력의 배치 크기는 cache.batch와 같아야 한다.
    """
    if not isinstance(ids, Tensor) or ids.dim() != 2:
        raise ValueError(f"ids는 [B, S] 모양이어야 한다: {getattr(ids, 'shape', None)}")
    if ids.shape[0] != cache.batch:
        raise ValueError(f"ids 배치 {ids.shape[0]} != cache.batch {cache.batch}")
    return model(ids, cache=cache, start_pos=0)


def decode_step(model, token: int | Tensor, cache: ContiguousKVCache) -> Tensor:
    """새 토큰을 넣는다. 토큰 하나는 `[1, 1, V]`, 배치 텐서는 `[B, 1, V]`를 돌려준다.

    K, V는 cache에 붙는다. 배치 텐서는 1차원 [B] 모양이고 cache.batch와 같아야 한다.
    """
    if isinstance(token, Tensor):
        if token.dim() != 1 or token.shape[0] != cache.batch:
            raise ValueError(f"토큰 배치는 [B] 모양이고 cache.batch와 같아야 한다: {tuple(token.shape)}")
        ids = token.to(device=cache.device, dtype=torch.long).reshape(-1, 1)
    else:
        if cache.batch != 1:
            raise ValueError(f"토큰 하나는 cache.batch가 1이어야 한다: {cache.batch}")
        ids = torch.tensor([[token]], device=cache.device)
    return model(ids, cache=cache, start_pos=cache.seq_len)


def generate(
    forward: ForwardFn,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    sampling: SamplingConfig,
    eos_id: int | None = None,
    mode: Mode = "none",
    cache: ContiguousKVCache | None = None,
    report_seqs: list[int] | None = None,
    device: str | torch.device = "cpu",
) -> GenerateResult:
    """생성한다. mode가 "none"이면 캐시 없이 매 단계 전체 문맥을 다시 순전파한다.

    mode가 "cat" 또는 "prealloc"이면 cache에 K, V를 붙이고 새 토큰만 순전파한다.
    forward는 cache/start_pos 인자를 받아야 한다(우리 엔진 규약).

    eos_id를 주면 eos를 뽑을 때 멈춘다(eos는 new_ids에 포함한다).
    eos_id가 None이면 항상 max_new_tokens개를 만든다. --timing은 eos_id=None을 쓴다:
    뽑은 eos를 그대로 다음 입력으로 넣어 계속하고, 로짓은 바꾸지 않는다.

    report_seqs를 주면 cache 길이가 그 값에 도달할 때마다 (seq, nbytes)를 kv_report에 넣는다.
    device는 입력 id 텐서를 만들 장치다(모델 장치와 같아야 한다). cuda면 잴 때마다
    시작 시각과 끝 시각을 읽기 직전에 각각 torch.cuda.synchronize()를 부른다.
    """
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens는 1 이상이어야 하다(받은 것: {max_new_tokens})")
    if mode == "none":
        if cache is not None:
            raise ValueError("mode가 none이면 cache를 주지 않는다")
        return _generate_nocache(forward, prompt_ids, max_new_tokens=max_new_tokens,
                                 sampling=sampling, eos_id=eos_id, device=device)
    if mode not in ("cat", "prealloc"):
        raise ValueError(f"mode는 none, cat, prealloc 중 하나여야 하다: {mode!r}")
    if cache is None:
        raise ValueError(f"mode가 {mode!r}이면 cache가 필요하다")
    return _generate_cached(forward, prompt_ids, max_new_tokens=max_new_tokens,
                            sampling=sampling, eos_id=eos_id, cache=cache,
                            report_seqs=report_seqs, device=device)


def _generate_nocache(
    forward: ForwardFn,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    sampling: SamplingConfig,
    eos_id: int | None,
    device,
) -> GenerateResult:
    rng = Mulberry32(sampling.seed)

    ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    _sync_if_cuda(device)
    start = time.perf_counter_ns()
    logits = forward(ids)
    _sync_if_cuda(device)
    prefill_ns = time.perf_counter_ns() - start
    first = sample(logits[0, -1], sampling, rng)

    new_ids = [first]
    step_ns: list[int] = []
    while len(new_ids) < max_new_tokens:
        if eos_id is not None and new_ids[-1] == eos_id:
            break
        ids = torch.tensor([list(prompt_ids) + new_ids], dtype=torch.long, device=device)
        _sync_if_cuda(device)
        start = time.perf_counter_ns()
        logits = forward(ids)
        _sync_if_cuda(device)
        end = time.perf_counter_ns()
        token = sample(logits[0, -1], sampling, rng)
        new_ids.append(token)
        step_ns.append(end - start)

    return GenerateResult(
        prompt_ids=list(prompt_ids),
        new_ids=new_ids,
        prefill_ns=prefill_ns,
        step_ns=step_ns,
    )


def _generate_cached(
    forward: ForwardFn,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    sampling: SamplingConfig,
    eos_id: int | None,
    cache: ContiguousKVCache,
    report_seqs: list[int] | None,
    device,
) -> GenerateResult:
    rng = Mulberry32(sampling.seed)
    targets = set(report_seqs or ())
    kv_report: list[tuple[int, int]] = []

    def record() -> None:
        seq_len = cache.seq_len
        if seq_len in targets:
            kv_report.append((seq_len, cache.nbytes))

    ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    _sync_if_cuda(device)
    start = time.perf_counter_ns()
    logits = prefill(forward, ids, cache)
    _sync_if_cuda(device)
    end = time.perf_counter_ns()
    prefill_ns = end - start
    first = sample(logits[0, -1], sampling, rng)
    record()

    new_ids = [first]
    step_ns: list[int] = []
    while len(new_ids) < max_new_tokens:
        if eos_id is not None and new_ids[-1] == eos_id:
            break
        _sync_if_cuda(device)
        start = time.perf_counter_ns()
        logits = decode_step(forward, new_ids[-1], cache)
        _sync_if_cuda(device)
        end = time.perf_counter_ns()
        token = sample(logits[0, -1], sampling, rng)
        new_ids.append(token)
        step_ns.append(end - start)
        record()

    return GenerateResult(
        prompt_ids=list(prompt_ids),
        new_ids=new_ids,
        prefill_ns=prefill_ns,
        step_ns=step_ns,
        kv_report=kv_report,
    )


def _rotated(modes: list[Mode], r: int) -> list[Mode]:
    """modes를 r칸 돌린 순서. 반복 r의 판 순서다(두 판이면 매번 뒤집힌다)."""
    r = r % len(modes)
    return list(modes[r:]) + list(modes[:r])


def run_interleaved(
    make_forward,
    prompt_ids: list[int],
    *,
    modes: list[Mode],
    max_new_tokens: int,
    warmup: int = 3,
    repeat: int = 30,
) -> dict[Mode, list[list[int]]]:
    """번갈아 실행해 판별 단계 지연 표본을 모은다.

    반복 단위는 생성 전체(prefill + decode)다. 한 반복 안에서 modes를 차례로 한 번씩
    돌리고, 반복 r의 순서는 modes를 r칸 돌린 것이다. 워밍업도 같은 순서 규칙을 따르지만
    기록하지 않는다(반복 카운터는 워밍업부터 연속이다).

    make_forward는 인자 없는 함수로, 모델을 한 번 만들어 돌려준다. 모든 판이 같은
    가중치 객체를 쓴다(판마다 모델을 다시 읽지 않는다). 모델은 cfg(ModelConfig)와
    dtype, device 속성을 갖고, forward는 cache/start_pos 인자를 받아야 한다.
    캐시와 입력 텐서는 model.device에 만든다.

    돌려주는 값: 판마다 [반복][decode 단계] 단계 시간(ns).
    """
    if warmup < 0:
        raise ValueError(f"warmup은 0 이상이어야 하다: {warmup}")
    if repeat < 1:
        raise ValueError(f"repeat은 1 이상이어야 하다: {repeat}")
    if not modes:
        raise ValueError("modes가 비어 있다")
    for m in modes:
        if m not in ("none", "cat", "prealloc"):
            raise ValueError(f"mode는 none, cat, prealloc 중 하나여야 하다: {m!r}")
    model = make_forward()
    cfg = model.cfg
    dtype = model.dtype
    device = model.device
    greedy = SamplingConfig(temperature=0.0)
    samples: dict[Mode, list[list[int]]] = {m: [] for m in modes}
    for r in range(warmup + repeat):
        for m in _rotated(modes, r):
            cache = None
            if m != "none":
                cache = ContiguousKVCache(
                    cfg, batch=1, dtype=dtype, impl=m,
                    max_seq=len(prompt_ids) + max_new_tokens if m == "prealloc" else None,
                    device=device,
                )
            result = generate(
                model.forward, prompt_ids, max_new_tokens=max_new_tokens,
                sampling=greedy, eos_id=None, mode=m, cache=cache, device=device,
            )
            if r >= warmup:
                samples[m].append(result.step_ns)
    return samples


def teacher_forced_logits(model, ids: list[int], *, prompt_len: int, mode: Mode) -> Tensor:
    """고정 입력 토큰열의 위치별 다음 토큰 로짓 [T, V].

    ids(프롬프트 + 고정 토큰열)를 넣고, 위치 prompt_len-1 .. len(ids)-2에서
    다음 토큰 로짓을 낸다. T = len(ids) - prompt_len.
    none은 위치마다 앞 토큰 전체를 다시 넣고, cat/prealloc은 prefill 뒤 고정 토큰을
    한 개씩 넣는다. 생성 결과와 무관하게 같은 입력을 쓰므로, 토큰이 한 위치에서
    갈라져도 뒤 위치를 계속 비교한다.
    """
    ids = [int(t) for t in ids]
    if prompt_len < 1:
        raise ValueError(f"prompt_len은 1 이상이어야 하다: {prompt_len}")
    fixed = len(ids) - prompt_len
    if fixed < 1:
        raise ValueError(f"고정 토큰이 없다: ids {len(ids)}개, prompt_len {prompt_len}")
    device = model.device
    if mode == "none":
        rows = []
        with torch.no_grad():
            for t in range(fixed):
                ctx = torch.tensor([ids[:prompt_len + t]], device=device)
                rows.append(model(ctx)[0, -1])
        return torch.stack(rows)
    if mode not in ("cat", "prealloc"):
        raise ValueError(f"mode는 none, cat, prealloc 중 하나여야 하다: {mode!r}")
    cache = ContiguousKVCache(
        model.cfg, batch=1, dtype=model.dtype, impl=mode,
        max_seq=len(ids) if mode == "prealloc" else None,
        device=device,
    )
    rows = []
    with torch.no_grad():
        logits = prefill(model, torch.tensor([ids[:prompt_len]], device=device), cache)
        rows.append(logits[0, -1])
        for t in range(1, fixed):
            rows.append(decode_step(model, ids[prompt_len + t - 1], cache)[0, -1])
    return torch.stack(rows)