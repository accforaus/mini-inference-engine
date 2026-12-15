"""캐시 없는 생성 루프.

ch01의 순전파는 HF 모델로 대신한다(ch02에서 엔진 순전파로 교체한다).
시계는 time.perf_counter_ns()다: 단계 앞뒤에서 읽은 두 정수의 차이고,
cuda면 읽기 직전에 torch.cuda.synchronize()를 부른다.
"""

import time
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor

from mie.sampling import SamplingConfig, sample
from sim.prng import Mulberry32

__all__ = ["CPU_THREADS", "ForwardFn", "GenerateResult", "generate"]

CPU_THREADS = 4  # CPU 스레드 수 고정. 지연 레코드 실측과 같은 조건이다.

ForwardFn = Callable[[Tensor], Tensor]     # ids[1, S] -> logits[1, S, V]


@dataclass
class GenerateResult:
    prompt_ids: list[int]
    new_ids: list[int]
    prefill_ns: int                        # 프롬프트 처리 + 첫 토큰(위치 P) 시간
    step_ns: list[int]                     # decode 단계만. step_ns[i]는 위치 P+1+i 토큰의 시간


def _synchronize_if_cuda(tensor: Tensor) -> None:
    if tensor.device.type == "cuda":
        torch.cuda.synchronize()


def generate(
    forward: ForwardFn,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    sampling: SamplingConfig,
    eos_id: int | None = None,
) -> GenerateResult:
    """캐시 없이 생성한다. 매 단계 전체 문맥을 다시 순전파한다.

    eos_id를 주면 eos를 뽑을 때 멈춘다(eos는 new_ids에 포함한다).
    eos_id가 None이면 항상 max_new_tokens개를 만든다. --timing은 eos_id=None을 쓴다:
    뽑은 eos를 그대로 다음 입력으로 넣어 계속하고, 로짓은 바꾸지 않는다.
    """
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens는 1 이상이어야 하다(받은 것: {max_new_tokens})")
    rng = Mulberry32(sampling.seed)

    ids = torch.tensor([list(prompt_ids)], dtype=torch.long)
    start = time.perf_counter_ns()
    logits = forward(ids)
    first = sample(logits[0, -1], sampling, rng)
    _synchronize_if_cuda(logits)
    prefill_ns = time.perf_counter_ns() - start

    new_ids = [first]
    step_ns: list[int] = []
    while len(new_ids) < max_new_tokens:
        if eos_id is not None and new_ids[-1] == eos_id:
            break
        ids = torch.tensor([list(prompt_ids) + new_ids], dtype=torch.long)
        start = time.perf_counter_ns()
        logits = forward(ids)
        token = sample(logits[0, -1], sampling, rng)
        _synchronize_if_cuda(logits)
        end = time.perf_counter_ns()
        new_ids.append(token)
        step_ns.append(end - start)

    return GenerateResult(
        prompt_ids=list(prompt_ids),
        new_ids=new_ids,
        prefill_ns=prefill_ns,
        step_ns=step_ns,
    )