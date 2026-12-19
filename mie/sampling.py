"""ch01 표본 추출기.

입력은 1차원 로짓(torch.Tensor)이다. torch.Tensor와 numpy를 모두 받지 않고 torch만 받는다.
난수는 torch.Generator가 아니라 sim/prng.py의 정수 PRNG(Mulberry32)에서 u를 받는다.
그래야 사이트 sampling.ts의 sampleWithSeed와 같은 토큰을 낼 수 있다.

필터 순서는 온도 → top-k → top-p다. HF generate(do_sample)의 로짓 처리기 순서와 같다.
top-k·top-p 규칙은 HF transformers 5.25.0의 TopKLogitsWarper·TopPLogitsWarper
(transformers/generation/logits_process.py)를 그대로 따른다.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from sim.prng import Mulberry32

__all__ = [
    "SamplingConfig",
    "greedy",
    "apply_temperature",
    "top_k_filter",
    "top_p_filter",
    "sample_index",
    "sample",
    "SAMPLING_EXAMPLE_LOGITS",
    "SAMPLING_EXAMPLE_TEMPERATURES",
]

# ch01-sampling-example-illustrative 레코드 진입점의 데이터(티켓 F78).
# 설명용 로짓 5개와 기본 온도 목록. 확률은 apply_temperature 후 softmax로 낸다.
SAMPLING_EXAMPLE_LOGITS: list[float] = [2.0, 1.0, 0.5, 0.0, -1.0]
SAMPLING_EXAMPLE_TEMPERATURES: list[float] = [0.5, 1.0, 2.0]


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.0      # 0이면 greedy
    top_k: int | None = None
    top_p: float | None = None
    seed: int = 0


def greedy(logits: Tensor) -> int:
    """로짓이 가장 큰 원소의 id. 동점이면 가장 작은 id를 고른다(torch.argmax 규약과 같다)."""
    return int(torch.argmax(logits))


def apply_temperature(logits: Tensor, temperature: float) -> Tensor:
    """로짓을 온도로 나눈다. temperature는 0보다 커야 하다."""
    if not temperature > 0:
        raise ValueError(f"temperature는 0보다 커야 하다(받은 것: {temperature})")
    return logits / temperature


def top_k_filter(logits: Tensor, k: int) -> Tensor:
    """앞의 k개 로짓만 남기고 나머지는 -inf로 만든다.

    HF TopKLogitsWarper(5.25.0)와 같은 규칙: k번째로 큰 값보다 작은 것을 지운다.
    k번째 값과 같은 값(동점)은 함께 남는다.
    """
    if k < 1:
        raise ValueError(f"k는 1 이상이어야 하다(받은 것: {k})")
    k = min(k, logits.numel())
    kth_value = torch.topk(logits, k)[0][-1]
    return logits.masked_fill(logits < kth_value, float("-inf"))


def top_p_filter(logits: Tensor, p: float) -> Tensor:
    """핵(nucleus) 집합만 남기고 나머지는 -inf로 만든다.

    HF TopPLogitsWarper(5.25.0)와 같은 규칙: 오름차순 정렬 뒤 누적 확률이
    1 - p 이하인 토큰을 지우고, 가장 큰 토큰을 최소 1개 남긴다.
    """
    if not 0 < p <= 1:
        raise ValueError(f"top_p는 0 초과 1 이하이어야 하다(받은 것: {p})")
    sorted_logits, sorted_indices = torch.sort(logits, descending=False)
    cumulative = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
    to_remove = cumulative <= (1 - p)
    to_remove[-1:] = False  # min_tokens_to_keep = 1: 가장 큰 토큰은 항상 남긴다
    keep = sorted_indices[~to_remove]
    out = torch.full_like(logits, float("-inf"))
    out[keep] = logits[keep]
    return out


def sample_index(probs: Tensor, u: float) -> int:
    """역누적분포. 누적 확률이 u를 처음으로 넘어서는 원소의 index를 돌려준다.

    u는 [0, 1)이다. u=0이면 첫 양수 확률 원소고, u가 누적값 경계 바로 아래면
    그 원소다. 마지막 누적값이 부동소수점 반올림으로 1보다 살짝 작아 u를 넘지
    못하면 fallback으로 마지막 양의 확률 원소를 돌려준다. 마스크로 제외된
    위치는 확률이 정확히 0이므로 fallback이 지원 밖 index를 고르지 않는다
    (리뷰 F153-r1 MEDIUM-1). 전부 0이면 이전 동작대로 마지막 index다.
    """
    cumulative = probs.cumsum(dim=-1)
    above = torch.nonzero(cumulative > u)
    if above.numel() == 0:
        positive = torch.nonzero(probs > 0)
        if positive.numel() == 0:
            return int(probs.numel() - 1)
        return int(positive[-1])
    return int(above[0])


def sample(logits: Tensor, cfg: SamplingConfig, rng: Mulberry32) -> int:
    """토큰 하나를 뽑는다. temperature가 0이면 greedy이고,
    그 외에는 온도 → top-k → top-p → 역누적분포 순서다."""
    if cfg.temperature == 0:
        return greedy(logits)
    logits = apply_temperature(logits, cfg.temperature)
    if cfg.top_k is not None:
        logits = top_k_filter(logits, cfg.top_k)
    if cfg.top_p is not None:
        logits = top_p_filter(logits, cfg.top_p)
    probs = logits.softmax(dim=-1)
    return sample_index(probs, rng.next_float())