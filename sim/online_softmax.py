"""online softmax 점화식과 HBM 접근량 모델의 기준 구현."""

import math

__all__ = [
    "hbm_traffic_naive",
    "hbm_traffic_tiled",
    "online_softmax_step",
    "trace_online_softmax",
]


def online_softmax_step(scores, m: float, ell: float) -> tuple[float, float]:
    """한 점수 블록에 대해 (m, ell)을 갱신한다.

    빈 블록은 상태가 바뀌지 않는 연산으로 다룬다. 모든 점수가 -inf이면
    정규화합도 0으로 둔다.
    """
    values = [float(score) for score in scores]
    m = float(m)
    ell = float(ell)
    if not values:
        return m, ell
    new_m = max(m, *values)
    if new_m == float("-inf"):
        return new_m, 0.0
    old_scale = 0.0 if m == float("-inf") else math.exp(m - new_m)
    new_ell = ell * old_scale + math.fsum(math.exp(score - new_m) for score in values)
    return new_m, new_ell


def trace_online_softmax(scores, block: int) -> list[dict]:
    """점수열을 block마다 나누고 각 블록 끝의 (block, m, ell)을 돌려준다."""
    values = [float(score) for score in scores]
    if not values:
        raise ValueError("scores는 비어 있으면 안 된다")
    if type(block) is not int or block < 1:
        raise ValueError(f"block은 1 이상의 정수여야 한다: {block!r}")
    m = float("-inf")
    ell = 0.0
    rows = []
    for index, start in enumerate(range(0, len(values), block)):
        m, ell = online_softmax_step(values[start:start + block], m, ell)
        rows.append({"block": index, "m": m, "ell": ell})
    return rows


def _positive_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name}는 int여야 한다: {value!r}")
    if value < 1:
        raise ValueError(f"{name}는 1 이상이어야 한다: {value}")
    return value


def hbm_traffic_naive(n: int, d: int, m: int) -> int:
    """standard attention의 HBM 접근 횟수 모델: Nd + N²."""
    n = _positive_int("n", n)
    d = _positive_int("d", d)
    _positive_int("m", m)
    return n * d + n**2


def hbm_traffic_tiled(n: int, d: int, m: int) -> float:
    """FlashAttention의 HBM 접근 횟수 모델: N²d²/M."""
    n = _positive_int("n", n)
    d = _positive_int("d", d)
    m = _positive_int("m", m)
    return n**2 * d**2 / m
