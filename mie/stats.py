"""표본 요약과 위치별 지연 표. 표준 라이브러리만 쓰는 순수 함수다.

단위는 중립이다: 입력 표본의 단위는 부르는 쪽이 정한다(지연은 ns, 할당 증가량은 B).
ch03 벤치 하네스와 ch04 지연 표가 같은 함수를 쓴다.
"""

import math
import statistics
from dataclasses import dataclass

__all__ = [
    "MEDIAN_MIN_N",
    "P95_MIN_N",
    "Stats",
    "EVIDENCE_STATS_KEYS",
    "summarize",
    "to_evidence_stats",
    "position_table",
]

MEDIAN_MIN_N = 10     # 반복 기준: 중앙값은 10회 이상
P95_MIN_N = 30        # p95는 30회 이상. 그 아래는 max 열


@dataclass(frozen=True)
class Stats:
    """표본 요약. 단위는 부르는 쪽이 정한다(지연은 ns, 할당 증가량은 B)."""

    n: int
    median: float             # statistics.median (짝수 n이면 가운데 두 값의 평균)
    p95: int | None           # n >= P95_MIN_N일 때만. nearest-rank: 오름차순 r번째 값,
                              # r = -(-95·n // 100)(= ⌈0.95n⌉을 정수로만 계산, 부동소수점 곱을 쓰지 않는다)
    min: int
    max: int
    samples: list[int]


def _p95_nearest_rank(ordered: list[int]) -> int:
    """오름차순 정렬된 표본의 p95. nearest-rank, 정수식만 쓴다."""
    r = -(-95 * len(ordered) // 100)
    return ordered[r - 1]


def summarize(samples: list[int]) -> Stats:
    """표본을 요약한다. n < MEDIAN_MIN_N이면 ValueError."""
    if len(samples) < MEDIAN_MIN_N:
        raise ValueError(f"표본은 최소 {MEDIAN_MIN_N}개가 필요하다(받은 것: {len(samples)}개)")
    return Stats(
        n=len(samples),
        median=statistics.median(samples),
        p95=_p95_nearest_rank(sorted(samples)) if len(samples) >= P95_MIN_N else None,
        min=min(samples),
        max=max(samples),
        samples=list(samples),
    )


EVIDENCE_STATS_KEYS = {"n", "mean", "std", "min", "max", "p50", "p95", "p99"}


def to_evidence_stats(s: Stats, *, scale: float = 1.0) -> dict:
    """증거 레코드의 stats로 바꾼다.

    키는 n, min, max, p50(= median), 그리고 n >= P95_MIN_N이면 p95다. samples는 넣지 않는다.
    값은 scale을 곱한 레코드 단위다(ns → ms는 scale=1e-6, 바이트는 1). n은 정수 그대로다.
    """
    out: dict = {
        "n": s.n,
        "min": s.min * scale,
        "max": s.max * scale,
        "p50": s.median * scale,
    }
    if s.p95 is not None:
        out["p95"] = s.p95 * scale
    for key, value in out.items():
        if not math.isfinite(value):
            raise ValueError(f"stats의 {key!r} 값이 유한한 수가 아니다: {value!r}")
    return out


def position_table(samples: dict[str, list[list[int]]], *, first_position: int) -> dict:
    """위치별 단계 지연 표.

    samples[mode][반복][단계] (단위 ns)에서
    {"columns": ["position", "mode", "n", "median", "p95" 또는 "max"], "rows": [...]}를 만든다.
    값은 ms(ns / 1e6)다. 열 이름은 모든 행의 n이 P95_MIN_N 이상이면 p95, 아니면 max다.
    행 순서는 position 오름차순, 그 안에서 mode를 준 순서다.
    반복마다 단계 수가 다르면 ValueError다(모드 사이에도 같은 단계 수를 요구한다).
    """
    modes = list(samples)
    steps_by_mode: dict[str, int] = {}
    for mode in modes:
        counts = {len(repeat) for repeat in samples[mode]}
        if len(counts) != 1:
            raise ValueError(f"모드 {mode!r}의 반복마다 단계 수가 다르다: {sorted(counts)}")
        steps_by_mode[mode] = counts.pop()
    step_counts = set(steps_by_mode.values())
    if len(step_counts) > 1:
        raise ValueError(f"모드 사이의 단계 수가 다르다: {steps_by_mode}")
    n_steps = step_counts.pop() if step_counts else 0

    n_by_mode = {mode: len(samples[mode]) for mode in modes}
    use_p95 = all(n >= P95_MIN_N for n in n_by_mode.values())
    stat_column = "p95" if use_p95 else "max"
    columns = ["position", "mode", "n", "median", stat_column]

    rows: list[list] = []
    for step in range(n_steps):
        position = first_position + step
        for mode in modes:
            column_ns = [repeat[step] for repeat in samples[mode]]
            ordered = sorted(column_ns)
            median_ms = statistics.median(column_ns) / 1e6
            stat_ms = (_p95_nearest_rank(ordered) if use_p95 else max(column_ns)) / 1e6
            rows.append([position, mode, len(column_ns), median_ms, stat_ms])
    return {"columns": columns, "rows": rows}