"""표본 요약과 위치별 지연 표(mie/stats.py)의 시험.

단위 규약: 입력 표본은 정수(ns 또는 B), p95는 nearest-rank(오름차순 r번째 값,
r = ⌈0.95n⌉을 정수식 -(-95·n // 100)으로만 계산), 중앙값은 statistics.median이다.
"""

import math
import statistics
from dataclasses import dataclass

import pytest

from mie.stats import (
    EVIDENCE_STATS_KEYS,
    MEDIAN_MIN_N,
    P95_MIN_N,
    Stats,
    position_table,
    summarize,
    to_evidence_stats,
)


def test_summarize_rejects_n_lt_10():
    # 표본 9개면 ValueError
    with pytest.raises(ValueError):
        summarize(list(range(1, 10)))
    assert MEDIAN_MIN_N == 10
    # 10개면 Stats를 돌려준다
    s = summarize(list(range(1, 11)))
    assert isinstance(s, Stats)
    assert s.n == 10
    assert s.median == 5.5
    assert s.min == 1
    assert s.max == 10
    assert s.samples == list(range(1, 11))
    assert s.p95 is None  # n=10 < P95_MIN_N


def test_median_even_n():
    # 짝수 n에서 가운데 두 값의 평균. 정렬 후 5번째·6번째는 5와 6이다.
    s = summarize([100, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    assert s.median == 5.5
    # 16개 표본에서 가운데 두 값(8번째·9번째)은 15와 16이다.
    s2 = summarize([20, 30, 40, 50, 60, 70, 80, 15, 16, 1, 2, 3, 4, 5, 6, 7])
    assert s2.median == 15.5


def test_p95_only_when_n_ge_30():
    assert P95_MIN_N == 30
    # n=29면 p95는 None
    assert summarize(list(range(1, 30))).p95 is None
    # n=30이면 값이 있다. 1..30에서 nearest-rank r=29이므로 29이다.
    assert summarize(list(range(1, 31))).p95 == 29


@pytest.mark.parametrize("n, expected", [
    (30, 29),
    (31, 30),   # numpy percentile(method="nearest")는 29. 이 사례가 두 정의를 가른다.
    (38, 37),   # numpy는 36. 이 사례도 두 정의를 가른다.
    (40, 38),   # 두 정의 모두 38(경계 확인용)
    (60, 57),
    (100, 95),
])
def test_p95_nearest_rank(n, expected):
    # 1..n 표본의 p95. r = -(-95·n // 100)(= ⌈0.95n⌉, 정수식)번째 값.
    s = summarize(list(range(1, n + 1)))
    assert s.p95 == expected


def test_to_evidence_stats_schema_keys():
    # n=29: 키가 정확히 {n, min, max, p50}이고 EVIDENCE_STATS_KEYS의 부분집합이다.
    d29 = to_evidence_stats(summarize(list(range(1, 30))))
    assert set(d29) == {"n", "min", "max", "p50"}
    assert set(d29) <= EVIDENCE_STATS_KEYS
    # n은 정수(bool 아님), 나머지는 유한한 수다.
    assert isinstance(d29["n"], int) and not isinstance(d29["n"], bool)
    for key in ("min", "max", "p50"):
        assert isinstance(d29[key], (int, float))
        assert math.isfinite(d29[key])
    # samples, median 같은 키가 없다.
    assert "samples" not in d29 and "median" not in d29
    # n=30: 여기에 p95가 더해진다.
    d30 = to_evidence_stats(summarize(list(range(1, 31))))
    assert set(d30) == {"n", "min", "max", "p50", "p95"}
    assert d30["p50"] == 15.5  # 1..30의 중앙값
    assert d30["p95"] == 29


def test_to_evidence_stats_scale():
    # ns 표본에 scale=1e-6을 주면 p50, max가 ms 값이고 n은 바뀌지 않는다.
    samples = list(range(1_000_000, 1_000_031))  # 1 ms 부근의 ns 표본 31개
    d = to_evidence_stats(summarize(samples), scale=1e-6)
    assert d["n"] == 31
    assert d["min"] == pytest.approx(1.0)
    assert d["max"] == pytest.approx(1_000_030 * 1e-6)
    assert d["p50"] == pytest.approx(statistics.median(samples) * 1e-6)
    assert d["p95"] == pytest.approx(1_000_029 * 1e-6)  # nearest-rank r=30 → 표본 값 1_000_029...
    # 바이트 표본은 scale=1로 그대로다.
    bytes_samples = [1024, 2048, 4096, 512, 8192, 256, 128, 64, 32, 16]
    d2 = to_evidence_stats(summarize(bytes_samples), scale=1)
    assert d2["min"] == 16
    assert d2["max"] == 8192
    assert d2["p50"] == statistics.median(bytes_samples)


def _repeats(repeat_count: int, steps: int, base_ns: int = 1000):
    """repeat_count × steps 표본. 값은 (반복·단계)에서 결정적으로 나온다."""
    return [[(r * steps + i) * base_ns + 500 for i in range(steps)] for r in range(repeat_count)]


def test_position_table_columns_and_order():
    # 모든 행의 n이 30 이상이면 열이 position, mode, n, median, p95다.
    t30 = position_table(
        {"a": _repeats(30, 3), "b": _repeats(30, 3)},
        first_position=10,
    )
    assert t30["columns"] == ["position", "mode", "n", "median", "p95"]
    rows = t30["rows"]
    # 행 순서는 position 오름차순, 그 안에서 mode를 준 순서다.
    assert [row[0] for row in rows] == [10, 10, 11, 11, 12, 12]
    assert [row[1] for row in rows] == ["a", "b", "a", "b", "a", "b"]
    # n 열은 그 행의 mode 반복 수다.
    assert all(row[2] == 30 for row in rows)
    # 값은 ms다. mode "a"의 position 10 단계 표본은 (r*3+0)*1000+500 ns 이다.
    a_col = [(r * 3 + 0) * 1000 + 500 for r in range(30)]
    assert rows[0][3] == pytest.approx(statistics.median(a_col) / 1e6)
    assert rows[0][4] == pytest.approx(sorted(a_col)[28] / 1e6)  # nearest-rank r=29
    # 행 하나라도 n이 30 미만이면(n=12) 마지막 열이 max다.
    tmix = position_table({"a": _repeats(30, 2), "b": _repeats(12, 2)}, first_position=1)
    assert tmix["columns"][-1] == "max"
    b_col = [(r * 2 + 0) * 1000 + 500 for r in range(12)]  # step 0, mode b
    assert tmix["rows"][1][4] == pytest.approx(max(b_col) / 1e6)
    # n=10이면 마지막 열이 max다.
    t10 = position_table({"a": _repeats(10, 2)}, first_position=1)
    assert t10["columns"] == ["position", "mode", "n", "median", "max"]
    a2 = [(r * 2 + 0) * 1000 + 500 for r in range(10)]
    assert t10["rows"][0][4] == pytest.approx(max(a2) / 1e6)


def test_position_table_rejects_ragged():
    # 반복마다 단계 수가 다르면 ValueError다.
    with pytest.raises(ValueError):
        position_table({"a": [[1_000, 2_000, 3_000], [4_000, 5_000]]}, first_position=0)