"""ch03 측정 하네스. 표본(ns)을 모아 mie.stats.summarize에 넘긴다.

통계 규칙(p95·max, 최소 표본 수)은 ch01의 mie/stats.py 한 곳에 있다.
"""

import math
import os
import time
from collections.abc import Callable
from numbers import Real

from bench import sysinfo
from mie.stats import Stats, summarize

__all__ = ["measure", "warmup_for_time", "collect_env"]


def _normalize_min_warmup_s(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"min_warmup_s는 유한한 음이 아닌 숫자여야 한다: {value!r}")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"min_warmup_s는 유한한 음이 아닌 숫자여야 한다: {value!r}") from None
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"min_warmup_s는 유한한 음이 아닌 숫자여야 한다: {value!r}")
    return result


def warmup_for_time(
    fn: Callable[[], object],
    *,
    warmup: int = 3,
    min_warmup_s: float = 0.0,
    sync: Callable[[], None] | None = None,
    on_warmup_complete: Callable[[int], None] | None = None,
) -> int:
    """시간 표본 전에 required 호출과 추가 호출을 끝내고 실제 호출 수를 돌려준다."""
    if type(warmup) is not int or warmup < 0:
        raise ValueError(f"warmup은 0 이상의 정수여야 한다: {warmup!r}")
    minimum_s = _normalize_min_warmup_s(min_warmup_s)
    if minimum_s == 0.0:
        for _ in range(warmup):
            fn()
        return warmup

    started = time.perf_counter_ns()
    warmup_calls = warmup
    for _ in range(warmup):
        fn()
    while time.perf_counter_ns() - started < minimum_s * 1e9:
        fn()
        warmup_calls += 1
    if sync is not None:
        sync()
    if on_warmup_complete is not None:
        on_warmup_complete(warmup_calls)
    return warmup_calls


def measure(
    fn: Callable[[], object],
    *,
    warmup: int = 3,
    repeat: int = 30,
    sync: Callable[[], None] | None = None,
    min_warmup_s: float = 0.0,
    on_warmup_complete: Callable[[int], None] | None = None,
) -> Stats:
    """fn을 warmup회(측정하지 않음) 부른 뒤 repeat회 측정하고 표본(ns)을 요약한다.

    sync가 주어지면 측정 표본마다 앞뒤로 한 번씩 부른다(워밍업 호출은 감싸지 않는다).
    순서는 sync → 시작 시각 → fn → sync → 종료 시각이다. 비동기 작업이면 두 번째 sync가
    끝까지 기다린 뒤에 종료 시각을 읽는다.
    표본 수는 repeat이며 mie.stats.summarize가 최소 표본 수 미만이면 ValueError다.
    min_warmup_s가 양수이면 required warmup 호출 후 지정된 시간까지 fn을 더 부른다.
    """
    if type(warmup) is not int or warmup < 0:
        raise ValueError(f"warmup은 0 이상의 정수여야 한다: {warmup!r}")
    if type(repeat) is not int or repeat < 1:
        raise ValueError(f"repeat은 1 이상의 정수여야 한다: {repeat!r}")
    minimum_s = _normalize_min_warmup_s(min_warmup_s)
    warmup_for_time(
        fn,
        warmup=warmup,
        min_warmup_s=minimum_s,
        sync=sync,
        on_warmup_complete=on_warmup_complete,
    )
    samples: list[int] = []
    for _ in range(repeat):
        if sync is not None:
            sync()
        start = time.perf_counter_ns()
        fn()
        if sync is not None:
            sync()
        stop = time.perf_counter_ns()
        samples.append(stop - start)
    return summarize(samples)


def _measure_with_warmup_count(
    fn: Callable[[], object],
    *,
    warmup: int = 3,
    repeat: int = 30,
    sync: Callable[[], None] | None = None,
    min_warmup_s: float = 0.0,
) -> tuple[Stats, int]:
    """Stats 계약을 바꾸지 않고 표 meta에 실제 워밍업 호출 수를 전달한다."""
    minimum_s = _normalize_min_warmup_s(min_warmup_s)
    kwargs = {"warmup": warmup, "repeat": repeat}
    if sync is not None:
        kwargs["sync"] = sync
    if minimum_s == 0.0:
        return measure(fn, **kwargs), warmup
    reported: list[int] = []
    stats = measure(
        fn, **kwargs, min_warmup_s=minimum_s,
        on_warmup_complete=reported.append,
    )
    if len(reported) != 1:
        raise RuntimeError("measure가 실제 워밍업 호출 수를 한 번 보고하지 않았다")
    return stats, reported[0]


def _torch_threads() -> int | None:
    try:
        import torch
    except ImportError:
        return None
    return torch.get_num_threads()


def collect_env() -> dict:
    """bench.sysinfo.collect 결과에 스레드 설정(torch_threads, OMP_NUM_THREADS)을 더한다.

    LLC를 못 읽으면 cpu.llc가 None이고 notes에 이유가 적힌다(오류가 아니다).
    """
    doc = sysinfo.collect()
    doc["torch_threads"] = _torch_threads()
    doc["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS")
    return doc