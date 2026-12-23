"""ch03 측정 하네스. 표본(ns)을 모아 mie.stats.summarize에 넘긴다.

통계 규칙(p95·max, 최소 표본 수)은 ch01의 mie/stats.py 한 곳에 있다.
"""

import os
import time
from collections.abc import Callable

from bench import sysinfo
from mie.stats import Stats, summarize

__all__ = ["measure", "collect_env"]


def measure(
    fn: Callable[[], object],
    *,
    warmup: int = 3,
    repeat: int = 30,
    sync: Callable[[], None] | None = None,
) -> Stats:
    """fn을 warmup회(측정하지 않음) 부른 뒤 repeat회 측정하고 표본(ns)을 요약한다.

    sync가 주어지면 측정 표본마다 앞뒤로 한 번씩 부른다(워밍업 호출은 감싸지 않는다).
    순서는 sync → 시작 시각 → fn → sync → 종료 시각이다. 비동기 작업이면 두 번째 sync가
    끝까지 기다린 뒤에 종료 시각을 읽는다.
    표본 수는 repeat이며 mie.stats.summarize가 최소 표본 수 미만이면 ValueError다.
    """
    if type(warmup) is not int or warmup < 0:
        raise ValueError(f"warmup은 0 이상의 정수여야 한다: {warmup!r}")
    if type(repeat) is not int or repeat < 1:
        raise ValueError(f"repeat은 1 이상의 정수여야 한다: {repeat!r}")
    for _ in range(warmup):
        fn()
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