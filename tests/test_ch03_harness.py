"""ch03 측정 하네스(bench/harness.py) 시험(메모 5.3, 5.5)."""

import pytest

from bench import harness, sysinfo
from mie import stats as mie_stats


def test_measure_excludes_warmup():
    # 호출 횟수 = warmup + repeat, 표본 수 = repeat.
    calls = []

    def fn():
        calls.append(1)

    s = harness.measure(fn, warmup=3, repeat=12)
    assert len(calls) == 3 + 12
    assert s.n == 12
    assert len(s.samples) == 12


def test_measure_uses_mie_stats():
    # measure가 돌려준 값이 같은 표본으로 부른 mie.stats.summarize와 같다.
    s = harness.measure(lambda: None, warmup=1, repeat=10)
    assert s == mie_stats.summarize(s.samples)


def test_measure_calls_sync_around_each_sample():
    # sync가 주어지면 표본마다 앞뒤로 부른다. 워밍업 호출은 감싸지 않는다.
    events = []

    def fn():
        events.append("call")

    def sync():
        events.append("sync")

    harness.measure(fn, warmup=2, repeat=10, sync=sync)
    assert events == ["call"] * 2 + ["sync", "call", "sync"] * 10


def test_collect_env_keys():
    # collect_env()는 bench.sysinfo.collect의 키와 스레드 설정 키를 함께 낸다.
    doc = harness.collect_env()
    base = sysinfo.collect()
    assert set(doc) == set(base) | {"torch_threads", "OMP_NUM_THREADS"}
    threads = doc["torch_threads"]
    assert threads is None or (isinstance(threads, int) and threads >= 1)
    omp = doc["OMP_NUM_THREADS"]
    assert omp is None or isinstance(omp, str)
    # LLC를 못 읽으면 값이 None이고 오류가 아니다(collect가 이미 그렇게 만든다).
    assert doc["cpu"]["llc"] is None or isinstance(doc["cpu"]["llc"], dict)


def test_harness_median_order_matches_torch_timer():
    # 메모 5.5: 하네스는 torch.utils.benchmark.Timer와 같은 함수에서 중앙값 순서가 같은지만
    # 시험으로 본다(값 일치는 단언하지 않는다).
    torch_tb = pytest.importorskip("torch.utils.benchmark")

    def fast():
        pass

    def slow():
        return sum(range(2000))

    fns = {"fast": fast, "slow": slow}
    timer_medians = {
        name: torch_tb.Timer(stmt="fn()", globals={"fn": fn}).timeit(10).median
        for name, fn in fns.items()
    }
    harness_medians = {
        name: harness.measure(fn, warmup=1, repeat=10).median for name, fn in fns.items()
    }
    order_timer = sorted(fns, key=timer_medians.__getitem__)
    order_harness = sorted(fns, key=harness_medians.__getitem__)
    assert order_timer == order_harness