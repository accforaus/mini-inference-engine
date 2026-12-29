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


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), float("-inf"), True, False])
def test_measure_rejects_invalid_min_warmup_s(monkeypatch, value):
    events = []

    def fn():
        events.append("fn")

    monkeypatch.setattr(
        harness.time, "perf_counter_ns", lambda: events.append("clock") or 0
    )
    with pytest.raises(ValueError):
        harness.measure(fn, warmup=1, repeat=10, min_warmup_s=value)
    assert events == []


def test_measure_zero_min_warmup_preserves_event_order(monkeypatch):
    events = []
    ticks = iter(range(0, 10000, 10))

    def fake_clock():
        value = next(ticks)
        events.append(("clock", value))
        return value

    def fn():
        events.append(("call", None))

    def sync():
        events.append(("sync", None))

    def complete(count):
        events.append(("complete", count))

    monkeypatch.setattr(harness.time, "perf_counter_ns", fake_clock)
    stats = harness.measure(
        fn, warmup=2, repeat=10, sync=sync, min_warmup_s=0.0,
        on_warmup_complete=complete,
    )
    assert [name for name, _ in events] == (
        ["call", "call"]
        + ["sync", "clock", "call", "sync", "clock"] * 10
    )
    assert stats.samples == [10] * 10


def test_measure_time_warmup_adds_calls_and_excludes_samples(monkeypatch):
    now = [0]
    events = []
    reported = []

    def fake_clock():
        events.append("clock")
        return now[0]

    def fn():
        events.append("call")
        now[0] += 40_000_000

    def sync():
        events.append("sync")

    def complete(count):
        events.append("complete")
        reported.append(count)

    monkeypatch.setattr(harness.time, "perf_counter_ns", fake_clock)
    stats = harness.measure(
        fn, warmup=2, repeat=10, sync=sync, min_warmup_s=0.1,
        on_warmup_complete=complete,
    )
    assert events[:8] == [
        "clock", "call", "call", "clock", "call", "clock", "sync", "complete",
    ]
    assert events.count("call") == 13
    assert events.count("sync") == 21
    assert reported == [3]
    assert stats.n == 10
    assert stats.samples == [40_000_000] * 10


def test_measure_time_warmup_keeps_required_calls(monkeypatch):
    now = [0]
    calls = []
    reported = []

    def fn():
        calls.append(now[0])
        now[0] += 2_000_000_000

    monkeypatch.setattr(harness.time, "perf_counter_ns", lambda: now[0])
    stats = harness.measure(
        fn, warmup=3, repeat=10, min_warmup_s=1.0,
        on_warmup_complete=reported.append,
    )
    assert calls[:3] == [0, 2_000_000_000, 4_000_000_000]
    assert len(calls) == 13
    assert reported == [3]
    assert stats.samples == [2_000_000_000] * 10


def test_warmup_for_time_zero_skips_clock_sync_and_callback(monkeypatch):
    events = []

    def fn():
        events.append("call")

    monkeypatch.setattr(
        harness.time, "perf_counter_ns", lambda: events.append("clock") or 0
    )
    count = harness.warmup_for_time(
        fn,
        warmup=2,
        min_warmup_s=0.0,
        sync=lambda: events.append("sync"),
        on_warmup_complete=lambda count: events.append(("complete", count)),
    )

    assert count == 2
    assert events == ["call", "call"]


def test_warmup_for_time_positive_returns_actual_calls_in_order(monkeypatch):
    now = [0]
    events = []
    reported = []

    def fake_clock():
        events.append("clock")
        return now[0]

    def fn():
        events.append("call")
        now[0] += 40_000_000

    monkeypatch.setattr(harness.time, "perf_counter_ns", fake_clock)
    count = harness.warmup_for_time(
        fn,
        warmup=2,
        min_warmup_s=0.1,
        sync=lambda: events.append("sync"),
        on_warmup_complete=lambda count: (
            events.append("complete"), reported.append(count)
        ),
    )

    assert count == 3
    assert reported == [3]
    assert events == [
        "clock", "call", "call", "clock", "call", "clock", "sync", "complete",
    ]


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), True, False])
def test_warmup_for_time_rejects_invalid_min_warmup_s(monkeypatch, value):
    events = []
    monkeypatch.setattr(
        harness.time, "perf_counter_ns", lambda: events.append("clock") or 0
    )
    with pytest.raises(ValueError):
        harness.warmup_for_time(lambda: events.append("call"), min_warmup_s=value)
    assert events == []