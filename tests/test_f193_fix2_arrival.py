"""F193 fix2 ch10 Poisson arrivals and one-time utilization calibration."""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from bench.workload import (
    load_trace, make_trace, poisson_arrivals, trace_from_header, trace_to_text, write_trace,
)
import bench.run_ch10_chunked as runner
import mie.engine.paged_serve as paged
from mie import cli


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def _trace():
    rows = [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1] * 4, "output_len": 2, "long": True},
        {"id": 1, "arrival": 1.0, "prompt_ids": [2] * 4, "output_len": 2, "long": False},
        {"id": 2, "arrival": 2.0, "prompt_ids": [3] * 4, "output_len": 2, "long": False},
        {"id": 3, "arrival": 3.0, "prompt_ids": [4] * 4, "output_len": 2, "long": False},
    ]
    header = {
        "format": "mie-trace-v1", "seed": 7, "n": 4, "prompt_tokens": 4,
        "output_len": 2, "shared_prefix_ratio": 0.0, "long_prompt_ratio": 0.25,
        "long_prompt_len": 4, "vocab_limit": 100, "arrival_mean_interval": 1.0,
    }
    return {"header": header, "rows": rows}


def _results():
    return [
        SimpleNamespace(
            long=True, ttft_s=1.0, itl_s=[0.1], prefill_tokens_between=[2],
        ),
        SimpleNamespace(
            long=False, ttft_s=2.0, itl_s=[0.2, 0.3],
            prefill_tokens_between=[3, 4],
        ),
    ]


def test_trace_make_has_seeded_poisson_arrivals_and_header_roundtrip():
    first = make_trace(
        seed=7, n=8, prompt_tokens=4, output_len=2, vocab_limit=100,
        arrival_mean_interval=1.0,
    )
    second = make_trace(
        seed=7, n=8, prompt_tokens=4, output_len=2, vocab_limit=100,
        arrival_mean_interval=1.0,
    )

    assert trace_to_text(first) == trace_to_text(second)
    assert first["header"]["arrival_mean_interval"] == 1.0
    arrivals = [row["arrival"] for row in first["rows"]]
    assert arrivals[0] == 0.0
    assert all(later > earlier for earlier, later in zip(arrivals, arrivals[1:]))
    assert trace_to_text(trace_from_header(first["header"])) == trace_to_text(first)


def test_committed_f193_trace_uses_regenerable_poisson_arrivals():
    path = runner.F193_LONG_TRACE
    document = load_trace(path)

    assert document["header"]["arrival_mean_interval"] == 1.0
    assert [row["arrival"] for row in document["rows"]] == pytest.approx(
        poisson_arrivals(document["header"]["seed"], len(document["rows"]), 1.0)
    )
    assert any(row["arrival"] > 0.0 for row in document["rows"])
    assert trace_to_text(trace_from_header(document["header"])) == path.read_text(
        encoding="utf-8"
    )


def test_trace_cli_accepts_arrival_mean_interval(tmp_path):
    out = tmp_path / "arrival.jsonl"

    assert cli.main([
        "trace", "make", "--seed", "7", "--n", "8", "--prompt-tokens", "4",
        "--output-len", "2", "--vocab-limit", "100",
        "--arrival-mean-interval", "1", "--out", str(out),
    ]) == 0

    document = trace_from_header(__import__("bench.workload", fromlist=["load_trace"]).load_trace(out)["header"])
    assert document["rows"][1]["arrival"] > 0.0


def test_utilization_calibrates_once_and_reuses_arrivals_for_every_trial(
        tmp_path, monkeypatch, capsys):
    trace_path = tmp_path / "arrival.jsonl"
    write_trace(_trace(), trace_path)
    original_text = trace_path.read_text(encoding="utf-8")
    clock = _Clock()
    calls = []
    emitted = []
    calibration_calls = []
    original_calibrate = runner._calibrate_arrival

    def counted_calibrate(*args, **kwargs):
        calibration_calls.append(args)
        return original_calibrate(*args, **kwargs)

    def fake_serve(*args, **kwargs):
        trace = args[2]
        rows = trace.get("rows", trace.get("requests", []))
        calls.append({
            "token_budget": kwargs.get("token_budget"),
            "arrivals": [row.get("arrival", 0.0) for row in rows],
            "n": len(rows),
        })
        clock.advance(0.5)
        return _results()

    monkeypatch.setattr(runner, "_load_model", lambda args: (object(), object(), "fp32"))
    monkeypatch.setattr(runner, "_calibrate_arrival", counted_calibrate)
    monkeypatch.setattr(paged, "serve_offline", fake_serve)
    monkeypatch.setattr(runner.time, "perf_counter", clock)
    monkeypatch.setattr(runner, "_emit", lambda table, table_out: emitted.append(table))

    assert runner.main([
        "--mode", "ttft-long-compare", "--budgets", "512,256,64",
        "--trials", "2", "--trace", str(trace_path), "--utilization", "0.6",
        "--table-out", "ch10.json",
    ]) == 0

    assert trace_path.read_text(encoding="utf-8") == original_text
    assert len(calibration_calls) == 1
    assert len(calls) == 10
    assert calls[0]["n"] < 4
    assert set(calls[0]["arrivals"]) == {0.0}
    assert calls[1]["n"] == 4
    assert set(calls[1]["arrivals"]) == {0.0}
    assert calls[1]["token_budget"] is None
    measured = calls[2:]
    assert [call["token_budget"] for call in measured] == [
        None, 512, 256, 64, None, 512, 256, 64,
    ]
    expected_multiplier = (0.5 / 4) / 0.6
    expected_arrivals = [index * expected_multiplier for index in range(4)]
    for call in measured:
        assert call["arrivals"] == pytest.approx(expected_arrivals)

    calibration_events = [
        json.loads(line) for line in capsys.readouterr().err.splitlines()
        if json.loads(line).get("event") == "f193_arrival_calibration"
    ]
    assert len(calibration_events) == 1
    assert calibration_events[0]["per_request_s"] == pytest.approx(0.125)
    assert calibration_events[0]["arrival_multiplier"] == pytest.approx(expected_multiplier)
    assert emitted[0]["meta"]["arrival"]["per_request_s"] == pytest.approx(0.125)
    assert emitted[0]["meta"]["arrival"]["arrival_multiplier"] == pytest.approx(
        expected_multiplier
    )


def test_utilization_preparation_uses_measurement_thread_condition(
        tmp_path, monkeypatch):
    trace_path = tmp_path / "arrival.jsonl"
    write_trace(_trace(), trace_path)
    active_threads = []
    calibration_threads = []
    measurement_threads = []
    load_calls = []

    @contextmanager
    def fake_pinned_threads(threads):
        active_threads.append(threads)
        try:
            yield
        finally:
            active_threads.pop()

    def fake_load_model(args):
        load_calls.append(args.threads)
        return object(), object(), "fp32"

    def fake_calibrate(args, model, cfg, dtype, trace):
        calibration_threads.append(active_threads[-1] if active_threads else None)
        return trace, {}

    def fake_serve(*args, **kwargs):
        measurement_threads.append(active_threads[-1] if active_threads else None)
        return _results()

    monkeypatch.setattr(runner, "pinned_threads", fake_pinned_threads)
    monkeypatch.setattr(runner, "_load_model", fake_load_model)
    monkeypatch.setattr(runner, "_calibrate_arrival", fake_calibrate)
    monkeypatch.setattr(paged, "serve_offline", fake_serve)
    monkeypatch.setattr(runner, "_emit", lambda table, table_out: None)

    assert runner.main([
        "--mode", "ttft-long-compare", "--budgets", "1", "--trials", "1",
        "--threads", "2", "--trace", str(trace_path), "--utilization", "0.6",
        "--table-out", "ch10.json",
    ]) == 0

    assert load_calls == [2]
    assert calibration_threads == [2]
    assert measurement_threads == [2, 2]


@pytest.mark.parametrize("seed", [2, 3, 4])
def test_poisson_arrivals_reject_overflow_from_large_finite_interval(seed):
    with pytest.raises(ValueError):
        poisson_arrivals(seed, 4, 1.7e308)


@pytest.mark.parametrize("location", ["header", "row"])
def test_trace_to_text_rejects_nonfinite_json(location):
    trace = _trace()
    if location == "header":
        trace["header"]["arrival_mean_interval"] = float("nan")
    else:
        trace["rows"][0]["arrival"] = float("inf")

    with pytest.raises(ValueError, match="Out of range float values"):
        trace_to_text(trace)
