"""F193 T7: prefill-between observations and comparison table contracts."""

import json
import tomllib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import bench.run_ch10_chunked as runner
import mie.engine.paged_serve as paged
from mie.engine.paged_serve import RequestResult, serve_offline

ROOT = Path(__file__).resolve().parents[1]
PREFILL_COLUMN_NAMES = [
    "prefill_tokens_between_p50",
    "prefill_tokens_between_p95",
    "prefill_tokens_between_max",
]
PREFILL_METRIC_KEYS = PREFILL_COLUMN_NAMES
TTFT_BREAKDOWN_COLUMNS = [
    "wait_long_p50_s",
    "wait_long_p95_s",
    "prefill_long_p50_s",
    "prefill_long_p95_s",
]


class _Clock:
    def __call__(self):
        return 0.0


class _Model:
    def __init__(self):
        self.cfg = SimpleNamespace(
            num_hidden_layers=1, num_key_value_heads=1, head_dim=1,
        )
        self.dtype = torch.float32

    def __call__(self, ids, *, cache, start_pos=0):
        tokens = [int(token) for token in ids[0].tolist()]
        cache._len = start_pos + len(tokens)
        logits = torch.zeros((1, len(tokens), 16), dtype=torch.float32)
        logits[0, :, 1] = 1.0
        return logits


def _rows():
    return [
        {"id": 0, "prompt_ids": [1], "output_len": 2, "long": True},
        {"id": 1, "prompt_ids": [2], "output_len": 2},
        {"id": 2, "prompt_ids": [3], "output_len": 2},
    ]


def _serve(budget):
    model = _Model()
    return serve_offline(
        model, model.cfg, _rows(), round_robin=True, token_budget=budget,
        clock=_Clock(), dtype=torch.float32, block_size=4, num_blocks=64,
    )


def _request_result():
    return RequestResult(
        id=1, prompt_len=1, output_ids=[1], ttft_s=0.0, itl_s=[],
        hit_blocks=0, long=False,
    )


def _metrics_with_prefill():
    return {
        "ttft_long_p50_s": 1.0,
        "ttft_long_p95_s": 2.0,
        "itl_p95_s": 3.0,
        "prefill_tokens_between_p50": 4,
        "prefill_tokens_between_p95": 5,
        "prefill_tokens_between_max": 6,
    }


def test_request_result_prefill_list_has_an_independent_default():
    first = _request_result()
    second = _request_result()

    assert first.prefill_tokens_between == []
    first.prefill_tokens_between.append(3)
    assert second.prefill_tokens_between == []


def test_prefill_observations_have_one_value_per_itl_sample():
    results = _serve(1)

    assert all(
        len(result.prefill_tokens_between) == len(result.itl_s)
        for result in results
    )
    metrics = runner._metrics(results)
    assert metrics["n_itl"] == sum(
        len(result.itl_s) for result in results if not result.long
    )
    assert all(metrics.get(key) is not None for key in PREFILL_METRIC_KEYS)


def test_unlimited_still_records_prefill_between_values():
    results = _serve(None)

    assert all(
        len(result.prefill_tokens_between) == len(result.itl_s)
        for result in results
    )
    assert any(
        value > 0
        for result in results if not result.long
        for value in result.prefill_tokens_between
    )
    metrics = runner._metrics(results)
    assert all(metrics.get(key) is not None for key in PREFILL_METRIC_KEYS)


def test_compare_rows_append_wait_metrics_in_both_orders(monkeypatch):
    monkeypatch.setattr(paged, "serve_offline", lambda *args, **kwargs: [])
    monkeypatch.setattr(runner, "_metrics", lambda results: _metrics_with_prefill())
    args = SimpleNamespace(token_budget=256, budgets="512", device="cpu")

    with_flag = runner._compare_rows(
        object(), object(), object(), object(), args,
        config_column="token_budget", flag_column="token_budget",
    )
    without_flag = runner._compare_rows(
        object(), object(), object(), object(), args,
        config_column="config", flag_column=None,
    )

    assert with_flag == [
        ["unlimited", 1.0, 2.0, 3.0, 4, 5, 6],
        ["512", 1.0, 2.0, 3.0, 4, 5, 6],
    ]
    assert without_flag == [
        ["unlimited", 3.0, 1.0, 2.0, 4, 5, 6],
        ["512", 3.0, 1.0, 2.0, 4, 5, 6],
    ]


def test_table_column_contracts_add_wait_metrics_only_to_cpu_comparisons(monkeypatch):
    monkeypatch.setattr(runner, "_load_model", lambda args: (object(), object(), "fp32"))
    monkeypatch.setattr(runner, "_long_trace", lambda *args, **kwargs: object())
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {})
    monkeypatch.setattr(runner, "_compare_rows", lambda *args, **kwargs: [])
    args = SimpleNamespace(
        model="unused", dtype="fp32", device="cpu", threads=2,
        budgets="512", token_budget=None, table_out=None,
    )

    ttft_table = runner._ttft_long_compare(args)
    compare_table = runner._compare(args)

    ttft_columns = [column["name"] for column in ttft_table["columns"]]
    compare_columns = [column["name"] for column in compare_table["columns"]]
    assert ttft_columns == [
        "token_budget", "ttft_long_p50_s", "ttft_long_p95_s",
        *TTFT_BREAKDOWN_COLUMNS, "itl_p95_other_s",
        *PREFILL_COLUMN_NAMES, "n_long", "n_itl",
    ]
    assert compare_columns == [
        "config", "itl_p95_s", "ttft_long_p50_s", "ttft_long_p95_s",
    ]


def test_itl_sweep_table_appends_wait_values(monkeypatch):
    monkeypatch.setattr(paged, "serve_offline", lambda *args, **kwargs: [])
    monkeypatch.setattr(runner, "_load_model", lambda args: (object(), object(), "fp32"))
    monkeypatch.setattr(runner, "_long_trace", lambda *args, **kwargs: object())
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {})
    monkeypatch.setattr(runner, "_metrics", lambda results: {
        **_metrics_with_prefill(), "n_long": 30, "n_itl": 4,
    })
    args = SimpleNamespace(
        model="unused", dtype="fp32", device="cpu", threads=2,
        budgets="512", table_out=None,
    )

    table = runner._itl_budget_sweep(args)
    assert [column["name"] for column in table["columns"]] == [
        "token_budget", "itl_p95_s", *PREFILL_COLUMN_NAMES, "n_long", "n_itl",
    ]
    assert table["rows"] == [[512, 3.0, 4, 5, 6, 30, 4]]


def test_cpu_record_columns_include_prefill_metrics_and_gpu_columns_match_cpu():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = {row["id"]: row for row in tomllib.load(stream)["record"]}

    assert records["ch10-itl-p95-chunked-smollm2-135m-cpu"]["columns"] == [
        "token_budget", "itl_p50_s", "itl_p95_s", "itl_p99_s", "itl_max_s",
        *PREFILL_COLUMN_NAMES, "n_long", "n_itl",
    ]
    ttft_columns = [
        "token_budget", "ttft_long_p50_s", "ttft_long_p95_s",
        *TTFT_BREAKDOWN_COLUMNS, "itl_p95_other_s",
        *PREFILL_COLUMN_NAMES, "n_long", "n_itl",
    ]
    assert records["ch10-ttft-long-chunked-smollm2-135m-cpu"]["columns"] == ttft_columns
    assert records["ch10-serving-qwen3-8b-gpu"]["columns"] == ttft_columns


class _AdvanceClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def _diagnostic_args(**overrides):
    values = {
        "model": "unused", "dtype": "fp32", "device": "cpu", "threads": 2,
        "budgets": "512", "token_budget": None, "table_out": None,
        "trace": "bench/traces/ch10-long-mixed.jsonl",
        "mode": "ttft-long-compare",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _diagnostic_metrics():
    return {**_metrics_with_prefill(), "n_long": 1, "n_itl": 2}


def test_condition_and_request_logs_are_stderr_json(monkeypatch, capsys):
    clock = _AdvanceClock()
    calls = []

    def fake_serve(*args, **kwargs):
        calls.append(kwargs)
        start = clock()
        kwargs["diagnostic"]({
            "event": "request", "id": 9, "arrival": start, "start": start,
            "first_token": start + 1.0, "wait_s": 0.0,
            "prefill_s": 1.0, "status": "complete",
        })
        clock.advance(2.0)
        return []

    monkeypatch.setattr(paged, "serve_offline", fake_serve)
    monkeypatch.setattr(runner, "_metrics", lambda results: _diagnostic_metrics())
    trace = {"rows": [
        {"prompt_ids": [1], "output_len": 1, "arrival": 1.5},
        {"prompt_ids": [2], "output_len": 1, "arrival": 2.5},
    ]}
    args = _diagnostic_args(clock=clock)

    rows = runner._compare_rows(
        object(), object(), object(), trace, args,
        config_column="token_budget", flag_column="token_budget",
    )

    assert [row[0] for row in rows] == ["unlimited", "512"]
    assert len(calls) == 2
    assert all(call["clock"] is clock for call in calls)
    captured = capsys.readouterr()
    assert captured.out == ""
    events = [json.loads(line) for line in captured.err.splitlines()]
    assert [event["event"] for event in events] == [
        "f193_condition_start", "request", "f193_condition_end",
        "f193_condition_start", "request", "f193_condition_end",
    ]
    starts = [event for event in events if event["event"] == "f193_condition_start"]
    ends = [event for event in events if event["event"] == "f193_condition_end"]
    requests = [event for event in events if event["event"] == "request"]
    assert [event["start_s"] for event in starts] == [0.0, 2.0]
    assert [event["end_s"] for event in ends] == [2.0, 4.0]
    assert [event["elapsed_s"] for event in ends] == [2.0, 2.0]
    assert all(event["status"] == "complete" for event in ends)
    assert all(event["arrival_offsets"] == [1.5, 2.5] for event in starts)
    assert all(event["trace"].endswith("ch10-long-mixed.jsonl") for event in starts)
    assert [event["config"] for event in requests] == ["unlimited", "512"]
    assert [event["token_budget"] for event in requests] == [None, 512]
    for event in requests:
        assert event["mode"] == "ttft-long-compare"
        assert event["wait_s"] == event["start"] - event["arrival"]
        assert event["prefill_s"] == event["first_token"] - event["start"]
        assert event["wait_s"] + event["prefill_s"] == (
            event["first_token"] - event["arrival"]
        )


def test_non_f193_and_gpu_paths_leave_diagnostic_disabled(monkeypatch, capsys):
    calls = []

    def fake_serve(*args, **kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr(paged, "serve_offline", fake_serve)
    monkeypatch.setattr(runner, "_metrics", lambda results: _diagnostic_metrics())
    for device, trace_path in [
        ("cpu", None),
        ("cuda", "bench/traces/ch10-long-mixed.jsonl"),
    ]:
        args = _diagnostic_args(device=device, trace=trace_path, mode="compare")
        runner._compare_rows(
            object(), object(), object(), {"rows": []}, args,
            config_column="config", flag_column=None,
            include_prefill_metrics=False,
        )

    assert len(calls) == 4
    assert all(call.get("diagnostic") is None for call in calls)
    assert capsys.readouterr().err == ""


def test_condition_end_log_is_emitted_when_serve_raises(monkeypatch, capsys):
    clock = _AdvanceClock()

    def fail_serve(*args, **kwargs):
        clock.advance(3.0)
        raise RuntimeError("injected condition failure")

    monkeypatch.setattr(paged, "serve_offline", fail_serve)
    args = _diagnostic_args(clock=clock)

    with pytest.raises(RuntimeError, match="injected condition"):
        runner._compare_rows(
            object(), object(), object(), {"rows": []}, args,
            config_column="token_budget", flag_column="token_budget",
        )

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert [event["event"] for event in events] == [
        "f193_condition_start", "f193_condition_end",
    ]
    assert events[-1]["status"] == "error"
    assert events[-1]["elapsed_s"] == 3.0


def test_request_diagnostic_fields_stay_out_of_metrics():
    metrics = runner._metrics(_serve(None))

    assert not {
        "arrival", "start", "first_token", "wait_s", "prefill_s",
    }.intersection(metrics)
