"""F193 T8: repeated ch10 measurements and long-prompt sample contracts."""

import argparse
import json
import os
import tempfile
import tomllib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import bench.run_ch10_chunked as runner
import mie.engine.paged_serve as paged

ROOT = Path(__file__).resolve().parents[1]
F193_TRACE = "bench/traces/ch10-long-mixed.jsonl"
PREFILL_COLUMNS = [
    "prefill_tokens_between_p50",
    "prefill_tokens_between_p95",
    "prefill_tokens_between_max",
]


def _read_trace(name):
    lines = [
        json.loads(line)
        for line in (ROOT / name).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return lines[0], lines[1:]


def _results(long_count=30, short_count=2):
    long_results = [
        SimpleNamespace(
            long=True, ttft_s=0.1 + index * 0.001, itl_s=[],
            prefill_tokens_between=[],
        )
        for index in range(long_count)
    ]
    short_results = [
        SimpleNamespace(
            long=False, ttft_s=0.2, itl_s=[0.01, 0.02],
            prefill_tokens_between=[1, 2],
        )
        for _ in range(short_count)
    ]
    return long_results + short_results


def _args(trace=F193_TRACE):
    return SimpleNamespace(
        model="unused", dtype="fp32", device="cpu", threads=2,
        budgets="512", token_budget=None, table_out=None, trace=trace,
    )


def _fake_runner(monkeypatch):
    monkeypatch.setattr(runner, "_load_model", lambda args: (object(), object(), "fp32"))
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {})


def _capture_serve(monkeypatch):
    calls = []

    def fake_serve(*args, **kwargs):
        calls.append(kwargs)
        return _results(long_count=1, short_count=1)

    monkeypatch.setattr(paged, "serve_offline", fake_serve)
    return calls


class _PoolModel:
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


def _fake_measurement(monkeypatch, trace, results):
    monkeypatch.setattr(runner, "_load_model", lambda args: (object(), object(), "fp32"))
    monkeypatch.setattr(runner, "_long_trace", lambda *args, **kwargs: trace)
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {})
    monkeypatch.setattr(paged, "serve_offline", lambda *args, **kwargs: results)
    monkeypatch.setattr(runner, "_emit", lambda table, table_out: None)


def _trace_with_long_count(count):
    rows = [
        {"id": index, "long": True, "prompt_ids": [1], "output_len": 1}
        for index in range(count)
    ]
    rows.extend(
        {"id": count + index, "long": False, "prompt_ids": [2], "output_len": 1}
        for index in range(2)
    )
    return {"header": {"n": len(rows)}, "rows": rows}


def test_existing_trace_keeps_64_rows_and_seven_long_requests():
    header, rows = _read_trace("bench/traces/ch10-long.jsonl")

    assert header["n"] == 64
    assert header["long_prompt_ratio"] == 0.1
    assert len(rows) == 64
    assert sum(bool(row.get("long")) for row in rows) == 7


def test_f193_trace_has_64_rows_and_32_long_requests():
    header, rows = _read_trace(F193_TRACE)

    assert header["n"] == 64
    assert header["long_prompt_ratio"] == 0.5
    assert header["long_prompt_len"] == 1024
    assert header["output_len"] == 32
    assert len(rows) == 64
    assert sum(bool(row.get("long")) for row in rows) == 32


def test_metrics_report_long_and_itl_sample_counts():
    metrics = runner._metrics(_results(long_count=30, short_count=2))

    assert metrics["n_long"] == 30
    assert metrics["n_itl"] == 4


def test_f193_summary_rejects_29_original_long_rows(monkeypatch):
    trace = _trace_with_long_count(29)
    _fake_measurement(monkeypatch, trace, _results(long_count=29))

    with pytest.raises(ValueError, match="30"):
        runner._ttft_long_compare(_args())


def test_f193_summary_accepts_30_and_outputs_actual_sample_counts(monkeypatch):
    trace = _trace_with_long_count(30)
    _fake_measurement(monkeypatch, trace, _results(long_count=30))

    table = runner._ttft_long_compare(_args())

    assert [column["name"] for column in table["columns"]][-2:] == ["n_long", "n_itl"]
    assert all(row[-2:] == [30, 4] for row in table["rows"])


def test_itl_sweep_outputs_sample_counts(monkeypatch):
    trace = _trace_with_long_count(30)
    _fake_measurement(monkeypatch, trace, _results(long_count=30))

    table = runner._itl_budget_sweep(_args())

    assert [column["name"] for column in table["columns"]][-2:] == ["n_long", "n_itl"]
    assert table["rows"][0][-2:] == [30, 4]


def _trial_table(value):
    return {
        "columns": [{"name": "token_budget"}, {"name": "value"}],
        "rows": [[512, value]],
        "meta": {},
    }


def test_default_trials_is_one_and_emits_the_single_table(monkeypatch):
    calls = []
    emitted = []

    def measure(args):
        calls.append(args)
        return _trial_table(7)

    monkeypatch.setattr(runner, "_ttft_long_compare", measure)
    monkeypatch.setattr(runner, "_emit", lambda table, table_out: emitted.append(table))

    assert runner.main(["--mode", "ttft-long-compare", "--table-out", "ch10.json"]) == 0
    assert len(calls) == 1
    assert emitted[0]["rows"] == [[512, 7]]


def test_trials_five_calls_measure_five_times_and_uses_median(monkeypatch):
    calls = []
    emitted = []

    def measure(args):
        value = len(calls) + 1
        calls.append(value)
        return _trial_table(value)

    monkeypatch.setattr(runner, "_ttft_long_compare", measure)
    monkeypatch.setattr(runner, "_emit", lambda table, table_out: emitted.append(table))

    assert runner.main([
        "--mode", "ttft-long-compare", "--table-out", "ch10.json", "--trials", "5",
    ]) == 0
    assert calls == [1, 2, 3, 4, 5]
    assert emitted[0]["rows"] == [[512, 3]]
    assert emitted[0]["meta"]["trials"]["n"] == 5


def test_f193_record_commands_and_column_contracts():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = {row["id"]: row for row in tomllib.load(stream)["record"]}

    cpu_ids = [
        "ch10-itl-p95-chunked-smollm2-135m-cpu",
        "ch10-ttft-long-chunked-smollm2-135m-cpu",
    ]
    for record_id in cpu_ids:
        record = records[record_id]
        assert "--trials 5" in record["command"]
        assert f"--trace {F193_TRACE}" in record["command"]
        assert "--utilization 0.6" in record["command"]
        assert record["columns"][-2:] == ["n_long", "n_itl"]

    gpu = records["ch10-serving-qwen3-8b-gpu"]
    assert "--trials 5" in gpu["command"]
    assert f"--trace {F193_TRACE}" in gpu["command"]
    assert "--utilization 0.6" in gpu["command"]
    assert gpu["columns"] == records[
        "ch10-ttft-long-chunked-smollm2-135m-cpu"
    ]["columns"]

    for record_id in [*cpu_ids, "ch10-serving-qwen3-8b-gpu"]:
        note = records[record_id]["note"]
        assert "1024토큰" in note
        assert "8192토큰" in note
        assert "40960토큰" in note
        assert "512·256·64" in note
        assert "2048→1024→640→544→520" not in note
        assert "5분" not in note
        assert "축소" not in note
        assert "8토큰" not in note


def test_f193_fixed_trace_needs_2432_blocks():
    header, rows = _read_trace(F193_TRACE)
    required = sum(
        (len(row["prompt_ids"]) + row["output_len"] + 15) // 16
        for row in rows
    )
    long_rows = [row for row in rows if row.get("long")]

    assert header["long_prompt_len"] == 1024
    assert len(rows) == 64
    assert len(long_rows) == 32
    assert all(len(row["prompt_ids"]) == 1024 for row in long_rows)
    assert required == 2432
    assert required > 2048


def test_itl_sweep_uses_sized_pool_for_f193_trace(monkeypatch):
    calls = _capture_serve(monkeypatch)
    _fake_runner(monkeypatch)

    runner._itl_budget_sweep(_args())

    assert len(calls) == 1
    assert calls[0]["num_blocks"] == 2432


def test_compare_rows_uses_sized_pool_for_f193_trace(monkeypatch):
    calls = _capture_serve(monkeypatch)
    trace = runner._long_trace(F193_TRACE)

    runner._compare_rows(
        object(), object(), object(), trace, _args(),
        config_column="token_budget", flag_column="token_budget",
    )

    assert len(calls) == 2
    assert [call["num_blocks"] for call in calls] == [2432, 2432]


def test_default_trace_keeps_serve_offline_default_pool(monkeypatch):
    calls = _capture_serve(monkeypatch)
    _fake_runner(monkeypatch)
    _, rows = _read_trace("bench/traces/ch10-long.jsonl")
    required = sum(
        (len(row["prompt_ids"]) + row["output_len"] + 15) // 16
        for row in rows
    )
    assert required <= 2048

    runner._itl_budget_sweep(_args(trace=None))
    runner._compare_rows(
        object(), object(), object(), runner._long_trace(), _args(trace=None),
        config_column="token_budget", flag_column="token_budget",
    )

    assert len(calls) == 3
    assert all("num_blocks" not in call for call in calls)


def test_f193_fixed_trace_runs_through_real_serve_with_sized_pool(monkeypatch):
    model = _PoolModel()
    monkeypatch.setattr(
        runner, "_load_model", lambda args: (model, model.cfg, torch.float32),
    )
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {})

    table = runner._itl_budget_sweep(_args())

    assert len(table["rows"]) == 1


def test_compare_rows_passes_sized_pool_for_synthetic_trace(monkeypatch):
    calls = _capture_serve(monkeypatch)
    rows = [
        {"prompt_ids": [1] * 2048, "output_len": 32, "long": True}
        for _ in range(16)
    ]
    trace = {"header": {"n": len(rows)}, "rows": rows}
    required = sum(
        (len(row["prompt_ids"]) + row["output_len"] + 15) // 16
        for row in rows
    )
    assert required > 2048
    assert runner._round_robin_pool_kwargs(trace) == {"num_blocks": required}

    runner._compare_rows(
        object(), object(), object(), trace, _args(),
        config_column="token_budget", flag_column="token_budget",
    )

    assert [call["num_blocks"] for call in calls] == [required, required]


def test_trials_keep_table_contract_when_diagnostic_stderr_is_present(
        monkeypatch, capsys):
    calls = []
    emitted = []

    def measure(args):
        calls.append(args)
        print(json.dumps({
            "event": "request", "id": len(calls), "wait_s": 1.0,
            "prefill_s": 2.0, "status": "complete",
        }), file=runner.sys.stderr)
        return _trial_table(len(calls))

    monkeypatch.setattr(runner, "_ttft_long_compare", measure)
    monkeypatch.setattr(runner, "_emit", lambda table, table_out: emitted.append(table))

    assert runner.main([
        "--mode", "ttft-long-compare", "--table-out", "ch10.json", "--trials", "5",
    ]) == 0

    assert len(calls) == 5
    assert emitted[0]["columns"] == [{"name": "token_budget"}, {"name": "value"}]
    assert emitted[0]["rows"] == [[512, 3]]
    assert len(capsys.readouterr().err.splitlines()) == 5


def test_run_command_keeps_axis_options_and_rejects_reordered_axis_rows(monkeypatch, tmp_path):
    from bench import trials

    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    calls = []

    def main(argv):
        calls.append(argv)
        directory = Path(os.environ["EVIDENCE_TABLE_DIR"])
        block_size = 4 if len(calls) == 1 else 8
        table = {
            "columns": [{"name": "block_size"}, {"name": "value"}],
            "rows": [[block_size, len(calls) * 10]],
        }
        (directory / "axis.json").write_text(json.dumps(table), encoding="utf-8")
        (directory / "axis.json.meta.json").write_text(
            json.dumps({"axis_columns": ["block_size"]}), encoding="utf-8",
        )
        return 0

    args = SimpleNamespace(trials=2, table_out="axis.json", json=False)
    parser = argparse.ArgumentParser()
    argv = [
        "serve", "--block-size", "4", "--block-size", "8",
        "--trials", "2", "--table-out", "axis.json",
    ]
    with pytest.raises(SystemExit):
        trials.run_command(main, argv, args, parser)

    assert len(calls) == 2
    for call in calls:
        assert call.count("--block-size") == 2
        assert call[-2:] == ["--trials", "1"]


def _run_fake_trials(monkeypatch, tmp_path, metas, *, merge_ch16_meta=False):
    """table-out trial을 가짜 main으로 실행하고 최종 sidecar을 읽는다."""
    from bench import trials

    output = tmp_path / "output"
    output.mkdir()
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(output))
    directories = []
    calls = []

    def main(argv):
        index = len(calls)
        calls.append(argv)
        directory = Path(os.environ["EVIDENCE_TABLE_DIR"])
        directories.append(directory)
        table = {
            "columns": [{"name": "rate"}, {"name": "value"}],
            "rows": [[1.0, float(index + 1)]],
        }
        (directory / "trial.json").write_text(json.dumps(table), encoding="utf-8")
        (directory / "trial.json.meta.json").write_text(
            json.dumps(metas[index]), encoding="utf-8"
        )
        return 0

    args = SimpleNamespace(
        trials=len(metas), table_out="trial.json", json=False,
    )
    parser = argparse.ArgumentParser()
    kwargs = {"merge_ch16_meta": True} if merge_ch16_meta else {}
    trials.run_command(
        main,
        ["--trials", str(len(metas)), "--table-out", "trial.json"],
        args,
        parser,
        **kwargs,
    )
    meta = json.loads((output / "trial.json.meta.json").read_text(encoding="utf-8"))
    return meta, directories


def _load_snapshot(marker):
    return {
        "loadavg_1m": float(marker),
        "loadavg_5m": float(marker) + 0.1,
        "loadavg_15m": float(marker) + 0.2,
        "logical_cores": marker,
    }


def test_trial_tables_use_standard_temp_root(monkeypatch, tmp_path):
    standard = tmp_path / "standard"
    standard.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("TMPDIR", str(standard))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(tempfile, "tempdir", None)

    _meta, directories = _run_fake_trials(monkeypatch, tmp_path, [{}, {}])
    assert len(directories) == 2
    assert all(directory.parent == standard for directory in directories)
    assert all(not directory.is_relative_to(home) for directory in directories)


def test_trial_meta_merges_server_load(monkeypatch, tmp_path):
    first_start = _load_snapshot(1)
    first_end = _load_snapshot(2)
    last_end = _load_snapshot(3)
    metas = [
        {
            "server_load": {"start": first_start, "end": first_end},
            "p95_null_reasons": [],
        },
        {
            "server_load": {"start": _load_snapshot(4), "end": last_end},
            "p95_null_reasons": [],
        },
    ]

    meta, _directories = _run_fake_trials(
        monkeypatch, tmp_path, metas, merge_ch16_meta=True,
    )
    assert meta["server_load"] == {"start": first_start, "end": last_end}


def test_trial_meta_rejects_partial_server_load(monkeypatch, tmp_path):
    metas = [
        {
            "server_load": {
                "start": _load_snapshot(1), "end": _load_snapshot(2),
            },
            "p95_null_reasons": [],
        },
        {"p95_null_reasons": []},
    ]
    with pytest.raises(SystemExit):
        _run_fake_trials(
            monkeypatch, tmp_path, metas, merge_ch16_meta=True,
        )


def test_trial_meta_concatenates_p95_null_reasons(monkeypatch, tmp_path):
    metas = [
        {
            "server_load": {
                "start": _load_snapshot(1), "end": _load_snapshot(2),
            },
            "p95_null_reasons": [
                {"rate": 1.0, "column": "p95_ttft_ms_hist", "reason": "empty histogram"},
            ],
        },
        {
            "server_load": {
                "start": _load_snapshot(3), "end": _load_snapshot(4),
            },
            "p95_null_reasons": [
                {"rate": 2.0, "column": "p95_ttft_ms_log", "reason": "too few samples"},
            ],
        },
    ]

    meta, _directories = _run_fake_trials(
        monkeypatch, tmp_path, metas, merge_ch16_meta=True,
    )
    assert meta["p95_null_reasons"] == [
        {
            "trial": 1,
            "rate": 1.0,
            "column": "p95_ttft_ms_hist",
            "reason": "empty histogram",
        },
        {
            "trial": 2,
            "rate": 2.0,
            "column": "p95_ttft_ms_log",
            "reason": "too few samples",
        },
    ]
