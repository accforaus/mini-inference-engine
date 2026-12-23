"""F186 CLI and ch08 serving behavior tests with CPU-only fakes."""

import json
import shlex
import statistics
import tomllib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest


RECORDS_TOML = Path(__file__).resolve().parent.parent / "bench" / "records.toml"


def _summary(value=1.0):
    return {
        "n": 1,
        "time_s": 2.0,
        "throughput_req_s": float(value),
        "p50_e2e_s": 2.0,
        "p95_e2e_s": 2.0,
        "p95_ttft_s": 2.0,
        "utilization": 1.0,
    }


def _args(mode="compare", **updates):
    values = {
        "mode": mode,
        "max_batch": 2,
        "prompt_len": 2,
        "n": 4,
        "seed": 0,
        "rate": 2.0,
        "len_dist": "fixed",
        "trace": "unused.jsonl",
        "device": "cpu",
        "dtype": "fp32",
        "warmup": 1,
        "trial_index": 0,
        "seeds": "0,1",
        "mean_output_len": 8,
        "observation_start": None,
        "observation_end": None,
    }
    values.update(updates)
    return SimpleNamespace(**values)


def _fake_loads(monkeypatch, rows):
    from bench import run_ch08_serving as runner

    monkeypatch.setattr(runner, "_load_requests", lambda _path: rows)
    monkeypatch.setattr(runner, "_load_model", lambda _args: object())
    return runner


def _capture_workloads(monkeypatch, args, rows):
    runner = _fake_loads(monkeypatch, rows)
    captured = []

    def fake_run(_model, workload, _scheduler_name, _max_batch):
        captured.append([dict(row) for row in workload])
        return {"summary": _summary(), "requests": []}

    monkeypatch.setattr(runner, "_run", fake_run)
    runner._serving_table(args)
    return captured


def _capture_pair_workloads(monkeypatch, args):
    runner = _fake_loads(monkeypatch, _trace_rows())
    captured = []

    def fake_run_pair(_model, workload, _max_batch, **_kwargs):
        captured.append([dict(row) for row in workload])
        return {
            name: {"summary": _summary(), "requests": []}
            for name in ("static", "continuous")
        }

    monkeypatch.setattr(runner, "_run_pair", fake_run_pair)
    runner._serving_table(args)
    return captured


def _trace_rows():
    return [
        {"id": index, "arrival": arrival, "prompt_ids": [1], "output_len": 2}
        for index, arrival in enumerate([0.5, 1.25, 2.5, 4.0])
    ]


@pytest.mark.parametrize("mode", ["fixed-mean-variance", "variance-sweep", "compare"])
def test_burst_arrival_zeroes_all_requests_in_serving_modes(monkeypatch, mode):
    args = _args(mode=mode, arrival="burst", warmup=0, n=4, seeds="0")
    captured = _capture_workloads(monkeypatch, args, _trace_rows())

    assert captured
    for workload in captured:
        assert len(workload) == 4
        assert [row["arrival"] for row in workload] == [0.0] * 4


@pytest.mark.parametrize("mode", ["fixed-mean-variance", "variance-sweep"])
def test_burst_keeps_the_same_request_samples_through_table_generation(monkeypatch, mode):
    common = {"mode": mode, "warmup": 0, "n": 4, "seeds": "0,1"}
    poisson = _capture_pair_workloads(
        monkeypatch, _args(arrival="poisson", **common)
    )
    burst = _capture_pair_workloads(
        monkeypatch, _args(arrival="burst", **common)
    )

    assert len(poisson) == len(burst)
    assert len(poisson) == (8 if mode == "fixed-mean-variance" else 4)
    for poisson_rows, burst_rows in zip(poisson, burst):
        assert [row["output_len"] for row in poisson_rows] == [
            row["output_len"] for row in burst_rows
        ]
        assert [row["prompt_ids"] for row in poisson_rows] == [
            row["prompt_ids"] for row in burst_rows
        ]
        assert [row["id"] for row in poisson_rows] == [row["id"] for row in burst_rows]
        assert any(row["arrival"] != 0.0 for row in poisson_rows)
        assert [row["arrival"] for row in burst_rows] == [0.0] * 4


@pytest.mark.parametrize("mode", ["fixed-mean-variance", "variance-sweep", "compare"])
@pytest.mark.parametrize("arrival", ["poisson", "missing"])
def test_poisson_and_missing_arrival_preserve_existing_arrivals(
    monkeypatch, mode, arrival,
):
    args = _args(mode=mode, warmup=0, n=4, seeds="0")
    if arrival != "missing":
        args.arrival = arrival
    rows = _trace_rows()
    captured = _capture_workloads(monkeypatch, args, rows)

    if mode == "fixed-mean-variance":
        from sim.batching import LENGTH_DISTS, generate_fixed_mean_workload

        expected = {
            tuple(
                row["arrival"]
                for row in generate_fixed_mean_workload(
                    0, 2.0, length_dist, n=4, prompt_len=2, mean_output_len=8,
                )
            )
            for length_dist in LENGTH_DISTS
        }
    elif mode == "variance-sweep":
        from sim.batching import LENGTH_DISTS, generate_workload

        expected = {
            tuple(
                row["arrival"]
                for row in generate_workload(0, 2.0, length_dist, n=4, prompt_len=2)
            )
            for length_dist in LENGTH_DISTS
        }
    else:
        expected = {tuple(row["arrival"] for row in rows)}

    actual = {tuple(row["arrival"] for row in workload) for workload in captured}
    assert actual == expected


def test_arrival_parser_defaults_to_poisson_and_accepts_burst():
    from bench.run_ch08_serving import _parser

    parser = _parser()
    default_args = parser.parse_args(["--mode", "compare"])
    burst_args = parser.parse_args(["--mode", "compare", "--arrival", "burst"])

    assert default_args.arrival == "poisson"
    assert burst_args.arrival == "burst"


@pytest.mark.parametrize("record_id, expected_arrival", [
    ("ch08-variance-fixed-mean-smollm2-135m-cpu", "poisson"),
    ("ch08-variance-fixed-mean-burst-smollm2-135m-cpu", "burst"),
])
def test_fixed_mean_record_command_parses_arrival_and_n32(record_id, expected_arrival):
    from bench.run_ch08_serving import _parser

    with RECORDS_TOML.open("rb") as stream:
        records = {record["id"]: record for record in tomllib.load(stream)["record"]}
    argv = shlex.split(records[record_id]["command"])
    args = _parser().parse_args(argv[2:])

    assert args.n == 32
    assert args.arrival == expected_arrival


def test_compare_warmup_is_excluded_and_scheduler_order_alternates(monkeypatch):
    from bench import run_ch08_serving as runner

    rows = [{"id": 0, "arrival": 0.0, "prompt_ids": [1], "output_len": 2}]
    _fake_loads(monkeypatch, rows)
    calls = []

    def fake_run(_model, _rows, scheduler_name, _max_batch):
        calls.append(scheduler_name)
        return {"summary": _summary(len(calls)), "requests": []}

    monkeypatch.setattr(runner, "_run", fake_run)
    first = runner._serving_table(_args(trial_index=0))
    second = runner._serving_table(_args(trial_index=1))

    # Each trial discards one warmup per scheduler before its measured pair.
    assert calls == [
        "static", "continuous", "static", "continuous",
        "continuous", "static", "continuous", "static",
    ]
    assert len(first["rows"]) == 2
    assert len(second["rows"]) == 2
    first_values = {row[0]: row[1] for row in first["rows"]}
    second_values = {row[0]: row[1] for row in second["rows"]}
    assert first_values == {"static": 3.0, "continuous": 4.0}
    assert second_values == {"static": 8.0, "continuous": 7.0}


def test_fixed_mean_variance_table_contains_actual_sample_statistics(monkeypatch):
    from bench import run_ch08_serving as runner

    rows = [{"id": 0, "arrival": 0.0, "prompt_ids": [1], "output_len": 2}]
    _fake_loads(monkeypatch, rows)

    def fake_run(_model, _rows, _scheduler_name, _max_batch):
        return {"summary": _summary(), "requests": []}

    monkeypatch.setattr(runner, "_run", fake_run)
    table = runner._serving_table(_args(
        mode="fixed-mean-variance", warmup=0, n=16, seeds="0,1",
    ))

    from sim.batching import LENGTH_DISTS, generate_fixed_mean_workload

    names = [column["name"] for column in table["columns"]]
    assert len(table["rows"]) == 2 * len(LENGTH_DISTS) * 2
    assert "population_variance_output_len" in names
    assert "sample_variance_output_len" not in names
    for row in table["rows"]:
        record = dict(zip(names, row))
        workload = generate_fixed_mean_workload(
            record["seed"], 2.0, record["len_dist"], n=16, prompt_len=2,
            mean_output_len=8,
        )
        lengths = [item["output_len"] for item in workload]
        assert record["sample_mean_output_len"] == pytest.approx(statistics.fmean(lengths))
        assert record["population_variance_output_len"] == pytest.approx(statistics.pvariance(lengths))
        assert record["sample_mean_output_len"] == pytest.approx(8.0)


@pytest.mark.parametrize("mode, expected_column", [
    ("little-law", "time_average_concurrency"),
    ("queue-breakdown", "wait_p50_s"),
])
def test_analysis_modes_emit_their_tables(monkeypatch, mode, expected_column):
    from bench import run_ch08_serving as runner

    rows = [{"id": 0, "arrival": 0.0, "prompt_ids": [1], "output_len": 3}]
    _fake_loads(monkeypatch, rows)
    request_row = {
        "id": 0,
        "arrival": 0.0,
        "start": 1.0,
        "first_token": 2.0,
        "finish": 5.0,
        "e2e": 5.0,
        "ttft": 2.0,
        "tokens": 3,
    }

    def fake_run(_model, _rows, _scheduler_name, _max_batch):
        return {"summary": _summary(), "requests": [request_row]}

    monkeypatch.setattr(runner, "_run", fake_run)
    table = runner._serving_table(_args(mode=mode, warmup=0))
    names = [column["name"] for column in table["columns"]]
    assert expected_column in names
    assert table["rows"]


def test_queue_breakdown_excludes_one_token_request_from_tpot(monkeypatch):
    from bench import run_ch08_serving as runner
    from bench.ch08_metrics import queue_breakdown

    rows = [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1], "output_len": 1},
        {"id": 1, "arrival": 0.0, "prompt_ids": [1], "output_len": 3},
    ]
    _fake_loads(monkeypatch, rows)
    request_rows = [
        {
            "id": 0, "arrival": 0.0, "start": 1.0, "first_token": 2.0,
            "finish": 2.0, "tokens": 1,
        },
        {
            "id": 1, "arrival": 0.0, "start": 1.0, "first_token": 2.0,
            "finish": 5.0, "tokens": 3,
        },
    ]

    def fake_run(_model, _rows, _scheduler_name, _max_batch):
        return {"summary": _summary(), "requests": request_rows}

    monkeypatch.setattr(runner, "_run", fake_run)
    table = runner._serving_table(_args(
        mode="queue-breakdown", warmup=0, scheduler="continuous",
    ))
    names = [column["name"] for column in table["columns"]]
    record = dict(zip(names, table["rows"][0]))
    breakdown = queue_breakdown({"continuous": request_rows})

    assert record["wait_n"] == 2
    assert record["tpot_n"] == 1
    assert record["tpot_max_s"] == pytest.approx(1.5)
    assert breakdown["continuous"]["tpot"]["samples"] == [1.5]


def test_clipped_observation_rejects_multiple_trials_before_model_execution(
    monkeypatch, capsys, tmp_path,
):
    from bench import run_ch08_serving as runner

    calls = []
    monkeypatch.setattr(runner, "_load_requests", lambda _path: [])
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    def fake_load_model(_args):
        calls.append("model")
        return object()

    def unexpected_run(*_args, **_kwargs):
        calls.append("run")
        raise AssertionError("model execution must not start")

    monkeypatch.setattr(runner, "_load_model", fake_load_model)
    monkeypatch.setattr(runner, "_run_pair", unexpected_run)

    with pytest.raises(SystemExit) as exc_info:
        runner.main([
            "--mode", "little-law", "--trace", "unused.jsonl",
            "--table-out", "little.json", "--trials", "2",
            "--observation-start", "0", "--observation-end", "5",
        ])

    assert exc_info.value.code == 2
    assert calls == []
    message = "--observation-start 또는 --observation-end를 지정한 채 --trials 2 이상을 사용할 수 없습니다"
    assert message in capsys.readouterr().err


def test_observation_free_trials_are_not_rejected(monkeypatch):
    from bench import run_ch08_serving as runner

    trial_counts = []

    def fake_run_command(_main, _argv, args, _parser):
        trial_counts.append(args.trials)
        return 0

    monkeypatch.setattr(runner.trials, "run_command", fake_run_command)
    assert runner.main([
        "--mode", "little-law", "--trace", "unused.jsonl",
        "--table-out", "little.json", "--trials", "5",
    ]) == 0
    assert trial_counts == [5]


def test_trace_summarize_cli_writes_summary_and_table(tmp_path, monkeypatch, capsys):
    from bench.workload import make_trace, write_trace
    from mie import cli

    path = tmp_path / "trace.jsonl"
    write_trace(path, make_trace(0, 2.0, "fixed", n=4, prompt_len=2))
    argv = ["trace", "summarize", "--trace", str(path)]
    assert cli.main(argv) == 0
    document = json.loads(capsys.readouterr().out.splitlines()[-1])
    names = [column["name"] for column in document["columns"]]
    row = dict(zip(names, document["rows"][0]))
    assert row["request_count"] == 4
    assert row["mean_output_len"] == pytest.approx(32.0)
    assert row["longest_request_arrival_ordinal"] >= 1

    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert cli.main([*argv, "--table-out", "trace_summary.json"]) == 0
    written = json.loads((tmp_path / "trace_summary.json").read_text(encoding="utf-8"))
    assert set(written) == {"columns", "rows"}
    assert written["columns"] == document["columns"]
    assert written["rows"] == document["rows"]
