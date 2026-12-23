"""F178 ch09 dual-clock replay and serve trial contracts."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "bench" / "traces" / "ch08.jsonl"


def _summary(*, time_s, iterations, utilization):
    return {
        "n": 1,
        "time_s": time_s,
        "throughput_req_s": 1 / time_s,
        "p50_e2e_s": time_s,
        "p95_e2e_s": time_s + 1,
        "p95_ttft_s": time_s + 2,
        "utilization": utilization,
        "iterations": iterations,
        "max_concurrency": iterations + 1,
        "preemptions": iterations + 2,
        "reserved": iterations + 3,
        "internal": iterations + 4,
        "external": iterations + 5,
        "paged_internal": iterations + 6,
        "kv": "contiguous",
    }


def _install_fake_serve(monkeypatch, replay):
    from mie import cli
    from mie.engine import offline

    cfg = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=2)
    monkeypatch.setattr(offline, "replay_offline", replay)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer", lambda *args: (object(), cfg, None)
    )
    return cli


def _serve_argv(*extra):
    return [
        "serve", "--offline", "--trace", str(TRACE), "--kv", "contiguous",
        "--kv-budget", "1KiB", *extra,
    ]


def test_fixed_cost_uses_fresh_dual_replays_and_column_clocks(monkeypatch, capsys):
    calls = []

    def fake_replay(model, requests, scheduler, **kwargs):
        calls.append((requests, scheduler, kwargs))
        if kwargs.get("step_cost_ns") is not None:
            summary = _summary(time_s=100, iterations=10, utilization=0.1)
        else:
            summary = _summary(time_s=2, iterations=20, utilization=0.8)
        return {"summary": summary, "requests": []}

    cli = _install_fake_serve(monkeypatch, fake_replay)
    assert cli.main(_serve_argv("--step-cost-ns", "123456")) == 0

    assert len(calls) == 2
    fixed_requests, fixed_scheduler, fixed_kwargs = calls[0]
    real_requests, real_scheduler, real_kwargs = calls[1]
    assert fixed_kwargs["step_cost_ns"] == 123456
    assert real_kwargs.get("step_cost_ns") is None
    assert fixed_requests is not real_requests
    assert fixed_scheduler is not real_scheduler
    assert fixed_requests[0] is not real_requests[0]

    output = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert output["iterations"] == 10
    assert output["max_concurrency"] == 11
    assert output["preemptions"] == 12
    assert output["reserved"] == 13
    assert output["internal"] == 14
    assert output["external"] == 15
    assert output["paged_internal"] == 16
    assert output["time_s"] == 2
    assert output["throughput_req_s"] == 0.5
    assert output["p50_e2e_s"] == 2
    assert output["p95_e2e_s"] == 3
    assert output["p95_ttft_s"] == 4
    assert output["utilization"] == 0.8
    assert output["meta"]["step_cost_ns"] == 123456
    clocks = output["meta"]["clock_by_column"]
    assert clocks["iterations"] == "fixed"
    assert clocks["max_concurrency"] == "fixed"
    assert clocks["preemptions"] == "fixed"
    assert clocks["reserved"] == "fixed"
    assert clocks["internal"] == "fixed"
    assert clocks["external"] == "fixed"
    assert clocks["paged_internal"] == "fixed"
    assert clocks["time_s"] == "real"
    assert clocks["throughput_req_s"] == "real"
    assert clocks["p50_e2e_s"] == "real"
    assert clocks["p95_e2e_s"] == "real"
    assert clocks["p95_ttft_s"] == "real"
    assert clocks["utilization"] == "real"


def test_serve_trials_repeat_dual_replay_and_write_cell_medians(monkeypatch, tmp_path, capsys):
    fixed_counts = [0]
    real_counts = [0]

    def fake_replay(model, requests, scheduler, **kwargs):
        if kwargs.get("step_cost_ns") is not None:
            index = fixed_counts[0]
            fixed_counts[0] += 1
            summary = _summary(
                time_s=100 + index, iterations=10 + index, utilization=0.1,
            )
        else:
            index = real_counts[0]
            real_counts[0] += 1
            summary = _summary(
                time_s=2 + index, iterations=20 + index, utilization=0.8,
            )
        return {"summary": summary, "requests": []}

    cli = _install_fake_serve(monkeypatch, fake_replay)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert cli.main(_serve_argv(
        "--step-cost-ns", "123456", "--trials", "3", "--table-out", "summary.json",
    )) == 0

    assert fixed_counts[0] == 3
    assert real_counts[0] == 3
    document = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    names = [column["name"] for column in document["columns"]]
    row = document["rows"][0]
    assert row[names.index("iterations")] == 11
    assert row[names.index("time_s")] == 3
    assert row[names.index("throughput_req_s")] == pytest.approx(1 / 3)
    assert row[names.index("p50_e2e_s")] == 3
    assert row[names.index("p95_e2e_s")] == 4
    assert row[names.index("p95_ttft_s")] == 5
    assert row[names.index("utilization")] == 0.8

    meta = json.loads((tmp_path / "summary.json.meta.json").read_text(encoding="utf-8"))
    assert meta["trials"]["n"] == 3
    assert meta["trials"]["min"] is not None
    assert meta["trials"]["max"] is not None
    cells = {
        (cell["row"], cell["column"]): cell
        for cell in meta["trials"]["cells"]
    }
    assert cells[(0, "iterations")]["n"] == 3
    assert cells[(0, "iterations")]["min"] == 10
    assert cells[(0, "iterations")]["max"] == 12
    assert cells[(0, "time_s")]["n"] == 3
    assert cells[(0, "time_s")]["min"] == 2
    assert cells[(0, "time_s")]["max"] == 4
    assert meta["clock_by_column"]["iterations"] == "fixed"
    assert meta["clock_by_column"]["time_s"] == "real"

    output = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert output["time_s"] == 3
    assert output["iterations"] == 11
    assert output["meta"]["clock_by_column"]["time_s"] == "real"
    assert output["meta"]["clock_by_column"]["iterations"] == "fixed"
    assert output["meta"]["trials"]["n"] == 3


def test_serve_trials_with_table_out_aggregate_summary_and_meta(monkeypatch, tmp_path, capsys):
    counts = {"fixed": 0, "real": 0}

    def fake_replay(model, requests, scheduler, **kwargs):
        kind = "fixed" if kwargs.get("step_cost_ns") is not None else "real"
        index = counts[kind]
        counts[kind] += 1
        if kind == "fixed":
            summary = _summary(time_s=100 + index, iterations=10 + index, utilization=0.1)
        else:
            summary = _summary(time_s=2 + index, iterations=20 + index, utilization=0.8)
        return {"summary": summary, "requests": []}

    cli = _install_fake_serve(monkeypatch, fake_replay)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert cli.main(_serve_argv(
        "--step-cost-ns", "123456", "--trials", "3", "--table-out", "summary.json",
    )) == 0

    assert counts == {"fixed": 3, "real": 3}
    output = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert output["time_s"] == 3
    assert output["iterations"] == 11
    assert output["meta"]["trials"]["n"] == 3
    assert output["meta"]["clock_by_column"]["time_s"] == "real"
    assert output["meta"]["clock_by_column"]["iterations"] == "fixed"


def test_step_latency_rejects_fixed_cost_before_model_load(monkeypatch, capsys):
    from mie import cli

    def unexpected_load(*args):
        raise AssertionError("model must not be loaded for an invalid clock combination")

    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", unexpected_load)
    with pytest.raises(SystemExit) as exc_info:
        cli.main(_serve_argv(
            "--kv", "paged", "--block-size", "4", "--step-latency",
            "--table-out", "steps.json", "--step-cost-ns", "123456",
        ))

    assert exc_info.value.code == 2
    assert "--step-cost-ns" in capsys.readouterr().err
