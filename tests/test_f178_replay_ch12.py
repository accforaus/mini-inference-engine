"""GPU-free contracts for F178 replay clocks and ch12 derived tables."""

import hashlib
import json
import shlex
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _records():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        return {row["id"]: row for row in tomllib.load(stream)["record"]}


def _row(throughput):
    return {
        "throughput_req_s": throughput,
        "ttft_p50_s": 1.0,
        "ttft_p95_s": 2.0,
        "tpot_p50_s": 1.0,
        "tpot_p95_s": 2.0,
    }


def _stage_row(combo, prefill, decode, sched, other, total):
    return {
        "combo": combo,
        "prefill": prefill,
        "decode": decode,
        "sched": sched,
        "other": other,
        "total": total,
    }


def _stage_document(rows):
    names = ["combo", "prefill", "decode", "sched", "other", "total"]
    document = {
        "columns": [{"name": name} for name in names],
        "rows": [[row[name] for name in names] for row in rows],
        "meta": {"inputs": "ch12-stage-time-smollm2-135m-cpu", "batch_size": 1},
    }
    payload = {"columns": document["columns"], "rows": document["rows"]}
    text = json.dumps(payload, ensure_ascii=False) + "\n"
    document["meta"].update({
        "command": (
            "python bench/run_ch12_stage_time.py --threads 4 --trials 5 "
            "--table-out ch12_stage_time.json"
        ),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    })
    return document


def _fake_serve(monkeypatch, argv):
    from mie import cli
    from mie.engine import offline

    calls = []
    summary = {
        "n": 1,
        "time_s": 2.0,
        "throughput_req_s": 0.5,
        "p50_e2e_s": 2.0,
        "p95_e2e_s": 2.0,
        "p95_ttft_s": 2.0,
        "utilization": 1.0,
        "iterations": 1,
        "max_concurrency": 1,
        "preemptions": 0,
        "reserved": 0,
        "internal": 0,
        "external": 0,
        "paged_internal": 0,
        "kv": "contiguous",
    }

    def fake_replay(model, requests, scheduler, **kwargs):
        calls.append(kwargs)
        return {"summary": summary, "requests": []}

    cfg = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=2)
    monkeypatch.setattr(offline, "replay_offline", fake_replay)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer", lambda *args: (object(), cfg, None)
    )
    rc = cli.main(argv)
    assert rc == 0
    return calls


def test_f178_fixed_step_cost_is_selected_only_for_schedule_shape_records():
    records = _records()
    fixed_ids = {
        "ch09-max-concurrency-smollm2-135m-cpu",
        "ch09-waste-vs-blocksize-cpu",
        "ch09-preemption-count-smollm2-135m-cpu",
    }
    actual_fixed_ids = {
        record_id
        for record_id, record in records.items()
        if "--step-cost-ns" in shlex.split(record["command"])
    }
    assert actual_fixed_ids == fixed_ids

    for record_id in sorted(fixed_ids):
        argv = shlex.split(records[record_id]["command"])
        assert int(argv[argv.index("--step-cost-ns") + 1]) > 0, record_id
        assert "--trials" in argv, record_id
        assert int(argv[argv.index("--trials") + 1]) >= 5, record_id

    # Timing records keep the real clock.  The fixed-shape records above instead
    # use separate fixed-shape and real-time replays; their time columns are not
    # supposed to become fixed-clock measurements.
    real_time_ids = {
        "ch09-step-latency-vs-blocksize-smollm2-135m-cpu",
        "ch09-serving-paged-qwen3-8b-gpu",
    }
    real_time_ids.update(record_id for record_id in records if record_id.startswith("ch12-"))
    for record_id in sorted(real_time_ids):
        assert "--step-cost-ns" not in shlex.split(records[record_id]["command"]), record_id


def test_serve_forwards_fixed_step_cost_and_records_it_in_meta(monkeypatch, capsys):
    trace = ROOT / "bench" / "traces" / "ch08.jsonl"
    calls = _fake_serve(monkeypatch, [
        "serve", "--offline", "--trace", str(trace), "--kv", "contiguous",
        "--kv-budget", "1KiB", "--step-cost-ns", "123456",
    ])

    assert calls[0]["step_cost_ns"] == 123456
    output = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert output["meta"]["step_cost_ns"] == 123456


def test_serve_without_fixed_step_cost_keeps_real_clock(monkeypatch, capsys):
    trace = ROOT / "bench" / "traces" / "ch08.jsonl"
    calls = _fake_serve(monkeypatch, [
        "serve", "--offline", "--trace", str(trace), "--kv", "contiguous",
        "--kv-budget", "1KiB",
    ])

    assert calls[0].get("step_cost_ns") is None
    output = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert "step_cost_ns" not in output["meta"]


def test_replay_fixed_cost_never_reads_the_wall_clock(monkeypatch):
    from mie.engine import offline
    from mie.engine.request import FINISHED, Request
    from mie.engine.scheduler import ContinuousScheduler

    class FakeEngine:
        def __init__(self, model, *, kv, block_size, num_blocks):
            self.num_blocks = num_blocks

        def step(self, requests):
            chosen = {}
            for request in requests:
                request.generated.append(7)
                request.status = FINISHED
                chosen[request.id] = 7
            return chosen

        def release(self, request_id):
            pass

    def unexpected_clock():
        raise AssertionError("fixed step cost must not read perf_counter_ns")

    monkeypatch.setattr(offline, "_OfflineEngine", FakeEngine)
    monkeypatch.setattr(offline, "_per_token", lambda model: 1)
    monkeypatch.setattr(offline.time, "perf_counter_ns", unexpected_clock)
    request = Request(0, 0.0, [1], output_len=1)
    result = offline.replay_offline(
        object(), [request], ContinuousScheduler(max_batch=1), step_cost_ns=2_000_000_000,
    )

    assert result["summary"]["time_s"] == 2.0
    assert result["step_timings"][0]["duration_s"] == 2.0


def test_ablation_trials_derive_contributions_from_round_differences(monkeypatch):
    from bench import run_ch12_ablation as runner

    steps = ("nocache", "kv")
    trial_count = 3
    combo_by_flags = {
        tuple(sorted(flags.items())): combo
        for _step, flags, combo in runner.cumulative_configs(steps)
    }
    values = {
        "nocache": [10.0, 20.0, 10.0],
        "nocache+kv": [15.0, 35.0, 20.0],
    }
    design = [combo for _step, _flags, combo in runner.cumulative_configs(steps)]
    calls = []
    round_slot = {}

    def fake_measure(_model, _cfg, _rows, flags, **_kwargs):
        combo = combo_by_flags[tuple(sorted(flags.items()))]
        index = len(calls) // len(design)
        calls.append(combo)
        if len(calls) <= len(design):
            return _row(999)
        if combo not in round_slot or round_slot[combo][0] != index:
            round_slot[combo] = (index, 0)
        order_index, seen = round_slot[combo]
        round_slot[combo] = (order_index, seen + 1)
        return _row(values[combo][order_index - 1])

    monkeypatch.setattr(runner, "measure_configuration", fake_measure)
    trace = {"rows": [{"id": 0, "arrival": 0.0, "prompt_ids": [1], "output_len": 1}]}
    table = runner.run_ablation(
        object(), object(), trace, steps, num_blocks=1, trials=trial_count,
    )

    names = [column["name"] for column in table["columns"]]
    kv_row = table["rows"][1]
    assert kv_row[names.index("throughput_req_s")] == 20.0
    assert kv_row[names.index("cumulative_throughput_req_s_contribution")] == 10.0
    assert kv_row[names.index("cumulative_throughput_req_s_contribution_min")] == 5.0
    assert kv_row[names.index("cumulative_throughput_req_s_contribution_max")] == 15.0
    sign_changed = kv_row[names.index("cumulative_throughput_req_s_contribution_sign_changed")]
    assert sign_changed == 0
    assert type(sign_changed) is int
    assert kv_row[names.index("removal_throughput_req_s_contribution")] is None
    assert kv_row[names.index("removal_throughput_req_s_contribution_max")] is None
    removal_sign = kv_row[names.index("removal_throughput_req_s_contribution_sign_changed")]
    assert removal_sign is None
    assert table["meta"]["trials"]["n"] == trial_count
    assert table["meta"]["warmup"] == design
    assert table["meta"]["round_order"] == [
        runner._rotate(design, index) for index in range(trial_count)
    ]
    assert len(calls) == len(design) + trial_count * len(design)
    assert all(
        "ratio" not in name and "/" not in name
        for name in names if name.endswith("_contribution")
    )


def test_amdahl_meta_lists_included_stages_and_fraction_sum():
    from bench.run_ch12_amdahl import build_amdahl_table

    baseline = _stage_row("nocache", 5, 3, 2, 0, 10)
    optimized = _stage_row("nocache+kv", 2.5, 1.5, 1, 0, 5)
    table = build_amdahl_table(_stage_document([baseline, optimized]))

    assert table["meta"]["included_stages"] == {
        "nocache": [],
        "nocache+kv": ["prefill", "decode", "sched"],
    }
    assert table["meta"]["fraction_sum"] == {
        "nocache": 0.0,
        "nocache+kv": pytest.approx(1.0),
    }
    assert table["rows"][1][3] is None
