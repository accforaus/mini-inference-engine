"""ch16 KV 압력 runner와 bench 관찰자 계약 시험."""

import importlib
import json
from contextlib import nullcontext

import pytest
import torch

from mie.config import ModelConfig
from mie.engine import offline
from mie.engine.request import Request
from mie.engine.scheduler import ContinuousScheduler
from mie.model.transformer import Transformer


@pytest.fixture
def runner():
    return importlib.import_module("bench.run_ch16_kv_pressure")


def _tiny_model(vocab_size=16):
    cfg = ModelConfig(
        vocab_size=vocab_size, hidden_size=4, intermediate_size=8, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=2,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=32, qk_norm=False, attention_bias=False,
    )
    generator = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=generator) * 0.2

    embed = rand(cfg.vocab_size, cfg.hidden_size)
    weights = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": embed,
        "model.layers.0.input_layernorm.weight": torch.ones(cfg.hidden_size),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(cfg.hidden_size),
        "model.layers.0.self_attn.q_proj.weight": rand(4, 4),
        "model.layers.0.self_attn.k_proj.weight": rand(2, 4),
        "model.layers.0.self_attn.v_proj.weight": rand(2, 4),
        "model.layers.0.self_attn.o_proj.weight": rand(4, 4),
        "model.layers.0.mlp.gate_proj.weight": rand(8, 4),
        "model.layers.0.mlp.up_proj.weight": rand(8, 4),
        "model.layers.0.mlp.down_proj.weight": rand(4, 8),
    }
    return Transformer(cfg, weights).eval()


def _requests():
    return [
        Request(0, 0.0, [1, 2], output_len=2),
        Request(1, 0.0, [3, 4], output_len=2),
        Request(2, 1.0, [5], output_len=1),
    ]


def _scheduler_kwargs(budget=64):
    return {
        "max_batch": 2,
        "kv": "paged",
        "block_size": 1,
        "kv_budget": budget,
        "kv_bytes_per_token": 1,
        "admission": "current",
        "preempt_on_pressure": True,
    }


def _replay(model, requests, scheduler, **kwargs):
    return offline.replay_offline(
        model, requests, scheduler, step_cost_ns=1_000_000_000,
        kv="paged", block_size=1, summary_contract="ch09", **kwargs,
    )


def _summary():
    return {
        "n": 2,
        "time_s": 2.0,
        "throughput_req_s": 1.0,
        "p50_e2e_s": 1.0,
        "p95_e2e_s": 2.0,
        "p95_ttft_s": 0.25,
        "preemptions": 1,
        "recomputed_tokens": 3,
    }


def _install_fake_sweep(monkeypatch, runner, calls):
    monkeypatch.setattr(runner, "_load_engine_and_tokenizer", lambda *args: (object(), None, None))
    monkeypatch.setattr(runner, "_pool_num_blocks", lambda *args, **kwargs: 8)
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(
        runner.loadgen, "thread_metadata", lambda threads: {"threads": threads, "thread_env": {}}
    )
    monkeypatch.setattr(
        runner.loadgen, "load_trace",
        lambda path: (
            {"rate": 2.0},
            [
                {"id": 0, "arrival": 1.0, "output_len": 1, "prompt_ids": [1]},
                {"id": 1, "arrival": 3.0, "output_len": 1, "prompt_ids": [2]},
            ],
        ),
    )

    def fake_replay(model, requests, scheduler, **kwargs):
        calls.append((requests, scheduler, kwargs))
        return {"requests": [], "summary": _summary(), "step_timings": []}

    monkeypatch.setattr(runner, "replay_observed", fake_replay)


def test_budget_is_same_for_all_rates(runner, monkeypatch, tmp_path):
    calls = []
    _install_fake_sweep(monkeypatch, runner, calls)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    rc = runner._cli([
        "--trace", "unused.jsonl", "--rates", "1,2,4", "--kv-budget", "1MiB",
        "--table-out", "kv.json",
    ])

    assert rc == 0
    assert len(calls) == 3
    assert [call[1].kv_budget for call in calls] == [1048576] * 3
    assert [call[2]["kv_budget"] for call in calls] == [1048576] * 3
    document = json.loads((tmp_path / "kv.json").read_text(encoding="utf-8"))
    assert [row[1] for row in document["rows"]] == [1048576] * 3


def test_queue_observer_tracks_waiting(runner):
    scheduler = runner.ObservedScheduler(
        max_batch=8, kv="paged", block_size=1,
        kv_budget=1, kv_bytes_per_token=1, admission="current",
        preempt_on_pressure=False,
    )
    requests = [Request(index, 0.0, [index + 1], output_len=1) for index in range(2)]
    for request in requests:
        scheduler.submit(request)

    assert scheduler.queue_length_max == 2
    assert [request.id for request in scheduler.schedule()] == [0]
    assert [request.id for request in scheduler.waiting] == [1]
    assert scheduler.blocked_by_budget == 1
    assert scheduler.queue_length_max == 2


def test_block_observer_uses_actual_allocator(runner):
    engine = runner.ObservedOfflineEngine(
        _tiny_model(), kv="paged", block_size=1, num_blocks=4,
    )
    shared_block = engine._allocator.allocate()
    engine._allocator.use(shared_block)

    assert engine._allocator.usage() == {shared_block: 2}
    engine.step([])
    assert engine.block_usage_max == pytest.approx(1 / 4)

    engine._allocator.allocate()
    engine.step([])
    assert engine.block_usage_max == pytest.approx(2 / 4)


def test_block_observer_observes_before_completion_release(runner):
    requests = [
        Request(0, 0.0, [1, 2, 3, 4], output_len=3),
        Request(1, 0.0, [5, 6], output_len=2),
        Request(2, 1.0, [7], output_len=1),
    ]
    scheduler = runner.ObservedScheduler(
        max_batch=3, kv="paged", block_size=2,
        kv_budget=12, kv_bytes_per_token=1, admission="current",
        preempt_on_pressure=True,
    )

    runner.replay_observed(
        _tiny_model(), requests, scheduler, step_cost_ns=1_000_000_000,
        kv="paged", block_size=2, summary_contract="ch09",
    )

    engine = runner.ObservedOfflineEngine.last_instance
    assert engine.block_usage_max == pytest.approx(1.0)


def test_observer_does_not_change_replay_result(runner, monkeypatch):
    model = _tiny_model()
    baseline = _replay(model, _requests(), ContinuousScheduler(**_scheduler_kwargs()))
    observed = runner.replay_observed(
        model, _requests(), runner.ObservedScheduler(**_scheduler_kwargs()),
        step_cost_ns=1_000_000_000, kv="paged", block_size=1,
        summary_contract="ch09",
    )

    assert observed["requests"] == baseline["requests"]
    assert observed["summary"] == baseline["summary"]
    assert observed["step_timings"] == baseline["step_timings"]

    original = offline._OfflineEngine

    def fail(*args, **kwargs):
        assert offline._OfflineEngine is runner.ObservedOfflineEngine
        raise RuntimeError("observer test failure")

    monkeypatch.setattr(offline, "replay_offline", fail)
    with pytest.raises(RuntimeError, match="observer test failure"):
        runner.replay_observed(model, _requests(), runner.ObservedScheduler(**_scheduler_kwargs()))
    assert offline._OfflineEngine is original


def test_arrival_scaling_uses_request_arrival(runner, monkeypatch, tmp_path):
    calls = []
    _install_fake_sweep(monkeypatch, runner, calls)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert runner._cli([
        "--trace", "unused.jsonl", "--rates", "1,2,4", "--kv-budget", "1MiB",
        "--table-out", "kv.json",
    ]) == 0

    arrivals = [[request.arrival for request in call[0]] for call in calls]
    assert arrivals == [[2.0, 6.0], [1.0, 3.0], [0.5, 1.5]]


def test_rates_require_three_steps(runner, monkeypatch, tmp_path):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setattr(
        runner, "_load_engine_and_tokenizer",
        lambda *args: pytest.fail("also load the model before validating rates"),
    )

    with pytest.raises(SystemExit) as exc_info:
        runner._cli([
            "--trace", "unused.jsonl", "--rates", "1,2", "--kv-budget", "1MiB",
            "--table-out", "kv.json",
        ])
    assert exc_info.value.code == 2
    assert list(tmp_path.iterdir()) == []


def test_trials_rejects_nonpositive_values(runner, monkeypatch, tmp_path):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    for trials in ("0", "-1"):
        with pytest.raises(SystemExit) as exc_info:
            runner._cli([
                "--trace", "unused.jsonl", "--rates", "1,2,4", "--kv-budget", "1MiB",
                "--trials", trials, "--table-out", "kv.json",
            ])
        assert exc_info.value.code == 2
    assert list(tmp_path.iterdir()) == []


def test_trials_aggregate_rows_and_keep_raw_meta(runner, monkeypatch, tmp_path):
    calls = []
    _install_fake_sweep(monkeypatch, runner, calls)
    snapshots = iter([
        {"loadavg_1m": float(index), "loadavg_5m": float(index), "loadavg_15m": float(index), "logical_cores": 8}
        for index in range(1, 5)
    ])
    monkeypatch.setattr(runner.sysinfo, "server_load_snapshot", lambda: next(snapshots))
    monkeypatch.setattr(
        runner, "_engine_observation", lambda: (len(calls) / 10.0, 8),
    )

    def fake_replay(model, requests, scheduler, **kwargs):
        calls.append((requests, scheduler, kwargs))
        index = len(calls) - 1
        scheduler.queue_length_max = index
        scheduler.preemptions = index
        scheduler.recomputed_tokens = index * 10
        if index == 4:
            raise ValueError("KV 예산이 부족해 요청을 끝낼 수 없다")
        summary = _summary()
        summary["preemptions"] = index
        summary["recomputed_tokens"] = index * 10
        summary["p95_ttft_s"] = (index + 1) / 10.0
        return {"requests": [], "summary": summary, "step_timings": []}

    monkeypatch.setattr(runner, "replay_observed", fake_replay)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert runner._cli([
        "--trace", "unused.jsonl", "--rates", "1,2,4", "--kv-budget", "1MiB",
        "--trials", "2", "--table-out", "kv.json",
    ]) == 0

    document = json.loads((tmp_path / "kv.json").read_text(encoding="utf-8"))
    names = [column["name"] for column in document["columns"]]
    rows = {row[0]: dict(zip(names, row)) for row in document["rows"]}
    assert list(rows) == [1.0, 2.0, 4.0]
    assert all(row["kv_budget"] == 1048576 for row in rows.values())
    assert rows[1.0]["preemptions"] == 1.5
    assert rows[1.0]["queue_length_max"] == 1.5
    assert rows[1.0]["recomputed_tokens"] == 15.0
    assert rows[1.0]["block_usage_max"] == pytest.approx(0.25)
    assert rows[1.0]["p95_ttft_ms"] == pytest.approx(250.0)
    assert rows[2.0]["p95_ttft_ms"] is None
    assert rows[4.0]["p95_ttft_ms"] == pytest.approx(450.0)

    meta = json.loads((tmp_path / "kv.json.meta.json").read_text(encoding="utf-8"))
    assert meta["axis_columns"] == ["rate", "kv_budget", "n"]
    raw_trials = meta["kv_pressure_trials"]
    assert len(raw_trials) == 2
    assert all(len(rows) == 3 for rows in raw_trials)
    assert [
        [row["preemptions"] for row in rows] for rows in raw_trials
    ] == [[0, 1, 2], [3, 4, 5]]
    assert [
        [row["queue_length_max"] for row in rows] for rows in raw_trials
    ] == [[0, 1, 2], [3, 4, 5]]
    assert [
        [row["recomputed_tokens"] for row in rows] for rows in raw_trials
    ] == [[0, 10, 20], [30, 40, 50]]
    assert [
        row["block_usage_max"] for rows in raw_trials for row in rows
    ] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert [
        [row["p95_ttft_ms"] for row in rows] for rows in raw_trials
    ][0] == pytest.approx([100.0, 200.0, 300.0])
    assert raw_trials[1][0]["p95_ttft_ms"] == pytest.approx(400.0)
    assert raw_trials[1][1]["p95_ttft_ms"] is None
    assert raw_trials[1][2]["p95_ttft_ms"] == pytest.approx(600.0)
    assert all(
        "server_load" not in row for rows in raw_trials for row in rows
    )
    assert meta["p95_null_reasons"] == [{
        "trial": 2,
        "rate": 2.0,
        "column": "p95_ttft_ms",
        "reason": "KV pressure error",
    }]
    assert meta["server_load"]["start"]["loadavg_1m"] == 1.0
    assert meta["server_load"]["end"]["loadavg_1m"] == 4.0


def test_trials_reject_different_budget_axes(runner, monkeypatch, tmp_path):
    calls = []
    _install_fake_sweep(monkeypatch, runner, calls)
    original_run_sweep = runner.run_sweep
    invocations = []

    def varying_budget(*args, **kwargs):
        rows, meta = original_run_sweep(*args, **kwargs)
        invocations.append(len(invocations) + 1)
        if len(invocations) == 2:
            rows[0]["kv_budget"] += 1
        return rows, meta

    monkeypatch.setattr(runner, "run_sweep", varying_budget)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    with pytest.raises(SystemExit) as exc_info:
        runner._cli([
            "--trace", "unused.jsonl", "--rates", "1,2,4", "--kv-budget", "1MiB",
            "--trials", "2", "--table-out", "kv.json",
        ])
    assert exc_info.value.code == 2
    assert len(invocations) == 2


def test_trials_reject_different_n(runner, monkeypatch, tmp_path):
    calls = []
    _install_fake_sweep(monkeypatch, runner, calls)
    original_run_sweep = runner.run_sweep
    invocations = []

    def varying_n(*args, **kwargs):
        rows, meta = original_run_sweep(*args, **kwargs)
        invocations.append(len(invocations) + 1)
        if len(invocations) == 2:
            rows[0]["n"] += 1
        return rows, meta

    monkeypatch.setattr(runner, "run_sweep", varying_n)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    with pytest.raises(SystemExit) as exc_info:
        runner._cli([
            "--trace", "unused.jsonl", "--rates", "1,2,4", "--kv-budget", "1MiB",
            "--trials", "2", "--table-out", "kv.json",
        ])
    assert exc_info.value.code == 2
    assert len(invocations) == 2


@pytest.mark.parametrize("message", [
    "요청 0에 입력 토큰이 없다",
    "블록 2를 자유롭게 할 수 없다",
    "KV 예산이 블록 하나도 담을 수 없다",
])
def test_run_sweep_propagates_non_pressure_value_errors(
    runner, monkeypatch, message,
):
    calls = []
    _install_fake_sweep(monkeypatch, runner, calls)

    def fail(*args, **kwargs):
        raise ValueError(message)

    monkeypatch.setattr(runner, "replay_observed", fail)
    with pytest.raises(ValueError) as exc_info:
        runner.run_sweep("unused.jsonl", [1.0, 2.0, 4.0], 1048576)
    assert str(exc_info.value) == message


def test_runner_meta_has_budget_and_observers(runner, monkeypatch, tmp_path):
    calls = []
    _install_fake_sweep(monkeypatch, runner, calls)
    snapshots = iter([
        {"loadavg_1m": 1.0, "loadavg_5m": 1.1, "loadavg_15m": 1.2, "logical_cores": 8},
        {"loadavg_1m": 2.0, "loadavg_5m": 2.1, "loadavg_15m": 2.2, "logical_cores": 8},
    ])
    monkeypatch.setattr(runner.sysinfo, "server_load_snapshot", lambda: next(snapshots))
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert runner._cli([
        "--trace", "unused.jsonl", "--rates", "1,2,4", "--kv-budget", "1MiB",
        "--table-out", "kv.json",
    ]) == 0

    meta = json.loads((tmp_path / "kv.json.meta.json").read_text(encoding="utf-8"))
    assert meta["kv_budget"] == 1048576
    assert meta["budget_kind"] == "bytes"
    assert meta["block_size"] == 16
    assert meta["num_blocks"] == 8
    assert meta["observers"] == {
        "scheduler": "ObservedScheduler",
        "engine": "ObservedOfflineEngine",
    }
    assert meta["scheduler"] == {
        "class": "ObservedScheduler",
        "base_class": "ContinuousScheduler",
        "max_batch": 8,
        "kv": "paged",
        "admission": "current",
        "preempt_on_pressure": True,
    }
    assert meta["server_load"]["start"]["loadavg_1m"] == 1.0
    assert meta["server_load"]["end"]["loadavg_1m"] == 2.0
    assert meta["axis_columns"] == ["rate", "kv_budget", "n"]
    assert meta["p95_null_reasons"] == []
    assert len(meta["kv_pressure_trials"]) == 1
    assert len(meta["kv_pressure_trials"][0]) == 3
    assert all(call[2]["step_cost_ns"] is None for call in calls)
    assert all(call[2]["summary_contract"] == "ch09" for call in calls)
