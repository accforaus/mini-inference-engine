"""F193 admission block cause and ch09 record contracts."""

import json
import shlex
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from bench.workload import make_trace, trace_to_text, write_trace
from mie import cli
from mie.engine import offline
from mie.engine.request import FINISHED, Request
from mie.engine.scheduler import ContinuousScheduler
from sim.kv_cache import kv_bytes_per_token

ROOT = Path(__file__).resolve().parents[1]
BLOCKED_COLUMNS = ["blocked_by_budget", "blocked_by_batch"]
SUMMARY_COLUMNS = [
    "n", "time_s", "throughput_req_s", "p50_e2e_s", "p95_e2e_s",
    "p95_ttft_s", "utilization", "iterations", "max_concurrency",
    *BLOCKED_COLUMNS, "preemptions", "recomputed_tokens", "reserved_avg", "reserved_max",
    "internal_avg", "internal_max", "external", "paged_internal_avg",
    "paged_internal_max", "kv",
]


def _requests(count=3):
    return [Request(index, 0.0, [1], output_len=1) for index in range(count)]


def _scheduler(kv, *, max_batch=8, budget=4):
    kwargs = {
        "max_batch": max_batch, "kv_budget": budget, "kv_bytes_per_token": 1,
        "block_size": 2, "kv": kv,
    }
    if kv == "contiguous":
        kwargs["slot_tokens"] = 2
    return ContinuousScheduler(**kwargs)


@pytest.mark.parametrize("kv", ["contiguous", "paged"])
def test_budget_failure_is_counted_before_batch_failure(kv):
    scheduler = _scheduler(kv)
    for request in _requests():
        scheduler.submit(request)

    assert [request.id for request in scheduler.schedule()] == [0, 1]
    assert scheduler.blocked_by_budget == 1
    assert scheduler.blocked_by_batch == 0


def test_batch_failure_is_counted_only_when_budget_fits():
    scheduler = _scheduler("contiguous", max_batch=1, budget=100)
    for request in _requests(2):
        scheduler.submit(request)

    assert [request.id for request in scheduler.schedule()] == [0]
    assert scheduler.blocked_by_budget == 0
    assert scheduler.blocked_by_batch == 1


def test_budget_failure_wins_when_batch_is_also_full():
    scheduler = _scheduler("contiguous", max_batch=1, budget=2)
    for request in _requests(2):
        scheduler.submit(request)

    assert [request.id for request in scheduler.schedule()] == [0]
    assert scheduler.blocked_by_budget == 1
    assert scheduler.blocked_by_batch == 0


def test_full_batch_does_not_preempt_when_budget_also_fails():
    scheduler = ContinuousScheduler(
        max_batch=1, kv_budget=2, kv_bytes_per_token=1,
        block_size=2, kv="contiguous", slot_tokens=2,
        preempt_on_pressure=True,
    )
    for request in _requests(2):
        scheduler.submit(request)

    assert [request.id for request in scheduler.schedule()] == [0]
    assert scheduler.preemptions == 0
    assert scheduler.blocked_by_budget == 1
    assert scheduler.blocked_by_batch == 0
    assert [request.id for request in scheduler.waiting] == [1]


@pytest.mark.parametrize("kv", ["contiguous", "paged"])
def test_replay_summary_reports_blocked_causes(monkeypatch, kv):
    class FakeEngine:
        def __init__(self, model, **kwargs):
            self.num_blocks = kwargs.get("num_blocks")

        def step(self, requests):
            chosen = {}
            for request in requests:
                request.generated.append(7)
                request.status = FINISHED
                chosen[request.id] = 7
            return chosen

        def release(self, request_id):
            pass

    monkeypatch.setattr(offline, "_OfflineEngine", FakeEngine)
    monkeypatch.setattr(offline, "_per_token", lambda model: 1)
    model = SimpleNamespace(
        cfg=SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=2),
        dtype=torch.float32, device="cpu",
    )
    scheduler = _scheduler(kv)

    slot_kwargs = {"slot_tokens": 2} if kv == "contiguous" else {}
    result = offline.replay_offline(
        model, _requests(), scheduler, step_cost_ns=1_000_000_000,
        kv=kv, block_size=2, kv_budget=4, **slot_kwargs,
    )

    assert result["summary"]["n"] == 3
    assert result["summary"]["blocked_by_budget"] == 1
    assert result["summary"]["blocked_by_batch"] == 0


def _summary():
    return {
        "n": 1, "time_s": 1.0, "throughput_req_s": 1.0,
        "p50_e2e_s": 1.0, "p95_e2e_s": 1.0, "p95_ttft_s": 1.0,
        "utilization": 1.0, "iterations": 1, "max_concurrency": 1,
        "blocked_by_budget": 0, "blocked_by_batch": 0,
        "preemptions": 0, "reserved": 0, "internal": 0, "external": 0,
        "paged_internal": 0, "kv": "contiguous",
    }


def _install_fake_replay(monkeypatch, calls):
    cfg = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=2)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer", lambda *args, **kwargs: (object(), cfg, None),
    )

    def fake_replay(model, requests, scheduler, **kwargs):
        calls.append((scheduler, kwargs))
        return {"requests": [], "summary": _summary()}

    monkeypatch.setattr(offline, "replay_offline", fake_replay)


def _write_ch09_trace(path):
    write_trace(path, make_trace(seed=0, n=1, prompt_tokens=1, output_len=1))


def _write_ch08_trace(path):
    write_trace(path, make_trace(seed=0, rate=2.0, length_dist="fixed", n=1))


def test_cli_ch09_forwards_explicit_max_batch(monkeypatch, tmp_path):
    calls = []
    _install_fake_replay(monkeypatch, calls)
    trace = tmp_path / "trace.jsonl"
    _write_ch09_trace(trace)

    rc = cli.main([
        "serve", "--offline", "--trace", str(trace), "--kv", "contiguous",
        "--kv-budget", "1KiB", "--max-batch", "3",
    ])

    assert rc == 0
    assert len(calls) == 1
    scheduler, kwargs = calls[0]
    assert scheduler.max_batch == 3
    assert kwargs.get("kv_budget") == 1024


def test_cli_ch09_defaults_to_eight_and_prints_blocked_columns(monkeypatch, tmp_path, capsys):
    calls = []
    _install_fake_replay(monkeypatch, calls)
    trace = tmp_path / "trace.jsonl"
    _write_ch09_trace(trace)

    rc = cli.main([
        "serve", "--offline", "--trace", str(trace), "--kv", "contiguous",
        "--kv-budget", "1KiB",
    ])

    assert rc == 0
    assert calls[0][0].max_batch == 8
    lines = capsys.readouterr().out.splitlines()
    assert "blocked_by_budget" in lines[-3]
    assert "blocked_by_batch" in lines[-3]
    output = json.loads(lines[-1])
    assert output["blocked_by_budget"] == 0
    assert output["blocked_by_batch"] == 0


def test_cli_ch08_max_batch_alone_keeps_summary_contract(monkeypatch, tmp_path, capsys):
    calls = []
    _install_fake_replay(monkeypatch, calls)
    trace = tmp_path / "trace.jsonl"
    _write_ch08_trace(trace)

    rc = cli.main([
        "serve", "--offline", "--trace", str(trace), "--max-batch", "2",
    ])

    assert rc == 0
    scheduler, kwargs = calls[0]
    assert scheduler.max_batch == 2
    assert kwargs == {}
    lines = capsys.readouterr().out.splitlines()
    assert "blocked_by_budget" not in lines[-3]
    assert "blocked_by_batch" not in lines[-3]
    output = json.loads(lines[-1])
    assert "blocked_by_budget" not in output
    assert "blocked_by_batch" not in output


def test_h1_records_use_same_burst_admission_contract():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = {row["id"]: row for row in tomllib.load(stream)["record"]}

    def option_values(argv, name):
        return [value for index, value in enumerate(argv) if index and argv[index - 1] == name]

    maximum = records["ch09-max-concurrency-smollm2-135m-cpu"]
    maximum_argv = shlex.split(maximum["command"])
    assert maximum_argv[maximum_argv.index("--trace") + 1] == "bench/traces/ch09-burst.jsonl"
    assert option_values(maximum_argv, "--kv") == ["contiguous", "paged"]
    assert option_values(maximum_argv, "--slot-tokens") == ["384"]
    assert option_values(maximum_argv, "--kv-budget") == ["70778880B"]
    assert option_values(maximum_argv, "--max-batch") == ["32"]
    assert option_values(maximum_argv, "--admission") == ["final"]
    assert int(maximum_argv[maximum_argv.index("--step-cost-ns") + 1]) > 0
    assert int(maximum_argv[maximum_argv.index("--trials") + 1]) >= 5
    assert maximum["columns"] == SUMMARY_COLUMNS
    assert "blocked_by_budget" in maximum["note"]
    assert "blocked_by_batch" in maximum["note"]

    waste = records["ch09-waste-vs-blocksize-cpu"]
    waste_argv = shlex.split(waste["command"])
    assert waste_argv[waste_argv.index("--trace") + 1] == "bench/traces/ch09-burst.jsonl"
    assert option_values(waste_argv, "--kv") == ["paged"]
    assert option_values(waste_argv, "--block-size") == ["4", "8", "16", "32"]
    assert option_values(waste_argv, "--kv-budget") == ["70778880B"]
    assert option_values(waste_argv, "--max-batch") == ["32"]
    assert option_values(waste_argv, "--admission") == ["final"]
    assert "--slot-tokens" not in waste_argv
    assert waste["columns"] == [*SUMMARY_COLUMNS[:-1], "block_size", "kv"]
    assert "blocked_by_budget" in waste["note"]
    assert "blocked_by_batch" in waste["note"]


def test_burst_trace_is_fixed_input_and_budget_fits_four_slots():
    from bench.workload import make_ch09_burst_trace

    path = ROOT / "bench" / "traces" / "ch09-burst.jsonl"
    assert path.is_file(), "fixed ch09 burst trace is missing"
    expected = make_ch09_burst_trace(
        seed=0, n=32, vocab_limit=4096,
        prompt_len_min=16, prompt_len_max=256,
        output_len_min=16, output_len_max=128,
    )
    assert path.read_text(encoding="utf-8") == trace_to_text(expected)

    lines = path.read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])
    rows = [json.loads(line) for line in lines[1:]]
    assert header["trace_kind"] == "ch09-burst"
    assert header["n"] == 32
    assert header["arrival"] == 0.0
    assert len(rows) == 32
    assert all(16 <= len(row["prompt_ids"]) <= 256 for row in rows)
    assert all(16 <= row["output_len"] <= 128 for row in rows)
    assert all(row["arrival"] == 0 for row in rows)

    per_token = kv_bytes_per_token(
        layers=30, kv_heads=3, head_dim=64, dtype="fp32",
    )
    assert per_token == 46080
    assert 4 * 384 * per_token == 70778880
    assert 5 * 384 * per_token > 70778880


def test_fix2_hand_case_compares_contiguous_slot_and_paged_final_blocks():
    requests = [
        Request(index, 0.0, [1] * (length - 1), output_len=1)
        for index, length in enumerate([3, 3, 3, 9])
    ]
    contiguous = ContinuousScheduler(
        max_batch=4, kv="contiguous", block_size=4,
        kv_budget=20, slot_tokens=12,
    )
    paged = ContinuousScheduler(
        max_batch=4, kv="paged", block_size=4, kv_budget=20,
    )
    for request in requests:
        contiguous.submit(request)
        paged.submit(request)

    assert [request.id for request in contiguous.schedule()] == [0]
    assert contiguous.blocked_by_budget > 0
    assert contiguous.blocked_by_batch == 0
    assert contiguous.reserved_tokens == 12

    assert [request.id for request in paged.schedule()] == [0, 1, 2]
    assert paged.blocked_by_budget > 0
    assert paged.blocked_by_batch == 0
    assert paged.reserved_tokens == 12


def test_fix2_paged_current_and_final_round_actual_lengths_without_slot():
    request = Request(7, 0.0, [1] * 5, output_len=4)
    request.generated = [3, 4]
    current = ContinuousScheduler(
        max_batch=1, kv="paged", block_size=4, admission="current",
        kv_budget=100,
    )
    final = ContinuousScheduler(
        max_batch=1, kv="paged", block_size=4, admission="final",
        kv_budget=100, kv_bytes_per_token=2,
    )

    assert current._need_tokens(request) == 8
    assert final._need_tokens(request) == 12
    assert final._need_bytes(request) == 24
    assert offline._pool_size(
        [request], kv="paged", block_size=4, budget=None,
        budget_kind="none", per_token=None, num_blocks=None,
    ) == 3
