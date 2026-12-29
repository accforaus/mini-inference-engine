"""F193 step-weighted waste and summary contract tests."""

import tomllib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from bench.workload import make_trace, write_trace
from mie import cli
from mie.engine import offline
from mie.engine.request import FINISHED, Request
from mie.engine.scheduler import ContinuousScheduler

ROOT = Path(__file__).resolve().parents[1]


def _model():
    return SimpleNamespace(
        cfg=SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=2),
        dtype=torch.float32,
        device="cpu",
    )


def _install_fake_engine(monkeypatch):
    class FakeEngine:
        def __init__(self, model, **kwargs):
            self.num_blocks = kwargs.get("num_blocks")

        def step(self, requests):
            chosen = {}
            for request in requests:
                request.generated.append(7)
                chosen[request.id] = 7
                if len(request.generated) >= request.output_len:
                    request.status = FINISHED
            return chosen

        def release(self, request_id):
            pass

    monkeypatch.setattr(offline, "_OfflineEngine", FakeEngine)
    monkeypatch.setattr(offline, "_per_token", lambda model: 1)


def _requests():
    return [
        Request(0, 0.0, [1], output_len=2),
        Request(1, 0.0, [1, 2], output_len=1),
    ]


def test_time_weighted_stats_use_independent_step_sums():
    from sim.paged_kv import (
        current_fragmentation_stats,
        fragmentation_stats,
        time_weighted_fragmentation_stats,
    )

    samples = [
        {
            "duration_s": 2.0,
            "final_lengths": [10, 6],
            "max_lengths": [12, 8],
            "current_lengths": [4, 5],
        },
        {
            "duration_s": 1.0,
            "final_lengths": [10, 6, 4],
            "max_lengths": [14, 8, 6],
            "current_lengths": [8, 2, 1],
        },
    ]

    assert current_fragmentation_stats([10], [12], [5], 4) == {
        "reserved": 5,
        "internal": 2,
        "external": 0,
        "paged_internal": 3,
    }
    # The existing simulator still derives paged_internal from final length 10.
    assert fragmentation_stats(
        [10], 4, max_lengths=[12], current_lengths=[5],
    )["paged_internal"] == 2

    result = time_weighted_fragmentation_stats(samples, 4)

    # Step sums are (reserved, internal, paged) = (7, 4, 3) and (9, 8, 5).
    # The duration weights are 2 and 1, so the denominators are 3.
    assert result["reserved_avg"] == pytest.approx(23 / 3)
    assert result["reserved_max"] == 9
    assert result["internal_avg"] == pytest.approx(16 / 3)
    assert result["internal_max"] == 8
    assert result["paged_internal_avg"] == pytest.approx(11 / 3)
    assert result["paged_internal_max"] == 5
    assert result["external"] == 0


@pytest.mark.parametrize(
    "kv,expected_internal_avg,expected_internal_max,expected_paged_avg,expected_paged_max",
    [
        ("contiguous", 4.5, 6, 0, 0),
        ("paged", 0, 0, 3.5, 5),
    ],
)
def test_replay_ch09_uses_pre_step_logical_lengths_and_keeps_legacy_default(
    monkeypatch, kv, expected_internal_avg, expected_internal_max,
    expected_paged_avg, expected_paged_max,
):
    _install_fake_engine(monkeypatch)
    model = _model()
    slot_kwargs = {"slot_tokens": 6} if kv == "contiguous" else {}
    scheduler = ContinuousScheduler(
        max_batch=2, kv=kv, block_size=4, **slot_kwargs,
    )

    legacy = offline.replay_offline(
        model, _requests(), scheduler, step_cost_ns=1_000_000_000,
        kv=kv, block_size=4, **slot_kwargs,
    )
    assert "reserved" in legacy["summary"]
    assert "reserved_avg" not in legacy["summary"]

    result = offline.replay_offline(
        model,
        _requests(),
        ContinuousScheduler(max_batch=2, kv=kv, block_size=4, **slot_kwargs),
        step_cost_ns=1_000_000_000,
        kv=kv,
        block_size=4,
        **slot_kwargs,
        summary_contract="ch09",
    )
    summary = result["summary"]

    # Before step 1: current=(1, 2), reserved=3, internal=6, paged=5.
    # Before step 2: current=(2), reserved=1, internal=3, paged=2.
    assert summary["reserved_avg"] == pytest.approx(2)
    assert summary["reserved_max"] == 3
    assert summary["internal_avg"] == pytest.approx(expected_internal_avg)
    assert summary["internal_max"] == expected_internal_max
    assert summary["paged_internal_avg"] == pytest.approx(expected_paged_avg)
    assert summary["paged_internal_max"] == expected_paged_max
    assert summary["external"] == 0
    assert "reserved" not in summary
    assert "internal" not in summary
    assert "paged_internal" not in summary


def test_ch09_summary_records_use_weighted_columns_and_external_note():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = {row["id"]: row for row in tomllib.load(stream)["record"]}

    expected = [
        "n", "time_s", "throughput_req_s", "p50_e2e_s", "p95_e2e_s",
        "p95_ttft_s", "utilization", "iterations", "max_concurrency",
        "blocked_by_budget", "blocked_by_batch", "preemptions", "recomputed_tokens",
        "reserved_avg", "reserved_max", "internal_avg", "internal_max",
        "external", "paged_internal_avg", "paged_internal_max", "kv",
    ]
    gpu_expected = [
        "n", "time_s", "throughput_req_s", "p50_e2e_s", "p95_e2e_s",
        "p95_ttft_s", "utilization", "iterations", "max_concurrency",
        "blocked_by_budget", "blocked_by_batch", "preemptions", "recomputed_tokens",
        "reserved_avg", "reserved_max", "internal_avg", "internal_max",
        "external", "paged_internal_avg", "paged_internal_max", "kv",
    ]
    for record_id, columns in (
        ("ch09-max-concurrency-smollm2-135m-cpu", expected),
        (
            "ch09-waste-vs-blocksize-cpu",
            [*expected[:-1], "block_size", "kv"],
        ),
        ("ch09-serving-paged-qwen3-8b-gpu", gpu_expected),
    ):
        record = records[record_id]
        assert record["columns"] == columns
        assert "external" in record["note"]
    assert "slot_tokens 384" in records["ch09-max-concurrency-smollm2-135m-cpu"]["note"]
    assert "block_size" in records["ch09-waste-vs-blocksize-cpu"]["note"]
    gpu_record = records["ch09-serving-paged-qwen3-8b-gpu"]
    assert gpu_record["command"] == (
        "mie serve --offline --trace bench/traces/ch09-burst.jsonl "
        "--kv contiguous --kv paged --slot-tokens 384 --block-size 16 "
        "--kv-budget 226492416B --max-batch 32 --admission final "
        "--model Qwen/Qwen3-8B --device cuda --dtype bf16 --trials 5 "
        "--table-out ch09_serving_paged_gpu.json"
    )
    assert "연속" in gpu_record["note"] and "paged" in gpu_record["note"]
    assert "같은 예산" in gpu_record["note"] and "슬롯 4개" in gpu_record["note"]
    assert "2 × 36 × 8 × 128 × 2 = 147456" in gpu_record["note"]
    assert "147456 × 384 × 4 = 226492416B" in gpu_record["note"]


def test_ch09_gpu_record_has_recomputed_column(monkeypatch, tmp_path, capsys):
    model = _model()
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args, **kwargs: (model, model.cfg, None),
    )
    monkeypatch.setattr(cli, "pinned_threads", lambda threads: nullcontext())
    summary = {
        "n": 1, "time_s": 1.0, "throughput_req_s": 1.0,
        "p50_e2e_s": 1.0, "p95_e2e_s": 1.0, "p95_ttft_s": 1.0,
        "utilization": 1.0, "iterations": 1, "max_concurrency": 1,
        "blocked_by_budget": 0, "blocked_by_batch": 0,
        "preemptions": 0, "recomputed_tokens": 7,
        "reserved_avg": 0.0, "reserved_max": 0,
        "internal_avg": 0.0, "internal_max": 0, "external": 0,
        "paged_internal_avg": 0.0, "paged_internal_max": 0, "kv": "paged",
    }
    monkeypatch.setattr(
        offline, "replay_offline",
        lambda *args, **kwargs: {"requests": [], "summary": dict(summary)},
    )
    trace = tmp_path / "trace.jsonl"
    write_trace(trace, make_trace(seed=0, n=1, prompt_tokens=1, output_len=1))

    rc = cli.main([
        "serve", "--offline", "--trace", str(trace), "--kv", "paged",
        "--block-size", "16", "--kv-budget", "256MiB",
        "--device", "cpu", "--dtype", "fp32",
    ])

    assert rc == 0
    output_keys = capsys.readouterr().out.splitlines()[-3].split("\t")
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = {row["id"]: row for row in tomllib.load(stream)["record"]}
    record_columns = records["ch09-serving-paged-qwen3-8b-gpu"]["columns"]
    assert output_keys == record_columns
