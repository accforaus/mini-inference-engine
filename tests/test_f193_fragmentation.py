"""F193 fragmentation distributions, fork counts, and decode sample filtering."""

import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mie import cli
from mie.engine.request import FINISHED, Request
from mie.engine.scheduler import ContinuousScheduler

ROOT = Path(__file__).resolve().parents[1]


def _model():
    return SimpleNamespace(
        cfg=SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=2),
        dtype=torch.float32,
        device="cpu",
    )


def _trace_doc(output_len=2):
    return {
        "header": {
            "generator": "mie trace make", "version": 1, "seed": 0,
            "rate": 2.0, "n": 2, "len_dist": "fixed", "prompt_len": 2,
        },
        "requests": [
            {"id": 0, "arrival": 0.0, "output_len": output_len, "prompt_ids": [1, 2]},
            {"id": 1, "arrival": 0.0, "output_len": output_len, "prompt_ids": [3, 4]},
        ],
    }


def _write_trace(tmp_path, output_len=2):
    from bench.workload import write_trace

    trace = tmp_path / "trace.jsonl"
    write_trace(trace, _trace_doc(output_len=output_len))
    return trace


def _install_fake_model(monkeypatch):
    model = _model()
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args, **kwargs: (model, model.cfg, None),
    )


def test_fragmentation_distribution_matches_independent_expectation():
    from sim.paged_kv import fragmentation_stats

    for block_size in (4, 8, 16, 32):
        lengths = list(range(1, block_size + 1))
        expected_slots = [
            (block_size - length % block_size) % block_size
            for length in lengths
        ]
        stats = fragmentation_stats(
            lengths, block_size,
            max_lengths=lengths, current_lengths=lengths,
        )
        assert stats["paged_internal"] == sum(expected_slots)
        assert stats["paged_internal"] / len(lengths) == pytest.approx(
            (block_size - 1) / 2
        )


def test_kv_sim_waste_repeated_block_sizes_cover_uniform_distribution(
    monkeypatch, tmp_path,
):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    lengths = ",".join(str(length) for length in range(1, 33))
    argv = [
        "kv-sim", "--scenario", "waste", "--samples", "1",
        "--lengths", lengths, "--max-length", "32", "--current-length", "1",
    ]
    for block_size in (4, 8, 16, 32):
        argv.extend(["--block-size", str(block_size)])
    argv.extend(["--table-out", "waste.json"])

    rc = cli.main(argv)

    assert rc == 0
    document = json.loads((tmp_path / "waste.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in document["columns"]] == [
        "block_size", "samples", "length", "max_length", "current_length",
        "reserved", "internal", "external", "paged_internal", "n",
    ]
    assert len(document["rows"]) == 4 * 32
    for block_size in (4, 8, 16, 32):
        rows = [row for row in document["rows"] if row[0] == block_size]
        assert [row[2] for row in rows] == list(range(1, 33))
        assert all(row[1] == 1 and row[-1] == 1 for row in rows)
        mean_internal = sum(row[-2] for row in rows) / len(rows)
        assert mean_internal == pytest.approx((block_size - 1) / 2)


def test_cow_blocks_counts_multi_block_divergence(monkeypatch, tmp_path):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main([
        "kv-sim", "--scenario", "cow-blocks", "--samples", "3",
        "--table-out", "cow.json",
    ])
    assert rc == 0
    document = json.loads((tmp_path / "cow.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in document["columns"]] == [
        "samples", "shared_blocks", "independent_blocks", "used_blocks",
    ]
    assert document["rows"] == [
        [1, 2, 6, 4], [2, 2, 9, 5], [3, 2, 12, 6],
    ]


def test_fork_scenario_reports_shared_and_independent_blocks(monkeypatch, tmp_path):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main([
        "kv-sim", "--scenario", "fork", "--samples", "2",
        "--table-out", "fork.json",
    ])
    assert rc == 0
    document = json.loads((tmp_path / "fork.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in document["columns"]] == [
        "event", "sample", "block_table", "refcount", "free_blocks",
        "shared_blocks", "independent_blocks",
    ]
    assert document["rows"] == [
        ["before", 0, "0,1,2", 1, 2, 0, 3],
        ["fork", 1, "0,1,3", 2, 1, 2, 6],
        ["fork", 2, "0,1,4", 3, 0, 2, 9],
    ]


def test_replay_step_timings_mark_decode_prefill_and_mixed(monkeypatch):
    from mie.engine import offline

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
    requests = [
        Request(0, 0.0, [1], output_len=3),
        Request(1, 1.0, [2], output_len=2),
    ]
    scheduler = ContinuousScheduler(max_batch=2, block_size=4, kv="paged")
    result = offline.replay_offline(
        _model(), requests, scheduler, step_cost_ns=1_000_000_000,
        kv="paged", block_size=4,
    )
    assert [timing.get("kind") for timing in result["step_timings"]] == [
        "prefill", "mixed", "decode",
    ]


def test_step_latency_filters_kind_and_twenty_nine_samples(monkeypatch, tmp_path):
    from mie.engine import offline

    _install_fake_model(monkeypatch)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    trace = _write_trace(tmp_path)

    def fake_replay(model, requests, scheduler, **kwargs):
        timings = [
            {"duration_s": float(index), "kind": "decode", "positions": {0: 1}}
            for index in range(29)
        ]
        timings.extend(
            {"duration_s": float(index), "kind": "decode", "positions": {0: 2}}
            for index in range(30)
        )
        timings.extend(
            {"duration_s": 100.0, "kind": "prefill", "positions": {0: 3}}
            for _ in range(30)
        )
        timings.extend(
            {"duration_s": 200.0, "kind": "mixed", "positions": {0: 4}}
            for _ in range(30)
        )
        return {"step_timings": timings}

    monkeypatch.setattr(offline, "replay_offline", fake_replay)
    rc = cli.main([
        "serve", "--offline", "--trace", str(trace), "--kv", "paged",
        "--block-size", "4", "--kv-budget", "1KiB", "--step-latency",
        "--warmup", "0", "--repeat", "1", "--table-out", "steps.json",
    ])
    assert rc == 0
    document = json.loads((tmp_path / "steps.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in document["columns"]] == [
        "block_size", "position", "n", "trials", "median", "max", "kv",
    ]
    assert document["rows"] == [[4, 2, 30, 1, 14.5, 29, "paged"]]


def test_step_latency_trials_merge_raw_decode_samples_before_filter(
    monkeypatch, tmp_path,
):
    from mie.engine import offline

    _install_fake_model(monkeypatch)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    trace = _write_trace(tmp_path)
    calls = 0

    def fake_replay(model, requests, scheduler, **kwargs):
        nonlocal calls
        trial = calls
        calls += 1
        timings = [
            {"duration_s": 1000.0, "kind": "prefill", "positions": {0: 2}},
            {"duration_s": 2000.0, "kind": "mixed", "positions": {0: 2}},
        ]
        timings.extend(
            {
                "duration_s": float(trial * 15 + index),
                "kind": "decode", "positions": {0: 2},
            }
            for index in range(15)
        )
        return {"step_timings": timings}

    monkeypatch.setattr(offline, "replay_offline", fake_replay)
    rc = cli.main([
        "serve", "--offline", "--trace", str(trace), "--kv", "paged",
        "--block-size", "4", "--kv-budget", "1KiB", "--step-latency",
        "--warmup", "0", "--repeat", "1", "--trials", "2",
        "--table-out", "steps.json",
    ])
    assert rc == 0
    assert calls == 2
    document = json.loads((tmp_path / "steps.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in document["columns"]] == [
        "block_size", "position", "n", "trials", "median", "max", "kv",
    ]
    assert document["rows"] == [[4, 2, 30, 2, 14.5, 29.0, "paged"]]


def test_d5_record_column_contracts():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = {row["id"]: row for row in tomllib.load(stream)["record"]}
    assert records["ch09-step-latency-vs-blocksize-smollm2-135m-cpu"]["columns"] == [
        "block_size", "position", "n", "trials", "median", "max", "kv",
    ]
    assert records["ch09-cow-blocks-cpu"]["columns"] == [
        "samples", "shared_blocks", "independent_blocks", "used_blocks",
    ]
    assert records["ch09-sim-example-illustrative"]["columns"] == [
        "event", "sample", "block_table", "refcount", "free_blocks",
        "shared_blocks", "independent_blocks",
    ]
    assert records["ch09-waste-contig-vs-paged-model"]["columns"] == [
        "block_size", "samples", "length", "max_length", "current_length",
        "reserved", "internal", "external", "paged_internal", "n",
    ]
