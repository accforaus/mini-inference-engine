"""ch09 오프라인 재생·스케줄러·CLI와 Task 1 경계 회귀 시험."""

import json
from pathlib import Path

import pytest
import torch

from mie import cli
from mie.config import ModelConfig
from mie.model.transformer import Transformer

ROOT = Path(__file__).resolve().parent.parent


def _cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=16, hidden_size=4, intermediate_size=8, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=2,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=32, qk_norm=False, attention_bias=False,
    )


def _tiny_model(seed: int = 0) -> Transformer:
    cfg = _cfg()
    generator = torch.Generator().manual_seed(seed)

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


def _trace_doc() -> dict:
    return {
        "header": {
            "generator": "mie trace make", "version": 1, "seed": 0,
            "rate": 2.0, "n": 2, "len_dist": "fixed", "prompt_len": 2,
        },
        "requests": [
            {"id": 0, "arrival": 0.0, "output_len": 1, "prompt_ids": [1, 2]},
            {"id": 1, "arrival": 0.0, "output_len": 1, "prompt_ids": [3, 4]},
        ],
    }


def _new_requests():
    from mie.engine.request import Request

    return [
        Request(0, 0.0, [1, 2], output_len=1),
        Request(1, 0.0, [3, 4], output_len=1),
    ]


def test_scheduler_stops_at_kv_budget_and_admits_after_finish():
    from mie.engine.request import Request
    from mie.engine.scheduler import ContinuousScheduler

    first = Request(0, 0.0, [1, 2], output_len=2)  # 4 tokens
    second = Request(1, 0.0, [1, 2], output_len=2)  # 4 tokens
    third = Request(2, 0.0, [1], output_len=1)  # 2 tokens
    scheduler = ContinuousScheduler(
        max_batch=2, kv_budget=6, kv_bytes_per_token=1,
    )
    for request in (first, second, third):
        scheduler.submit(request)

    assert [request.id for request in scheduler.schedule()] == [0]
    assert second.status == "waiting" and third.status == "waiting"

    first.generated.extend([0, 0])
    assert [request.id for request in scheduler.schedule()] == [1, 2]


def test_preemption_returns_latest_running_request_to_waiting():
    from mie.engine.request import Request
    from mie.engine.scheduler import ContinuousScheduler

    first = Request(0, 0.0, [1], output_len=2)
    latest = Request(1, 0.0, [2], output_len=2)
    scheduler = ContinuousScheduler(max_batch=2)
    scheduler.submit(first)
    scheduler.submit(latest)
    assert [request.id for request in scheduler.schedule()] == [0, 1]

    preempted = scheduler.preempt_latest()
    assert preempted is latest
    assert latest.status == "waiting"
    assert scheduler.running == [first]
    assert scheduler.waiting == [latest]
    assert scheduler.preemptions == 1


@pytest.mark.parametrize("kv", ["contiguous", "paged"])
def test_offline_replay_runs_tiny_model_for_both_kv_modes(kv):
    from sim.kv_cache import kv_bytes_per_token
    from mie.engine.offline import replay_offline
    from mie.engine.scheduler import ContinuousScheduler

    model = _tiny_model()
    per_token = kv_bytes_per_token(
        layers=model.cfg.num_hidden_layers,
        kv_heads=model.cfg.num_key_value_heads,
        head_dim=model.cfg.head_dim,
        dtype="fp32",
    )
    scheduler = ContinuousScheduler(
        max_batch=2, kv_budget=4096, kv_bytes_per_token=per_token,
        block_size=2, kv=kv,
    )
    requests = _new_requests()
    result = replay_offline(
        model, requests, scheduler, step_cost_ns=1_000_000_000,
        kv=kv, block_size=2, kv_budget=4096,
    )
    assert result["summary"]["n"] == 2
    assert result["summary"]["iterations"] == 1
    assert result["summary"]["max_concurrency"] == 2
    assert all(request.status == "finished" for request in requests)
    assert [row["tokens"] for row in result["requests"]] == [1, 1]


def test_offline_replay_rejects_empty_requests():
    from mie.engine.offline import replay_offline
    from mie.engine.scheduler import ContinuousScheduler

    with pytest.raises(ValueError):
        replay_offline(
            _tiny_model(), [], ContinuousScheduler(max_batch=1), step_cost_ns=1,
        )


def test_trace_fixture_load_write_roundtrip(tmp_path):
    from bench.workload import load_trace, trace_to_text, write_trace

    source = ROOT / "bench" / "traces" / "ch08.jsonl"
    document = load_trace(source)
    assert len(document["requests"]) >= 3
    assert all(row["output_len"] > 0 for row in document["requests"])
    target = tmp_path / "roundtrip.jsonl"
    write_trace(target, document)
    assert trace_to_text(load_trace(target)) == source.read_text(encoding="utf-8")


@pytest.mark.parametrize("kv", ["contiguous", "paged"])
def test_cli_serve_offline_with_tiny_model(monkeypatch, capsys, tmp_path, kv):
    from bench.workload import write_trace

    model = _tiny_model()
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda name, dtype, device="cpu": (model, model.cfg, None),
    )
    trace = tmp_path / "trace.jsonl"
    write_trace(trace, _trace_doc())
    rc = cli.main([
        "serve", "--offline", "--trace", str(trace), "--kv", kv,
        "--block-size", "2", "--kv-budget", "1KiB",
    ])
    assert rc == 0
    output = capsys.readouterr().out
    assert "req=" in output
    assert "throughput_req_s" in output
    assert "max_concurrency" in output
    summary = json.loads([line for line in output.splitlines() if line.strip()][-1])
    assert summary["n"] == 2


def test_cli_serve_rejects_empty_trace_before_model_load(monkeypatch, tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")

    def unexpected_load(*args, **kwargs):
        raise AssertionError("모델을 लोड하면 안 된다")

    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", unexpected_load)
    with pytest.raises(SystemExit) as exc:
        cli.main([
            "serve", "--offline", "--trace", str(empty), "--kv", "contiguous",
            "--kv-budget", "1KiB",
        ])
    assert exc.value.code != 0


def test_cli_serve_rejects_insufficient_budget(monkeypatch, tmp_path):
    from bench.workload import write_trace

    model = _tiny_model()
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda name, dtype, device="cpu": (model, model.cfg, None),
    )
    trace = tmp_path / "trace.jsonl"
    write_trace(trace, _trace_doc())
    with pytest.raises(SystemExit) as exc:
        cli.main([
            "serve", "--offline", "--trace", str(trace), "--kv", "contiguous",
            "--kv-budget", "1B",
        ])
    assert exc.value.code != 0


@pytest.mark.parametrize(
    "argv",
    [
        ["kv-sim", "--scenario", "fork", "--samples", "3"],
        ["kv-sim", "--scenario", "waste", "--samples", "2", "--length", "5",
         "--max-length", "8", "--current-length", "3"],
    ],
)
def test_cli_kv_sim_writes_table(monkeypatch, tmp_path, argv):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main([*argv, "--table-out", "sim.json"])
    assert rc == 0
    document = json.loads((tmp_path / "sim.json").read_text(encoding="utf-8"))
    assert document["rows"]
    assert document["columns"]


def test_cli_kv_sim_rejects_zero_samples():
    with pytest.raises(SystemExit) as exc:
        cli.main(["kv-sim", "--scenario", "fork", "--samples", "0"])
    assert exc.value.code != 0


def test_cli_kv_sim_cow_blocks_literal_columns_and_rows(monkeypatch, tmp_path):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main([
        "kv-sim", "--scenario", "cow-blocks", "--samples", "4",
        "--table-out", "cow_blocks.json",
    ])
    assert rc == 0
    document = json.loads((tmp_path / "cow_blocks.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in document["columns"]] == [
        "samples", "independent_blocks", "used_blocks",
    ]
    assert document["rows"] == [
        [1, 1, 1], [2, 2, 1], [3, 3, 1], [4, 4, 1],
    ]


def test_cli_kv_sim_cow_blocks_rejects_zero_samples(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["kv-sim", "--scenario", "cow-blocks", "--samples", "0"])
    assert exc.value.code != 0
    assert "--samples는 1 이상" in capsys.readouterr().err


def test_cow_copy_error_rolls_back_new_block(monkeypatch):
    from mie.kv.block_allocator import BlockAllocator
    from mie.kv.block_table import BlockTable
    from mie.kv.paged_cache import PagedKVCache

    cfg = _cfg()
    allocator = BlockAllocator(num_blocks=4, block_size=4)
    table = BlockTable(allocator)
    table.ensure_capacity(1)
    original = PagedKVCache(cfg, 4, 4, torch.float32, block_table=table)
    k = torch.zeros(1, 1, 1, 2)
    v = torch.zeros(1, 1, 1, 2)
    original.append(0, k, v)
    forked = original.fork()

    def fail_copy(*args):
        raise RuntimeError("injected copy failure")

    monkeypatch.setattr(forked, "_copy_block", fail_copy)
    with pytest.raises(RuntimeError):
        forked.append(0, k, v)
    assert original.block_table == [0]
    assert forked.block_table == [0]
    assert allocator.usage() == {0: 2}
    assert allocator.free_count == 3


def test_rank5_pool_exact_block_boundary():
    from mie.model.attention import attention_paged

    keys = torch.zeros(1, 2, 2, 1, 1)
    values = torch.arange(4, dtype=torch.float32).reshape(1, 2, 2, 1, 1)
    query = torch.zeros(1, 1, 1, 1)
    result = attention_paged(
        query, keys, values, block_table=[0, 1], q_start=3,
    )
    assert result.shape == (1, 1, 1, 1)
    assert result.item() == pytest.approx(1.5)


def test_scheduler_impossible_request_restores_running_and_waiting_lists():
    from mie.engine.request import Request
    from mie.engine.scheduler import ContinuousScheduler

    first = Request(0, 0.0, [1], output_len=1)
    impossible = Request(1, 0.0, [1, 2, 3, 4, 5], output_len=1)
    preempted = []
    scheduler = ContinuousScheduler(
        max_batch=2, kv_budget=4, kv_bytes_per_token=1,
        preempt_on_pressure=True, on_preempt=preempted.append,
    )
    scheduler.submit(first)
    scheduler.submit(impossible)
    running_list = scheduler.running
    waiting_list = scheduler.waiting

    assert [request.id for request in scheduler.schedule()] == [0]
    assert scheduler.running is running_list
    assert scheduler.waiting is waiting_list
    assert scheduler.running == [first]
    assert scheduler.waiting == [impossible]
    assert first.status == "running"
    assert impossible.status == "waiting"
    assert scheduler.preemptions == 0
    assert preempted == []


@pytest.mark.parametrize("length,expected", [(3, 1), (4, 1), (5, 2)])
def test_required_blocks_exact_block_boundary(length, expected):
    from mie.engine.offline import _required_blocks
    from mie.engine.request import Request

    request = Request(0, 0.0, [1] * (length - 1), output_len=1)
    assert _required_blocks(request, block_size=4) == expected


def test_cli_kv_sim_waste_length_distribution_has_literal_rows(monkeypatch, tmp_path):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main([
        "kv-sim", "--scenario", "waste", "--samples", "2",
        "--lengths", "4,8", "--max-length", "8", "--current-length", "4",
        "--block-size", "4", "--table-out", "waste.json",
    ])
    assert rc == 0
    document = json.loads((tmp_path / "waste.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in document["columns"]] == [
        "samples", "length", "max_length", "current_length", "reserved",
        "internal", "external", "paged_internal",
    ]
    assert document["rows"] == [
        [2, 4, 8, 4, 0, 8, 0, 0],
        [2, 8, 8, 4, 8, 0, 0, 0],
    ]


def test_cli_serve_step_latency_sweeps_block_sizes(monkeypatch, tmp_path):
    from bench.workload import write_trace

    model = _tiny_model()
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda name, dtype, device="cpu": (model, model.cfg, None),
    )
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    trace = tmp_path / "trace.jsonl"
    write_trace(trace, _trace_doc())
    rc = cli.main([
        "serve", "--offline", "--trace", str(trace), "--kv", "paged",
        "--block-size", "2", "--block-size", "4", "--kv-budget", "1KiB",
        "--step-latency", "--warmup", "0", "--repeat", "2",
        "--table-out", "steps.json",
    ])
    assert rc == 0
    document = json.loads((tmp_path / "steps.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in document["columns"]] == [
        "block_size", "position", "n", "median", "max",
    ]
    assert [row[0] for row in document["rows"]] == [2, 4]
    assert [row[1] for row in document["rows"]] == [1, 1]
    assert [row[2] for row in document["rows"]] == [4, 4]
    assert all(row[3] >= 0 and row[4] >= row[3] for row in document["rows"])


def test_p95_nearest_rank_literal():
    from mie.engine.offline import _p95

    values = [7, 20, 3, 15, 1, 18, 10, 5, 12, 2, 19, 8, 14, 4, 17, 6, 13, 9, 16, 11]
    assert _p95(values) == 19.0


def test_pool_size_literal_sum_and_byte_floor():
    from mie.engine.offline import _pool_size
    from mie.engine.request import Request

    requests = [
        Request(0, 0.0, [1, 2, 3], output_len=1),
        Request(1, 0.0, [1, 2, 3, 4, 5], output_len=1),
    ]
    common = {
        "requests": requests, "kv": "paged", "block_size": 4, "num_blocks": None,
    }
    assert _pool_size(**common, budget=50, budget_kind="bytes", per_token=3) == 4
    assert _pool_size(**common, budget=10, budget_kind="tokens", per_token=None) == 2
    assert _pool_size(**common, budget=None, budget_kind="none", per_token=None) == 3


def test_parse_byte_size_units_and_zero():
    from mie.cli import _parse_byte_size

    assert _parse_byte_size("2B") == 2
    assert _parse_byte_size("1KB") == 1000
    assert _parse_byte_size("1KiB") == 1024
    assert _parse_byte_size("1MiB") == 1048576
    assert _parse_byte_size("1GB") == 1000000000
    assert _parse_byte_size("1GiB") == 1073741824
    assert _parse_byte_size("0.5KiB") == 512
    with pytest.raises(ValueError):
        _parse_byte_size("0B")
    with pytest.raises(ValueError):
        _parse_byte_size("0KiB")


def test_scheduler_need_reserved_and_exact_budget_literals():
    from mie.engine.request import Request
    from mie.engine.scheduler import ContinuousScheduler

    request = Request(0, 0.0, [1, 2, 3], output_len=2)
    paged = ContinuousScheduler(
        max_batch=2, kv_budget=100, kv_bytes_per_token=2,
        block_size=4, kv="paged",
    )
    assert paged._need_bytes(request) == 16
    contiguous = ContinuousScheduler(
        max_batch=2, kv_budget=100, kv_bytes_per_token=2,
        block_size=4, kv="contiguous",
    )
    assert contiguous._need_bytes(request) == 10

    first = Request(0, 0.0, [1, 2], output_len=1)
    second = Request(1, 0.0, [1], output_len=2)
    waiting = Request(2, 0.0, [1, 2, 3, 4], output_len=1)
    scheduler = ContinuousScheduler(
        max_batch=2, kv_budget=100, kv_bytes_per_token=1,
        block_size=4, kv="contiguous",
    )
    for item in (first, second, waiting):
        scheduler.submit(item)
    assert [item.id for item in scheduler.schedule()] == [0, 1]
    assert [item.id for item in scheduler.waiting] == [2]
    assert scheduler._reserved_tokens() == 6
    assert scheduler._reserved_bytes() == 6


def test_scheduler_fit_literal_axis_and_exact_budget():
    from mie.engine.request import Request
    from mie.engine.scheduler import ContinuousScheduler

    running = Request(0, 0.0, [1, 2], output_len=1)
    exact = Request(1, 0.0, [1, 2], output_len=1)
    over = Request(2, 0.0, [1, 2, 3, 4], output_len=1)
    token_scheduler = ContinuousScheduler(max_batch=3, max_total_tokens=6)
    token_scheduler.running = [running]
    assert token_scheduler._fits(exact) is True
    assert token_scheduler._fits(over) is False

    byte_scheduler = ContinuousScheduler(
        max_batch=3, kv_budget=7, kv_bytes_per_token=1,
        block_size=4, kv="contiguous",
    )
    byte_scheduler.running = [running]
    assert byte_scheduler._fits(Request(3, 0.0, [1, 2, 3], output_len=1)) is True
    assert byte_scheduler._fits(over) is False
    assert byte_scheduler._fits(Request(4, 0.0, [1, 2], output_len=1)) is True


def test_scheduler_admit_respects_max_batch():
    from mie.engine.request import Request
    from mie.engine.scheduler import ContinuousScheduler

    first = Request(0, 0.0, [1], output_len=2)
    second = Request(1, 0.0, [2], output_len=2)
    scheduler = ContinuousScheduler(max_batch=1)
    scheduler.submit(first)
    scheduler.submit(second)
    assert [item.id for item in scheduler.schedule()] == [0]
    assert scheduler._admit() == 0
    assert [item.id for item in scheduler.running] == [0]
    assert [item.id for item in scheduler.waiting] == [1]


def test_scheduler_admit_rollback_restores_running_order(monkeypatch):
    from mie.engine.request import RUNNING, WAITING, Request
    from mie.engine.scheduler import ContinuousScheduler

    first = Request(0, 0.0, [1], output_len=2)
    second = Request(1, 1.0, [2], output_len=2)
    impossible = Request(2, 2.0, [1, 2, 3], output_len=2)
    scheduler = ContinuousScheduler(
        max_batch=3, kv_budget=1, kv_bytes_per_token=1,
        preempt_on_pressure=True,
    )
    for item in (first, second, impossible):
        scheduler.submit(item)
    scheduler.waiting[:] = [impossible]
    scheduler.running.extend([first, second])
    first.status = RUNNING
    second.status = RUNNING
    callbacks = []
    scheduler._on_preempt = callbacks.append
    monkeypatch.setattr(scheduler, "_fits", lambda request: False)

    assert scheduler._admit() == 0
    assert [item.id for item in scheduler.running] == [0, 1]
    assert [item.id for item in scheduler.waiting] == [2]
    assert first.status == RUNNING
    assert second.status == RUNNING
    assert impossible.status == WAITING
    assert scheduler.preemptions == 0
    assert callbacks == []


@pytest.mark.parametrize("kv,expected_paged_internal", [("paged", 13), ("contiguous", 0)])
def test_replay_summary_literal_with_fake_engine(monkeypatch, kv, expected_paged_internal):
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
                chosen[request.id] = 7
                if len(request.generated) >= request.output_len:
                    request.status = FINISHED
            return chosen

        def release(self, request_id):
            pass

    monkeypatch.setattr(offline, "_OfflineEngine", FakeEngine)
    monkeypatch.setattr(
        offline, "fragmentation_stats",
        lambda *args, **kwargs: {
            "reserved": 7, "internal": 11, "external": 0, "paged_internal": 13,
        },
    )
    requests = [
        Request(0, 0.0, [1], output_len=1),
        Request(1, 0.0, [2], output_len=1),
        Request(2, 1.0, [3], output_len=1),
    ]
    scheduler = ContinuousScheduler(max_batch=2, block_size=4, kv=kv)
    result = offline.replay_offline(
        _tiny_model(), requests, scheduler, step_cost_ns=1_000_000_000,
        kv=kv, block_size=4,
    )
    summary = result["summary"]
    assert summary["iterations"] == 2
    assert summary["max_concurrency"] == 2
    assert summary["reserved"] == 7
    assert summary["internal"] == 11
    assert summary["external"] == 0
    assert summary["paged_internal"] == expected_paged_internal


def test_offline_engine_step_literal_token_and_completion():
    from mie.engine.offline import _OfflineEngine
    from mie.engine.request import FINISHED, Request

    engine = _OfflineEngine(
        _tiny_model(seed=0), kv="contiguous", block_size=2, num_blocks=None,
    )
    request = Request(0, 0.0, [1, 2], output_len=3)
    for expected_length in (1, 2, 3):
        assert engine.step([request]) == {0: 5}
        assert request.generated == [5] * expected_length
    assert request.status == FINISHED
    assert engine.caches == {}
    with pytest.raises(ValueError):
        engine.step([request])
    assert request.generated == [5, 5, 5]


def test_cli_kv_sim_waste_default_length_and_columns(monkeypatch, tmp_path):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main([
        "kv-sim", "--scenario", "waste", "--samples", "2",
        "--table-out", "default.json",
    ])
    assert rc == 0
    document = json.loads((tmp_path / "default.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in document["columns"]] == [
        "samples", "length", "max_length", "current_length", "reserved",
        "internal", "external", "paged_internal",
    ]
    assert document["rows"] == [[2, 8, 8, 8, 0, 0, 0, 0]]


def test_cli_serve_step_latency_median_repeat_and_sort(monkeypatch, tmp_path):
    from bench.workload import write_trace
    from mie.engine import offline

    model = _tiny_model()
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda name, dtype, device="cpu": (model, model.cfg, None),
    )
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    trace = tmp_path / "trace.jsonl"
    write_trace(trace, _trace_doc())
    calls = {}
    durations = {2: [100, 1, 2, 10], 4: [100, 4, 5, 6]}

    def fake_replay(model, requests, scheduler, **kwargs):
        block_size = kwargs["block_size"]
        run = calls.get(block_size, 0)
        calls[block_size] = run + 1
        values = durations[block_size]
        duration = values[run] if run < len(values) else 999
        return {
            "step_timings": [
                {"duration_s": duration, "positions": {0: 1, 1: 2}},
            ],
        }

    monkeypatch.setattr(offline, "replay_offline", fake_replay)
    rc = cli.main([
        "serve", "--offline", "--trace", str(trace), "--kv", "paged",
        "--block-size", "4", "--block-size", "2", "--kv-budget", "1KiB",
        "--step-latency", "--warmup", "1", "--repeat", "3",
        "--table-out", "steps.json",
    ])
    assert rc == 0
    assert calls == {4: 4, 2: 4}
    document = json.loads((tmp_path / "steps.json").read_text(encoding="utf-8"))
    assert document["rows"] == [
        [2, 1, 3, 2, 10],
        [2, 2, 3, 2, 10],
        [4, 1, 3, 5, 6],
        [4, 2, 3, 5, 6],
    ]
