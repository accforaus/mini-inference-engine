"""F193 fixed-size slot reservation contracts."""

from types import SimpleNamespace

import pytest
import torch

from mie.config import ModelConfig
from mie.engine.offline import _OfflineEngine, _pool_size, replay_offline
from mie.engine.request import Request
from mie.engine.scheduler import ContinuousScheduler
from mie.model.transformer import Transformer


def _model():
    cfg = SimpleNamespace(
        num_hidden_layers=1, num_key_value_heads=1, head_dim=2,
    )
    return SimpleNamespace(cfg=cfg, dtype=torch.float32, device="cpu")


def _tiny_model():
    cfg = ModelConfig(
        vocab_size=16, hidden_size=4, intermediate_size=8, num_hidden_layers=1,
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


def _write_ch08_trace(path):
    from bench.workload import write_trace

    write_trace(path, {
        "header": {
            "generator": "mie trace make", "version": 1, "seed": 0, "rate": 2.0,
            "n": 1, "len_dist": "fixed", "prompt_len": 2,
        },
        "requests": [
            {"id": 0, "arrival": 0.0, "output_len": 1, "prompt_ids": [1, 2]},
        ],
    })


def _ch08_replay_result():
    return {
        "requests": [],
        "summary": dict.fromkeys(
            (
                "n", "time_s", "throughput_req_s", "p50_e2e_s", "p95_e2e_s",
                "p95_ttft_s", "utilization", "iterations",
            ),
            0,
        ),
    }


def test_slot_tokens_drives_contiguous_scheduler_reservation():
    request = Request(7, 0.0, [1, 2], output_len=1)
    scheduler = ContinuousScheduler(
        max_batch=1, kv_budget=100, kv_bytes_per_token=2, slot_tokens=8,
    )

    assert scheduler._need_tokens(request) == 8
    assert scheduler._need_bytes(request) == 16


def test_slot_tokens_drives_contiguous_cache_capacity():
    engine = _OfflineEngine(
        _model(), kv="contiguous", block_size=4, num_blocks=None, slot_tokens=8,
    )
    request = Request(7, 0.0, [1, 2], output_len=1)

    cache = engine._new_cache(request)

    # One layer, one KV head, head_dim 2, fp32 K and V: 16 bytes per token.
    assert cache.allocated_bytes == 16 * 8


def test_paged_slot_is_rejected_by_scheduler_engine_and_pool():
    request = Request(7, 0.0, [1, 2], output_len=1)
    with pytest.raises(ValueError, match="slot_tokens"):
        ContinuousScheduler(
            max_batch=1, kv_budget=100, kv_bytes_per_token=2,
            block_size=4, kv="paged", slot_tokens=6,
        )
    with pytest.raises(ValueError, match="slot_tokens"):
        _OfflineEngine(
            _model(), kv="paged", block_size=4, num_blocks=2, slot_tokens=6,
        )
    with pytest.raises(ValueError, match="slot_tokens"):
        _pool_size(
            [request], kv="paged", block_size=4, budget=None,
            budget_kind="none", per_token=None, num_blocks=None, slot_tokens=6,
        )


def test_slot_tokens_rejects_request_longer_than_slot():
    request = Request(7, 0.0, [1, 2, 3], output_len=2)
    scheduler = ContinuousScheduler(max_batch=1, slot_tokens=4)

    with pytest.raises(ValueError) as exc:
        scheduler.submit(request)
        scheduler.schedule()

    message = str(exc.value)
    assert "7" in message
    assert "5" in message
    assert "slot_tokens" in message


def test_cli_forwards_slot_tokens_to_scheduler_and_replay(monkeypatch, tmp_path):
    from bench.workload import write_trace
    from mie import cli
    from mie.engine import offline

    cfg = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=2)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args, **kwargs: (object(), cfg, None),
    )
    calls = []

    def fake_replay(model, requests, scheduler, **kwargs):
        calls.append((scheduler, kwargs))
        return {
            "requests": [],
            "summary": {
                "n": 0, "time_s": 1.0, "throughput_req_s": 0.0,
                "p50_e2e_s": 0.0, "p95_e2e_s": 0.0, "p95_ttft_s": 0.0,
                "utilization": 0.0, "iterations": 0, "max_concurrency": 0,
                "preemptions": 0, "reserved": 0, "internal": 0,
                "external": 0, "paged_internal": 0, "kv": "contiguous",
            },
        }

    monkeypatch.setattr(offline, "replay_offline", fake_replay)
    trace = tmp_path / "trace.jsonl"
    write_trace(trace, {
        "header": {
            "generator": "mie trace make", "version": 1, "seed": 0, "rate": 2.0,
            "n": 1, "len_dist": "fixed", "prompt_len": 2,
        },
        "requests": [
            {"id": 0, "arrival": 0.0, "output_len": 1, "prompt_ids": [1, 2]},
        ],
    })

    rc = cli.main([
        "serve", "--offline", "--trace", str(trace), "--kv", "contiguous",
        "--kv-budget", "1KiB", "--slot-tokens", "8",
    ])

    assert rc == 0
    assert len(calls) == 1
    scheduler, kwargs = calls[0]
    assert scheduler.slot_tokens == 8
    assert kwargs["slot_tokens"] == 8


def test_ch08_slot_tokens_is_rejected_by_parser(monkeypatch, tmp_path, capsys):
    from mie import cli
    from mie.engine import offline

    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args, **kwargs: (object(), None, None),
    )

    def fake_replay(model, requests, scheduler, **kwargs):
        return _ch08_replay_result()

    monkeypatch.setattr(offline, "replay_offline", fake_replay)
    trace = tmp_path / "ch08-slot.jsonl"
    _write_ch08_trace(trace)

    with pytest.raises(SystemExit) as exc:
        cli.main([
            "serve", "--offline", "--trace", str(trace),
            "--scheduler", "continuous", "--max-batch", "2",
            "--slot-tokens", "8",
        ])

    assert exc.value.code != 0
    error = capsys.readouterr().err
    assert "--slot-tokens" in error
    assert "ch09" in error


def test_ch08_default_call_keeps_baseline_arguments(monkeypatch, tmp_path):
    from mie import cli
    from mie.engine import offline

    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args, **kwargs: (object(), None, None),
    )
    calls = []

    def fake_replay(model, requests, scheduler, **kwargs):
        calls.append((scheduler, kwargs))
        return _ch08_replay_result()

    monkeypatch.setattr(offline, "replay_offline", fake_replay)
    trace = tmp_path / "ch08-default.jsonl"
    _write_ch08_trace(trace)

    rc = cli.main([
        "serve", "--offline", "--trace", str(trace),
        "--scheduler", "continuous", "--max-batch", "2",
    ])

    assert rc == 0
    assert len(calls) == 1
    scheduler, kwargs = calls[0]
    assert scheduler.max_batch == 2
    assert kwargs == {}


def test_replay_slot_runs_with_fixed_cache_capacity():
    requests = [
        Request(0, 0.0, [1, 2], output_len=1),
        Request(1, 0.0, [1, 2, 3], output_len=1),
    ]
    scheduler = ContinuousScheduler(max_batch=2, kv="contiguous", block_size=4)

    result = replay_offline(
        _tiny_model(), requests, scheduler, step_cost_ns=1_000_000_000,
        kv="contiguous", block_size=4, slot_tokens=8,
    )

    assert scheduler.slot_tokens == 8
    assert result["summary"]["n"] == 2
    assert result["summary"]["iterations"] == 1


def test_replay_rejects_paged_slot_and_mismatched_axes():
    request = Request(0, 0.0, [1, 2], output_len=1)
    with pytest.raises(ValueError, match="slot_tokens"):
        replay_offline(
            _tiny_model(), [request], ContinuousScheduler(max_batch=1, kv="paged", block_size=4),
            kv="paged", block_size=4, slot_tokens=8,
        )
    with pytest.raises(ValueError, match="kv"):
        replay_offline(
            _tiny_model(), [request], ContinuousScheduler(max_batch=1, kv="contiguous"),
            kv="paged", block_size=4,
        )
    with pytest.raises(ValueError, match="block_size"):
        replay_offline(
            _tiny_model(), [request], ContinuousScheduler(max_batch=1, kv="paged", block_size=4),
            kv="paged", block_size=8,
        )


def test_replay_slot_error_includes_request_id_and_final_length():
    request = Request(7, 0.0, [1, 2, 3], output_len=2)

    with pytest.raises(ValueError) as exc:
        replay_offline(
            _tiny_model(), [request], ContinuousScheduler(max_batch=1), slot_tokens=4,
        )

    message = str(exc.value)
    assert "7" in message
    assert "5" in message
    assert "slot_tokens" in message


def test_default_slot_none_keeps_final_length_reservation():
    request = Request(7, 0.0, [1, 2], output_len=1)
    scheduler = ContinuousScheduler(
        max_batch=1, kv_budget=100, kv_bytes_per_token=2,
    )

    assert scheduler.slot_tokens is None
    assert scheduler._need_tokens(request) == 3
    assert scheduler._need_bytes(request) == 6


def test_cli_rejects_paged_slot_before_model_load(monkeypatch, tmp_path, capsys):
    from bench.workload import write_trace
    from mie import cli

    def unexpected_load(*args, **kwargs):
        raise AssertionError("paged slot 오류 전에 모델을 읽으면 안 된다")

    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", unexpected_load)
    trace = tmp_path / "paged-slot.jsonl"
    write_trace(trace, {
        "header": {
            "format": "mie-trace-v1", "seed": 0, "n": 1,
            "prompt_tokens": 2, "output_len": 1, "shared_prefix_ratio": 0.0,
            "long_prompt_ratio": 0.0, "long_prompt_len": 2048, "vocab_limit": 4096,
        },
        "rows": [
            {"id": 0, "arrival": 0.0, "output_len": 1, "prompt_ids": [1, 2], "long": False},
        ],
    })

    with pytest.raises(SystemExit) as exc:
        cli.main([
            "serve", "--offline", "--trace", str(trace), "--kv", "paged",
            "--kv-budget", "1KiB", "--slot-tokens", "8",
        ])

    assert exc.value.code != 0
    error = capsys.readouterr().err
    assert "--slot-tokens" in error
    assert "paged" in error
