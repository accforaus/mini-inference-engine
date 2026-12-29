"""F208 core serving, prefix lifetime, and CLI scheduler contracts."""

from types import SimpleNamespace

import pytest
import torch

import mie.cli as cli
import mie.engine.paged_serve as paged
from bench.workload import load_trace, make_trace, write_trace
from mie.config import ModelConfig
from mie.engine.offline import _OfflineEngine
from mie.engine.paged_serve import serve_offline
from mie.engine.request import Request
from mie.kv.block_allocator import BlockAllocator, NoFreeBlocksError
from mie.kv.block_table import BlockTable
from mie.kv.prefix_cache import PrefixCache, expected_hit_rate
from mie.model.transformer import Transformer


def _tiny_model() -> Transformer:
    cfg = ModelConfig(
        vocab_size=16, hidden_size=4, intermediate_size=8, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=2,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=64, qk_norm=False, attention_bias=False,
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


def test_cli_offline_round_robin_unlimited_and_budget_use_valid_flags(
    monkeypatch, tmp_path,
):
    calls = []
    result = SimpleNamespace(
        id=0, long=False, hit_blocks=0, ttft_s=1.0,
        output_ids=[1], prompt_len=2, itl_s=[],
    )

    def fake_serve(*args, **kwargs):
        calls.append(kwargs)
        return [result]

    monkeypatch.setattr(paged, "serve_offline", fake_serve)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args, **kwargs: (object(), object(), object()),
    )
    trace = tmp_path / "trace.jsonl"
    write_trace(make_trace(seed=0, n=1, prompt_tokens=2, output_len=1), trace)

    for extra in (
        [],
        ["--chunked-prefill", "--token-budget", "4"],
    ):
        rc = cli.main([
            "serve", "--offline", "--trace", str(trace), "--kv", "paged", *extra,
        ])
        assert rc == 0

    assert [call.get("round_robin", False) for call in calls] == [True, True]
    assert [call.get("chunked_prefill") for call in calls] == [False, True]
    assert [call.get("token_budget") for call in calls] == [None, 4]


def test_cli_round_robin_ttft_starts_at_arrival_for_unlimited_and_budget(
    monkeypatch, tmp_path,
):
    class Clock:
        def __init__(self):
            self.now = 0.0

        def __call__(self):
            return self.now

        def advance(self, seconds):
            self.now += seconds

    class Model:
        def __init__(self, clock):
            self.cfg = SimpleNamespace(
                num_hidden_layers=1, num_key_value_heads=1, head_dim=1,
            )
            self.dtype = torch.float32
            self.device = "cpu"
            self.clock = clock
            self.calls = []

        def __call__(self, ids, *, cache, start_pos=0):
            tokens = [int(token) for token in ids[0].tolist()]
            self.calls.append((tokens, start_pos, self.clock()))
            cache._len = start_pos + len(tokens)
            self.clock.advance(1.0)
            logits = torch.zeros((1, len(tokens), 16), dtype=torch.float32)
            logits[0, :, 1] = 1.0
            return logits

    trace = tmp_path / "trace.jsonl"
    document = make_trace(seed=0, n=2, prompt_tokens=32, output_len=2)
    for row, arrival in zip(document["rows"], [0.0, 3.0]):
        row["arrival"] = arrival
        row["prompt_ids"] = [1] * 32
        row["output_len"] = 2
    write_trace(document, trace)
    rows = load_trace(trace)
    real_serve = paged.serve_offline

    def run_cli(token_budget):
        clock = Clock()
        model = Model(clock)
        results = []
        calls = []

        def recording_serve(*args, **kwargs):
            calls.append(kwargs)
            current = real_serve(*args, **kwargs)
            results.extend(current)
            return current

        monkeypatch.setattr(paged, "serve_offline", recording_serve)
        monkeypatch.setattr(
            cli, "_load_engine_and_tokenizer",
            lambda *args, **kwargs: (model, model.cfg, object()),
        )
        monkeypatch.setattr(paged, "time", SimpleNamespace(perf_counter=clock, sleep=clock.advance))
        extra = []
        if token_budget is not None:
            extra.extend(["--chunked-prefill", "--token-budget", str(token_budget)])
        rc = cli.main([
            "serve", "--offline", "--trace", str(trace), "--kv", "paged",
            "--prefix-cache", *extra,
        ])
        assert rc == 0
        assert len(calls) == 1
        assert calls[0]["round_robin"] is True
        return model.calls, results

    def run_direct(token_budget):
        clock = Clock()
        model = Model(clock)
        monkeypatch.setattr(paged, "time", SimpleNamespace(perf_counter=clock, sleep=clock.advance))
        results = real_serve(
            model, model.cfg, rows, prefix_cache=True,
            chunked_prefill=token_budget is not None,
            token_budget=token_budget, round_robin=True,
            dtype=torch.float32, device="cpu",
        )
        return model.calls, results

    for token_budget in (None, 4):
        cli_calls, cli_results = run_cli(token_budget)
        direct_calls, direct_results = run_direct(token_budget)

        assert cli_calls == direct_calls
        assert [row.output_ids for row in cli_results] == [
            row.output_ids for row in direct_results
        ]
        assert [row.hit_blocks for row in cli_results] == [
            row.hit_blocks for row in direct_results
        ]
        assert [row.ttft_s for row in cli_results] == pytest.approx([
            row.ttft_s for row in direct_results
        ])
        assert [row.wait_s for row in cli_results] == pytest.approx([
            row.wait_s for row in direct_results
        ])
        assert all(row.wait_s is not None for row in cli_results)


def test_combined_prefix_and_chunked_prefill_registers_fragments_and_hits():
    model = _tiny_model()
    rows = [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1, 2, 3, 4, 5, 6], "output_len": 2},
        {"id": 1, "arrival": 0.0, "prompt_ids": [1, 2, 3, 4, 5, 6], "output_len": 2},
    ]
    baseline = serve_offline(
        model, model.cfg, rows, round_robin=True, token_budget=None,
        block_size=2, num_blocks=64,
    )
    combined = serve_offline(
        model, model.cfg, rows, round_robin=True, prefix_cache=True,
        token_budget=2, block_size=2, num_blocks=64,
    )

    assert [row.output_ids for row in combined] == [row.output_ids for row in baseline]
    assert combined[0].hit_blocks == 0
    assert combined[1].hit_blocks > 0


def test_second_request_hits_blocks_registered_during_first_prefill_chunk():
    model = _tiny_model()
    engine = _OfflineEngine(
        model, kv="paged", block_size=2, num_blocks=64,
        prefix_cache=True, token_budget=2,
    )
    first = Request(0, 0.0, [1, 2, 3, 4, 5, 6], 2)

    engine.step_advanced([first])

    assert engine.states[first.id].prefill_done == 2
    second = Request(1, 0.1, [1, 2, 3, 4, 5, 6], 2)
    engine.token_budget = 6
    engine.step_advanced([first, second])

    assert engine._hit_tokens_by_request[second.id] == 2
    assert len(engine.states[second.id].plan.hit_block_ids) == 1


def test_block_table_free_returns_extra_blocks_in_reverse_order():
    allocator = BlockAllocator(num_blocks=3, block_size=2)
    table = BlockTable(allocator, block_size=2)
    table.ensure_capacity(3)

    table.free()

    assert [allocator.allocate() for _ in range(3)] == [2, 1, 0]


def test_prefix_lookup_rolls_back_hit_reference_when_extra_allocation_fails():
    cache = PrefixCache(num_blocks=1, block_size=2)
    plan = cache.lookup_and_allocate([1, 2])
    cache.register(plan)
    before = (
        cache.allocator.refcounts,
        cache.allocator.free_blocks,
        list(cache.block_hashes),
    )

    with pytest.raises(NoFreeBlocksError):
        cache.lookup_and_allocate([1, 2, 3])

    assert (
        cache.allocator.refcounts,
        cache.allocator.free_blocks,
        list(cache.block_hashes),
    ) == before


def test_computed_hit_rate_includes_first_request_miss():
    model = _tiny_model()
    rows = [
        {"id": 0, "prompt_ids": [1, 2, 3, 4, 5, 6, 7, 8], "output_len": 1},
        {"id": 1, "prompt_ids": [1, 2, 3, 4, 9, 10, 11, 12], "output_len": 1},
        {"id": 2, "prompt_ids": [1, 2, 3, 4, 13, 14, 15, 15], "output_len": 1},
    ]

    results = serve_offline(
        model, model.cfg, rows, prefix_cache=True, block_size=4, num_blocks=64,
    )

    assert [row.hit_blocks for row in results] == [0, 1, 1]
    n = len(rows)
    r = expected_hit_rate(shared=4, prompt=8, block=4)
    measured = sum(row.hit_blocks * 4 for row in results) / sum(
        row.prompt_len for row in results
    )
    assert measured == pytest.approx((n - 1) / n * r)
