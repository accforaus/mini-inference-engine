"""F218 ch10 sequential replay, timing, and cache isolation contracts."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import bench.run_ch10_prefix as prefix
import mie.cli as cli
import mie.engine.offline as offline
import mie.engine.paged_serve as paged
from bench.workload import make_trace, write_trace
from mie.config import ModelConfig
from mie.engine.offline import _OfflineEngine
from mie.engine.request import Request
from mie.kv.prefix_cache import PrefixCache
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


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class _NonFused:
    def __init__(self, model):
        self._model = model
        self.cfg = model.cfg
        self.dtype = model.dtype
        self.device = model.device

    def __getattr__(self, name):
        if name in {"blocks", "embed_weight", "final_norm", "lm_head_weight"}:
            raise AttributeError(name)
        return getattr(self._model, name)

    def __call__(self, ids, *, cache, start_pos=0):
        return self._model(ids, cache=cache, start_pos=start_pos)


def test_t1_ttft_sweep_real_replay_has_exact_hit_rates(monkeypatch):
    model = _tiny_model()
    emitted = []
    monkeypatch.setattr(prefix, "_load_model", lambda args: (model, model.cfg, torch.float32))
    monkeypatch.setattr(prefix, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(prefix, "thread_metadata", lambda threads: {})
    monkeypatch.setattr(prefix, "_emit", lambda table, table_out: emitted.append(table))
    monkeypatch.setattr(prefix, "SWEEP_N", 4)
    monkeypatch.setattr(prefix, "SWEEP_RATIOS", [0.0, 0.5, 1.0])
    real_make_trace = make_trace

    def small_trace(**kwargs):
        kwargs.update(prompt_tokens=32, output_len=1, vocab_limit=15)
        return real_make_trace(**kwargs)

    monkeypatch.setattr("bench.workload.make_trace", small_trace)
    args = SimpleNamespace(
        model="tiny", dtype="fp32", device="cpu", threads=1,
        table_out="unused.json", trials=1,
    )

    assert prefix._ttft_sweep(args) == 0

    rows = emitted[0]["rows"]
    by_condition = {(row[0], row[1]): row for row in rows}
    n = prefix.SWEEP_N
    prompt_len = 32
    block_size = paged.DEFAULT_BLOCK_SIZE
    for ratio in prefix.SWEEP_RATIOS:
        shared_len = int(ratio * prompt_len)
        subsequent_rate = (shared_len // block_size) * block_size / prompt_len
        expected = (n - 1) / n * subsequent_rate
        assert by_condition[(ratio, "false")][6] == 0.0
        assert by_condition[(ratio, "true")][6] == pytest.approx(expected)


def test_t2_fused_max_batch_one_is_sequential_and_omitted_is_unchanged(monkeypatch):
    model = _tiny_model()
    rows = [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1, 2], "output_len": 2},
        {"id": 1, "arrival": 0.0, "prompt_ids": [3, 4], "output_len": 2},
    ]
    original_step = _OfflineEngine.step_advanced
    calls = []

    def recording_step(self, requests):
        result = original_step(self, requests)
        calls.append(list(self.last_actions or []))
        return result

    monkeypatch.setattr(_OfflineEngine, "step_advanced", recording_step)

    def run(limit):
        calls.clear()
        kwargs = {}
        if limit is not None:
            kwargs["max_batch"] = limit
        paged.serve_offline(
            model, model.cfg, rows, round_robin=True, clock=_Clock(),
            dtype=torch.float32, device="cpu", block_size=4, num_blocks=64,
            **kwargs,
        )
        return list(calls)

    baseline = run(None)
    sequential = run(1)

    assert baseline == [
        [(0, 2), (1, 2)],
        [(0, 0), (1, 0)],
    ]
    assert sequential == [
        [(0, 2)],
        [(0, 0)],
        [(1, 2)],
        [(1, 0)],
    ]


def test_t3_cli_cache_conditions_share_sequential_path_and_tokens(
    monkeypatch, tmp_path,
):
    model = _tiny_model()
    trace = make_trace(
        seed=0, n=3, prompt_tokens=32, output_len=2,
        shared_prefix_ratio=0.5, vocab_limit=15,
    )
    trace_path = tmp_path / "trace.jsonl"
    write_trace(trace, trace_path)
    runs = []
    current = None
    real_serve = paged.serve_offline
    original_step = _OfflineEngine.step_advanced

    def recording_step(self, requests):
        if current is not None:
            current["calls"].append([request.id for request in requests])
        return original_step(self, requests)

    def recording_serve(*args, **kwargs):
        nonlocal current
        run = {"kwargs": dict(kwargs), "calls": [], "results": None}
        runs.append(run)
        current = run
        try:
            run["results"] = real_serve(*args, **kwargs)
            return run["results"]
        finally:
            current = None

    monkeypatch.setattr(_OfflineEngine, "step_advanced", recording_step)
    monkeypatch.setattr(paged, "serve_offline", recording_serve)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args, **kwargs: (model, model.cfg, object()),
    )
    monkeypatch.setattr(cli, "pinned_threads", lambda threads: nullcontext())

    for enabled in (False, True):
        argv = [
            "serve", "--offline", "--trace", str(trace_path), "--kv", "paged",
            "--replay-max-batch", "1",
        ]
        if enabled:
            argv.append("--prefix-cache")
        assert cli.main(argv) == 0

    assert len(runs) == 2
    disabled, enabled = runs
    assert disabled["calls"] == enabled["calls"]
    assert disabled["calls"] == [[0], [0], [1], [1], [2], [2]]
    assert disabled["kwargs"]["max_batch"] == enabled["kwargs"]["max_batch"] == 1
    assert disabled["kwargs"]["round_robin"] is True
    assert enabled["kwargs"]["round_robin"] is True
    assert [row.output_ids for row in disabled["results"]] == [
        row.output_ids for row in enabled["results"]
    ]
    assert [row.hit_blocks for row in disabled["results"]] == [0, 0, 0]
    assert enabled["results"][0].hit_blocks == 0
    assert all(row.hit_blocks > 0 for row in enabled["results"][1:])


def test_t4_fused_prefill_belongs_to_current_decode_interval(monkeypatch):
    model = _tiny_model()
    rows = [
        # B executes before A in the first fused prefill. A therefore starts
        # with no pending prefill tokens when D arrives.
        {"id": 0, "arrival": 0.0, "prompt_ids": [2], "output_len": 8},
        {"id": 1, "arrival": 0.0, "prompt_ids": [1], "output_len": 8},
        {"id": 2, "arrival": 0.5, "prompt_ids": [3] * 16, "output_len": 1},
    ]
    original_forward = _OfflineEngine._forward_segments

    def run(budget):
        clock = _Clock()

        def advancing_forward(self, segments):
            result = original_forward(self, segments)
            clock.advance(1.0)
            return result

        monkeypatch.setattr(_OfflineEngine, "_forward_segments", advancing_forward)
        results = paged.serve_offline(
            model, model.cfg, rows, round_robin=True, token_budget=budget,
            clock=clock, dtype=torch.float32, device="cpu",
            block_size=4, num_blocks=128,
        )
        return next(row for row in results if row.id == 1)

    unlimited = run(None)
    budgeted = run(6)

    assert unlimited.prefill_tokens_between == [16, 0, 0, 0, 0, 0, 0]
    assert budgeted.prefill_tokens_between == [4, 4, 4, 4, 0, 0, 0]


def test_t5_prefix_release_returns_blocks_in_reverse_order():
    cache = PrefixCache(num_blocks=2, block_size=2)
    plan = cache.lookup_and_allocate([1, 2, 3, 4])

    cache.release(plan)

    assert cache.allocator.free_blocks == (1, 0)


def test_t6_concurrent_full_hit_recompute_preserves_original_block():
    model = _tiny_model()
    engine = _OfflineEngine(
        model, kv="paged", block_size=2, num_blocks=16, prefix_cache=True,
    )
    prompt = [1, 2, 3, 4]
    seed = Request(0, 0.0, prompt, 1)
    engine.step_advanced([seed])
    first = Request(1, 0.0, prompt, 2)
    second = Request(2, 0.0, prompt, 2)
    engine.prepare(first)
    engine.prepare(second)
    first_state = engine.states[first.id]
    second_state = engine.states[second.id]
    last_index = (len(prompt) - 1) // engine.block_size
    original_bid = first_state.cache.block_table[last_index]
    assert second_state.cache.block_table[last_index] == original_bid
    first_table = first_state.cache.block_table
    second_table = second_state.cache.block_table

    # Make an omitted copy and an accidental write to the shared block visible.
    for layer in range(model.cfg.num_hidden_layers):
        engine._pool.k_pool[layer].fill_(-777.0)
        engine._pool.v_pool[layer].fill_(-888.0)
        engine._pool.k_pool[layer][original_bid].fill_(111.0 + layer)
        engine._pool.v_pool[layer][original_bid].fill_(222.0 + layer)
    before_k = [pool[original_bid].clone() for pool in engine._pool.k_pool]
    before_v = [pool[original_bid].clone() for pool in engine._pool.v_pool]

    engine.step_advanced([first, second])

    for layer in range(model.cfg.num_hidden_layers):
        assert torch.equal(engine._pool.k_pool[layer][original_bid], before_k[layer])
        assert torch.equal(engine._pool.v_pool[layer][original_bid], before_v[layer])
    first_new_bid = first_state.cache.block_table[last_index]
    second_new_bid = second_state.cache.block_table[last_index]
    assert first_new_bid != original_bid
    assert second_new_bid != original_bid
    assert first_new_bid != second_new_bid
    assert first_state.cache.block_table[:last_index] == first_table[:last_index]
    assert second_state.cache.block_table[:last_index] == second_table[:last_index]
    for layer in range(model.cfg.num_hidden_layers):
        assert torch.equal(
            engine._pool.k_pool[layer][first_new_bid, 0], before_k[layer][0]
        )
        assert torch.equal(
            engine._pool.k_pool[layer][second_new_bid, 0], before_k[layer][0]
        )
        assert torch.equal(
            engine._pool.v_pool[layer][first_new_bid, 0], before_v[layer][0]
        )
        assert torch.equal(
            engine._pool.v_pool[layer][second_new_bid, 0], before_v[layer][0]
        )


def test_t6_public_nonfused_full_hit_recompute_preserves_shared_kv(monkeypatch):
    tiny = _tiny_model()
    clock = _Clock()
    states = {}
    cache_states = {}
    observed = {}

    class NonFused(_NonFused):
        def __call__(self, ids, *, cache, start_pos=0):
            st = cache_states.get(id(cache))
            is_other_full_hit = st is not None and st.id == 1 and start_pos == 3
            is_target_full_hit = st is not None and st.id == 2 and start_pos == 3
            if is_other_full_hit:
                index = (len(st.prompt) - 1) // 2
                shared_bid = st.rcache._table[index]
                assert states[2].rcache._table[index] == shared_bid
                observed.update(index=index, shared_bid=shared_bid)
            if is_target_full_hit:
                index = observed["index"]
                shared_bid = observed["shared_bid"]
                assert cache._table[index] == shared_bid
                for layer in range(self.cfg.num_hidden_layers):
                    cache._k[layer][shared_bid].fill_(123.0 + layer)
                    cache._v[layer][shared_bid].fill_(456.0 + layer)
                observed["before_k"] = [
                    cache._k[layer][shared_bid].clone()
                    for layer in range(self.cfg.num_hidden_layers)
                ]
                observed["before_v"] = [
                    cache._v[layer][shared_bid].clone()
                    for layer in range(self.cfg.num_hidden_layers)
                ]
                other = states[1]
                observed["other_k"] = [
                    other.rcache.view(layer)[0].clone()
                    for layer in range(self.cfg.num_hidden_layers)
                ]
                observed["other_v"] = [
                    other.rcache.view(layer)[1].clone()
                    for layer in range(self.cfg.num_hidden_layers)
                ]
            result = super().__call__(ids, cache=cache, start_pos=start_pos)
            clock.advance(1.0)
            if is_target_full_hit:
                other = states[1]
                for layer in range(self.cfg.num_hidden_layers):
                    assert torch.equal(
                        cache._k[layer][shared_bid], observed["before_k"][layer]
                    ), "original shared K block was overwritten"
                    assert torch.equal(
                        cache._v[layer][shared_bid], observed["before_v"][layer]
                    ), "original shared V block was overwritten"
                    assert torch.equal(
                        other.rcache.view(layer)[0], observed["other_k"][layer]
                    ), "another request's K view changed"
                    assert torch.equal(
                        other.rcache.view(layer)[1], observed["other_v"][layer]
                    ), "another request's V view changed"
            return result

    model = NonFused(tiny)
    real_prepare = paged._prepare

    def recording_prepare(st, pool, pcache, plain_alloc):
        real_prepare(st, pool, pcache, plain_alloc)
        states[st.id] = st
        cache_states[id(st.rcache)] = st

    monkeypatch.setattr(paged, "_prepare", recording_prepare)
    assert not paged._fused_forward_supported(model)
    rows = [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1, 2, 3, 4], "output_len": 1},
        {"id": 1, "arrival": 2.0, "prompt_ids": [1, 2, 3, 4], "output_len": 2},
        {"id": 2, "arrival": 2.0, "prompt_ids": [1, 2, 3, 4], "output_len": 2},
    ]

    paged.serve_offline(
        model, model.cfg, rows, round_robin=True, prefix_cache=True,
        clock=clock, dtype=torch.float32, device="cpu", block_size=2, num_blocks=32,
    )

    index = observed["index"]
    shared_bid = observed["shared_bid"]
    other_new_bid = states[1].rcache._table[index]
    target_new_bid = states[2].rcache._table[index]
    assert other_new_bid != shared_bid
    assert target_new_bid != shared_bid
    assert other_new_bid != target_new_bid


def test_n3_n7_nonfused_cow_copies_kv_and_releases_original():
    model = _tiny_model()
    pcache = PrefixCache(num_blocks=8, block_size=2)
    plan = pcache.lookup_and_allocate([1, 2])
    original_bid = plan.block_ids[0]
    pcache.allocator.use(original_bid)
    pool = paged.PagedKVCache(
        model.cfg, block_size=2, num_blocks=8,
        dtype=torch.float32, device="cpu",
    )
    cache = paged.PagedKVCache.from_pool(pool, plan.block_ids, start_len=2)
    cache._allocator = pcache.allocator
    cache._pcache = pcache
    for layer in range(model.cfg.num_hidden_layers):
        pool._k[layer].fill_(-1000.0)
        pool._v[layer].fill_(-2000.0)
        pool._k[layer][original_bid].fill_(10.0 + layer)
        pool._v[layer][original_bid].fill_(20.0 + layer)
    before_k = [pool._k[layer][original_bid].clone()
                for layer in range(model.cfg.num_hidden_layers)]
    before_v = [pool._v[layer][original_bid].clone()
                for layer in range(model.cfg.num_hidden_layers)]
    assert pcache.allocator.refcount(original_bid) == 2

    cache._cow_if_needed(0)

    new_bid = cache._table[0]
    assert new_bid != original_bid
    assert pcache.allocator.refcount(original_bid) == 1
    for layer in range(model.cfg.num_hidden_layers):
        assert torch.equal(pool._k[layer][new_bid], before_k[layer])
        assert torch.equal(pool._v[layer][new_bid], before_v[layer])


def test_n8_result_excludes_wait_from_prefill():
    st = paged._Request(0, {"id": 7, "prompt_ids": [1, 2], "output_len": 1})
    st.arrival_time = 10.0
    st.start_time = 12.0
    st.ts = [3.0]
    st.emitted = [4]

    result = paged._result(st)

    assert result.wait_s == 2.0
    assert result.ttft_s == 3.0
    assert result.prefill_s == 1.0


def test_n10_nonfused_max_batch_one_limits_second_request_wait():
    clock = _Clock()

    class AdvancingNonFused(_NonFused):
        def __call__(self, ids, *, cache, start_pos=0):
            result = super().__call__(ids, cache=cache, start_pos=start_pos)
            clock.advance(1.0)
            return result

    model = AdvancingNonFused(_tiny_model())
    assert not paged._fused_forward_supported(model)
    rows = [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1, 2], "output_len": 2},
        {"id": 1, "arrival": 0.0, "prompt_ids": [1, 2, 3, 4], "output_len": 1},
    ]

    results = paged.serve_offline(
        model, model.cfg, rows, round_robin=True, max_batch=1, clock=clock,
        dtype=torch.float32, device="cpu", block_size=2, num_blocks=32,
    )

    second = results[1]
    assert second.wait_s == 2.0
    assert second.ttft_s == 3.0
    assert second.prefill_s == 1.0
