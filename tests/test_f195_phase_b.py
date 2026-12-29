"""F195 phase B replay and ablation contracts."""

import pytest
import torch

from mie.config import ModelConfig
from mie.engine import offline
from mie.engine.engine import Engine, EngineConfig
from mie.engine.offline import replay_offline
from mie.engine.request import Request
from mie.engine.scheduler import ContinuousScheduler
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


def _scheduler(kv="paged", max_batch=2):
    return ContinuousScheduler(max_batch=max_batch, kv=kv, block_size=2)


def test_replay_rejects_prefix_and_budget_without_paged():
    model = _tiny_model()
    requests = [Request(0, 0.0, [1, 2, 3, 4], 2)]
    for kwargs in ({"prefix_cache": True}, {"token_budget": 2}):
        with pytest.raises(ValueError, match="paged"):
            replay_offline(
                model, requests, _scheduler("contiguous", 1), kv="contiguous",
                block_size=2, **kwargs,
            )


def test_chunked_rounds_share_one_forward_and_prioritize_decode(monkeypatch):
    model = _tiny_model()
    requests = [
        Request(0, 0.0, [1, 2, 3, 4, 5], 2),
        Request(1, 0.0, [6, 7, 8, 9, 10], 2),
    ]
    calls = []
    original = getattr(offline._OfflineEngine, "_forward_segments", None)

    def tracked(self, segments):
        assert original is not None
        calls.append([(request_id, len(tokens), start) for request_id, tokens, start, _ in segments])
        return original(self, segments)

    monkeypatch.setattr(offline._OfflineEngine, "_forward_segments", tracked, raising=False)
    result = replay_offline(
        model, requests, _scheduler(), kv="paged", block_size=2, num_blocks=32,
        token_budget=3, step_cost_ns=1_000_000_000,
    )

    assert len(calls) == result["summary"]["iterations"]
    assert all(sum(length for _rid, length, _start in call) <= 3 for call in calls)
    assert any(
        len(call) > 1 and call[0][0] == 0 and call[0][1] == 1
        for call in calls
    )
    assert result["summary"]["prefill_chunks"] > 0


def test_full_prefix_hit_recomputes_only_last_prompt_token(monkeypatch):
    model = _tiny_model()
    requests = [
        Request(0, 0.0, [1, 2, 3, 4], 2),
        Request(1, 1.0, [1, 2, 3, 4], 2),
    ]
    calls = []
    original = getattr(offline._OfflineEngine, "_forward_segments", None)

    def tracked(self, segments):
        assert original is not None
        calls.append([(request_id, len(tokens), start) for request_id, tokens, start, _ in segments])
        return original(self, segments)

    monkeypatch.setattr(offline._OfflineEngine, "_forward_segments", tracked, raising=False)
    result = replay_offline(
        model, requests, _scheduler(max_batch=1), kv="paged", block_size=2,
        num_blocks=32, prefix_cache=True, step_cost_ns=1_000_000_000,
    )

    second_prefill = next(call for call in calls if call and call[0][0] == 1)
    assert second_prefill == [(1, 1, 3)]
    assert result["summary"]["prefix_hit_rate"] == pytest.approx(0.5)
    assert [row["tokens"] for row in result["requests"]] == [2, 2]


def test_paged_forward_gathers_once_per_request_layer_step(monkeypatch):
    model = _tiny_model()
    engine = offline._OfflineEngine(
        model, kv="paged", block_size=2, num_blocks=16,
    )
    request = Request(0, 0.0, [1, 2, 3, 4], 1)
    engine.prepare(request)
    segments = engine._segments([request])
    cache = segments[0][3]
    gather_calls = []
    paged_attention_calls = []
    original_gather = cache.gather
    original_paged = getattr(offline, "attention_paged", None)

    def counted_gather(layer, block_table=None, seq_len=None):
        gather_calls.append(layer)
        return original_gather(layer, block_table, seq_len)

    def counted_paged(*args, **kwargs):
        paged_attention_calls.append(1)
        if original_paged is None:
            raise AssertionError("paged attention must not gather a second time")
        return original_paged(*args, **kwargs)

    monkeypatch.setattr(cache, "gather", counted_gather)
    monkeypatch.setattr(offline, "attention_paged", counted_paged, raising=False)
    engine._forward_segments(segments)

    assert gather_calls == [0]
    assert paged_attention_calls == []
    engine.release(request.id)


def test_fake_forward_round_token_budget_and_decode_priority(monkeypatch):
    model = _tiny_model()
    requests = [
        Request(0, 0.0, [1, 2, 3, 4, 5], 2),
        Request(1, 0.0, [6, 7, 8, 9, 10], 2),
    ]
    calls = []

    def fake_forward(self, segments):
        calls.append({
            "segments": [
                (request_id, len(tokens), start)
                for request_id, tokens, start, _cache in segments
            ],
            "generated_before": [len(request.generated) for request in requests],
        })
        logits = {}
        for request_id, tokens, start, cache in segments:
            # forward를 대체해도 요청별 캐시 길이 계약은 유지한다.
            cache._len = start + len(tokens)
            logits[request_id] = torch.zeros(
                (len(tokens), model.cfg.vocab_size), dtype=model.dtype,
            )
        return logits

    monkeypatch.setattr(offline._OfflineEngine, "_forward_segments", fake_forward)
    result = replay_offline(
        model, requests, _scheduler(), kv="paged", block_size=2, num_blocks=32,
        token_budget=3, step_cost_ns=1_000_000_000,
    )

    assert [call["segments"] for call in calls] == [
        [(0, 3, 0)],
        [(0, 2, 3), (1, 1, 0)],
        [(0, 1, 5), (1, 2, 1)],
        [(1, 2, 3)],
        [(1, 1, 5)],
    ]
    assert calls[2]["generated_before"] == [1, 0]
    assert calls[3]["generated_before"] == [2, 0]
    assert all(
        sum(length for _request_id, length, _start in call["segments"]) <= 3
        for call in calls
    )
    assert result["summary"]["iterations"] == len(calls) == 5
    assert [row["first_token"] for row in result["requests"]] == [2.0, 4.0]
    assert [row["tokens"] for row in result["requests"]] == [2, 2]


def test_same_round_identical_prefixes_do_not_hit_each_other():
    engine = offline._OfflineEngine(
        _tiny_model(), kv="paged", block_size=2, num_blocks=16, prefix_cache=True,
    )
    first = Request(0, 0.0, [1, 2, 3, 4], 2)
    second = Request(1, 0.0, [1, 2, 3, 4], 2)
    engine.prepare(first)
    engine.prepare(second)
    assert engine.states[0].plan.hit_block_ids == []
    assert engine.states[1].plan.hit_block_ids == []
    engine.release(first.id)
    engine.release(second.id)


def test_preemption_reprepare_keeps_first_hit_token_accounting(monkeypatch):
    requests = [
        Request(0, 0.0, [1, 2, 3, 4], 3),
        Request(1, 0.0, [1, 2, 3, 4], 2),
        Request(2, 1.0, [7], 1),
    ]
    scheduler = ContinuousScheduler(
        max_batch=3, kv="paged", block_size=2,
        kv_budget=8, kv_bytes_per_token=1,
        admission="current", preempt_on_pressure=False,
    )
    preempted = []
    scheduler._on_preempt = preempted.append
    engines = []
    preparations = []
    original_engine = offline._OfflineEngine

    class TrackingEngine(original_engine):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            engines.append(self)

        def prepare(self, request):
            super().prepare(request)
            state = self.states.get(request.id)
            hit_blocks = (
                [] if state is None or state.plan is None
                else list(state.plan.hit_block_ids)
            )
            preparations.append((request.id, hit_blocks, len(preempted)))

    monkeypatch.setattr(offline, "_OfflineEngine", TrackingEngine)
    result = replay_offline(
        _tiny_model(), requests, scheduler, step_cost_ns=1_000_000_000,
        kv="paged", block_size=2, prefix_cache=True,
    )

    engine = engines[0]
    first_plans = [plan for rid, plan, _count in preparations if rid == 0]
    assert preempted
    assert first_plans[0] == []
    assert any(
        hit_blocks and preemption_count > 0
        for _rid, hit_blocks, preemption_count in preparations
        if _rid == 0
    )
    assert engine._hit_tokens_by_request == {0: 0, 1: 4, 2: 0}
    assert engine.prefix_hit_tokens == 4
    assert result["prefix_hit_tokens_by_request"] == engine._hit_tokens_by_request
    assert result["prefix_hit_tokens_by_request"] is not engine._hit_tokens_by_request
    assert result["summary"]["prefix_hit_rate"] == pytest.approx(4 / 9)


def test_advanced_prefill_orders_by_arrival_before_id():
    engine = offline._OfflineEngine(
        _tiny_model(), kv="paged", block_size=2, num_blocks=16, token_budget=3,
    )
    later = Request(0, 5.0, [1, 2, 3, 4, 5, 6, 7, 8], 1)
    earlier = Request(1, 0.0, [2, 3, 4, 5, 6, 7, 8, 9], 1)

    actions = engine._advanced_actions([later, earlier])

    assert actions == [(1, 3)]
    engine.release(later.id)
    engine.release(earlier.id)


def test_preemption_release_preserves_shared_block_reference():
    engine = offline._OfflineEngine(
        _tiny_model(), kv="paged", block_size=2, num_blocks=16, prefix_cache=True,
    )
    first = Request(0, 0.0, [1, 2, 3, 4], 3)
    second = Request(1, 0.0, [1, 2, 3, 4], 2)
    engine.step_advanced([first])
    engine.prepare(second)
    shared = set(engine.states[0].plan.block_ids) & set(engine.states[1].plan.block_ids)
    assert shared
    block = next(iter(shared))
    assert engine._allocator.refcount(block) >= 2
    engine.release(first.id)
    assert engine._allocator.refcount(block) == 1
    engine.release(second.id)
    assert engine._allocator.refcount(block) == 0


def test_all_ablation_steps_use_replay_clock_and_expose_kv(monkeypatch):
    from bench import run_ch12_ablation as runner

    calls = []

    def fake_replay(model, requests, scheduler, **kwargs):
        calls.append((scheduler, kwargs))
        rows = [
            {"ttft": 1.0, "first_token": 1.0, "finish": 2.0, "tokens": 2}
            for _ in requests
        ]
        return {
            "requests": rows,
            "summary": {
                "n": len(requests), "time_s": 2.0, "max_concurrency": scheduler.max_batch,
                "kv": kwargs.get("kv", scheduler.kv),
                "prefix_hit_rate": 0.5 if kwargs.get("prefix_cache") else None,
                "prefill_chunks": 4 if kwargs.get("token_budget") is not None else None,
            },
        }

    monkeypatch.setattr(offline, "replay_offline", fake_replay)
    rows = [{"id": 0, "arrival": 0.0, "prompt_ids": [1, 2], "output_len": 2}]
    for step, flags, _combo in runner.cumulative_configs():
        result = runner.measure_configuration(
            object(), object(), rows, flags, max_batch=4, token_budget=3,
            block_size=2, num_blocks=32,
        )
        assert result["kv"] == calls[-1][1].get("kv", calls[-1][0].kv)

    assert len(calls) == 7
    assert [call[0].max_batch for call in calls] == [1, 1, 4, 4, 4, 4, 4]
    assert calls[0][1]["kv"] == "none"
    assert calls[5][1]["prefix_cache"] is True
    assert calls[5][1].get("token_budget") is None
    assert calls[6][1]["token_budget"] == 3
    assert "kv" in [column["name"] for column in runner._columns()]


def test_real_ablation_runs_all_seven_steps_on_replay():
    from bench import run_ch12_ablation as runner

    model = _tiny_model()
    rows = [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1, 2, 3, 4], "output_len": 2},
        {"id": 1, "arrival": 0.0, "prompt_ids": [1, 2, 3, 5], "output_len": 2},
    ]
    table = runner.run_ablation(
        model, model.cfg, {"rows": rows}, runner.STEP_NAMES,
        max_batch=2, token_budget=3, block_size=2, num_blocks=32, trials=1,
    )
    names = [column["name"] for column in table["columns"]]
    measured = [dict(zip(names, row)) for row in table["rows"]]

    step_rows = measured[:len(runner.STEP_NAMES)]
    assert [row["step"] for row in measured] == [
        *runner.STEP_NAMES, "without_continuous", "without_prefix",
    ]
    assert [row["kv"] for row in step_rows] == [
        "none", "contiguous", "contiguous", "contiguous",
        "paged", "paged", "paged",
    ]
    assert [row["max_concurrency"] for row in step_rows] == [1, 1, 2, 2, 2, 2, 2]
    assert all(row["prefix_hit_rate"] is None for row in step_rows[:5])
    assert all(row["prefix_hit_rate"] is not None for row in step_rows[5:])
    assert all(row["prefill_chunks"] is None for row in step_rows[:6])
    assert step_rows[6]["prefill_chunks"] > 0
    assert measured[7]["max_concurrency"] == 2
    assert measured[8]["max_concurrency"] == 2


def test_chunked_metrics_use_actual_forward_segments(monkeypatch):
    model = _tiny_model()
    requests = [
        Request(0, 0.0, [1, 2, 3, 4], 2),
        Request(1, 0.0, [5, 6, 7, 8], 2),
    ]
    calls = []

    def fake_forward(self, segments):
        calls.append([
            (request_id, len(tokens), start)
            for request_id, tokens, start, _cache in segments
        ])
        logits = {}
        for request_id, tokens, start, cache in segments:
            cache._len = start + len(tokens)
            logits[request_id] = torch.zeros(
                (len(tokens), model.cfg.vocab_size), dtype=model.dtype,
            )
        return logits

    monkeypatch.setattr(offline._OfflineEngine, "_forward_segments", fake_forward)
    result = replay_offline(
        model, requests, _scheduler(max_batch=2), kv="paged", block_size=2,
        num_blocks=32, token_budget=1, step_cost_ns=1_000_000_000,
    )

    assert calls == [
        [(0, 1, 0)], [(0, 1, 1)], [(0, 1, 2)], [(0, 1, 3)], [(0, 1, 4)],
        [(1, 1, 0)], [(1, 1, 1)], [(1, 1, 2)], [(1, 1, 3)], [(1, 1, 4)],
    ]
    assert result["summary"]["max_concurrency"] == 1
    assert result["summary"]["utilization"] == pytest.approx(0.5)
    assert [timing["positions"] for timing in result["step_timings"]] == [
        {0: 0}, {0: 0}, {0: 0}, {0: 1}, {0: 2},
        {1: 0}, {1: 0}, {1: 0}, {1: 1}, {1: 2},
    ]
    assert [timing["kind"] for timing in result["step_timings"]] == (
        ["prefill"] * 4 + ["decode"] + ["prefill"] * 4 + ["decode"]
    )


def test_unsupported_multi_segment_model_fails_before_forward():
    class SingleRequestModel:
        def __init__(self, model):
            self._model = model
            self.cfg = model.cfg
            self.device = model.device
            self.dtype = model.dtype
            self.calls = 0

        def __call__(self, *args, **kwargs):
            self.calls += 1
            return self._model(*args, **kwargs)

    wrapped = SingleRequestModel(_tiny_model())
    engine = offline._OfflineEngine(
        wrapped, kv="paged", block_size=2, num_blocks=16,
    )
    first = Request(0, 0.0, [1, 2, 3, 4], 1)
    second = Request(1, 0.0, [5, 6, 7, 8], 1)
    engine.prepare(first)
    engine.prepare(second)
    segments = [
        (first.id, [1, 2], 0, engine.states[first.id].cache),
        (second.id, [5, 6], 0, engine.states[second.id].cache),
    ]

    with pytest.raises(ValueError, match="multiple segments"):
        engine._forward_segments(segments)
    assert wrapped.calls == 0

    engine._forward_segments(segments[:1])
    assert wrapped.calls == 1
    engine.release(first.id)
    engine.release(second.id)


def test_partial_prefill_does_not_register_identical_prefix():
    engine = offline._OfflineEngine(
        _tiny_model(), kv="paged", block_size=2, num_blocks=16,
        prefix_cache=True, token_budget=1,
    )
    first = Request(0, 0.0, [1, 2, 3, 4], 2)
    second = Request(1, 0.0, [1, 2, 3, 4], 2)
    engine.prepare(first)
    engine.step_advanced([first])

    assert engine.states[0].prefill_done == 1
    assert engine._prefix.block_hashes == []
    engine.prepare(second)
    assert engine.states[1].plan.hit_block_ids == []
    engine.release(first.id)
    engine.release(second.id)


def test_partial_prefix_reuse_preserves_greedy_tokens():
    specs = [
        ([1, 2, 3, 4, 5], 3, 0.0),
        ([1, 2, 3, 4, 6], 2, 0.0),
        ([1, 2, 3, 4, 5], 2, 2.0),
    ]
    requests = [
        Request(index, arrival, list(prompt), output_len)
        for index, (prompt, output_len, arrival) in enumerate(specs)
    ]
    model = _tiny_model()
    result = replay_offline(
        model, requests, ContinuousScheduler(max_batch=3, kv="paged", block_size=2),
        kv="paged", block_size=2, num_blocks=128,
        prefix_cache=True, token_budget=3, step_cost_ns=1_000_000_000,
    )

    expected = []
    for prompt, output_len, _arrival in specs:
        reference = Engine(model, EngineConfig(
            kv_cache=True, continuous=True, paged=True,
            prefix_cache=True, chunked_prefill=True, token_budget=3,
            block_size=2, num_blocks=128,
        ))
        expected.append(reference.generate(list(prompt), output_len))
    assert [request.generated for request in requests] == expected
    assert [row["tokens"] for row in result["requests"]] == [3, 2, 2]


def test_ablation_measure_uses_replay_clock_not_wall_clock(monkeypatch):
    from types import SimpleNamespace
    from bench import run_ch12_ablation as runner

    def fake_replay(model, requests, scheduler, **kwargs):
        return {
            "requests": [{
                "ttft": 1.0, "first_token": 1.0, "finish": 2.0, "tokens": 1,
            }],
            "summary": {
                "n": 1, "time_s": 2.0, "max_concurrency": scheduler.max_batch,
                "kv": kwargs.get("kv", scheduler.kv),
                "prefix_hit_rate": None, "prefill_chunks": None,
            },
        }

    monkeypatch.setattr(offline, "replay_offline", fake_replay)
    clock_values = iter([10.0, 15.0])
    monkeypatch.setattr(
        runner, "time", SimpleNamespace(perf_counter=lambda: next(clock_values)),
    )
    flags = runner.cumulative_configs()[-1][1]
    result = runner.measure_configuration(
        object(), object(),
        [{"id": 0, "arrival": 0.0, "prompt_ids": [1], "output_len": 1}],
        flags, max_batch=4, token_budget=3, block_size=2, num_blocks=32,
    )

    assert result["throughput_req_s"] == pytest.approx(0.5)
