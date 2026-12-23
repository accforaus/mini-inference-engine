"""F186: offline continuous batching versus standalone greedy generation."""

import torch

from mie.config import ModelConfig
from mie.engine.engine import Engine
from mie.engine.offline import replay_offline
from mie.engine.request import FINISHED, Request
from mie.engine.scheduler import ContinuousScheduler
from mie.model.transformer import Transformer


def _tiny_model(seed=0):
    cfg = ModelConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=64, qk_norm=True, attention_bias=False,
    )
    generator = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float32) * 0.2

    embed = rand(cfg.vocab_size, cfg.hidden_size)
    weights = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": embed,
    }
    for i in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{i}."
        weights[prefix + "input_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[prefix + "post_attention_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[prefix + "self_attn.q_proj.weight"] = rand(
            cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size,
        )
        weights[prefix + "self_attn.k_proj.weight"] = rand(
            cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size,
        )
        weights[prefix + "self_attn.v_proj.weight"] = rand(
            cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size,
        )
        weights[prefix + "self_attn.o_proj.weight"] = rand(
            cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim,
        )
        weights[prefix + "self_attn.q_norm.weight"] = torch.ones(cfg.head_dim)
        weights[prefix + "self_attn.k_norm.weight"] = torch.ones(cfg.head_dim)
        weights[prefix + "mlp.gate_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        weights[prefix + "mlp.up_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        weights[prefix + "mlp.down_proj.weight"] = rand(cfg.hidden_size, cfg.intermediate_size)
    return Transformer(cfg, weights).eval()


def test_offline_continuous_batch_tokens_match_standalone_engine(monkeypatch):
    from mie.engine import offline

    model = _tiny_model()
    specifications = [
        (0, 0.0, [1, 2], 4),
        (1, 0.0, [3, 4, 5, 6], 3),
        (2, 0.0, [7], 2),
    ]
    batched = [
        Request(request_id, arrival, list(prompt_ids), output_len)
        for request_id, arrival, prompt_ids, output_len in specifications
    ]
    batched_tokens = {request.id: [] for request in batched}
    original_step = offline._OfflineEngine.step

    def recording_step(engine, requests):
        chosen = original_step(engine, requests)
        for request_id, token in chosen.items():
            batched_tokens[request_id].append(token)
        return chosen

    monkeypatch.setattr(offline._OfflineEngine, "step", recording_step)
    replay_offline(
        model, batched, ContinuousScheduler(max_batch=3), step_cost_ns=1_000_000,
    )

    for request, (_request_id, _arrival, prompt_ids, output_len) in zip(batched, specifications):
        standalone = Request(request.id, 0.0, list(prompt_ids), output_len)
        engine = Engine(model)
        standalone_tokens = []
        while standalone.status != FINISHED:
            chosen = engine.step([standalone])
            standalone_tokens.append(chosen[standalone.id])
        assert batched_tokens[request.id] == standalone_tokens, request.id
        assert request.generated == standalone.generated, request.id


def test_offline_batch_records_each_request_prompt_and_decode_positions(monkeypatch):
    from mie.engine import offline

    model = _tiny_model()
    specifications = [
        (0, 0.0, [1, 2], 4),
        (1, 0.0, [3, 4, 5, 6], 3),
        (2, 0.0, [7], 2),
    ]
    requests = [
        Request(request_id, arrival, list(prompt_ids), output_len)
        for request_id, arrival, prompt_ids, output_len in specifications
    ]
    records = {request.id: [] for request in requests}
    current_segments = []
    flat_positions = []
    segment_calls = []
    original_segments = offline._OfflineEngine._segments
    original_rope = offline.rope_cos_sin

    def recording_segments(engine, batch):
        segments = original_segments(engine, batch)
        current_segments[:] = segments
        return segments

    def recording_rope(position, *args, **kwargs):
        flat_positions.append(position.detach().cpu().tolist())
        segment_calls.append(list(current_segments))
        return original_rope(position, *args, **kwargs)

    monkeypatch.setattr(offline._OfflineEngine, "_segments", recording_segments)
    monkeypatch.setattr(offline, "rope_cos_sin", recording_rope)
    offline.replay_offline(
        model, requests, ContinuousScheduler(max_batch=3), step_cost_ns=1_000_000,
    )

    for positions, segments in zip(flat_positions, segment_calls):
        offset = 0
        for request_id, tokens, _start, _cache in segments:
            length = len(tokens)
            records[request_id].append(positions[offset:offset + length])
            offset += length

    assert records == {
        0: [[0, 1], [2], [3], [4]],
        1: [[0, 1, 2, 3], [4], [5]],
        2: [[0], [1]],
    }


def test_offline_single_request_fallback_records_positions_and_matches_standalone(monkeypatch):
    from mie.engine import offline

    base_model = _tiny_model()
    specifications = [
        (0, 0.0, [1, 2], 4),
        (1, 0.5, [3, 4, 5, 6], 3),
        (2, 1.5, [7], 2),
    ]
    requests = [
        Request(request_id, arrival, list(prompt_ids), output_len)
        for request_id, arrival, prompt_ids, output_len in specifications
    ]
    records = {request.id: [] for request in requests}
    cache_request_ids = {}
    original_new_cache = offline._OfflineEngine._new_cache

    def recording_new_cache(engine, request):
        cache = original_new_cache(engine, request)
        cache_request_ids[id(cache)] = request.id
        return cache

    class FallbackModel:
        def __init__(self):
            self.cfg = base_model.cfg
            self.dtype = base_model.dtype
            self.device = base_model.device

        def __call__(self, ids, *, cache=None, start_pos=0):
            request_id = cache_request_ids[id(cache)]
            records[request_id].append(
                list(range(start_pos, start_pos + ids.shape[1]))
            )
            return base_model(ids, cache=cache, start_pos=start_pos)

    monkeypatch.setattr(offline._OfflineEngine, "_new_cache", recording_new_cache)
    offline.replay_offline(
        FallbackModel(), requests, ContinuousScheduler(max_batch=3),
        step_cost_ns=1_000_000_000,
    )

    assert records == {
        0: [[0, 1], [2], [3], [4]],
        1: [[0, 1, 2, 3], [4], [5]],
        2: [[0], [1]],
    }
    for request, (_request_id, _arrival, prompt_ids, output_len) in zip(
            requests, specifications):
        standalone = Request(request.id, 0.0, list(prompt_ids), output_len)
        engine = Engine(base_model)
        while standalone.status != FINISHED:
            engine.step([standalone])
        assert request.generated == standalone.generated, request.id


def test_offline_staggered_arrival_records_positions_when_request_joins_batch(monkeypatch):
    from mie.engine import offline

    model = _tiny_model()
    requests = [
        Request(0, 0.0, [1, 2], 4),
        Request(1, 0.5, [3, 4, 5], 3),
    ]
    records = {request.id: [] for request in requests}
    current_segments = []
    flat_positions = []
    segment_calls = []
    original_segments = offline._OfflineEngine._segments
    original_rope = offline.rope_cos_sin

    def recording_segments(engine, batch):
        segments = original_segments(engine, batch)
        current_segments[:] = segments
        return segments

    def recording_rope(position, *args, **kwargs):
        flat_positions.append(position.detach().cpu().tolist())
        segment_calls.append(list(current_segments))
        return original_rope(position, *args, **kwargs)

    monkeypatch.setattr(offline._OfflineEngine, "_segments", recording_segments)
    monkeypatch.setattr(offline, "rope_cos_sin", recording_rope)
    offline.replay_offline(
        model, requests, ContinuousScheduler(max_batch=2),
        step_cost_ns=1_000_000_000,
    )

    for positions, segments in zip(flat_positions, segment_calls):
        offset = 0
        for request_id, tokens, _start, _cache in segments:
            length = len(tokens)
            records[request_id].append(positions[offset:offset + length])
            offset += length

    assert any(
        {request_id for request_id, _tokens, _start, _cache in segments} == {0, 1}
        for segments in segment_calls
    )
    assert records == {
        0: [[0, 1], [2], [3], [4]],
        1: [[0, 1, 2], [3], [4]],
    }
    for request in requests:
        standalone = Request(
            request.id, request.arrival, list(request.prompt_ids), request.output_len,
        )
        engine = Engine(model)
        while standalone.status != FINISHED:
            engine.step([standalone])
        assert request.generated == standalone.generated, request.id
