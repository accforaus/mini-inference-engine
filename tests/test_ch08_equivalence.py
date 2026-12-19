"""ch08 selective batching 동등성 시험."""

import torch

from mie.config import ModelConfig
from mie.engine.engine import Engine
from mie.engine.request import FINISHED, Request
from mie.model.transformer import Transformer
from sim.kv_cache import kv_bytes


def tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=64, qk_norm=True, attention_bias=False,
    )


def tiny_model(seed: int = 0) -> Transformer:
    cfg = tiny_cfg()
    g = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32) * 0.2

    embed = rand(cfg.vocab_size, cfg.hidden_size)
    weights = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": embed,
    }
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        weights[p + "input_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[p + "post_attention_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[p + "self_attn.q_proj.weight"] = rand(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "self_attn.k_proj.weight"] = rand(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "self_attn.v_proj.weight"] = rand(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "self_attn.o_proj.weight"] = rand(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim)
        weights[p + "self_attn.q_norm.weight"] = torch.ones(cfg.head_dim)
        weights[p + "self_attn.k_norm.weight"] = torch.ones(cfg.head_dim)
        weights[p + "mlp.gate_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        weights[p + "mlp.up_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        weights[p + "mlp.down_proj.weight"] = rand(cfg.hidden_size, cfg.intermediate_size)
    return Transformer(cfg, weights).eval()


def _full_logits(model, ids):
    with torch.no_grad():
        return model(torch.tensor([ids], dtype=torch.long))[0]


def test_mixed_iteration_logits_match_standalone_and_causal():
    model = tiny_model()
    engine = Engine(model)

    running = Request(10, 0.0, [4, 5, 6], output_len=4)
    engine.step([running])  # prefill + 첫 토큰. 이제 decode 상태다.
    engine.step([running])  # 두 번째 decode. generated[-1]과 generated[0]을 가른다.
    assert len(running.generated) == 2

    new_long = Request(1, 0.0, [1, 2, 3, 4, 5], output_len=2)
    new_short = Request(2, 0.0, [7, 8], output_len=2)

    mixed = engine.step_logits([new_long, new_short, running])

    assert mixed[new_long.id].shape == (5, model.cfg.vocab_size)
    assert mixed[new_short.id].shape == (2, model.cfg.vocab_size)
    assert mixed[running.id].shape == (1, model.cfg.vocab_size)

    full_long = _full_logits(model, new_long.prompt_ids)
    full_short = _full_logits(model, new_short.prompt_ids)
    full_running = _full_logits(model, running.prompt_ids + running.generated)

    torch.testing.assert_close(mixed[new_long.id], full_long, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mixed[new_short.id], full_short, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mixed[running.id][-1], full_running[-1], atol=1e-4, rtol=1e-4)

    # 요청 안 causal mask: 첫 위치 로짓은 첫 토큰만 넣은 단독 실행과 같아야 한다.
    first_only = _full_logits(model, [new_long.prompt_ids[0]])
    torch.testing.assert_close(mixed[new_long.id][0], first_only[0], atol=1e-4, rtol=1e-4)
    first_short = _full_logits(model, [new_short.prompt_ids[0]])
    torch.testing.assert_close(mixed[new_short.id][0], first_short[0], atol=1e-4, rtol=1e-4)


def test_greedy_token_matches_model_argmax():
    model = tiny_model()
    req = Request(0, 0.0, [3, 1, 4], output_len=1)
    with torch.no_grad():
        direct = int(torch.argmax(_full_logits(model, req.prompt_ids)[-1]).item())
    engine = Engine(model)
    chosen = engine.step([req])
    assert req.status == FINISHED
    assert chosen == {0: direct}
    assert req.generated == [direct]


def test_multi_step_decode_greedy_matches_full_model():
    model = tiny_model()
    req = Request(0, 0.0, [1, 2, 3], output_len=5)
    engine = Engine(model)
    engine.step([req])
    while req.status != FINISHED:
        with torch.no_grad():
            direct = int(torch.argmax(
                _full_logits(model, req.prompt_ids + req.generated)[-1]
            ).item())
        chosen = engine.step([req])
        assert chosen[req.id] == direct, (req.generated, direct)
    assert len(req.generated) == 5
    assert req.status == FINISHED
    assert not engine.caches


def test_greedy_batched_matches_standalone():
    model = tiny_model()
    reqs = [
        Request(0, 0.0, [1, 2], output_len=4),
        Request(1, 0.0, [3, 4, 5, 6], output_len=3),
        Request(2, 0.0, [7], output_len=2),
    ]
    engine = Engine(model)
    active = list(reqs)
    for step in range(8):
        batch = [r for r in active if r.status != FINISHED]
        if not batch:
            break
        engine.step(batch)
        if step == 0:
            # Orca §4.2: 요청별 캐시를 프롬프트+최대 출력 길이로 예약한다.
            for r in reqs:
                reserve = len(r.prompt_ids) + r.output_len
                expected = kv_bytes(
                    layers=model.cfg.num_hidden_layers,
                    kv_heads=model.cfg.num_key_value_heads,
                    head_dim=model.cfg.head_dim,
                    seq=reserve, batch=1, dtype="fp32",
                )
                assert engine.caches[r.id].allocated_bytes == expected, r.id
    assert all(r.status == FINISHED for r in reqs)
    assert not engine.caches, "완료한 요청의 캐시가 남아 있다"

    for r in reqs:
        solo_engine = Engine(model)
        solo = Request(r.id, 0.0, list(r.prompt_ids), r.output_len)
        for _ in range(r.output_len):
            solo_engine.step([solo])
        assert solo.generated == r.generated, r.id
        assert solo.status == FINISHED
        assert not solo_engine.caches
