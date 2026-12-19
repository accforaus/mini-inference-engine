"""ch05 지표와 단계 비용의 계산 규칙을 고정한다."""

import math
from types import SimpleNamespace

import pytest

from bench.metrics import (
    batch_throughput,
    e2e,
    e2e_from_timestamps,
    e2e_ms,
    itl,
    itl_ms,
    itl_samples,
    throughput,
    tokens_per_second,
    ttft,
    ttft_ms,
    tpot,
    tpot_ms,
)
from mie.cost.phases import decode_step_cost, prefill_cost


def tiny_cfg():
    # model_forward_flops가 쓰는 이름과 weight_bytes가 쓰는 이름을 모두 가진다.
    return SimpleNamespace(
        n_layers=2,
        num_hidden_layers=2,
        hidden_size=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        intermediate_size=32,
        vocab_size=64,
        tie_word_embeddings=True,
        attention_bias=False,
        qk_norm=False,
    )


def test_fixed_timestamp_metrics_use_first_token_and_output_len():
    # 도착 100 ns, 첫 토큰 140 ns, 마지막 토큰 260 ns, 출력 4 토큰.
    assert ttft(100, 140) == 40
    assert tpot(140, 260, 4) == 40
    assert itl_samples([140, 180, 220, 260]) == [40, 40, 40]
    assert itl([140, 180, 220, 260]) == 40
    assert e2e(40, 40, 4) == 160
    assert e2e_from_timestamps(100, 260) == 160
    assert throughput(8, 2.0) == 4.0
    assert batch_throughput(2, 4, 2.0) == 4.0
    assert tokens_per_second(8, 2.0) == 4.0


def test_metric_millisecond_wrappers_convert_ns_once():
    # 100_000_000 ns = 100 ms이므로 40_000_000 ns 차이는 40 ms다.
    assert ttft_ms(100_000_000, 140_000_000) == pytest.approx(40.0)
    assert tpot_ms(140_000_000, 260_000_000, 4) == pytest.approx(40.0)
    assert itl_ms([140_000_000, 180_000_000, 220_000_000]) == pytest.approx(40.0)


def test_e2e_millisecond_adapter_accepts_nanosecond_components():
    assert e2e_ms(100_000_000, 40_000_000, 4) == pytest.approx(220.0)


def test_metric_boundaries_are_explicit():
    assert tpot(10, 10, 1) == 0
    assert itl([10]) == 0
    assert itl_samples([10]) == []
    with pytest.raises(ValueError):
        itl_samples([])
    with pytest.raises(ValueError):
        tpot(10, 9, 2)
    with pytest.raises(ValueError):
        throughput(1, 0)


def test_prefill_cost_counts_causal_attention_and_all_lm_head_positions():
    cfg = tiny_cfg()
    result = prefill_cost(cfg, prompt_len=3, batch=2, dtype="bf16")
    base_2n = 2 * (
        cfg.n_layers
        * (
            cfg.hidden_size * cfg.num_attention_heads * cfg.head_dim
            + 2 * cfg.hidden_size * cfg.num_key_value_heads * cfg.head_dim
            + cfg.num_attention_heads * cfg.head_dim * cfg.hidden_size
            + 3 * cfg.hidden_size * cfg.intermediate_size
        )
    )
    # causal pairs = S(S+1)/2; QK와 AV는 각각 2·H·d FLOPs를 쓴다.
    attention = 2 * cfg.n_layers * cfg.num_attention_heads * cfg.head_dim * 3 * 4
    assert result["2N"] == 2 * 3 * base_2n
    assert result["lm_head"] == 2 * 3 * (2 * cfg.hidden_size * cfg.vocab_size)
    assert result["attention"] == 2 * attention
    assert result["flops"] == result["2N"] + result["lm_head"] + result["attention"]
    assert result["bytes"] == result["weight_bytes"] + result["kv_bytes"]
    assert result["intensity"] == pytest.approx(result["flops"] / result["bytes"])


def test_prefill_cost_can_count_only_last_lm_head():
    all_positions = prefill_cost(tiny_cfg(), prompt_len=3, dtype="bf16", lm_head="all")
    last = prefill_cost(tiny_cfg(), prompt_len=3, dtype="bf16", lm_head="last")
    one = 2 * tiny_cfg().hidden_size * tiny_cfg().vocab_size
    assert last["lm_head"] == one
    assert all_positions["lm_head"] == 3 * one
    assert last["flops"] == all_positions["flops"] - 2 * one


def test_decode_step_cost_scales_flops_but_reads_weights_once_per_batch():
    cfg = tiny_cfg()
    one = decode_step_cost(cfg, n_ctx=5, batch=1, dtype="bf16")
    eight = decode_step_cost(cfg, n_ctx=5, batch=8, dtype="bf16")
    assert eight["flops"] == 8 * one["flops"]
    assert eight["weight_bytes"] == one["weight_bytes"]
    assert eight["kv_bytes"] == 8 * one["kv_bytes"]
    assert eight["bytes"] == eight["weight_bytes"] + eight["kv_bytes"]
    assert eight["intensity"] == pytest.approx(eight["flops"] / eight["bytes"])
    assert eight["intensity"] > one["intensity"]


def test_phase_cost_rejects_empty_or_invalid_dimensions():
    with pytest.raises(ValueError):
        prefill_cost(tiny_cfg(), prompt_len=0)
    with pytest.raises(ValueError):
        decode_step_cost(tiny_cfg(), n_ctx=0)
    with pytest.raises(ValueError):
        prefill_cost(tiny_cfg(), prompt_len=2, batch=0)
    with pytest.raises(ValueError):
        prefill_cost(tiny_cfg(), prompt_len=2, lm_head="middle")
