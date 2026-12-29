"""ch12 flags record generation and mutation-sensitive contract tests."""

import json

import pytest


def test_flag_interpretation_covers_all_axes_and_asymmetric_combinations():
    from bench.run_ch12_flags import config_for_combo, flag_combinations

    combinations = flag_combinations()
    assert len(combinations) == 32
    assert len({combo for combo, _flags in combinations}) == 32

    asymmetric = "kv_cache=1-continuous=0-paged=1-prefix_cache=0-chunked_prefill=1"
    assert config_for_combo(asymmetric) == {
        "kv_cache": True,
        "continuous": False,
        "paged": True,
        "prefix_cache": False,
        "chunked_prefill": True,
    }
    assert config_for_combo(combinations[0][0]) == {
        "kv_cache": False,
        "continuous": False,
        "paged": False,
        "prefix_cache": False,
        "chunked_prefill": False,
    }
    assert config_for_combo(combinations[-1][0]) == {
        "kv_cache": True,
        "continuous": True,
        "paged": True,
        "prefix_cache": True,
        "chunked_prefill": True,
    }


def _tiny_model():
    import torch
    from mie.config import ModelConfig
    from mie.model.transformer import Transformer

    cfg = ModelConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=64, qk_norm=False, attention_bias=False,
    )
    generator = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float32) * 0.2

    embed = rand(cfg.vocab_size, cfg.hidden_size)
    weights = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": embed,
        "model.layers.0.input_layernorm.weight": torch.ones(cfg.hidden_size),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(cfg.hidden_size),
        "model.layers.0.self_attn.q_proj.weight": rand(16, 16),
        "model.layers.0.self_attn.k_proj.weight": rand(8, 16),
        "model.layers.0.self_attn.v_proj.weight": rand(8, 16),
        "model.layers.0.self_attn.o_proj.weight": rand(16, 16),
        "model.layers.0.mlp.gate_proj.weight": rand(32, 16),
        "model.layers.0.mlp.up_proj.weight": rand(32, 16),
        "model.layers.0.mlp.down_proj.weight": rand(16, 32),
    }
    return Transformer(cfg, weights).eval()


def _compare_with_prefix_hit_records(hit_tokens, *, include_hit_records=True):
    from bench.run_ch12_flags import compare_flag_combinations

    def fake_direct(_model, _prompt_ids, output_len):
        return [1] * output_len

    def fake_replay(_model, requests, _scheduler, **kwargs):
        for request in requests:
            request.generated.extend([1] * request.output_len)
        prefix = kwargs.get("prefix_cache")
        budget = kwargs.get("token_budget")
        prompt_tokens = sum(len(request.prompt_ids) for request in requests)
        result = {
            "requests": [],
            "summary": {
                "prefix_hit_rate": (
                    sum(hit_tokens.values()) / prompt_tokens if prefix else None
                ),
                "prefill_chunks": (
                    (1 if prefix else 3) if budget is not None else None
                ),
            },
        }
        if include_hit_records and prefix:
            result["prefix_hit_tokens_by_request"] = dict(hit_tokens)
        return result

    return compare_flag_combinations(
        object(), list(range(1, 11)), 4,
        direct_greedy_fn=fake_direct, replay_fn=fake_replay,
        block_size=4, token_budget=4,
    )


def test_flag_record_comparison_runs_two_requests_on_replay_and_reports_columns():
    from bench.run_ch12_flags import COLUMNS, compare_flag_combinations, config_for_combo

    rows = compare_flag_combinations(_tiny_model(), list(range(1, 11)), 4)

    assert COLUMNS == [
        "combo", "match", "tokens", "prefix_hit_tokens", "prefill_chunks", "effective",
    ]
    assert len(rows) == 32
    assert all(row["match"] == 1 for row in rows)
    assert {row["tokens"] for row in rows} == {8}
    for row in rows:
        assert isinstance(row["effective"], str)
        flags = config_for_combo(row["combo"])
        hit = flags["kv_cache"] and flags["prefix_cache"]
        if hit:
            assert row["prefix_hit_tokens"] > 0, row["combo"]
        else:
            assert row["prefix_hit_tokens"] == 0, row["combo"]
        chunked = flags["kv_cache"] and flags["chunked_prefill"]
        if chunked:
            assert row["prefill_chunks"] > 2, row["combo"]
        else:
            assert row["prefill_chunks"] == 0, row["combo"]


def test_flag_record_comparison_uses_shared_prefix_time_gap_block4_budget4():
    from bench.run_ch12_flags import compare_flag_combinations

    calls = []

    def fake_direct(_model, _prompt_ids, output_len):
        return [1] * output_len

    def fake_replay(_model, requests, scheduler, **kwargs):
        calls.append((list(requests), scheduler, kwargs))
        for request in requests:
            request.generated.extend([1] * request.output_len)
        hit = kwargs.get("prefix_cache")
        return {
            "requests": [],
            "summary": {
                "prefix_hit_rate": 0.5 if hit else None,
                "prefill_chunks": 3 if kwargs.get("token_budget") is not None else None,
            },
        }

    prompt_ids = list(range(1, 11))
    rows = compare_flag_combinations(
        object(), prompt_ids, 4,
        direct_greedy_fn=fake_direct, replay_fn=fake_replay,
    )

    assert len(calls) == 32
    assert all(row["match"] == 1 for row in rows)
    first_requests, first_scheduler, first_kwargs = calls[0]
    assert len(first_requests) == 2
    assert list(first_requests[0].prompt_ids) == prompt_ids[:8]
    assert list(first_requests[1].prompt_ids) == prompt_ids
    assert first_requests[0].arrival < first_requests[1].arrival
    assert first_kwargs["step_cost_ns"] == 1_000_000
    assert first_kwargs["block_size"] == 4
    assert first_kwargs["num_blocks"] == 64
    assert first_kwargs["kv"] == "none"
    assert first_kwargs["token_budget"] is None
    assert type(first_scheduler).__name__ == "StaticScheduler"
    assert first_scheduler.block_size == 4

    last_requests, last_scheduler, last_kwargs = calls[-1]
    assert last_kwargs["kv"] == "paged"
    assert last_kwargs["prefix_cache"] is True
    assert last_kwargs["token_budget"] == 4
    assert last_kwargs["block_size"] == 4
    assert type(last_scheduler).__name__ == "ContinuousScheduler"
    assert last_scheduler.max_batch == 2
    assert len(last_requests) == 2

    first_effective = json.loads(rows[0]["effective"])
    assert first_effective["kv"] == "none"
    assert first_effective["scheduler"] == "StaticScheduler"
    assert first_effective["scheduler_kv"] == "contiguous"
    assert first_effective["prefix_cache"] is False
    assert first_effective["token_budget"] is None
    last_effective = json.loads(rows[-1]["effective"])
    assert last_effective["kv"] == "paged"
    assert last_effective["scheduler"] == "ContinuousScheduler"
    assert last_effective["scheduler_kv"] == "paged"
    assert last_effective["max_batch"] == 2
    assert last_effective["prefix_cache"] is True
    assert last_effective["token_budget"] == 4


def test_flag_record_comparison_fails_when_a_hit_combination_has_zero_hits():
    from bench.run_ch12_flags import compare_flag_combinations

    def fake_direct(_model, _prompt_ids, output_len):
        return [1] * output_len

    def fake_replay(_model, requests, _scheduler, **kwargs):
        for request in requests:
            request.generated.extend([1] * request.output_len)
        return {
            "requests": [],
            "summary": {
                "prefix_hit_rate": 0.0 if kwargs.get("prefix_cache") else None,
                "prefill_chunks": 3 if kwargs.get("token_budget") is not None else None,
            },
        }

    with pytest.raises(RuntimeError):
        compare_flag_combinations(
            object(), list(range(1, 11)), 4,
            direct_greedy_fn=fake_direct, replay_fn=fake_replay,
        )


def test_flag_record_comparison_rejects_chunked_prefill_without_splitting():
    from bench.run_ch12_flags import compare_flag_combinations

    def fake_direct(_model, _prompt_ids, output_len):
        return [1] * output_len

    def fake_replay(_model, requests, _scheduler, **kwargs):
        for request in requests:
            request.generated.extend([1] * request.output_len)
        return {
            "requests": [],
            "summary": {
                "prefix_hit_rate": 0.5 if kwargs.get("prefix_cache") else None,
                "prefill_chunks": 2 if kwargs.get("token_budget") is not None else None,
            },
        }

    with pytest.raises(RuntimeError, match="prefill_chunks"):
        compare_flag_combinations(
            object(), list(range(1, 11)), 4,
            direct_greedy_fn=fake_direct, replay_fn=fake_replay,
        )


def test_flag_record_comparison_prefix_hit_exception_requires_no_remaining_split():
    from bench.run_ch12_flags import compare_flag_combinations

    def fake_direct(_model, _prompt_ids, output_len):
        return [1] * output_len

    def run_with_hit_rate(hit_rate):
        hit_tokens = {0: 8, 1: 10} if hit_rate == 1.0 else {0: 4, 1: 5}

        def fake_replay(_model, requests, _scheduler, **kwargs):
            for request in requests:
                request.generated.extend([1] * request.output_len)
            budget = kwargs.get("token_budget")
            prefix = kwargs.get("prefix_cache")
            result = {
                "requests": [],
                "summary": {
                    "prefix_hit_rate": hit_rate if prefix else None,
                    "prefill_chunks": (
                        (2 if prefix else 3) if budget is not None else None
                    ),
                },
            }
            if prefix:
                result["prefix_hit_tokens_by_request"] = dict(hit_tokens)
            return result

        return compare_flag_combinations(
            object(), list(range(1, 11)), 4,
            direct_greedy_fn=fake_direct, replay_fn=fake_replay,
        )

    rows = run_with_hit_rate(1.0)
    row = next(row for row in rows if row["combo"].endswith("chunked_prefill=1")
               and "kv_cache=1" in row["combo"] and "prefix_cache=1" in row["combo"])
    assert row["prefix_hit_tokens"] == 18
    assert row["prefill_chunks"] == 2

    with pytest.raises(RuntimeError, match="prefill_chunks"):
        run_with_hit_rate(0.5)


def test_flag_prefix_exception_checks_each_request_remaining_tokens():
    with pytest.raises(RuntimeError, match="prefill_chunks"):
        _compare_with_prefix_hit_records({0: 8, 1: 4})


def test_flag_prefix_exception_requires_complete_request_hit_records():
    with pytest.raises(RuntimeError, match="prefill_chunks"):
        _compare_with_prefix_hit_records(
            {0: 8, 1: 4}, include_hit_records=False,
        )


def test_flag_prefix_exception_allows_each_request_within_budget():
    rows = _compare_with_prefix_hit_records({0: 4, 1: 8})

    assert len(rows) == 32
    assert rows[-1]["prefill_chunks"] == 1
    assert rows[-1]["prefix_hit_tokens"] == 12


def test_flag_record_table_has_exactly_the_record_columns():
    from bench.run_ch12_flags import flag_table

    table = flag_table([
        {"combo": "kv_cache=0-continuous=0-paged=0-prefix_cache=0-chunked_prefill=0",
         "match": 1, "tokens": 8, "prefix_hit_tokens": 0, "prefill_chunks": 0,
         "effective": '{"kv":"none"}'},
    ], meta={"threads": 4})

    assert [column["name"] for column in table["columns"]] == [
        "combo", "match", "tokens", "prefix_hit_tokens", "prefill_chunks", "effective",
    ]
    assert table["rows"] == [[
        "kv_cache=0-continuous=0-paged=0-prefix_cache=0-chunked_prefill=0",
        1, 8, 0, 0, '{"kv":"none"}',
    ]]
    assert table["meta"] == {"threads": 4}
    json.dumps(table, allow_nan=False)


def test_flags_script_rejects_invalid_generation_length_before_loading_model():
    from bench import run_ch12_flags

    with pytest.raises(SystemExit) as exc_info:
        run_ch12_flags.main(["--max-new-tokens", "0"])

    assert exc_info.value.code == 2
