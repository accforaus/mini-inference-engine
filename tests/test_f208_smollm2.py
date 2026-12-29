"""F208 real-model equivalence for the four ch10 execution conditions."""

import time

import mie.cli as cli
from mie.engine.paged_serve import serve_offline


_load_engine_and_tokenizer = cli._load_engine_and_tokenizer


def test_smollm2_135m_output_tokens_match_all_core_conditions():
    model, cfg, _tokenizer = _load_engine_and_tokenizer(
        "smollm2-135m", "fp32", "cpu",
    )
    rows = [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1, 2, 3, 4, 5, 6], "output_len": 2},
        {"id": 1, "arrival": 0.0, "prompt_ids": [1, 2, 3, 4, 7, 8], "output_len": 2},
    ]
    conditions = [
        {"prefix_cache": False, "token_budget": None},
        {"prefix_cache": False, "token_budget": 2},
        {"prefix_cache": True, "token_budget": None},
        {"prefix_cache": True, "token_budget": 2},
    ]

    started = time.perf_counter()
    outputs = []
    results = []
    for condition in conditions:
        current = serve_offline(
            model, cfg, rows, round_robin=True, block_size=2, num_blocks=64,
            dtype=model.dtype, device="cpu", **condition,
        )
        results.append(current)
        outputs.append([row.output_ids for row in current])
    elapsed = time.perf_counter() - started

    assert elapsed < 60.0
    assert outputs[1:] == outputs[:-1]
    assert all(len(tokens) == 2 for tokens in outputs[0])
    assert results[-1][0].hit_blocks == 0
    assert results[-1][1].hit_blocks > 0
