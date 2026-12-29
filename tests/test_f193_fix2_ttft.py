"""F193 fix2 ch10 TTFT breakdown and decode-budget contracts."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import bench.run_ch10_chunked as runner
import mie.engine.paged_serve as paged


BREAKDOWN_COLUMNS = [
    "wait_long_p50_s",
    "wait_long_p95_s",
    "prefill_long_p50_s",
    "prefill_long_p95_s",
]


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class _Model:
    def __init__(self, clock):
        self.cfg = SimpleNamespace(
            num_hidden_layers=1, num_key_value_heads=1, head_dim=1,
        )
        self.dtype = torch.float32
        self.clock = clock

    def __call__(self, ids, *, cache, start_pos=0):
        tokens = [int(token) for token in ids[0].tolist()]
        cache._len = start_pos + len(tokens)
        self.clock.advance(0.5 * len(tokens))
        logits = torch.zeros((1, len(tokens), 16), dtype=torch.float32)
        logits[0, :, 1] = 1.0
        return logits


def _args(**overrides):
    values = {
        "model": "unused", "dtype": "fp32", "device": "cpu", "threads": 2,
        "budgets": "512", "token_budget": None, "table_out": None,
        "trace": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _metrics_dict():
    return {
        "ttft_long_p50_s": 5.0,
        "ttft_long_p95_s": 9.0,
        "itl_p95_s": 0.5,
        "wait_long_p50_s": 2.0,
        "wait_long_p95_s": 4.0,
        "prefill_long_p50_s": 3.0,
        "prefill_long_p95_s": 5.0,
        "prefill_tokens_between_p50": 6,
        "prefill_tokens_between_p95": 7,
        "prefill_tokens_between_max": 8,
        "n_long": 2,
        "n_itl": 4,
    }


def test_round_robin_result_separates_wait_and_prefill():
    clock = _Clock()
    model = _Model(clock)
    rows = [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1], "output_len": 2},
        {"id": 1, "arrival": 0.0, "prompt_ids": [2, 3], "output_len": 2, "long": True},
    ]
    events = []

    results = paged.serve_offline(
        model, model.cfg, rows, round_robin=True, token_budget=1,
        clock=clock, diagnostic=events.append, dtype=torch.float32,
        block_size=4, num_blocks=64,
    )

    by_id = {event["id"]: event for event in events}
    for result in results:
        event = by_id[result.id]
        assert result.wait_s == pytest.approx(event["wait_s"])
        assert result.prefill_s == pytest.approx(event["prefill_s"])
        assert result.ttft_s == pytest.approx(result.wait_s + result.prefill_s)
    long_result = next(result for result in results if result.long)
    assert long_result.wait_s > 0.0
    assert long_result.prefill_s > 0.0


def test_metrics_summarize_long_wait_and_prefill():
    results = [
        SimpleNamespace(
            long=True, ttft_s=5.0, itl_s=[0.1], wait_s=2.0, prefill_s=3.0,
            prefill_tokens_between=[1],
        ),
        SimpleNamespace(
            long=True, ttft_s=9.0, itl_s=[0.2], wait_s=4.0, prefill_s=5.0,
            prefill_tokens_between=[2],
        ),
        SimpleNamespace(
            long=False, ttft_s=1.0, itl_s=[0.3, 0.4], wait_s=0.0, prefill_s=1.0,
            prefill_tokens_between=[3, 4],
        ),
    ]

    metrics = runner._metrics(results)

    assert metrics["wait_long_p50_s"] == 2.0
    assert metrics["wait_long_p95_s"] == 4.0
    assert metrics["prefill_long_p50_s"] == 3.0
    assert metrics["prefill_long_p95_s"] == 5.0


def test_ttft_table_and_rows_include_breakdown_before_itl(monkeypatch):
    monkeypatch.setattr(runner, "_load_model", lambda args: (object(), object(), "fp32"))
    monkeypatch.setattr(runner, "_long_trace", lambda *args, **kwargs: {"rows": []})
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {})
    monkeypatch.setattr(runner, "_compare_rows", lambda *args, **kwargs: [])

    table = runner._ttft_long_compare(_args())

    assert [column["name"] for column in table["columns"]] == [
        "token_budget", "ttft_long_p50_s", "ttft_long_p95_s",
        *BREAKDOWN_COLUMNS, "itl_p95_other_s",
        "prefill_tokens_between_p50", "prefill_tokens_between_p95",
        "prefill_tokens_between_max", "n_long", "n_itl",
    ]


def test_compare_rows_insert_breakdown_values(monkeypatch):
    monkeypatch.setattr(paged, "serve_offline", lambda *args, **kwargs: [])
    monkeypatch.setattr(runner, "_metrics", lambda results: _metrics_dict())

    rows = runner._compare_rows(
        object(), object(), object(), {"rows": []}, _args(),
        config_column="token_budget", flag_column="token_budget",
        include_ttft_breakdown=True,
    )

    assert rows == [
        ["unlimited", 5.0, 9.0, 2.0, 4.0, 3.0, 5.0, 0.5, 6, 7, 8],
        ["512", 5.0, 9.0, 2.0, 4.0, 3.0, 5.0, 0.5, 6, 7, 8],
    ]


def test_budget_64_never_schedules_more_than_64_decodes(monkeypatch):
    clock = _Clock()
    model = _Model(clock)
    rows = [
        {"id": index, "arrival": 0.0, "prompt_ids": [index + 1], "output_len": 2}
        for index in range(70)
    ]
    observations = []
    original_policy_actions = paged._policy_actions

    def recording_policy_actions(order, states, token_budget):
        actions = original_policy_actions(order, states, token_budget)
        observations.append({
            "active": len(order),
            "decode_state": sum(
                states[rid].phase == "decode" for rid in order
            ),
            "selected_decode": sum(n == 0 for _, n in actions),
        })
        return actions

    monkeypatch.setattr(paged, "_policy_actions", recording_policy_actions)
    paged.serve_offline(
        model, model.cfg, rows, round_robin=True, token_budget=64,
        clock=clock, dtype=torch.float32, block_size=16, num_blocks=128,
    )

    assert observations
    assert max(item["selected_decode"] for item in observations) == 64
    assert max(item["decode_state"] for item in observations) <= 64
    assert max(item["active"] for item in observations) == 70
