"""F193 T6: ch10 comparison uses one round-robin serving path."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import bench.run_ch10_chunked as runner
import mie.engine.paged_serve as paged
from mie.engine.paged_serve import serve_offline
from mie.kv.block_allocator import NoFreeBlocksError


class _Clock:
    def __init__(self, now=0.0):
        self.now = now
        self.reads = 0

    def __call__(self):
        self.reads += 1
        return self.now

    def advance(self, seconds):
        self.now += seconds


class _Model:
    def __init__(self, clock=None, step=0.0):
        self.cfg = SimpleNamespace(
            num_hidden_layers=1, num_key_value_heads=1, head_dim=1,
        )
        self.dtype = torch.float32
        self.clock = clock
        self.step = step
        self.calls = []

    def __call__(self, ids, *, cache, start_pos=0):
        tokens = [int(token) for token in ids[0].tolist()]
        now = self.clock() if self.clock is not None else None
        self.calls.append((tokens, start_pos, now))
        cache._len = start_pos + len(tokens)
        if self.clock is not None and self.step:
            self.clock.advance(self.step)
        logits = torch.zeros((1, len(tokens), 16), dtype=torch.float32)
        logits[0, :, 1] = 1.0
        return logits


def _rows():
    return [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1, 2, 3, 4], "output_len": 1},
    ]


def _serve(model, rows, budget, clock):
    return serve_offline(
        model, model.cfg, rows, round_robin=True, token_budget=budget,
        clock=clock, dtype=torch.float32, block_size=4, num_blocks=64,
    )


def test_round_robin_baseline_prefills_whole_prompt_and_budget_chunks_it():
    baseline_clock = _Clock()
    baseline_model = _Model(baseline_clock)
    baseline = _serve(baseline_model, _rows(), None, baseline_clock)

    assert [call[0] for call in baseline_model.calls] == [[1, 2, 3, 4]]
    assert baseline[0].output_ids == [1]

    budget_clock = _Clock()
    budget_model = _Model(budget_clock)
    budgeted = _serve(budget_model, _rows(), 2, budget_clock)

    assert [len(call[0]) for call in budget_model.calls] == [2, 2]
    assert [result.output_ids for result in budgeted] == [
        result.output_ids for result in baseline
    ]


def test_round_robin_budgets_keep_output_and_admission_order():
    rows = [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1, 2, 3], "output_len": 2},
        {"id": 1, "arrival": 0.0, "prompt_ids": [4, 5], "output_len": 2},
    ]
    outputs = []
    first_calls = []
    for budget in (None, 2, 1):
        clock = _Clock()
        model = _Model(clock)
        results = _serve(model, rows, budget, clock)
        outputs.append([result.output_ids for result in results])
        first_calls.append([
            next(call[0] for call in model.calls if call[0][0] == prompt[0])
            for prompt in ([1, 2, 3], [4, 5])
        ])

    assert outputs[1:] == outputs[:-1]
    assert first_calls == [
        [[1, 2, 3], [4, 5]],
        [[1, 2], [4]],
        [[1], [4]],
    ]


def test_round_robin_waits_for_arrival_and_starts_ttft_at_arrival():
    clock = _Clock()
    model = _Model(clock, step=1.0)
    rows = [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1, 2], "output_len": 1},
        {"id": 1, "arrival": 3.0, "prompt_ids": [3], "output_len": 1},
    ]

    results = _serve(model, rows, None, clock)

    assert [call[2] for call in model.calls] == [0.0, 3.0]
    assert [result.ttft_s for result in results] == [1.0, 1.0]


def test_legacy_budget_validation_is_unchanged():
    model = _Model()
    with pytest.raises(ValueError):
        serve_offline(model, model.cfg, _rows(), chunked_prefill=True)
    with pytest.raises(ValueError):
        serve_offline(model, model.cfg, _rows(), token_budget=2)


def test_compare_rows_uses_round_robin_for_baseline_and_all_budgets(monkeypatch):
    calls = []

    def fake_serve(*args, **kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr(paged, "serve_offline", fake_serve)
    monkeypatch.setattr(
        runner, "_metrics",
        lambda results: {
            "ttft_long_p50_s": 1.0, "ttft_long_p95_s": 2.0, "itl_p95_s": 3.0,
            "prefill_tokens_between_p50": 4, "prefill_tokens_between_p95": 5,
            "prefill_tokens_between_max": 6,
        },
    )
    args = SimpleNamespace(token_budget=256, budgets="512,256,64", device="cpu")

    rows = runner._compare_rows(
        object(), object(), object(), object(), args,
        config_column="token_budget", flag_column="token_budget",
    )

    assert [call["token_budget"] for call in calls] == [None, 512, 256, 64]
    assert all(call["round_robin"] is True for call in calls)
    assert [row[0] for row in rows] == ["unlimited", "512", "256", "64"]


def test_budget_sweep_uses_round_robin_for_every_budget(monkeypatch):
    calls = []

    def fake_serve(*args, **kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr(paged, "serve_offline", fake_serve)
    monkeypatch.setattr(runner, "_load_model", lambda args: (object(), object(), "fp32"))
    monkeypatch.setattr(runner, "_long_trace", lambda *args, **kwargs: object())
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {})
    monkeypatch.setattr(runner, "_metrics", lambda results: {
        "itl_p95_s": 3.0, "prefill_tokens_between_p50": 4,
        "prefill_tokens_between_p95": 5, "prefill_tokens_between_max": 6,
        "n_long": 30, "n_itl": 4,
    })
    args = SimpleNamespace(
        model="unused", dtype="fp32", device="cpu", threads=2,
        budgets="512,256,64", table_out=None,
    )

    table = runner._itl_budget_sweep(args)
    assert [call["token_budget"] for call in calls] == [512, 256, 64]
    assert all(call["round_robin"] is True for call in calls)
    assert [row[0] for row in table["rows"]] == [512, 256, 64]


def test_round_robin_diagnostic_separates_wait_prefill_and_ttft():
    clock = _Clock()
    model = _Model(clock, step=1.0)
    rows = [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1, 2, 3], "output_len": 1},
        {"id": 1, "arrival": 0.0, "prompt_ids": [4, 5], "output_len": 1},
    ]
    events = []

    results = serve_offline(
        model, model.cfg, rows, round_robin=True, token_budget=1,
        clock=clock, diagnostic=events.append, dtype=torch.float32,
        block_size=4, num_blocks=64,
    )

    assert len(events) == 2
    by_id = {event["id"]: event for event in events}
    assert any(event["wait_s"] > 0 for event in events)
    for result in results:
        event = by_id[result.id]
        assert event["status"] == "complete"
        assert event["wait_s"] == pytest.approx(event["start"] - event["arrival"])
        assert event["prefill_s"] == pytest.approx(
            event["first_token"] - event["start"]
        )
        assert result.ttft_s == pytest.approx(
            event["first_token"] - event["arrival"]
        )
        assert result.ttft_s == pytest.approx(event["wait_s"] + event["prefill_s"])


def test_round_robin_diagnostic_marks_arrival_without_prefill_incomplete():
    clock = _Clock()
    model = _Model(clock)
    rows = [
        {"id": 7, "arrival": 0.0, "prompt_ids": [1] * 32, "output_len": 1},
    ]
    events = []

    with pytest.raises(NoFreeBlocksError):
        serve_offline(
            model, model.cfg, rows, round_robin=True, token_budget=None,
            clock=clock, diagnostic=events.append, dtype=torch.float32,
            block_size=4, num_blocks=1,
        )

    assert len(events) == 1
    event = events[0]
    assert event["id"] == 7
    assert event["status"] == "incomplete"
    assert event["arrival"] == 0.0
    assert event["start"] is None
    assert event["first_token"] is None
    assert event["wait_s"] is None
    assert event["prefill_s"] is None


def test_round_robin_diagnostic_marks_started_prefill_incomplete():
    class FailingModel(_Model):
        def __call__(self, ids, *, cache, start_pos=0):
            raise RuntimeError("injected prefill failure")

    clock = _Clock()
    model = FailingModel(clock)
    rows = [
        {"id": 8, "arrival": 0.0, "prompt_ids": [1, 2], "output_len": 1},
    ]
    events = []

    with pytest.raises(RuntimeError, match="injected"):
        serve_offline(
            model, model.cfg, rows, round_robin=True, token_budget=None,
            clock=clock, diagnostic=events.append, dtype=torch.float32,
            block_size=4, num_blocks=64,
        )

    assert len(events) == 1
    event = events[0]
    assert event["status"] == "incomplete"
    assert event["arrival"] == 0.0
    assert event["start"] == 0.0
    assert event["wait_s"] == 0.0
    assert event["first_token"] is None
    assert event["prefill_s"] is None


def test_round_robin_diagnostic_wait_uses_arrival_with_nonzero_origin():
    origin = 100.0
    arrival_offset = 5.0
    clock = _Clock(now=origin)
    model = _Model(clock, step=1.0)
    rows = [
        {"id": 11, "arrival": arrival_offset, "prompt_ids": [1, 2], "output_len": 1},
    ]
    events = []

    results = serve_offline(
        model, model.cfg, rows, round_robin=True, token_budget=None,
        clock=clock, diagnostic=events.append, dtype=torch.float32,
        block_size=4, num_blocks=64,
    )

    assert len(events) == 1
    event = events[0]
    result = results[0]
    assert event["arrival"] == pytest.approx(origin + arrival_offset)
    assert event["start"] == pytest.approx(origin + arrival_offset)
    assert event["wait_s"] == pytest.approx(event["start"] - event["arrival"])
    assert event["wait_s"] == pytest.approx(0.0)
    assert event["start"] - origin == pytest.approx(arrival_offset)
    assert event["wait_s"] != pytest.approx(event["start"] - origin)
    assert result.ttft_s == pytest.approx(event["wait_s"] + event["prefill_s"])


def test_round_robin_diagnostic_emits_late_arrivals_on_condition_error(monkeypatch):
    class FailingModel(_Model):
        def __call__(self, ids, *, cache, start_pos=0):
            self.clock.advance(10.0)
            raise RuntimeError("injected failure after later arrival")

    clock = _Clock()
    model = FailingModel(clock)
    rows = [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1, 2], "output_len": 1},
        {"id": 1, "arrival": 5.0, "prompt_ids": [3], "output_len": 1},
    ]
    condition_events = []
    monkeypatch.setattr(runner, "_write_diagnostic", condition_events.append)
    args = SimpleNamespace(
        trace=str(runner.F193_LONG_TRACE), device="cpu", clock=clock,
    )

    with pytest.raises(RuntimeError, match="injected failure after later arrival"):
        with runner._condition_diagnostics(
                args, rows, mode="ttft-long-compare", config="unlimited",
                token_budget=None) as (diagnostic, diagnostic_clock):
            serve_offline(
                model, model.cfg, rows, round_robin=True, token_budget=None,
                clock=diagnostic_clock, diagnostic=diagnostic, dtype=torch.float32,
                block_size=4, num_blocks=64,
            )

    requests = [
        event for event in condition_events if event["event"] == "request"
    ]
    assert [event["id"] for event in requests] == [0, 1]
    assert [event["status"] for event in requests] == ["incomplete", "incomplete"]
    assert requests[1]["start"] is None
    assert requests[1]["first_token"] is None
    assert requests[1]["wait_s"] is None
    assert requests[1]["prefill_s"] is None
    assert condition_events[-1]["event"] == "f193_condition_end"
    assert condition_events[-1]["status"] == "error"
