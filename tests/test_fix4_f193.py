"""F193 fix4 pressure recomputation and seeded-arrival contracts."""

from types import SimpleNamespace

import torch

from bench import run_ch10_chunked as runner
from mie.engine import offline
from mie.engine.request import FINISHED, Request
from mie.engine.scheduler import ContinuousScheduler


class _FakeEngine:
    def __init__(self, model, *, kv, block_size, num_blocks):
        del model, kv, block_size
        self.num_blocks = num_blocks
        self.caches = {}

    def step(self, requests):
        chosen = {}
        for request in requests:
            token = 10 + request.id
            request.generated.append(token)
            chosen[request.id] = token
            self.caches[request.id] = object()
            if len(request.generated) >= request.output_len:
                request.status = FINISHED
                self.release(request.id)
        return chosen

    def release(self, request_id):
        self.caches.pop(request_id, None)


def test_pressure_preemption_recomputed_tokens_include_generated_during_decode(
    monkeypatch,
):
    monkeypatch.setattr(offline, "_OfflineEngine", _FakeEngine)
    model = SimpleNamespace(
        cfg=SimpleNamespace(
            num_hidden_layers=1, num_key_value_heads=1, head_dim=2,
        ),
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    requests = [
        Request(0, 0.0, [1, 2], output_len=3),
        Request(1, 0.0, [3, 4], output_len=3),
    ]
    events = []
    scheduler = ContinuousScheduler(
        max_batch=2,
        kv="paged",
        block_size=1,
        kv_budget=6,
        kv_bytes_per_token=1,
        admission="current",
        preempt_on_pressure=True,
    )

    def on_preempt(request):
        events.append((
            request.id,
            len(request.prompt_ids),
            len(request.generated),
            scheduler.recomputed_tokens,
        ))

    scheduler._on_preempt = on_preempt
    result = offline.replay_offline(
        model,
        requests,
        scheduler,
        step_cost_ns=1_000_000,
        kv="paged",
        block_size=1,
        summary_contract="ch09",
    )

    # 예산 6에서 첫 단계 후 다음 토큰 필요량은 각 4이다. 최신 요청 1을
    # 선점하면 재계산은 프롬프트 2 + 생성 1 = 3토큰이다.
    assert events == [(1, 2, 1, 3)]
    assert result["summary"]["preemptions"] == 1
    assert result["summary"]["recomputed_tokens"] == 3
    assert [step["positions"] for step in result["step_timings"]] == [
        {0: 1, 1: 1},
        {0: 2},
        {0: 3},
        {1: 2},
        {1: 3},
    ]
    assert [row["tokens"] for row in result["requests"]] == [3, 3]


def _zero_arrival_trace(seed):
    return {
        "header": {"seed": seed, "n": 6},
        "rows": [
            {
                "id": index,
                "arrival": 0.0,
                "prompt_ids": [index + 1],
                "output_len": 1,
            }
            for index in range(6)
        ],
    }


def test_ensure_poisson_trace_without_mean_interval_is_seeded_and_increasing():
    first_input = _zero_arrival_trace(23)
    second_input = _zero_arrival_trace(23)

    first = runner._ensure_poisson_trace(first_input)
    second = runner._ensure_poisson_trace(second_input)
    arrivals = [row["arrival"] for row in first["rows"]]

    assert "arrival_mean_interval" not in first_input["header"]
    assert first["header"]["arrival_mean_interval"] == 1.0
    assert arrivals[0] == 0.0
    assert any(arrival != 0.0 for arrival in arrivals)
    assert all(later > earlier for earlier, later in zip(arrivals, arrivals[1:]))
    assert arrivals == [row["arrival"] for row in second["rows"]]
