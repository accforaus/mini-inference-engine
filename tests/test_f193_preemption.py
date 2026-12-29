"""F193 current-block admission and recomputation preemption contracts."""

import json
import shlex
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from bench.workload import make_trace, write_trace
from mie import cli
from mie.config import ModelConfig
from mie.engine import offline
from mie.engine.offline import _pool_size, replay_offline
from mie.engine.request import Request
from mie.engine.scheduler import ContinuousScheduler
from mie.model.transformer import Transformer

ROOT = Path(__file__).resolve().parents[1]
CH09_SUMMARY_COLUMNS = [
    "n", "time_s", "throughput_req_s", "p50_e2e_s", "p95_e2e_s",
    "p95_ttft_s", "utilization", "iterations", "max_concurrency",
    "blocked_by_budget", "blocked_by_batch", "preemptions", "recomputed_tokens",
    "reserved_avg", "reserved_max", "internal_avg", "internal_max",
    "external", "paged_internal_avg", "paged_internal_max", "kv",
]


def _tiny_model(vocab_size=16):
    cfg = ModelConfig(
        vocab_size=vocab_size, hidden_size=4, intermediate_size=8, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=2,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=32, qk_norm=False, attention_bias=False,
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


def _requests():
    return [
        Request(0, 0.0, [1, 2, 3, 4], output_len=3),
        Request(1, 0.0, [5, 6], output_len=2),
        Request(2, 1.0, [7], output_len=1),
    ]


def _burst_requests():
    document = make_trace(seed=0, n=16, prompt_tokens=1, output_len=1)
    return [
        Request(
            row["id"], row["arrival"], row["prompt_ids"],
            output_len=row["output_len"],
        )
        for row in document["rows"]
    ]


def _scheduler_kwargs(budget):
    return {
        "max_batch": 3,
        "kv": "paged",
        "block_size": 2,
        "kv_budget": budget,
        "kv_bytes_per_token": 1,
        "preempt_on_pressure": True,
    }


def _current_scheduler(budget):
    kwargs = _scheduler_kwargs(budget)
    kwargs["admission"] = "current"
    return ContinuousScheduler(**kwargs)


def _final_scheduler(budget):
    return ContinuousScheduler(**_scheduler_kwargs(budget))


def _replay(model, requests, scheduler):
    return replay_offline(
        model, requests, scheduler, step_cost_ns=1_000_000_000,
        kv="paged", block_size=2, summary_contract="ch09",
    )


IMPOSSIBLE_ADMISSION_CASES = [
    ([1, 5], 2, 2, [0], [1]),
    ([1, 5], 2, 3, [0], [1]),
    ([1, 5], 2, 4, [0], [1]),
    ([1, 5], 4, 2, [0], [1]),
    ([1, 5], 4, 3, [0], [1]),
    ([1, 5], 4, 4, [0], [1]),
    ([2, 1, 5], 4, 3, [0, 1], [2]),
    ([2, 1, 5], 4, 4, [0, 1], [2]),
    ([1, 5, 1], 2, 2, [0], [1, 2]),
    ([1, 5, 1], 2, 3, [0], [1, 2]),
    ([1, 5, 1], 2, 4, [0], [1, 2]),
    ([1, 5, 1], 4, 2, [0], [1, 2]),
    ([1, 5, 1], 4, 3, [0], [1, 2]),
    ([1, 5, 1], 4, 4, [0], [1, 2]),
    ([2, 3, 5, 1], 2, 2, [0], [1, 2, 3]),
    ([2, 3, 5, 1], 2, 3, [0], [1, 2, 3]),
    ([2, 3, 5, 1], 2, 4, [0], [1, 2, 3]),
]

# 압력 옵션이 켜지면 입장은 다음 토큰 필요량까지 심사한다. 아래 두 길이
# 조합만 현재 길이 기준 표와 실행 목록이 달라지며, 값은 블록 크기 1로 손계산했다.
NEXT_TOKEN_ADMISSION_EXPECTATIONS = {
    ((2, 1, 5), 4): ([0], [1, 2]),
    ((2, 3, 5, 1), 2): ([], [0, 1, 2, 3]),
}


def test_current_waiting_pressure_does_not_preempt_and_preserves_tokens():
    model = _tiny_model()
    current_requests = _requests()
    preempted = []
    scheduler = _current_scheduler(8)
    scheduler._on_preempt = preempted.append
    current = _replay(model, current_requests, scheduler)

    baseline_requests = _requests()
    baseline = _replay(model, baseline_requests, _final_scheduler(64))

    # 옛 값 [1, 0]은 대기 요청이 예산에 못 들어갈 때 실행 요청을
    # 내보낸 결과였다. fix3에서는 그 원인만으로 선점하지 않는다.
    assert preempted == []
    assert current["summary"]["preemptions"] == 0
    assert current["summary"]["recomputed_tokens"] == 0
    assert baseline["summary"]["preemptions"] == 0
    assert baseline["summary"]["recomputed_tokens"] == 0
    assert [request.generated for request in current_requests] == [
        request.generated for request in baseline_requests
    ]
    assert [row["tokens"] for row in current["requests"]] == [3, 2, 1]


def test_current_pressure_with_four_waiters_only_blocks():
    requests = [Request(index, 0.0, [index + 1], output_len=1) for index in range(4)]
    scheduler = ContinuousScheduler(
        max_batch=8, kv="paged", block_size=2,
        kv_budget=256 * 1024, kv_bytes_per_token=46080,
        admission="current", preempt_on_pressure=True,
    )
    for request in requests:
        scheduler.submit(request)

    assert [request.id for request in scheduler.schedule()] == [0, 1]
    assert scheduler.preemptions == 0
    assert scheduler.blocked_by_budget == 1
    assert [request.id for request in scheduler.waiting] == [2, 3]


def test_current_pressure_burst_preserves_output_without_waiting_preemption():
    model = _tiny_model(vocab_size=4096)
    pressure_requests = _burst_requests()
    baseline_requests = _burst_requests()

    def scheduler(preempt_on_pressure):
        return ContinuousScheduler(
            max_batch=8, kv="paged", block_size=2,
            kv_budget=256 * 1024, kv_bytes_per_token=46080,
            admission="current", preempt_on_pressure=preempt_on_pressure,
        )

    def replay(requests, scheduler):
        return replay_offline(
            model, requests, scheduler, step_cost_ns=1_000_000_000,
            kv="paged", block_size=2, summary_contract="ch09",
        )

    pressure = replay(pressure_requests, scheduler(True))
    baseline = replay(baseline_requests, scheduler(False))

    # output_len=1이므로 대기 요청이 들어가지 않는 것만으로 선점하면 안 된다.
    assert pressure["summary"]["preemptions"] == 0
    assert baseline["summary"]["preemptions"] == 0
    assert [request.generated for request in pressure_requests] == [
        request.generated for request in baseline_requests
    ]
    assert [row["tokens"] for row in pressure["requests"]] == [1] * 16
    pressure_order = [list(step["positions"]) for step in pressure["step_timings"]]
    baseline_order = [list(step["positions"]) for step in baseline["step_timings"]]
    assert pressure_order == baseline_order
    assert all(ids == sorted(ids) for ids in pressure_order)


@pytest.mark.parametrize("preempt_on_pressure", [False, True])
@pytest.mark.parametrize(
    "lengths,budget,max_batch,running_ids,waiting_ids",
    IMPOSSIBLE_ADMISSION_CASES,
)
def test_current_impossible_request_rolls_back_pressure(
    lengths, budget, max_batch, running_ids, waiting_ids, preempt_on_pressure,
):
    if preempt_on_pressure:
        running_ids, waiting_ids = NEXT_TOKEN_ADMISSION_EXPECTATIONS.get(
            (tuple(lengths), budget), (running_ids, waiting_ids),
        )
    requests = [
        Request(index, 0.0, [index + 1] * length, output_len=1)
        for index, length in enumerate(lengths)
    ]
    preempted = []
    scheduler = ContinuousScheduler(
        max_batch=max_batch, kv="paged", block_size=1,
        kv_budget=budget, kv_bytes_per_token=1,
        admission="current", preempt_on_pressure=preempt_on_pressure,
    )
    scheduler._on_preempt = preempted.append
    for request in requests:
        scheduler.submit(request)

    assert [request.id for request in scheduler.schedule()] == running_ids
    assert [request.id for request in scheduler.running] == running_ids
    assert [request.id for request in scheduler.waiting] == waiting_ids
    assert scheduler.preemptions == 0
    assert [request.id for request in preempted] == []
    assert scheduler.blocked_by_budget == 1
    assert scheduler.blocked_by_batch == 0


def test_forced_recovery_counts_discarded_cache_recompute(monkeypatch):
    model = _tiny_model()
    requests = _requests()
    scheduler = ContinuousScheduler(
        max_batch=3, kv="paged", block_size=2, kv_budget=8,
        kv_bytes_per_token=1,
        admission="current", preempt_on_pressure=False,
    )
    original_segments = offline._OfflineEngine._segments
    recomputed = []
    ever_cached = set()

    def segments(self, batch):
        before = {request.id: request.id in self.caches for request in batch}
        result = original_segments(self, batch)
        for request in batch:
            if before.get(request.id, False):
                ever_cached.add(request.id)
            elif request.id in ever_cached:
                tokens = next(item[1] for item in result if item[0] == request.id)
                recomputed.append((request.id, len(tokens)))
            if request.id in self.caches:
                ever_cached.add(request.id)
        return result

    monkeypatch.setattr(offline._OfflineEngine, "_segments", segments)
    result = _replay(model, requests, scheduler)

    assert recomputed == [(0, 5), (1, 3)]
    assert sum(length for _, length in recomputed) == 8
    assert result["summary"]["preemptions"] == 1
    assert result["summary"]["recomputed_tokens"] == 8
    assert [row["tokens"] for row in result["requests"]] == [3, 2, 1]


def test_default_final_admission_does_not_preempt_when_budget_fits():
    scheduler = ContinuousScheduler(
        max_batch=2, kv="paged", block_size=2,
        kv_budget=100, kv_bytes_per_token=1, preempt_on_pressure=True,
    )
    requests = [
        Request(0, 0.0, [1], output_len=1),
        Request(1, 0.0, [2], output_len=1),
    ]
    for request in requests:
        scheduler.submit(request)

    assert scheduler.admission == "final"
    assert [request.id for request in scheduler.schedule()] == [0, 1]
    assert scheduler.preemptions == 0
    assert scheduler.recomputed_tokens == 0


def test_current_without_slot_uses_actual_blocks_and_final_pool():
    request = Request(7, 0.0, [1, 2], output_len=4)
    request.generated = [3]
    kwargs = {"max_batch": 1, "kv": "paged", "block_size": 4}
    current = ContinuousScheduler(**kwargs, admission="current")
    final = ContinuousScheduler(**kwargs)

    assert current._need_tokens(request) == 4
    assert final._need_tokens(request) == 8
    assert _pool_size(
        [request], kv="paged", block_size=4, budget=None,
        budget_kind="none", per_token=None, num_blocks=None,
    ) == 2


def test_current_admission_rejects_contiguous():
    with pytest.raises(ValueError) as exc:
        ContinuousScheduler(max_batch=1, kv="contiguous", admission="current")

    assert "paged" in str(exc.value)


def test_cli_forwards_paged_admission_and_pressure(monkeypatch, tmp_path, capsys):
    cfg = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=2)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args, **kwargs: (object(), cfg, None),
    )
    calls = []

    def fake_replay(model, requests, scheduler, **kwargs):
        calls.append((scheduler, kwargs))
        return {
            "requests": [],
            "summary": {
                "n": 1, "time_s": 1.0, "throughput_req_s": 1.0,
                "p50_e2e_s": 1.0, "p95_e2e_s": 1.0, "p95_ttft_s": 1.0,
                "utilization": 1.0, "iterations": 1, "max_concurrency": 1,
                "blocked_by_budget": 0, "blocked_by_batch": 0,
                "preemptions": 0, "recomputed_tokens": 7,
                "reserved_avg": 0, "reserved_max": 0,
                "internal_avg": 0, "internal_max": 0, "external": 0,
                "paged_internal_avg": 0, "paged_internal_max": 0,
                "kv": "paged",
            },
        }

    monkeypatch.setattr(offline, "replay_offline", fake_replay)
    trace = tmp_path / "trace.jsonl"
    write_trace(trace, {
        "header": {
            "generator": "mie trace make", "version": 1, "seed": 0, "rate": 2.0,
            "n": 1, "len_dist": "fixed", "prompt_len": 2,
        },
        "requests": [
            {"id": 0, "arrival": 0.0, "output_len": 1, "prompt_ids": [1, 2]},
        ],
    })

    rc = cli.main([
        "serve", "--offline", "--trace", str(trace), "--kv", "paged",
        "--kv-budget", "1KiB", "--admission", "current", "--preempt-on-pressure",
    ])

    assert rc == 0
    assert len(calls) == 1
    scheduler, kwargs = calls[0]
    assert scheduler.admission == "current"
    assert scheduler.preempt_on_pressure is True
    assert kwargs["summary_contract"] == "ch09"
    lines = capsys.readouterr().out.splitlines()
    assert lines[-3].split("\t") == CH09_SUMMARY_COLUMNS
    output = json.loads(lines[-1])
    assert output["recomputed_tokens"] == 7


def test_preemption_record_contract():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = {row["id"]: row for row in tomllib.load(stream)["record"]}

    record = records["ch09-preemption-count-smollm2-135m-cpu"]
    argv = shlex.split(record["command"])

    def option(name):
        return argv[argv.index(name) + 1]

    def option_values(name):
        return [value for index, value in enumerate(argv) if index and argv[index - 1] == name]

    assert option("--trace") == "bench/traces/ch09-burst.jsonl"
    assert option_values("--kv") == ["paged"]
    assert option_values("--block-size") == ["16"]
    assert option_values("--kv-budget") == ["70778880B", "35389440B", "17694720B"]
    assert "--slot-tokens" not in argv
    assert option("--max-batch") == "32"
    assert option("--admission") == "current"
    assert "--preempt-on-pressure" in argv
    assert int(option("--step-cost-ns")) > 0
    assert int(option("--trials")) >= 5
    assert record["columns"] == [*CH09_SUMMARY_COLUMNS[:-1], "kv_budget", "kv"]
    for name in ("preemptions", "recomputed_tokens", "max_concurrency"):
        assert name in record["note"]
    assert "측정값은 만들지 않는다" not in record["note"]
    assert "계약만 정한다" not in record["note"]


def test_fix2_preemption_during_generation_preserves_every_output_token():
    def requests():
        return [
            Request(0, 0.0, [1, 2, 3, 4], output_len=20),
            Request(1, 0.0, [5, 6], output_len=20),
            Request(2, 0.0, [7], output_len=16),
        ]

    pressure_requests = requests()
    preempted = []

    def on_preempt(request):
        preempted.append((request.id, len(request.generated), request.output_len))

    pressure_scheduler = ContinuousScheduler(
        max_batch=3, kv="paged", block_size=2, kv_budget=48,
        kv_bytes_per_token=1, admission="current", preempt_on_pressure=True,
        on_preempt=on_preempt,
    )
    pressure = _replay(_tiny_model(), pressure_requests, pressure_scheduler)

    baseline_requests = requests()
    baseline_scheduler = ContinuousScheduler(
        max_batch=3, kv="paged", block_size=2, kv_budget=1024,
        kv_bytes_per_token=1, admission="final", preempt_on_pressure=False,
    )
    baseline = _replay(_tiny_model(), baseline_requests, baseline_scheduler)

    assert pressure["summary"]["preemptions"] > 0
    assert any(
        output_len >= 16 and 0 < generated < output_len
        for _request_id, generated, output_len in preempted
    )
    assert baseline["summary"]["preemptions"] == 0
    assert [request.generated for request in pressure_requests] == [
        request.generated for request in baseline_requests
    ]
