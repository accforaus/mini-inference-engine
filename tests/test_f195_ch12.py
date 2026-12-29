"""F195 ch12 trace and measurement-contract tests."""

import tomllib
from pathlib import Path

import pytest

from bench.workload import load_trace


ROOT = Path(__file__).resolve().parents[1]


def _trace(name):
    return load_trace(ROOT / "bench" / "traces" / name)


def _records():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        return {row["id"]: row for row in tomllib.load(stream)["record"]}


def test_ch12_traces_have_32_requests_and_spread_output_lengths():
    for name in ("ch12-chat.jsonl", "ch12-sharedprefix.jsonl", "ch12-longdoc.jsonl"):
        document = _trace(name)
        header = document["header"]
        assert header["n"] == 32
        assert header["output_len"] == 32
        assert header["output_len_min"] == 16
        assert header["output_len_max"] == 48
        assert len(document["rows"]) == 32
        lengths = [row["output_len"] for row in document["rows"]]
        assert all(16 <= length <= 48 for length in lengths)
        assert min(lengths) < 32 < max(lengths)
        assert sum(lengths) == 32 * len(lengths)
        assert all(row["arrival"] == 0.0 for row in document["rows"])


def test_sharedprefix_full_block_hits_include_empty_initial_cache():
    from mie.kv.prefix_cache import PrefixCache, block_hashes

    rows = _trace("ch12-sharedprefix.jsonl")["rows"]
    first = rows[0]["prompt_ids"]
    second = rows[1]["prompt_ids"]
    assert len(first) == len(second) == 64
    shared = next(
        (index for index, (left, right) in enumerate(zip(first, second)) if left != right),
        min(len(first), len(second)),
    )
    assert shared == 48
    first_hashes = block_hashes(None, first, block_size=16)
    second_hashes = block_hashes(None, second, block_size=16)
    assert len(first_hashes) == len(second_hashes) == 4
    assert first_hashes[:3] == second_hashes[:3]

    cache = PrefixCache(num_blocks=128, block_size=16)
    first_plan = cache.lookup_and_allocate(first)
    assert first_plan.hit_block_ids == []
    cache.register(first_plan)
    cache.release(first_plan)
    second_plan = cache.lookup_and_allocate(second)
    assert len(second_plan.hit_block_ids) == 3
    assert second_plan.start_pos == 48
    assert len(second_plan.hit_block_ids) * 16 / len(second) == pytest.approx(0.75)

    cache = PrefixCache(num_blocks=128, block_size=16)
    hit_tokens = 0
    prompt_tokens = 0
    for row in rows:
        prompt = row["prompt_ids"]
        plan = cache.lookup_and_allocate(prompt)
        hit_tokens += len(plan.hit_block_ids) * 16
        prompt_tokens += len(prompt)
        cache.register(plan)
        cache.release(plan)
    assert hit_tokens == 31 * 48
    assert prompt_tokens == 32 * 64
    assert hit_tokens / prompt_tokens == pytest.approx(1488 / 2048)


def test_longdoc_has_eight_512_token_prompts_and_splits_at_128():
    from mie.engine.scheduler import ChunkedPrefillPolicy, PrefillJob

    rows = _trace("ch12-longdoc.jsonl")["rows"]
    long_rows = [row for row in rows if row["long"]]
    assert len(long_rows) == 8
    assert all(len(row["prompt_ids"]) == 512 for row in long_rows)

    policy = ChunkedPrefillPolicy(token_budget=128)
    remaining = 512
    chunks = []
    while remaining:
        actions = policy.schedule([
            PrefillJob(id=0, decoding=False, prefill_remaining=remaining),
        ])
        assert len(actions) == 1
        chunk = actions[0][1]
        assert 0 < chunk <= 128
        chunks.append(chunk)
        remaining -= chunk
    assert chunks == [128, 128, 128, 128]


def test_ch12_notes_describe_zero_arrival_waiting_and_32_request_comparisons():
    records = _records()
    ablation_ids = [
        rid for rid in records if rid.startswith("ch12-ablation-")
    ]
    assert ablation_ids
    for rid in ablation_ids:
        note = records[rid]["note"]
        assert "0초" in note
        assert "대기" in note
    for rid in ("ch12-vs-vllm-qwen3-8b-gpu", "ch12-vs-sglang-qwen3-8b-gpu"):
        assert "32" in records[rid]["note"]


def test_ch12_ablation_notes_attribute_batch_and_explain_nulls():
    records = _records()
    ablation_ids = [rid for rid in records if rid.startswith("ch12-ablation-")]
    assert len(ablation_ids) == 6
    for rid in ablation_ids:
        note = records[rid]["note"]
        assert (
            "static 기여도에는 배치 차이가, continuous 기여도에는 스케줄러 차이가 "
            "들어갑니다"
            in note
        )
        assert "without_continuous" in note
        assert "without_prefix" in note
        assert "without_chunked" in note
        assert "kv·paged·static은" in note
        assert "removal_* 열이 null" in note
        assert "null은 해당 단계에 없는 지표" in note
        assert "p50 10개·p95 30개 미만" in note
        assert "nocache 기여도에는 배치 차이도 포함됩니다" not in note


def test_ch12_ablation_notes_describe_request_and_chunk_relationships():
    records = _records()
    for rid in (
        "ch12-ablation-smollm2-135m-chat-cpu",
        "ch12-ablation-qwen3-8b-chat-gpu",
    ):
        note = records[rid]["note"]
        assert "prefill_chunks는 요청 수 32와 같습니다" in note
        assert "조각 prefill 효과로 읽을 수 없습니다" in note
    shared_ids = (
        "ch12-ablation-smollm2-135m-sharedprefix-cpu",
        "ch12-ablation-qwen3-8b-sharedprefix-gpu",
    )
    long_ids = (
        "ch12-ablation-smollm2-135m-longdoc-cpu",
        "ch12-ablation-qwen3-8b-longdoc-gpu",
    )
    for rid in shared_ids + long_ids:
        note = records[rid]["note"]
        assert "실측 조각 수 총값은 표의 prefill_chunks 열로 확인합니다" in note
        assert "현재 replay 경로의 prefill_chunks는 요청 수 32보다 많습니다" not in note
    for rid in shared_ids:
        assert (
            "전 요청이 한 번씩 prefill될 때 조각 수는 요청 수 32와 같은 관계이며"
            in records[rid]["note"]
        )
    for rid in long_ids:
        assert (
            "재계산 없이 모든 요청을 처리할 때 전체 조각 수는 요청 수 32보다 많습니다"
            in records[rid]["note"]
        )


def test_sharedprefix_notes_leave_totals_to_prefill_chunks_column():
    records = _records()
    for rid in (
        "ch12-ablation-smollm2-135m-sharedprefix-cpu",
        "ch12-ablation-qwen3-8b-sharedprefix-gpu",
    ):
        note = records[rid]["note"]
        assert "요청당 조각은 하나입니다" not in note
        assert "실측 조각 수 총값은 표의 prefill_chunks 열로 확인합니다" in note


def test_summary_enforces_valid_sample_minima_and_null_one_token_tpot():
    from bench.run_ch12_ablation import _request_tpot, _summary

    assert _request_tpot({
        "tokens": 1, "first_token": 2.0, "finish": 2.0,
    }) is None

    nine = _summary(
        9, 9.0, [float(index) for index in range(9)],
        [float(index) for index in range(9)],
    )
    assert nine["ttft_p50_s"] is None
    assert nine["ttft_p95_s"] is None
    assert nine["tpot_p50_s"] is None
    assert nine["tpot_p95_s"] is None

    ten = _summary(
        10, 10.0, [float(index) for index in range(10)],
        [float(index) for index in range(10)], max_concurrency=3,
    )
    assert ten["ttft_p50_s"] == 4.0
    assert ten["ttft_p95_s"] is None
    assert ten["tpot_p50_s"] == 4.0
    assert ten["tpot_p95_s"] is None
    assert ten["max_concurrency"] == 3

    thirty = _summary(
        30, 30.0, [float(index) for index in range(30)],
        [float(index) for index in range(30)],
    )
    assert thirty["ttft_p95_s"] == 28.0
    assert thirty["tpot_p95_s"] == 28.0

    no_decode = _summary(2, 2.0, [1.0, 2.0], [None, None])
    assert no_decode["tpot_p50_s"] is None
    assert no_decode["tpot_p95_s"] is None


def test_ablation_table_exposes_new_raw_columns_and_nulls_unsupported():
    from bench.run_ch12_ablation import STEP_NAMES, build_ablation_table

    def _row(index):
        return {
            "throughput_req_s": 10.0 + index,
            "ttft_p50_s": 8.0,
            "ttft_p95_s": 9.0,
            "tpot_p50_s": 4.0,
            "tpot_p95_s": 5.0,
            "max_concurrency": index + 1,
            "prefix_hit_rate": 0.5 if index >= 5 else None,
            "prefill_chunks": 4 if index == 6 else None,
        }

    cumulative = {
        step: _row(index) for index, step in enumerate(STEP_NAMES)
    }
    table = build_ablation_table(cumulative, cumulative, cumulative)
    names = [column["name"] for column in table["columns"]]
    assert "max_concurrency" in names
    assert "prefix_hit_rate" in names
    assert "prefill_chunks" in names
    for index, row in enumerate(table["rows"]):
        assert row[names.index("max_concurrency")] == index + 1
        assert row[names.index("prefix_hit_rate")] == (0.5 if index >= 5 else None)
        assert row[names.index("prefill_chunks")] == (4 if index == 6 else None)


def test_measure_configuration_uses_replay_summary_for_hit_rate_and_chunks(monkeypatch):
    from bench import run_ch12_ablation as runner
    from mie.engine import offline

    calls = []

    def fake_replay(model, requests, scheduler, **kwargs):
        calls.append((requests, scheduler, kwargs))
        return {
            "requests": [
                {"ttft": 1.0, "first_token": 1.0, "finish": 2.0, "tokens": 2},
                {"ttft": 2.0, "first_token": 2.0, "finish": 3.0, "tokens": 2},
            ],
            "summary": {
                "n": len(requests),
                "time_s": 4.0,
                "max_concurrency": scheduler.max_batch,
                "kv": kwargs["kv"],
                "prefix_hit_rate": 48 / 97,
                "prefill_chunks": 4,
            },
        }

    monkeypatch.setattr(offline, "replay_offline", fake_replay)
    rows = [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1] * 65, "output_len": 2},
        {"id": 1, "arrival": 0.0, "prompt_ids": [2] * 32, "output_len": 2},
    ]
    flags = runner.cumulative_configs()[-1][1]
    result = runner.measure_configuration(
        object(), object(), rows, flags, max_batch=2, token_budget=128,
        block_size=16, num_blocks=128, device="cpu",
    )

    assert len(calls) == 1
    _requests, scheduler, kwargs = calls[0]
    assert scheduler.max_batch == 2
    assert kwargs["prefix_cache"] is True
    assert kwargs["token_budget"] == 128
    assert result["prefix_hit_rate"] == pytest.approx(48 / 97)
    assert result["prefill_chunks"] == 4
    assert result["max_concurrency"] == 2


def test_ablation_default_token_budget_splits_the_512_token_prompt(monkeypatch):
    from bench import run_ch12_ablation as runner

    calls = []

    def fake_measure(*args, **kwargs):
        calls.append(kwargs)
        return {
            "throughput_req_s": 10.0,
            "ttft_p50_s": 8.0,
            "ttft_p95_s": 9.0,
            "tpot_p50_s": 4.0,
            "tpot_p95_s": 5.0,
        }

    monkeypatch.setattr(runner, "measure_configuration", fake_measure)
    trace = {"rows": [{
        "id": 0, "arrival": 0.0, "prompt_ids": [1] * 512, "output_len": 2,
    }]}
    runner.run_ablation(
        object(), object(), trace, runner.STEP_NAMES, num_blocks=1, trials=1,
    )

    assert calls
    assert all(call["token_budget"] == 128 for call in calls)


def test_ablation_warms_each_configuration_and_rotates_round_order(monkeypatch):
    from bench import run_ch12_ablation as runner

    steps = ("nocache", "kv", "static", "continuous")
    configs = runner.cumulative_configs(steps)
    combo_by_flags = {
        tuple(sorted(flags.items())): combo for _step, flags, combo in configs
    }
    calls = []

    def fake_measure(_model, _cfg, _rows, flags, **_kwargs):
        combo = combo_by_flags[tuple(sorted(flags.items()))]
        calls.append(combo)
        return {
            "throughput_req_s": 10.0,
            "ttft_p50_s": 1.0,
            "ttft_p95_s": 2.0,
            "tpot_p50_s": 1.0,
            "tpot_p95_s": 2.0,
        }

    monkeypatch.setattr(runner, "measure_configuration", fake_measure)
    trace = {"rows": [{"id": 0, "arrival": 0.0, "prompt_ids": [1], "output_len": 1}]}
    table = runner.run_ablation(
        object(), object(), trace, steps, num_blocks=1, trials=3,
    )

    design_order = [combo for _step, _flags, combo in configs]
    expected_orders = [
        design_order[index % len(configs):] + design_order[:index % len(configs)]
        for index in range(3)
    ]
    assert calls[:len(configs)] == design_order
    assert table["meta"]["warmup"] == design_order
    assert table["meta"]["round_order"] == expected_orders
    assert len(table["meta"]["measurements"]["cumulative"]["nocache"]) == 3
    assert len(table["meta"]["measurements"]["removal"]["nocache"]) == 3
    assert len(calls) == len(configs) + 3 * len(configs)
