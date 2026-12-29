"""F208 bench contracts for combined replay and computed hit rate."""

import hashlib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

import bench.run_ch10_chunked as runner
import bench.run_ch10_prefix as prefix
import mie.engine.paged_serve as paged
from bench.workload import load_trace, trace_from_header, trace_to_text

ROOT = Path(__file__).resolve().parents[1]


def _args(**overrides):
    values = {
        "model": "unused", "dtype": "fp32", "device": "cpu", "threads": 2,
        "budgets": "512,256,64", "token_budget": None, "table_out": None,
        "trace": None, "utilization": None, "trials": 1,
        "mode": "budget-combined",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _result(long, value, *, hit_blocks=0, prompt_len=128, itl=None, between=None):
    return SimpleNamespace(
        long=long,
        ttft_s=value,
        itl_s=[] if itl is None else itl,
        prefill_tokens_between=[] if between is None else between,
        wait_s=0.0,
        prefill_s=value,
        hit_blocks=hit_blocks,
        prompt_len=prompt_len,
    )


def _trace():
    return {
        "header": {"n": 2},
        "rows": [
            {"id": 0, "arrival": 0.0, "prompt_ids": [1] * 1024, "output_len": 1, "long": True},
            {"id": 1, "arrival": 0.5, "prompt_ids": [2] * 128, "output_len": 1, "long": False},
        ],
    }


def _install_fakes(monkeypatch, fake_serve):
    monkeypatch.setattr(runner, "_load_model", lambda args: (object(), object(), "fp32"))
    monkeypatch.setattr(runner, "_selected_trace", lambda args: _trace())
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {})
    monkeypatch.setattr(paged, "serve_offline", fake_serve)


def _names(table):
    return [column["name"] for column in table["columns"]]


def test_combined_budget_derives_both_tables_from_one_result_per_budget(monkeypatch):
    combined = getattr(runner, "_combined_budget", None)
    assert combined is not None, "combined budget replay is missing"
    calls = []

    def fake_serve(model, cfg, trace, **kwargs):
        del model, cfg, trace
        budget = kwargs["token_budget"]
        value = 999.0 if budget is None else float(budget)
        between = 10 if budget is None else budget - 1
        calls.append(kwargs)
        return [
            _result(True, value, prompt_len=1024),
            _result(
                False, value, prompt_len=128, itl=[value], between=[between],
            ),
        ]

    _install_fakes(monkeypatch, fake_serve)
    itl_table, ttft_table = combined(_args())

    assert [call["token_budget"] for call in calls] == [None, 512, 256, 64]
    assert all(call["round_robin"] for call in calls)
    assert [row[0] for row in itl_table["rows"]] == [
        "unlimited", "512", "256", "64",
    ]
    assert [row[0] for row in ttft_table["rows"]] == [
        "unlimited", "512", "256", "64",
    ]
    assert _names(itl_table) == [
        "token_budget", "itl_p50_s", "itl_p95_s", "itl_p99_s", "itl_max_s",
        "prefill_tokens_between_p50", "prefill_tokens_between_p95",
        "prefill_tokens_between_max", "n_long", "n_itl",
    ]
    assert _names(ttft_table) == [
        "token_budget", "ttft_long_p50_s", "ttft_long_p95_s",
        "wait_long_p50_s", "wait_long_p95_s", "prefill_long_p50_s",
        "prefill_long_p95_s", "itl_p95_other_s",
        "prefill_tokens_between_p50", "prefill_tokens_between_p95",
        "prefill_tokens_between_max", "n_long", "n_itl",
    ]
    for itl_row, ttft_row in zip(itl_table["rows"], ttft_table["rows"]):
        # Both rows came from the same fake result, not from separate replays.
        assert itl_row[1] == ttft_row[1]
    for row, budget in zip(itl_table["rows"][1:], [512, 256, 64]):
        assert row[7] <= budget - 1


def test_metrics_assert_numeric_itl_percentiles_and_max():
    metrics = runner._metrics([
        _result(True, 1.0, prompt_len=1024),
        _result(
            False, 1.0, prompt_len=128, itl=[0.1, 0.2, 0.4], between=[0, 1, 2],
        ),
    ])

    assert metrics["itl_p50_s"] == pytest.approx(0.2)
    assert metrics["itl_p95_s"] == pytest.approx(0.4)
    assert metrics["itl_p99_s"] == pytest.approx(0.4)
    assert metrics["itl_max_s"] == pytest.approx(0.4)


def test_prefix_chunked_record_compares_four_conditions(monkeypatch):
    combined = getattr(runner, "_prefix_chunked", None)
    assert combined is not None, "prefix/chunked combined record mode is missing"
    calls = []

    def fake_serve(model, cfg, trace, **kwargs):
        del model, cfg, trace
        enabled = kwargs["prefix_cache"]
        calls.append((enabled, kwargs["token_budget"], kwargs["round_robin"]))
        hit_blocks = 2 if enabled else 0
        return [
            _result(True, 1.0, prompt_len=1024),
            _result(
                False, 2.0, hit_blocks=hit_blocks, prompt_len=128,
                itl=[0.1, 0.2, 0.3, 0.4], between=[0, 0, 0, 0],
            ),
        ]

    _install_fakes(monkeypatch, fake_serve)
    table = combined(_args(mode="prefix-chunked", budgets=None))

    assert calls == [
        (False, None, True),
        (True, None, True),
        (False, 256, True),
        (True, 256, True),
    ]
    assert _names(table) == [
        "config", "itl_p50_s", "itl_p95_s", "itl_p99_s", "itl_max_s",
        "ttft_long_p50_s", "ttft_long_p95_s", "hit_rate",
    ]
    assert [row[0] for row in table["rows"]] == [
        "off", "prefix", "chunked", "both",
    ]
    assert table["rows"][0][-1] == 0.0
    assert table["rows"][1][-1] == pytest.approx(32 / 1152)
    assert table["rows"][2][-1] == 0.0
    assert table["rows"][3][-1] == pytest.approx(32 / 1152)


def test_budget_combined_rotates_conditions_and_records_actual_round_order(monkeypatch):
    calls = []
    arrivals = []

    def fake_serve(model, cfg, trace, **kwargs):
        del model, cfg
        arrivals.append([row["arrival"] for row in trace["rows"]])
        budget = kwargs["token_budget"]
        calls.append((
            budget, kwargs["prefix_cache"], kwargs["chunked_prefill"],
            kwargs["round_robin"],
        ))
        between = 0 if budget is None else budget - 1
        return [
            _result(True, 1.0, prompt_len=1024),
            _result(
                False, 1.0, prompt_len=128, itl=[0.1], between=[between],
            ),
        ]

    _install_fakes(monkeypatch, fake_serve)
    emitted = []
    monkeypatch.setattr(runner, "_emit", lambda table, table_out: emitted.append(table))

    assert runner.main([
        "--mode", "budget-combined", "--table-kind", "itl",
        "--budgets", "512,256,64", "--trials", "2", "--table-out", "ch10.json",
    ]) == 0

    assert [call[0] for call in calls] == [
        None, None, 512, 256, 64, 512, 256, 64, None,
    ]
    assert [call[2] for call in calls] == [
        False, False, True, True, True, True, True, True, False,
    ]
    assert all(call[1] is False and call[3] is True for call in calls)
    assert arrivals[0] == [0.0, 0.5]
    assert all(value == arrivals[0] for value in arrivals)
    table = emitted[0]
    assert [row[0] for row in table["rows"]] == [
        "unlimited", "512", "256", "64",
    ]
    assert table["meta"]["round_order"] == [
        ["unlimited", "512", "256", "64"],
        ["512", "256", "64", "unlimited"],
    ]


def test_prefix_chunked_rotates_conditions_and_records_actual_round_order(monkeypatch):
    calls = []
    arrivals = []

    def fake_serve(model, cfg, trace, **kwargs):
        del model, cfg
        arrivals.append([row["arrival"] for row in trace["rows"]])
        enabled = kwargs["prefix_cache"]
        budget = kwargs["token_budget"]
        calls.append((
            enabled, budget, kwargs["chunked_prefill"], kwargs["round_robin"],
        ))
        return [
            _result(True, 1.0, prompt_len=1024),
            _result(
                False, 2.0, hit_blocks=2 if enabled else 0, prompt_len=128,
                itl=[0.1, 0.2, 0.3, 0.4], between=[0, 0, 0, 0],
            ),
        ]

    _install_fakes(monkeypatch, fake_serve)
    emitted = []
    monkeypatch.setattr(runner, "_emit", lambda table, table_out: emitted.append(table))

    assert runner.main([
        "--mode", "prefix-chunked", "--trials", "2", "--table-out", "ch10.json",
    ]) == 0

    assert [(call[0], call[1]) for call in calls] == [
        (False, None),
        (False, None), (True, None), (False, 256), (True, 256),
        (True, None), (False, 256), (True, 256), (False, None),
    ]
    assert all(call[3] is True for call in calls)
    assert arrivals[0] == [0.0, 0.5]
    assert all(value == arrivals[0] for value in arrivals)
    table = emitted[0]
    assert [row[0] for row in table["rows"]] == [
        "off", "prefix", "chunked", "both",
    ]
    assert table["meta"]["round_order"] == [
        ["off", "prefix", "chunked", "both"],
        ["prefix", "chunked", "both", "off"],
    ]


def test_mixed_trace_is_f207_legacy_content_and_regenerates():
    path = ROOT / "bench" / "traces" / "ch10-long-mixed.jsonl"
    document = load_trace(path)
    header = document["header"]

    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "02d948b16e8b6d1d24aa2afc3a7437f92799e76cfaec9f5ebb0657a64b7c763c"
    )
    assert len(document["rows"]) == 64
    assert header["shared_prefix_ratio"] == 0.0
    assert header.get("long_shared_prefix_tokens", 0) == 0
    assert trace_to_text(trace_from_header(header)) == path.read_text(encoding="utf-8")


def test_shared_trace_shares_long_prefix_and_regenerates():
    mixed = load_trace(ROOT / "bench" / "traces" / "ch10-long-mixed.jsonl")
    path = ROOT / "bench" / "traces" / "ch10-long-shared.jsonl"
    document = load_trace(path)
    header = document["header"]
    long_rows = [row for row in document["rows"] if row.get("long")]

    assert len(document["rows"]) == 64
    assert len(long_rows) == 32
    assert all(len(row["prompt_ids"]) == 1024 for row in long_rows)
    assert header["long_prompt_ratio"] == 0.5
    assert header["long_prompt_len"] == 1024
    assert header["long_shared_prefix_tokens"] == 512
    assert all(
        row["prompt_ids"][:512] == long_rows[0]["prompt_ids"][:512]
        for row in long_rows
    )
    for key in (
        "seed", "n", "prompt_tokens", "output_len", "shared_prefix_ratio",
        "long_prompt_ratio", "long_prompt_len", "vocab_limit",
        "arrival_mean_interval",
    ):
        assert header.get(key) == mixed["header"].get(key)
    assert trace_to_text(trace_from_header(header)) == path.read_text(encoding="utf-8")


def test_report_records_that_pl_reverted_external_draft_changes():
    report = (ROOT / "docs" / "reports" / "F208.md").read_text(encoding="utf-8")

    assert "초안 변경은 PL 이 되돌렸다" in report
    assert "외부 책 draft 를 수정했다" not in report


def test_computed_hit_rate_uses_synthetic_results_and_first_request_miss():
    helper = getattr(prefix, "_hit_rate_from_results", None)
    assert helper is not None, "synthetic hit-rate helper is missing"
    results = [
        SimpleNamespace(hit_blocks=0, prompt_len=128),
        SimpleNamespace(hit_blocks=3, prompt_len=256),
        SimpleNamespace(hit_blocks=3, prompt_len=128),
        SimpleNamespace(hit_blocks=3, prompt_len=128),
    ]
    subsequent_prompt_tokens = sum(result.prompt_len for result in results[1:])
    subsequent_hit_tokens = sum(result.hit_blocks for result in results[1:]) * 16
    subsequent_request_rate = subsequent_hit_tokens / subsequent_prompt_tokens

    expected = (len(results) - 1) / len(results) * subsequent_request_rate
    aggregate_token_ratio = (
        sum(result.hit_blocks for result in results) * 16
        / sum(result.prompt_len for result in results)
    )
    assert expected != pytest.approx(aggregate_token_ratio)
    assert helper(results, block_size=16) == pytest.approx(expected)


def test_changed_cpu_records_use_combined_replay():
    import tomllib

    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = {row["id"]: row for row in tomllib.load(stream)["record"]}
    for record_id, table_kind in [
        ("ch10-itl-p95-chunked-smollm2-135m-cpu", "itl"),
        ("ch10-ttft-long-chunked-smollm2-135m-cpu", "ttft"),
    ]:
        command = records[record_id]["command"]
        assert "--mode budget-combined" in command
        assert f"--table-kind {table_kind}" in command
        assert "ch10-long-mixed.jsonl" in command


def test_budget_combined_calibrates_with_one_unlimited_replay(monkeypatch):
    class Clock:
        def __init__(self):
            self.now = 0.0

        def __call__(self):
            return self.now

        def advance(self, seconds):
            self.now += seconds

    clock = Clock()
    calls = []
    emitted = []
    trace = _trace()
    trace["header"]["n"] = 4
    trace["rows"] = [
        dict(row, id=index) for index, row in enumerate(trace["rows"] * 2)
    ]

    def fake_serve(model, cfg, current_trace, **kwargs):
        del model, cfg
        rows = current_trace["rows"]
        calls.append({
            "n": len(rows),
            "has_clock": "clock" in kwargs,
            "token_budget": kwargs["token_budget"],
        })
        clock.advance(0.5)
        return [
            _result(True, 1.0, prompt_len=1024),
            _result(False, 1.0, prompt_len=128, itl=[0.1], between=[0]),
        ]

    monkeypatch.setattr(runner, "_load_model", lambda args: (object(), object(), "fp32"))
    monkeypatch.setattr(runner, "_selected_trace", lambda args: trace)
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {})
    monkeypatch.setattr(runner.time, "perf_counter", clock)
    monkeypatch.setattr(runner, "_emit", lambda table, table_out: emitted.append(table))
    monkeypatch.setattr(paged, "serve_offline", fake_serve)

    assert runner.main([
        "--mode", "budget-combined", "--table-kind", "itl",
        "--budgets", "512,256,64", "--trials", "2", "--utilization", "0.6",
        "--table-out", "ch10.json",
    ]) == 0

    calibration_calls = [call for call in calls if call["has_clock"]]
    assert [call["n"] for call in calibration_calls] == [len(trace["rows"])]
    assert [call["token_budget"] for call in calls] == [
        None, None, 512, 256, 64, 512, 256, 64, None,
    ]
    assert len(calls) == 1 + 2 * 4
    assert emitted[0]["meta"]["arrival"]["per_request_s"] == pytest.approx(0.125)
    assert emitted[0]["meta"]["round_order"] == [
        ["unlimited", "512", "256", "64"],
        ["512", "256", "64", "unlimited"],
    ]
