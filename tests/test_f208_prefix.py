"""F208 prefix TTFT sweep contracts using synthetic request results."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

import bench.run_ch10_prefix as prefix
import mie.engine.paged_serve as paged


def _args(trials=1):
    return SimpleNamespace(
        model="unused", dtype="fp32", device="cpu", threads=2,
        table_out="prefix.json", trials=trials,
    )


def _install_fakes(monkeypatch):
    calls = []
    emitted = []

    def fake_make_trace(**kwargs):
        ratio = kwargs.get("shared_prefix_ratio", 0.0)
        n = kwargs.get("n", 1)
        return {
            "header": {
                "shared_prefix_ratio": ratio,
                "measurement": n == prefix.SWEEP_N,
            },
            "rows": [{
                "id": index, "arrival": index * 0.5,
                "prompt_ids": [1] * 128, "output_len": 1, "long": False,
            } for index in range(prefix.SWEEP_N)],
        }

    def fake_serve(model, cfg, trace, **kwargs):
        del model, cfg
        ratio = trace["header"]["shared_prefix_ratio"]
        enabled = kwargs["prefix_cache"]
        calls.append({
            "trace": trace,
            "ratio": ratio,
            "prefix_cache": enabled,
        })
        return [
            SimpleNamespace(
                ttft_s=1.0 + ratio + (0.0 if enabled else 1.0),
                prefill_s=0.2 + ratio + (0.0 if enabled else 0.1),
                hit_blocks=2 if enabled and ratio > 0 else 0,
                prompt_len=128,
            ),
            SimpleNamespace(
                ttft_s=2.0 + ratio + (0.0 if enabled else 1.0),
                prefill_s=0.4 + ratio + (0.0 if enabled else 0.1),
                hit_blocks=2 if enabled and ratio > 0 else 0,
                prompt_len=128,
            ),
        ]

    monkeypatch.setattr(prefix, "_load_model", lambda args: (object(), object(), "fp32"))
    monkeypatch.setattr(prefix, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(prefix, "thread_metadata", lambda threads: {})
    monkeypatch.setattr(prefix, "_emit", lambda table, table_out: emitted.append(table))
    monkeypatch.setattr("bench.workload.make_trace", fake_make_trace)
    monkeypatch.setattr(paged, "serve_offline", fake_serve)
    return calls, emitted


def _names(table):
    return [column["name"] for column in table["columns"]]


def test_ttft_sweep_has_off_on_rows_and_prefill_hit_columns(monkeypatch):
    _calls, emitted = _install_fakes(monkeypatch)

    assert prefix._ttft_sweep(_args()) == 0

    table = emitted[-1]
    assert _names(table) == [
        "shared_prefix_ratio", "prefix_cache", "ttft_p50_s", "ttft_p95_s",
        "prefill_p50_s", "prefill_p95_s", "hit_token_ratio",
    ]
    assert len(table["rows"]) == 2 * len(prefix.SWEEP_RATIOS)
    assert [row[1] for row in table["rows"]] == ["false", "true"] * len(prefix.SWEEP_RATIOS)
    assert all(type(row[1]) is str for row in table["rows"])
    assert table["rows"][0][0] == table["rows"][1][0] == 0.0
    assert table["rows"][0][4] == pytest.approx(0.3)
    assert table["rows"][1][4] == pytest.approx(0.2)
    assert table["rows"][0][6] == 0.0
    assert table["rows"][3][6] > 0.0


def test_ttft_sweep_warms_up_once_and_alternates_trial_order(monkeypatch):
    calls, emitted = _install_fakes(monkeypatch)

    assert prefix._ttft_sweep(_args(trials=2)) == 0

    measurement_calls = [
        call for call in calls if call["trace"]["header"]["measurement"]
    ]
    warmup_calls = [
        call for call in calls if not call["trace"]["header"]["measurement"]
    ]
    arrival_lists = [
        [row["arrival"] for row in call["trace"]["rows"]]
        for call in calls
    ]
    assert arrival_lists[0] == [index * 0.5 for index in range(prefix.SWEEP_N)]
    assert all(value == arrival_lists[0] for value in arrival_lists)
    conditions = [
        (ratio, enabled)
        for ratio in prefix.SWEEP_RATIOS
        for enabled in (False, True)
    ]
    per_trial = len(conditions)
    assert len(warmup_calls) == 1
    assert len(measurement_calls) == 2 * per_trial
    assert [
        (call["ratio"], call["prefix_cache"])
        for call in measurement_calls[:per_trial]
    ] == conditions
    assert [
        (call["ratio"], call["prefix_cache"])
        for call in measurement_calls[per_trial:]
    ] == list(reversed(conditions))

    for ratio in prefix.SWEEP_RATIOS:
        pair = [
            call["trace"] for call in measurement_calls[:per_trial]
            if call["ratio"] == ratio
        ]
        assert len(pair) == 2
        assert pair[0] is pair[1]

    # 실행 순서를 바꿔도 집계 표는 기본 행 순서를 유지한다.
    assert [row[1] for row in emitted[-1]["rows"]] == ["false", "true"] * len(prefix.SWEEP_RATIOS)
    assert all(type(row[1]) is str for row in emitted[-1]["rows"])
