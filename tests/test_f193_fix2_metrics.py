"""F193 fix2 ch10 prefill-between ITL metric and table contracts."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

import bench.run_ch10_chunked as runner
import mie.engine.paged_serve as paged


PREFILL_COLUMNS = [
    "prefill_tokens_between_p50",
    "prefill_tokens_between_p95",
    "prefill_tokens_between_max",
]


def _results():
    return [
        SimpleNamespace(
            long=True, ttft_s=1.0, itl_s=[0.1, 0.2],
            prefill_tokens_between=[100, 101],
        ),
        SimpleNamespace(
            long=False, ttft_s=2.0, itl_s=[0.3, 0.4, 0.5],
            prefill_tokens_between=[1, 2, 3],
        ),
        SimpleNamespace(
            long=False, ttft_s=3.0, itl_s=[0.6],
            prefill_tokens_between=[4],
        ),
    ]


def _args(**overrides):
    values = {
        "model": "unused", "dtype": "fp32", "device": "cpu", "threads": 2,
        "budgets": "512", "token_budget": None, "table_out": None,
        "trace": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_metrics_use_the_same_other_request_itl_population_as_n_itl():
    results = _results()
    metrics = runner._metrics(results)
    non_long = [result for result in results if not result.long]

    assert metrics["n_itl"] == sum(len(result.itl_s) for result in non_long)
    assert metrics["n_itl"] == sum(
        len(result.prefill_tokens_between) for result in non_long
    )
    assert metrics["n_itl"] == 4
    assert metrics["prefill_tokens_between_p50"] == 2
    assert metrics["prefill_tokens_between_p95"] == 4
    assert metrics["prefill_tokens_between_max"] == 4
    assert not {
        "waited_prefill_tokens_p50", "waited_prefill_tokens_p95",
        "waited_prefill_tokens_max", "n_wait",
    }.intersection(metrics)


def test_metrics_rejects_misaligned_itl_and_prefill_samples():
    results = _results()
    results[1].prefill_tokens_between = [1, 2]

    with pytest.raises(ValueError, match="ITL"):
        runner._metrics(results)


def test_itl_sweep_columns_and_rows_use_prefill_between_metrics(monkeypatch):
    monkeypatch.setattr(runner, "_load_model", lambda args: (object(), object(), "fp32"))
    monkeypatch.setattr(runner, "_long_trace", lambda *args, **kwargs: {"rows": []})
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {})
    monkeypatch.setattr(paged, "serve_offline", lambda *args, **kwargs: _results())

    table = runner._itl_budget_sweep(_args())

    assert [column["name"] for column in table["columns"]] == [
        "token_budget", "itl_p95_s", *PREFILL_COLUMNS, "n_long", "n_itl",
    ]
    assert table["rows"] == [[512, 0.6, 2, 4, 4, 1, 4]]


def test_compare_rows_append_prefill_between_values(monkeypatch):
    monkeypatch.setattr(paged, "serve_offline", lambda *args, **kwargs: _results())

    rows = runner._compare_rows(
        object(), object(), object(), {"rows": []}, _args(),
        config_column="token_budget", flag_column="token_budget",
        include_sample_counts=True,
    )

    assert rows == [
        ["unlimited", 1.0, 1.0, 0.6, 2, 4, 4, 1, 4],
        ["512", 1.0, 1.0, 0.6, 2, 4, 4, 1, 4],
    ]
