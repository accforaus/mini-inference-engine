"""F178 decision 5 stdout argument and value aggregation regressions."""

import argparse
import json
from contextlib import nullcontext

import pytest


def test_ch16_saturation_rejects_repeated_plain_stdout_before_measurement(monkeypatch, capsys):
    from bench import run_ch16_saturation as runner

    calls = []

    def fake_sweep(*args, **kwargs):
        calls.append((args, kwargs))
        return []

    monkeypatch.setattr(runner, "run_sweep", fake_sweep)
    with pytest.raises(SystemExit) as exc_info:
        runner._cli(["--trace", "unused.jsonl", "--rates", "1", "--trials", "2"])

    assert exc_info.value.code == 2
    assert calls == []
    error = capsys.readouterr().err
    assert "--table-out" in error
    assert "--json" not in error


def test_ch13_table_rejects_repeated_plain_stdout_before_measurement(monkeypatch, capsys):
    from bench import run_ch13_quant as runner

    calls = []

    def fake_mode(args, weights):
        calls.append((args, weights))
        print("weights  kv_dtype  ppl")
        print("fp32  full  1.0")
        return 0

    monkeypatch.setattr(runner, "_mode_ppl", fake_mode)
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    with pytest.raises(SystemExit) as exc_info:
        runner.main(["--mode", "ppl", "--weights", "fp32", "--trials", "2"])

    assert exc_info.value.code == 2
    assert calls == []
    error = capsys.readouterr().err
    assert "--table-out" in error
    assert "--json" in error


def test_ch13_scalar_json_aggregates_value_only_trials(monkeypatch, capsys):
    from bench import run_ch13_quant as runner

    rates = iter([0.25, 0.75])
    calls = []

    def fake_load(*args, **kwargs):
        return object(), object(), object()

    def fake_greedy_agree(*args, **kwargs):
        calls.append((args, kwargs))
        return {"rate": next(rates), "matches": 1, "n": 4}

    monkeypatch.setattr(runner, "_load", fake_load)
    monkeypatch.setattr(runner, "greedy_agree", fake_greedy_agree)
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())

    assert runner.main([
        "--mode", "greedy-agree", "--weights", "fp32", "--json", "--trials", "2",
    ]) == 0
    assert len(calls) == 2
    output = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert output == {
        "value": 0.5,
        "stats": {"n": 2, "min": 0.25, "max": 0.75},
    }


@pytest.mark.parametrize("outputs", [
    [json.dumps({"value": "not-a-number"}), json.dumps({"value": 2})],
    [json.dumps({"value": True}), json.dumps({"value": 2})],
    [
        json.dumps({"value": 1}) + "\n" + json.dumps({"value": 2}),
        json.dumps({"value": 3}),
    ],
])
def test_value_only_stdout_requires_one_numeric_value_per_trial(outputs, capsys):
    from bench import trials

    parser = argparse.ArgumentParser()
    with pytest.raises(SystemExit) as exc_info:
        trials._aggregate_stdout(parser, outputs)

    assert exc_info.value.code == 2
    error = capsys.readouterr().err
    assert "trial" in error
    assert "value" in error


def test_mixed_table_and_value_stdout_keeps_shape_error(capsys):
    from bench import trials

    parser = argparse.ArgumentParser()
    with pytest.raises(SystemExit) as exc_info:
        trials._aggregate_stdout(parser, [
            json.dumps({"columns": [{"name": "x"}], "rows": [[1]]}),
            json.dumps({"value": 2}),
        ])

    assert exc_info.value.code == 2
    assert "trial마다 표 형태가 다르다" in capsys.readouterr().err
