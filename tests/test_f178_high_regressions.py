"""Regression tests for F178 review HIGH findings."""

from contextlib import nullcontext
import hashlib
import json

import pytest


STAGE_COLUMNS = ["combo", "prefill", "decode", "sched", "other", "total"]


def _stage_row(combo, prefill, decode, sched, other, total):
    return {
        "combo": combo,
        "prefill": prefill,
        "decode": decode,
        "sched": sched,
        "other": other,
        "total": total,
    }


def _stage_table(rows):
    return {
        "columns": [{"name": name} for name in STAGE_COLUMNS],
        "rows": [[row[name] for name in STAGE_COLUMNS] for row in rows],
    }


def _input_metadata(table):
    payload = {"columns": table["columns"], "rows": table["rows"]}
    text = json.dumps(payload, ensure_ascii=False) + "\n"
    return {
        "command": (
            "python bench/run_ch12_stage_time.py --threads 4 --trials 5 "
            "--table-out ch12_stage_time.json"
        ),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def test_stage_time_trials_select_whole_row_and_retain_raw_measurements(monkeypatch, tmp_path):
    from bench import run_ch12_stage_time as runner
    from mie import cli

    calls = []

    def fake_run_stage_time(model, prompt_ids, output_len, *, repeats=3, **kwargs):
        index = len(calls)
        calls.append(index)
        prefill = 10.0 + 2.0 * index
        row = _stage_row("nocache", prefill, 5.0, 2.0, 23.0 - prefill, 30.0)
        return runner.build_stage_time_table(
            {"nocache": [row]},
            meta={"batch_size": 1, "repeats": repeats, "inputs": "DUMMY-stage"},
        )

    class FakeTokenizer:
        def encode(self, text):
            return [1]

    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(
        runner, "thread_metadata", lambda threads: {"requested_threads": threads}
    )
    monkeypatch.setattr(runner, "run_stage_time", fake_run_stage_time)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer", lambda *args: (object(), object(), FakeTokenizer())
    )

    assert runner.main([
        "--model", "DUMMY-model", "--prompt", "DUMMY-prompt",
        "--trials", "2", "--repeats", "1", "--threads", "1",
        "--table-out", "stage.json",
    ]) == 0

    document = json.loads((tmp_path / "stage.json").read_text(encoding="utf-8"))
    meta = json.loads((tmp_path / "stage.json.meta.json").read_text(encoding="utf-8"))
    measurements = meta["measurements"]["nocache"]
    assert len(calls) == 2
    assert set(document) == {"columns", "rows"}
    # Both trials have total 30, so the deterministic tie rule selects trial 1.
    assert document["rows"] == [["nocache", 10.0, 5.0, 2.0, 13.0, 30.0]]
    assert [sample["prefill"] for sample in measurements] == [10.0, 12.0]
    assert meta["trials"]["n"] == 2
    assert meta["trials"]["selected"] == [
        {"row": 0, "combo": "nocache", "trial": 1},
    ]
    prefill_cell = next(
        cell for cell in meta["trials"]["cells"]
        if cell["row"] == 0 and cell["column"] == "prefill"
    )
    assert prefill_cell == {
        "row": 0, "column": "prefill", "n": 2, "min": 10.0, "max": 12.0,
    }
    # repeats is the total raw sample count per combo after trial aggregation.
    assert meta["repeats"] == len(measurements) == 2


def test_amdahl_cli_merges_sidecar_and_preserves_trial_meta(monkeypatch, tmp_path, capsys):
    from bench import run_ch12_amdahl as runner

    baseline = _stage_row("nocache", 10.0, 5.0, 2.0, 13.0, 30.0)
    optimized = _stage_row("nocache+kv", 9.0, 5.0, 2.0, 14.0, 30.0)
    table = _stage_table([baseline, optimized])
    input_path = tmp_path / "stage.json"
    input_path.write_text(json.dumps(table), encoding="utf-8")

    trials_meta = {"n": 2, "min": 0.0, "max": 30.0, "cells": []}
    sidecar = {
        "batch_size": 1,
        "inputs": "DUMMY-input",
        **_input_metadata(table),
        "repeats": 2,
        "trials": trials_meta,
        "measurements": {
            "nocache": [baseline, baseline],
            # The optimized prefill samples are 0 and 18. Their mean is 9 and
            # sample spread is sqrt(162), so the 1 s improvement is not significant.
            "nocache+kv": [
                _stage_row("nocache+kv", 0.0, 5.0, 2.0, 23.0, 30.0),
                _stage_row("nocache+kv", 18.0, 5.0, 2.0, 5.0, 30.0),
            ],
        },
    }
    (tmp_path / "stage.json.meta.json").write_text(
        json.dumps(sidecar), encoding="utf-8"
    )
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())

    assert runner.main([
        "--inputs", str(input_path), "--input-id", "DUMMY-input",
        "--table-out", "amdahl.json", "--threads", "1",
    ]) == 0

    output = json.loads(capsys.readouterr().out)
    output_document = json.loads((tmp_path / "amdahl.json").read_text(encoding="utf-8"))
    output_meta = json.loads((tmp_path / "amdahl.json.meta.json").read_text(encoding="utf-8"))
    assert set(output_document) == {"columns", "rows"}
    for meta in (output["meta"], output_meta):
        assert meta["inputs"] == "DUMMY-input"
        assert meta["repeats"] == sidecar["repeats"]
        assert meta["trials"] == trials_meta
        assert meta["included_stages"] == {"nocache": [], "nocache+kv": []}
        assert meta["fraction_sum"]["nocache+kv"] == pytest.approx(0.0)


def test_amdahl_cli_rejects_missing_sidecar_for_sidecar_only_input(tmp_path):
    from bench import run_ch12_amdahl as runner

    row = _stage_row("nocache", 10.0, 5.0, 2.0, 13.0, 30.0)
    input_path = tmp_path / "stage.json"
    input_path.write_text(json.dumps(_stage_table([row])), encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        runner.main(["--inputs", str(input_path)])
    assert exc_info.value.code == 2


@pytest.mark.parametrize("sidecar_text", ["{", "[]"])
def test_amdahl_cli_rejects_invalid_sidecar(tmp_path, sidecar_text):
    from bench import run_ch12_amdahl as runner

    row = _stage_row("nocache", 10.0, 5.0, 2.0, 13.0, 30.0)
    input_path = tmp_path / "stage.json"
    input_path.write_text(json.dumps(_stage_table([row])), encoding="utf-8")
    (tmp_path / "stage.json.meta.json").write_text(sidecar_text, encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        runner.main(["--inputs", str(input_path)])
    assert exc_info.value.code == 2
