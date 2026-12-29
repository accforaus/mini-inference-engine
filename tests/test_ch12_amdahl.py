"""ch12 Amdahl calculations, vectors, and injected stage-time records."""

import hashlib
import json
import math
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
INPUT_ID = "ch12-stage-time-smollm2-135m-cpu"
STAGE_COLUMNS = ["combo", "prefill", "decode", "sched", "other", "total"]
STAGE_COMMAND = (
    "python bench/run_ch12_stage_time.py --threads 4 --trials 5 "
    "--table-out ch12_stage_time.json"
)


def _table_sha256(document):
    payload = {"columns": document["columns"], "rows": document["rows"]}
    text = json.dumps(payload, ensure_ascii=False) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stage_row(combo, prefill, decode, sched, other, total=None):
    if total is None:
        total = math.fsum((prefill, decode, sched, other))
    return {
        "combo": combo,
        "prefill": prefill,
        "decode": decode,
        "sched": sched,
        "other": other,
        "total": total,
    }


def _stage_document(rows, measurements=None):
    document = {
        "columns": [{"name": name} for name in STAGE_COLUMNS],
        "rows": [[row[name] for name in STAGE_COLUMNS] for row in rows],
        "meta": {
            "inputs": INPUT_ID,
            "batch_size": 1,
            "measurements": measurements or {},
        },
    }
    document["meta"].update({
        "command": STAGE_COMMAND,
        "sha256": _table_sha256(document),
    })
    return document


def test_amdahl_speedup_uses_fraction_and_speedup_axes():
    from sim.amdahl import amdahl_speedup

    # denominator = (1 - .2 - .3) + .2/2 + .3/5 = .66
    assert amdahl_speedup([0.2, 0.3], [2.0, 5.0]) == pytest.approx(1 / 0.66)


def test_amdahl_limit_and_full_coverage_null():
    from sim.amdahl import amdahl_limit

    assert amdahl_limit([0.25, 0.5]) == pytest.approx(4.0)
    assert amdahl_limit([0.2, 0.8]) is None
    assert amdahl_limit([0.1, 0.2, 0.7]) is None
    assert amdahl_limit([]) == pytest.approx(1.0)


def test_combine_stage_speedups_combines_pairs_without_changing_inputs():
    from sim.amdahl import amdahl_speedup, combine_stage_speedups

    stages = [(0.2, 2.0), (0.3, 5.0)]
    original = list(stages)
    assert combine_stage_speedups(stages) == pytest.approx(
        amdahl_speedup([0.2, 0.3], [2.0, 5.0])
    )
    assert stages == original


@pytest.mark.parametrize(
    "fractions,speedups",
    [
        ([-0.1], [2.0]),
        ([1.1], [2.0]),
        ([0.8, 0.3], [2.0, 2.0]),
        ([0.2], [0.0]),
        ([0.2], [-2.0]),
        ([0.2, 0.3], [2.0]),
        ([True], [2.0]),
        ([float("nan")], [2.0]),
    ],
)
def test_amdahl_functions_reject_invalid_inputs(fractions, speedups):
    from sim.amdahl import amdahl_speedup

    with pytest.raises((TypeError, ValueError)):
        amdahl_speedup(fractions, speedups)


def test_amdahl_vectors_are_generated_and_recomputable():
    from sim import make_vectors
    from sim.amdahl import amdahl_limit, amdahl_speedup, combine_stage_speedups

    documents = make_vectors.build()
    assert "amdahl.json" in documents
    document = json.loads(documents["amdahl.json"])
    assert document["generator"] == "sim/make_vectors.py"
    assert len(document["cases"]) >= 4
    functions = {
        "amdahl_speedup": amdahl_speedup,
        "amdahl_limit": amdahl_limit,
        "combine_stage_speedups": combine_stage_speedups,
    }
    seen = set()
    for case in document["cases"]:
        func = functions[case["func"]]
        if func is amdahl_speedup:
            actual = func(case["input"]["fractions"], case["input"]["speedups"])
            expected = case["expected"]["speedup"]
        elif func is amdahl_limit:
            actual = func(case["input"]["fractions"])
            expected = case["expected"]["limit"]
        else:
            actual = func(case["input"]["stages"])
            expected = case["expected"]["speedup"]
        if expected is None:
            assert actual is None
        else:
            assert actual == pytest.approx(expected, abs=1e-12, rel=1e-12)
        seen.add(case["func"])
    assert seen == set(functions)


def test_amdahl_table_uses_only_improved_stages_with_repeat_variance():
    from bench.run_ch12_amdahl import build_amdahl_table

    baseline = _stage_row("nocache", 8, 4, 2, 6, 20)
    optimized = _stage_row("nocache+kv", 4, 3.5, 2, 6, 15.5)
    measurements = {
        "nocache": [baseline, baseline],
        "nocache+kv": [
            _stage_row("nocache+kv", 4, 3, 2, 6.5, 15.5),
            _stage_row("nocache+kv", 4, 4, 2, 5.5, 15.5),
        ],
    }
    table = build_amdahl_table(_stage_document([baseline, optimized], measurements))

    assert [column["name"] for column in table["columns"]] == [
        "combo", "predicted_speedup", "measured_latency_ratio", "limit_speedup",
    ]
    assert table["meta"]["inputs"] == INPUT_ID
    assert table["rows"][0] == ["nocache", 1.0, 1.0, 1.0]
    combo = table["rows"][1]
    # prefill alone is outside the repeat spread. decode's 0.5 s mean change is
    # inside its sample spread, and other is never an Amdahl target.
    assert combo[1] == pytest.approx(1.25)
    assert combo[2] == pytest.approx(20 / 15.5)
    assert combo[3] == pytest.approx(1 / 0.6)


def test_amdahl_table_excludes_other_and_serializes_full_coverage_as_null():
    from bench.run_ch12_amdahl import build_amdahl_table

    baseline = _stage_row("nocache", 5, 3, 2, 0, 10)
    optimized = _stage_row("nocache+kv", 2.5, 1.5, 1, 0, 5)
    table = build_amdahl_table(_stage_document([baseline, optimized]))

    assert table["rows"][1][1] == pytest.approx(2.0)
    assert table["rows"][1][2] == pytest.approx(2.0)
    assert table["rows"][1][3] is None
    json.dumps(table, allow_nan=False)


def test_amdahl_table_excludes_other_and_returns_null_when_no_target_improves():
    from bench.run_ch12_amdahl import build_amdahl_table

    baseline = _stage_row("nocache", 8, 4, 2, 6, 20)
    optimized = _stage_row("nocache+kv", 8, 4, 2, 10, 24)
    table = build_amdahl_table(_stage_document([baseline, optimized]))

    assert table["rows"][1][1] is None
    assert table["rows"][1][2] == pytest.approx(20 / 24)
    assert table["rows"][1][3] is None
    assert table["meta"]["null_reasons"] == [{
        "combo": "nocache+kv",
        "fields": ["predicted_speedup", "limit_speedup"],
        "reason": "no stage improved beyond the repeat-sample noise",
    }]


def test_amdahl_table_rejects_a_stage_sum_that_does_not_match_total():
    from bench.run_ch12_amdahl import build_amdahl_table

    row = _stage_row("nocache", 8, 4, 2, 6, 21)
    with pytest.raises(ValueError):
        build_amdahl_table(_stage_document([row]))


def test_amdahl_cli_rejects_missing_input_before_loading_a_model(monkeypatch):
    from bench import run_ch12_amdahl
    from mie import cli

    loaded = []
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", lambda *args: loaded.append(args))
    with pytest.raises(SystemExit) as exc_info:
        run_ch12_amdahl.main(["--inputs", "does-not-exist.json"])
    assert exc_info.value.code == 2
    assert loaded == []


def test_amdahl_cli_reads_injected_stage_json(tmp_path, capsys):
    from bench import run_ch12_amdahl

    row = _stage_row("nocache", 8, 4, 2, 6, 20)
    path = tmp_path / "stage.json"
    path.write_text(json.dumps(_stage_document([row])), encoding="utf-8")

    assert run_ch12_amdahl.main(["--inputs", str(path)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert [column["name"] for column in output["columns"]] == [
        "combo", "predicted_speedup", "measured_latency_ratio", "limit_speedup",
    ]
    assert output["rows"] == [["nocache", 1.0, 1.0, 1.0]]
    assert output["meta"]["inputs"] == INPUT_ID


def test_amdahl_input_rejects_a_different_input_id():
    from bench.run_ch12_amdahl import build_amdahl_table

    row = _stage_row("nocache", 8, 4, 2, 6, 20)
    document = _stage_document([row])
    with pytest.raises(ValueError, match="id"):
        build_amdahl_table(document, input_id="another-stage-time-record")


@pytest.mark.parametrize(
    "field,value",
    [
        ("command", "python bench/run_ch12_stage_time.py --threads 1"),
        ("sha256", "0" * 64),
        ("batch_size", 2),
    ],
)
def test_amdahl_input_rejects_mismatched_command_hash_and_batch(field, value):
    from bench.run_ch12_amdahl import build_amdahl_table

    row = _stage_row("nocache", 8, 4, 2, 6, 20)
    document = _stage_document([row])
    document["meta"][field] = value
    with pytest.raises(ValueError):
        build_amdahl_table(document)


def test_amdahl_input_hash_covers_row_values_not_just_metadata():
    from bench.run_ch12_amdahl import build_amdahl_table

    row = _stage_row("nocache", 8, 4, 2, 6, 20)
    document = _stage_document([row])
    document["rows"][0][1] += 1
    document["rows"][0][4] -= 1
    with pytest.raises(ValueError, match="sha256"):
        build_amdahl_table(document)


def test_amdahl_noise_only_row_is_null_with_a_reason_not_one():
    from bench.run_ch12_amdahl import build_amdahl_table

    baseline = _stage_row("nocache", 8, 4, 2, 6, 20)
    optimized = _stage_row("nocache+kv", 8, 4, 2, 6, 20)
    measurements = {
        "nocache": [baseline, baseline],
        "nocache+kv": [optimized, optimized],
    }
    table = build_amdahl_table(_stage_document(
        [baseline, optimized], measurements,
    ))

    assert table["rows"][0][1:] == [1.0, 1.0, 1.0]
    assert table["rows"][1][1] is None
    assert table["rows"][1][2] == pytest.approx(1.0)
    assert table["rows"][1][3] is None
    assert table["meta"]["null_reasons"] == [{
        "combo": "nocache+kv",
        "fields": ["predicted_speedup", "limit_speedup"],
        "reason": "no stage improved beyond the repeat-sample noise",
    }]
