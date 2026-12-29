"""Interaction calculations and computed-record contracts for ch12."""

from contextlib import nullcontext
import copy
import json

import pytest

from ch12_interaction_fixtures import (
    INPUT_COMMAND,
    INPUT_ID,
    make_ablation_table,
    make_input_document,
    table_sha256,
)


COLUMNS = ["metric", "median", "min", "max", "sign_changed"]


def test_interaction_is_computed_per_round_before_summary():
    from bench.run_ch12_interaction import compute_interactions

    values = compute_interactions(make_input_document())

    # TTFT: [4, 4, 14, 4, 14] - 8 - 5 + [14, 4, 4, 14, 4].
    assert values["ttft_p50_s"] == pytest.approx([5, -5, 5, 5, 5])
    # TPOT: [4, 4, 14, 4, 14] - 10 - 5 + [24, 14, 14, 24, 14].
    assert values["tpot_p95_s"] == pytest.approx([13, 3, 13, 13, 13])


def test_interaction_table_summarizes_round_values_and_numeric_sign_change():
    from bench.run_ch12_interaction import build_interaction_table

    table = build_interaction_table(make_input_document())

    assert [column["name"] for column in table["columns"]] == COLUMNS
    assert [row[0] for row in table["rows"]] == ["ttft_p50_s", "tpot_p95_s"]
    ttft, tpot = table["rows"]
    assert ttft[1:4] == pytest.approx([5, -5, 5])
    assert ttft[4] == 1
    assert tpot[1:4] == pytest.approx([13, 3, 13])
    assert tpot[4] == 0
    for row in table["rows"]:
        for cell in row:
            assert cell is None or isinstance(cell, (str, int, float))
            assert not isinstance(cell, bool)
    json.dumps(table, allow_nan=False)


def test_interaction_summary_is_not_a_difference_of_medians():
    from bench.run_ch12_interaction import build_interaction_table

    table = build_interaction_table(make_input_document())

    # Medians of the four raw series would give TTFT -5 and TPOT 3.  The
    # required per-round calculation instead gives 5 and 13 respectively.
    assert table["rows"][0][1] == pytest.approx(5)
    assert table["rows"][1][1] == pytest.approx(13)


@pytest.mark.parametrize(
    "values,expected",
    [
        ([0, 4], 0),
        ([0, -4], 0),
        ([0, 0], 0),
        ([-4, -2], 0),
        ([-4, 4], 1),
    ],
)
def test_interaction_summary_sign_changed_boundaries(values, expected):
    from bench.run_ch12_interaction import _summary

    sign_changed = _summary(values)[3]

    assert sign_changed == expected
    assert type(sign_changed) is int


def test_interaction_cli_writes_computed_table_and_sidecar(tmp_path, monkeypatch, capsys):
    from bench import run_ch12_interaction as runner

    document = make_input_document()
    meta = document.pop("meta")
    input_path = tmp_path / "ablation.json"
    input_path.write_text(
        json.dumps({"columns": document["columns"], "rows": document["rows"]}),
        encoding="utf-8",
    )
    (tmp_path / "ablation.json.meta.json").write_text(
        json.dumps(meta), encoding="utf-8",
    )
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {"requested_threads": threads})

    assert runner.main([
        "--inputs", str(input_path), "--input-id", INPUT_ID,
        "--threads", "4", "--table-out", "interaction.json",
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert [column["name"] for column in output["columns"]] == COLUMNS
    assert output["meta"]["inputs"] == INPUT_ID
    written = json.loads((tmp_path / "interaction.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in written["columns"]] == COLUMNS
    assert written["rows"] == output["rows"]
    sidecar = json.loads((tmp_path / "interaction.json.meta.json").read_text(encoding="utf-8"))
    assert sidecar["inputs"] == INPUT_ID


@pytest.mark.parametrize("use_mie_cli", [False, True])
def test_ablation_cli_stamps_the_input_identity_needed_by_interaction(
    tmp_path, monkeypatch, capsys, use_mie_cli,
):
    from bench import run_ch12_ablation as ablation
    from mie import cli

    document = make_ablation_table()
    monkeypatch.setattr(ablation, "run_ablation", lambda *args, **kwargs: copy.deepcopy(document))
    monkeypatch.setattr(ablation, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(ablation, "thread_metadata", lambda threads: {})
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer", lambda *args: (object(), object(), None)
    )
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    arguments = [
        "--trace", "bench/traces/ch12-sharedprefix.jsonl",
        "--steps", "nocache,kv,static,continuous,paged,prefix,chunked",
        "--threads", "4", "--trials", "5",
        "--table-out", "ch12_ablation_sharedprefix.json",
    ]
    if use_mie_cli:
        assert cli.main(["bench", "ablation", *arguments]) == 0
    else:
        assert ablation.main(arguments) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["meta"]["inputs"] == INPUT_ID
    assert output["meta"]["command"] == INPUT_COMMAND
    assert output["meta"]["sha256"] == table_sha256(output)


def test_interaction_rejects_missing_measurements():
    from bench.run_ch12_interaction import build_interaction_table

    document = make_input_document()
    del document["meta"]["measurements"]
    with pytest.raises(ValueError, match="measurements"):
        build_interaction_table(document, input_id=INPUT_ID)


def test_interaction_rejects_missing_required_raw_value():
    from bench.run_ch12_interaction import build_interaction_table

    document = make_input_document()
    del document["meta"]["measurements"]["cumulative"]["paged"][2]["ttft_p50_s"]
    with pytest.raises(ValueError, match="ttft_p50_s"):
        build_interaction_table(document, input_id=INPUT_ID)


@pytest.mark.parametrize(
    "field,value",
    [
        ("inputs", "another-ablation-record"),
        ("command", "python bench/run_ch12_ablation.py --threads 1"),
        ("sha256", "0" * 64),
    ],
)
def test_interaction_rejects_mismatched_input_identity(field, value):
    from bench.run_ch12_interaction import build_interaction_table

    document = make_input_document()
    document["meta"][field] = value
    with pytest.raises(ValueError):
        build_interaction_table(document, input_id=INPUT_ID)


def test_interaction_rejects_misaligned_round_counts():
    from bench.run_ch12_interaction import build_interaction_table

    document = make_input_document()
    document["meta"]["measurements"]["removal"][
        "nocache+kv+static+continuous+paged+chunked"
    ].pop()
    with pytest.raises(ValueError, match="회차"):
        build_interaction_table(document, input_id=INPUT_ID)


def test_interaction_accepts_normal_rotated_round_order():
    from bench.run_ch12_interaction import compute_interactions

    document = make_input_document()

    values = compute_interactions(document, input_id=INPUT_ID)

    assert len(values["ttft_p50_s"]) == len(document["meta"]["round_order"])


def test_interaction_rejects_missing_round_order():
    from bench.run_ch12_interaction import build_interaction_table

    document = make_input_document()
    del document["meta"]["round_order"]

    with pytest.raises(ValueError, match="round_order"):
        build_interaction_table(document, input_id=INPUT_ID)


def test_interaction_rejects_reversed_round_order():
    from bench.run_ch12_interaction import build_interaction_table

    document = make_input_document()
    document["meta"]["round_order"] = [
        list(reversed(order)) for order in document["meta"]["round_order"]
    ]

    with pytest.raises(ValueError, match="round_order"):
        build_interaction_table(document, input_id=INPUT_ID)


def test_interaction_rejects_different_round_combo_order():
    from bench.run_ch12_interaction import build_interaction_table

    document = make_input_document()
    order = document["meta"]["round_order"][0]
    order[0], order[1] = order[1], order[0]

    with pytest.raises(ValueError, match="round_order"):
        build_interaction_table(document, input_id=INPUT_ID)


@pytest.mark.parametrize("outer", [False, True])
def test_interaction_rejects_round_order_length_mismatch(outer):
    from bench.run_ch12_interaction import build_interaction_table

    document = make_input_document()
    if outer:
        document["meta"]["round_order"].pop()
    else:
        document["meta"]["round_order"][0].pop()

    with pytest.raises(ValueError, match="round_order"):
        build_interaction_table(document, input_id=INPUT_ID)
