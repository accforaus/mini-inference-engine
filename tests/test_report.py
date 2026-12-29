"""mie.report의 표 JSON 쓰기 확인.

표 파일은 증거 수집 도구가 실행마다 만들어 넘기는 임시 디렉터리($EVIDENCE_TABLE_DIR) 아래에
이름 그대로 쓴다. 키는 "columns"와 "rows"뿐이다.
"""

import json

import pytest

import mie.report as report


STAGE_TIME_COLUMNS = ["combo", "prefill", "decode", "sched", "other", "total"]
PHASE_COLUMNS = [
    "prompt_len", "batch", "n", "ttft_ms", "tpot_ms", "itl_ms", "e2e_ms",
    "tokens_per_second",
]


def _stage_table(rows):
    return {
        "columns": [{"name": name} for name in STAGE_TIME_COLUMNS],
        "rows": [list(row) for row in rows],
    }


def _stage_row(combo, prefill, decode, sched, other):
    return [combo, prefill, decode, sched, other, prefill + decode + sched + other]


def _phase_row(ttft_ms, tpot_ms, *, batch=1):
    e2e_ms = ttft_ms + 3 * tpot_ms
    return [
        128, batch, 30, ttft_ms, tpot_ms, tpot_ms, e2e_ms,
        batch * 4 / (e2e_ms / 1000),
    ]


def _phase_table(rows, *, columns=None):
    return {
        "columns": [{"name": name} for name in (columns or PHASE_COLUMNS)],
        "rows": rows,
    }


def test_table_path_uses_evidence_table_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert report.table_path("step_latency.json") == tmp_path / "step_latency.json"


def test_table_path_rejects_separator_or_missing_env(monkeypatch, tmp_path):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        report.table_path("a/b.json")
    with pytest.raises(ValueError):
        report.table_path("../a.json")
    monkeypatch.delenv("EVIDENCE_TABLE_DIR")
    with pytest.raises(ValueError):
        report.table_path("step_latency.json")


def test_write_table_has_only_columns_and_rows(monkeypatch, tmp_path):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    columns = [{"name": "position", "unit": "token"}, {"name": "median", "unit": "ms"}]
    rows = [[11, 1.5], [12, 2.5]]
    got = report.write_table("t.json", columns, rows)
    assert got == tmp_path / "t.json"
    doc = json.loads(got.read_text(encoding="utf-8"))
    assert set(doc) == {"columns", "rows"}
    assert doc["columns"] == columns
    assert doc["rows"] == rows
    assert not (tmp_path / "t.json.meta.json").exists()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_write_table_rejects_non_finite_json_numbers(monkeypatch, tmp_path, value):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    with pytest.raises(ValueError, match="Out of range float values"):
        report.write_table("nonfinite.json", [{"name": "value"}], [[value]])

    assert not (tmp_path / "nonfinite.json").exists()


@pytest.mark.parametrize("writer_name", ["write_table", "write_table_with_meta_sidecar"])
@pytest.mark.parametrize("value", [True, ["x"], {"x": 1}])
def test_public_writers_reject_non_scalar_cells(monkeypatch, tmp_path, writer_name, value):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    writer = getattr(report, writer_name)
    columns = [{"name": "row_name"}, {"name": "value"}]
    rows = [["ok", 1], ["bad", value]]

    with pytest.raises(ValueError) as exc_info:
        writer("invalid.json", columns, rows, {"gpu_index": 2})

    message = str(exc_info.value)
    assert "행 1" in message
    assert "bad" in message
    assert "value" in message
    assert not (tmp_path / "invalid.json").exists()
    assert not (tmp_path / "invalid.json.meta.json").exists()


def test_write_table_writes_meta_to_sibling_file(monkeypatch, tmp_path):
    # 메타는 표 파일 안에 넣지 않고 형제 파일 <이름>.meta.json에 쓴다(F172).
    # 증거 스키마는 표 문서에서 columns·rows 외 키를 거부한다(evidence.schema.json).
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    columns = [{"name": "stage"}]
    rows = [["loaded"]]
    meta = {"requested_threads": 4, "torch_threads": 4}
    got = report.write_table("memory_rss.json", columns, rows, meta)
    doc = json.loads(got.read_text(encoding="utf-8"))
    assert set(doc) == {"columns", "rows"}
    sibling = tmp_path / "memory_rss.json.meta.json"
    assert sibling.is_file()
    assert json.loads(sibling.read_text(encoding="utf-8")) == meta


def test_write_table_with_meta_sidecar_separates_engine_meta(monkeypatch, tmp_path):
    # F170 엔진 호출부(ch11 일괄·ch12 비교)의 메타 분리 의도를 유지한다. 원래 시험은
    # 표 안 meta를 단정했지만 증거 스키마가 표 문서에서 columns·rows 외 키를 거부하므로
    # (F172) 같은 시나리오를 형제 파일 계약으로 검사한다.
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    columns = [{"name": "stage"}]
    rows = [["loaded"]]
    got = report.write_table_with_meta_sidecar("legacy.json", columns, rows, {"gpu_index": 2})
    doc = json.loads(got.read_text(encoding="utf-8"))
    assert set(doc) == {"columns", "rows"}
    sibling = tmp_path / "legacy.json.meta.json"
    assert sibling.is_file()
    assert json.loads(sibling.read_text(encoding="utf-8")) == {"gpu_index": 2}


def test_stage_time_trials_choose_median_total_whole_row_per_combo():
    tables = [
        _stage_table([
            _stage_row("a", 1, 1, 1, 1),
            _stage_row("b", 25, 25, 25, 25),
        ]),
        _stage_table([
            _stage_row("a", 2, 100, 100, 100),
            _stage_row("b", 10, 10, 10, 20),
        ]),
        _stage_table([
            _stage_row("a", 100, 2, 2, 2),
            _stage_row("b", 1, 2, 3, 34),
        ]),
    ]

    result = report.median_trial_tables(tables)

    assert result["rows"] == [
        ["a", 100, 2, 2, 2, 106],
        ["b", 10, 10, 10, 20, 50],
    ]
    assert result["meta"]["trials"]["n"] == 3
    assert result["meta"]["trials"]["selected"] == [
        {"row": 0, "combo": "a", "trial": 3},
        {"row": 1, "combo": "b", "trial": 2},
    ]
    cells = {
        (cell["row"], cell["column"]): cell
        for cell in result["meta"]["trials"]["cells"]
    }
    assert cells[(0, "total")] == {
        "row": 0, "column": "total", "n": 3, "min": 4, "max": 302,
    }
    assert cells[(0, "prefill")]["n"] == 3
    assert cells[(0, "prefill")]["min"] == 1
    assert cells[(0, "prefill")]["max"] == 100


def test_stage_time_trials_even_count_chooses_lower_middle_total():
    tables = [
        _stage_table([_stage_row("a", 10, 10, 10, 10)]),
        _stage_table([_stage_row("a", 2, 2, 2, 4)]),
        _stage_table([_stage_row("a", 5, 5, 10, 10)]),
        _stage_table([_stage_row("a", 4, 4, 6, 6)]),
    ]

    result = report.median_trial_tables(tables)

    assert result["rows"] == [["a", 4, 4, 6, 6, 20]]
    assert result["meta"]["trials"]["selected"] == [
        {"row": 0, "combo": "a", "trial": 4},
    ]


def test_stage_time_trials_tie_uses_earliest_trial():
    tables = [
        _stage_table([_stage_row("a", 1, 2, 3, 4)]),
        _stage_table([_stage_row("a", 4, 3, 2, 1)]),
        _stage_table([_stage_row("a", 5, 1, 1, 3)]),
    ]

    result = report.median_trial_tables(tables)

    assert result["rows"] == [["a", 1, 2, 3, 4, 10]]
    assert result["meta"]["trials"]["selected"] == [
        {"row": 0, "combo": "a", "trial": 1},
    ]


def test_near_stage_time_axis_keeps_cell_medians():
    columns = [{"name": name} for name in [*STAGE_TIME_COLUMNS, "extra"]]
    tables = [
        {"columns": columns, "rows": [["a", 1, 1, 1, 1, 4, 100]]},
        {"columns": columns, "rows": [["a", 2, 100, 100, 100, 302, 200]]},
        {"columns": columns, "rows": [["a", 100, 2, 2, 2, 106, 300]]},
    ]

    result = report.median_trial_tables(tables)

    assert result["rows"] == [["a", 2, 2, 2, 2, 106, 200]]
    assert "selected" not in result["meta"]["trials"]


def test_phase_trials_choose_median_e2e_whole_row():
    tables = [
        _phase_table([_phase_row(100, 1)]),
        _phase_table([_phase_row(10, 4)]),
        _phase_table([_phase_row(30, 8)]),
    ]

    result = report.median_trial_tables(tables)

    assert result["rows"] == [tables[2]["rows"][0]]
    assert result["meta"]["trials"]["n"] == 3
    assert result["meta"]["trials"]["selected"] == [
        {"row": 0, "prompt_len": 128, "batch": 1, "trial": 3},
    ]
    row = dict(zip(PHASE_COLUMNS, result["rows"][0]))
    assert row["e2e_ms"] == row["ttft_ms"] + 3 * row["tpot_ms"]
    assert row["tokens_per_second"] == pytest.approx(4 / (row["e2e_ms"] / 1000))
    cells = {
        (cell["row"], cell["column"]): cell
        for cell in result["meta"]["trials"]["cells"]
    }
    assert cells[(0, "e2e_ms")] == {
        "row": 0, "column": "e2e_ms", "n": 3, "min": 22, "max": 103,
    }


def test_phase_trials_even_count_uses_lower_middle_e2e():
    tables = [
        _phase_table([_phase_row(7, 1)]),
        _phase_table([_phase_row(14, 2)]),
        _phase_table([_phase_row(21, 3)]),
        _phase_table([_phase_row(28, 4)]),
    ]

    result = report.median_trial_tables(tables)

    assert result["rows"] == [tables[1]["rows"][0]]
    assert result["meta"]["trials"]["selected"] == [
        {"row": 0, "prompt_len": 128, "batch": 1, "trial": 2},
    ]


def test_phase_trials_tie_uses_earliest_trial():
    tables = [
        _phase_table([_phase_row(1, 3)]),
        _phase_table([_phase_row(4, 2)]),
        _phase_table([_phase_row(5, 5)]),
    ]

    result = report.median_trial_tables(tables)

    assert result["rows"] == [tables[0]["rows"][0]]
    assert result["meta"]["trials"]["selected"] == [
        {"row": 0, "prompt_len": 128, "batch": 1, "trial": 1},
    ]


def test_near_phase_axis_keeps_cell_medians():
    columns = [*PHASE_COLUMNS, "extra"]
    tables = [
        _phase_table([[*row, extra]], columns=columns)
        for row, extra in zip(
            [_phase_row(100, 1), _phase_row(10, 4), _phase_row(30, 8)],
            [100, 200, 300],
        )
    ]

    result = report.median_trial_tables(tables)

    assert result["rows"][0][3:7] == [30, 4, 4, 54]
    assert result["rows"][0][-1] == 200
    assert "selected" not in result["meta"]["trials"]


def _nullable_table(row):
    return {
        "columns": [
            {"name": "rate"},
            {"name": "p95_ttft_ms_log"},
            {"name": "label"},
        ],
        "rows": [row],
    }


def test_median_trial_tables_nulls_numeric_cell_with_none():
    tables = [
        _nullable_table([1, 10, "a"]),
        _nullable_table([2, None, "a"]),
        _nullable_table([3, 30, "a"]),
    ]

    result = report.median_trial_tables(tables)

    assert result["rows"] == [[2, None, "a"]]
    trials = result["meta"]["trials"]
    assert trials["n"] == 3
    assert trials["min"] == 1
    assert trials["max"] == 30
    cells = {
        (cell["row"], cell["column"]): cell
        for cell in trials["cells"]
    }
    assert cells[(0, "rate")] == {
        "row": 0, "column": "rate", "n": 3, "min": 1.0, "max": 3.0,
    }
    assert cells[(0, "p95_ttft_ms_log")] == {
        "row": 0,
        "column": "p95_ttft_ms_log",
        "n": 3,
        "n_null": 1,
        "min": 10.0,
        "max": 30.0,
        "values": [10.0, 30.0],
    }


def test_median_trial_tables_keeps_all_none_cell():
    tables = [
        _nullable_table([1, None, "a"]),
        _nullable_table([2, None, "a"]),
        _nullable_table([3, None, "a"]),
    ]

    result = report.median_trial_tables(tables)

    assert result["rows"] == [[2, None, "a"]]
    trials = result["meta"]["trials"]
    assert trials["n"] == 3
    assert trials["min"] == 1
    assert trials["max"] == 3
    cells = {
        (cell["row"], cell["column"]): cell
        for cell in trials["cells"]
    }
    assert cells[(0, "p95_ttft_ms_log")] == {
        "row": 0,
        "column": "p95_ttft_ms_log",
        "n": 3,
        "n_null": 3,
        "min": None,
        "max": None,
        "values": [],
    }


def test_stage_time_trials_null_selection_key_uses_cell_rule():
    tables = [
        _stage_table([_stage_row("a", 1, 1, 1, 1)]),
        _stage_table([["a", 2, 100, 100, 100, None]]),
        _stage_table([_stage_row("a", 100, 2, 2, 2)]),
    ]

    result = report.median_trial_tables(tables)

    assert result["rows"] == [["a", 2, 2, 2, 2, None]]
    assert result["meta"]["trials"]["selected"] == []
    cells = {
        (cell["row"], cell["column"]): cell
        for cell in result["meta"]["trials"]["cells"]
    }
    assert cells[(0, "total")] == {
        "row": 0,
        "column": "total",
        "n": 3,
        "n_null": 1,
        "min": 4.0,
        "max": 106.0,
        "values": [4.0, 106.0],
    }


def test_phase_trials_null_selection_key_uses_cell_rule():
    tables = [
        _phase_table([[128, 1, 30, 10, 1, 1, 13, 100]]),
        _phase_table([[128, 1, 30, 20, 2, 2, None, 200]]),
        _phase_table([[128, 1, 30, 30, 3, 3, 33, 300]]),
    ]

    result = report.median_trial_tables(tables)

    assert result["rows"] == [[128, 1, 30, 20, 2, 2, None, 200]]
    assert result["meta"]["trials"]["selected"] == []
    cells = {
        (cell["row"], cell["column"]): cell
        for cell in result["meta"]["trials"]["cells"]
    }
    assert cells[(0, "e2e_ms")] == {
        "row": 0,
        "column": "e2e_ms",
        "n": 3,
        "n_null": 1,
        "min": 13.0,
        "max": 33.0,
        "values": [13.0, 33.0],
    }


def test_stage_time_nonkey_null_uses_cell_wise_fallback():
    tables = [
        _stage_table([["a", 1, 1, 1, 1, 4]]),
        _stage_table([["a", None, 50, 100, 52, 302]]),
        _stage_table([["a", 1, 100, 2, 3, 106]]),
    ]

    result = report.median_trial_tables(tables)

    assert result["rows"] == [["a", None, 50, 2, 3, 106]]
    assert result["meta"]["trials"]["selected"] == []


def test_phase_nonkey_null_uses_cell_wise_fallback():
    tables = [
        _phase_table([[128, 1, 30, None, 4, 4, 13, 100]]),
        _phase_table([[128, 1, 30, 20, 2, 2, 26, 200]]),
        _phase_table([[128, 1, 30, 30, 3, 3, 39, 300]]),
    ]

    result = report.median_trial_tables(tables)

    assert result["rows"] == [[128, 1, 30, None, 3, 3, 26, 200]]
    assert result["meta"]["trials"]["selected"] == []


def test_median_trial_tables_rejects_other_mixed_types():
    tables = [
        _nullable_table([1, 10, "a"]),
        _nullable_table([2, "missing", "a"]),
        _nullable_table([3, 30, "a"]),
    ]

    with pytest.raises(ValueError) as exc_info:
        report.median_trial_tables(tables)

    assert str(exc_info.value) == "trial 'p95_ttft_ms_log' 칸의 타입이 섞여 있다"


def test_median_trial_tables_rejects_different_identifiers():
    tables = [
        _nullable_table([1, 10, "a"]),
        _nullable_table([2, 20, "b"]),
        _nullable_table([3, 30, "a"]),
    ]

    with pytest.raises(ValueError) as exc_info:
        report.median_trial_tables(tables)

    assert str(exc_info.value) == "trial 'label' 칸의 Identifiers가 다르다"


def _warmup_meta_table(value, meta):
    return {
        "columns": [{"name": "value"}],
        "rows": [[value]],
        "meta": meta,
    }


def test_median_trial_tables_merges_scalar_warmup_meta():
    tables = [
        _warmup_meta_table(index + 1, {
            "min_warmup_s": 0.2,
            "warmup_calls": count,
            "other": "first" if index == 0 else "later",
        })
        for index, count in enumerate([3, 9, 5, 7, 11])
    ]

    result = report.median_trial_tables(tables)

    assert result["meta"]["min_warmup_s"] == 0.2
    assert result["meta"]["warmup_calls"] == 7
    assert result["meta"]["other"] == "first"


def test_median_trial_tables_merges_combo_warmup_meta():
    counts = [
        {"8": 3, "16": 5},
        {"8": 9, "16": 7},
        {"8": 5, "16": 11},
        {"8": 7, "16": 13},
        {"8": 11, "16": 15},
    ]
    tables = [
        _warmup_meta_table(index + 1, {
            "min_warmup_s": 0.2,
            "warmup_calls": count,
        })
        for index, count in enumerate(counts)
    ]

    result = report.median_trial_tables(tables)

    assert result["meta"]["min_warmup_s"] == 0.2
    assert result["meta"]["warmup_calls"] == {"8": 7, "16": 11}


@pytest.mark.parametrize("metas", [
    [{"min_warmup_s": 0.1}, {"min_warmup_s": 0.2}],
    [{"warmup_calls": {"8": 3}}, {"warmup_calls": {"16": 5}}],
    [{"warmup_calls": 3}, {"warmup_calls": {"8": 5}}],
    [{"min_warmup_s": 0.1}, {}],
])
def test_median_trial_tables_rejects_inconsistent_warmup_meta(metas):
    tables = [
        _warmup_meta_table(index + 1, meta)
        for index, meta in enumerate(metas)
    ]

    with pytest.raises(ValueError):
        report.median_trial_tables(tables)


def _axis_table(rows):
    return {
        "columns": [{"name": "block_size"}, {"name": "value"}],
        "rows": rows,
        "meta": {"axis_columns": ["block_size"]},
    }


def test_median_trial_tables_preserves_numeric_axis_values():
    tables = [
        _axis_table([[4, 10], [8, 20]]),
        _axis_table([[4, 30], [8, 40]]),
    ]

    result = report.median_trial_tables(tables)

    assert result["rows"] == [[4, 20], [8, 30]]
    assert result["meta"]["axis_columns"] == ["block_size"]
    cells = {
        (cell["row"], cell["column"])
        for cell in result["meta"]["trials"]["cells"]
    }
    assert (0, "block_size") not in cells
    assert (1, "block_size") not in cells


def test_median_trial_tables_rejects_reordered_axis_rows():
    tables = [
        _axis_table([[4, 10], [8, 20]]),
        _axis_table([[4, 30], [16, 40]]),
    ]

    with pytest.raises(ValueError, match="block_size"):
        report.median_trial_tables(tables)
