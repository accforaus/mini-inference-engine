"""F220: 리틀의 법칙 표 셀을 증거 스키마가 받는 값으로 고정한다."""

import math
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench import run_ch08_serving as module


ROOT = Path(__file__).resolve().parents[1]
RECORD_ID = "ch08-little-law-check-smollm2-135m-cpu"
EXPECTED_COLUMNS = [
    "scheduler",
    "observation_start_s",
    "observation_end_s",
    "completed_requests",
    "throughput_req_s",
    "mean_e2e_s",
    "time_average_concurrency",
    "lambda_w",
    "law_residual",
    "law_holds",
    "trailing_request_ids",
    "note",
]
HOLDING_NOTE = (
    "관측 구간의 시작·끝을 사용해 도착·완료 사건을 적분한다. "
    "clipped_observation=false. 끝 잔여 요청 ID: trailing_request_ids=없음"
)
CLIPPED_NOTE = (
    "관측 구간의 시작·끝을 사용해 도착·완료 사건을 적분한다. "
    "clipped_observation=true. 끝 잔여 요청 ID: trailing_request_ids=[21]"
)


def _record_spec():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = tomllib.load(stream)["record"]
    return next(record for record in records if record["id"] == RECORD_ID)


def _table(rows, *, observation_end=4.0):
    results = {
        scheduler: {"requests": [dict(row) for row in rows]}
        for scheduler in ("static", "continuous")
    }
    args = SimpleNamespace(observation_start=0.0, observation_end=observation_end)
    return module._little_law_table(results, args)


def _holding_rows():
    return [
        {"id": 10, "arrival": 0.0, "finish": 2.0},
        {"id": 11, "arrival": 1.0, "finish": 3.0},
    ]


def _clipped_rows():
    return [
        {"id": 20, "arrival": 0.0, "finish": 2.0},
        {"id": 21, "arrival": 1.0, "finish": None},
    ]


def _record_document(table):
    spec = _record_spec()
    record = {
        "id": spec["id"],
        "kind": spec["kind"],
        "status": "ok",
        "value": None,
        "unit": spec["unit"],
        "command": spec["command"],
        "lab": {
            "repo": "https://example.invalid/lab.git",
            "commit": "0" * 40,
        },
        "env": {"os": "Linux", "python": "3.12"},
        "created_at": "2026-12-29T00:00:00Z",
        "table": table,
    }
    if "note" in spec:
        record["note"] = spec["note"]
    return {"records": [record]}


def _cell(table, row_index, column_name):
    names = [column["name"] for column in table["columns"]]
    return table["rows"][row_index][names.index(column_name)]


def _valid_cell(value):
    if value is None or isinstance(value, str):
        return True
    if isinstance(value, bool) or isinstance(value, (list, dict)):
        return False
    if isinstance(value, int):
        return abs(value) <= 2**53 - 1
    if not isinstance(value, float) or not math.isfinite(value):
        return False
    return not value.is_integer() or abs(value) <= 2**53 - 1


def _schema_errors(document):
    return [
        (record_index, row_index, column_index, value)
        for record_index, record in enumerate(document["records"])
        for row_index, row in enumerate(record["table"]["rows"])
        for column_index, value in enumerate(row)
        if not _valid_cell(value)
    ]


def test_workspace_module_is_loaded():
    print(f"module.__file__={module.__file__}")
    assert Path(module.__file__).resolve().is_relative_to("/workspace")


def test_little_law_table_law_holds_values_for_holding_and_clipped_cases():
    holding = _table(_holding_rows())
    clipped = _table(_clipped_rows())

    assert [_cell(holding, row, "law_holds") for row in range(2)] == [1, 1]
    assert [_cell(clipped, row, "law_holds") for row in range(2)] == [0, 0]


def test_little_law_table_columns_row_count_and_scheduler_order():
    table = _table(_holding_rows())

    assert [column["name"] for column in table["columns"]] == EXPECTED_COLUMNS
    assert _record_spec()["columns"] == EXPECTED_COLUMNS
    assert len(table["rows"]) == 2
    assert [row[0] for row in table["rows"]] == ["static", "continuous"]
    assert all(len(row) == len(EXPECTED_COLUMNS) for row in table["rows"])


def test_little_law_table_string_cells_keep_their_meaning():
    holding = _table(_holding_rows())
    clipped = _table(_clipped_rows())

    assert _cell(holding, 0, "trailing_request_ids") == "[]"
    assert _cell(clipped, 0, "trailing_request_ids") == "[21]"
    assert _cell(holding, 0, "note") == HOLDING_NOTE
    assert _cell(clipped, 0, "note") == CLIPPED_NOTE
    assert isinstance(_cell(holding, 0, "note"), str)
    assert isinstance(_cell(clipped, 0, "note"), str)


@pytest.mark.parametrize("rows", [_holding_rows(), _clipped_rows()])
def test_little_law_table_record_passes_local_cell_schema(rows):
    document = _record_document(_table(rows))

    assert _schema_errors(document) == []
    assert not _valid_cell(10**1000)
    assert _valid_cell(9007199254740991)
    assert _valid_cell(-9007199254740991)
    assert not _valid_cell(9007199254740992)
    assert not _valid_cell(9007199254740992.0)
    assert not _valid_cell(1e20)
    assert _valid_cell(0.5)
    assert _valid_cell(9007199254740991.0)
    assert not _valid_cell(True)
    assert not _valid_cell([])
    assert not _valid_cell({})
    assert not _valid_cell(float("inf"))
    assert not _valid_cell(float("nan"))


def test_little_law_record_note_documents_numeric_law_holds():
    note = _record_spec()["note"]

    assert "law_holds는 1이 성립, 0이 불성립이다." in note
