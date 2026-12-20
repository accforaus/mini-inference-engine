"""mie.report의 표 JSON 쓰기 확인.

표 파일은 증거 수집 도구가 실행마다 만들어 넘기는 임시 디렉터리($EVIDENCE_TABLE_DIR) 아래에
이름 그대로 쓴다. 키는 "columns"와 "rows"뿐이다.
"""

import json

import pytest

import mie.report as report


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


def test_write_table_keeps_legacy_meta_for_other_callers(monkeypatch, tmp_path):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    columns = [{"name": "stage"}]
    rows = [["loaded"]]
    got = report.write_table("legacy.json", columns, rows, {"gpu_index": 2})
    doc = json.loads(got.read_text(encoding="utf-8"))
    assert doc["meta"] == {"gpu_index": 2}
    assert not (tmp_path / "legacy.json.meta.json").exists()