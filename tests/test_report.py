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
    assert not (tmp_path / "t.json.meta.json").exists()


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