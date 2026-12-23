"""ch03 bench CLI 시험(메모 5.3). --quick으로 열과 행 수만 본다. 측정 레코드는 만들지 않는다."""

import json

import pytest

from mie import cli

FAKE_LLC = {
    "level": 3,
    "size_bytes": 8 * 1024 * 1024,
    "type": "Unified",
    "shared_cpu_list": "0-7",
}


@pytest.fixture
def fake_llc(monkeypatch):
    # LLC는 호스트에 따라 달라지므로 시험에서는 읽기 함수를 바꾼 사본으로 고정한다.
    from bench import sysinfo

    monkeypatch.setattr(sysinfo, "read_llc", lambda root: (dict(FAKE_LLC), None))


def run_table(monkeypatch, tmp_path, name, *argv):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert cli.main([*argv, "--table-out", name]) == 0
    return json.loads((tmp_path / name).read_text(encoding="utf-8"))


def read_table_meta(tmp_path, name):
    """표 옆 형제 meta 파일을 읽는다. 메타는 표 파일 안에 넣지 않는다(F172)."""
    return json.loads((tmp_path / (name + ".meta.json")).read_text(encoding="utf-8"))


def test_cli_bench_bandwidth_quick_columns(monkeypatch, tmp_path):
    doc = run_table(monkeypatch, tmp_path, "bw.json", "bench", "bandwidth", "--quick")
    assert [c["name"] for c in doc["columns"]] == [
        "bytes", "n", "median", "GB/s", "traffic GB/s",
    ]
    assert len(doc["rows"]) == 1
    row = doc["rows"][0]
    assert row[0] > 0
    assert row[1] == cli.QUICK_REPEAT
    assert row[4] == round(2 * row[0] / (row[2] * 1e6), 3)


def test_cli_bench_warmup_quick_columns(monkeypatch, tmp_path):
    doc = run_table(monkeypatch, tmp_path, "warm.json", "bench", "warmup", "--quick")
    assert [c["name"] for c in doc["columns"]] == ["iteration", "ns"]
    # 행 수가 반복 수와 같다.
    assert len(doc["rows"]) == cli.QUICK_REPEAT
    assert [r[0] for r in doc["rows"]] == list(range(cli.QUICK_REPEAT))
    meta = read_table_meta(tmp_path, "warm.json")
    assert meta["requested_threads"] == 4
    assert meta["torch_threads"] == 4


@pytest.mark.parametrize("size_mode", ["llc", "rotate", "resident"])
def test_cli_bench_gemm_columns(monkeypatch, tmp_path, fake_llc, size_mode):
    doc = run_table(
        monkeypatch,
        tmp_path,
        "gemm.json",
        "bench",
        "gemm",
        "--sweep",
        "--size-mode",
        size_mode,
        "--quick",
    )
    assert [c["name"] for c in doc["columns"]] == ["M", "GFLOP/s", "GB/s", "workset/llc"]
    assert len(doc["rows"]) >= 1
    meta = read_table_meta(tmp_path, "gemm.json")
    assert meta["requested_threads"] == 4
    assert meta["torch_threads"] == 4
    for m, gflops, gbps, ratio in doc["rows"]:
        assert m >= 8
        assert gflops > 0
        assert gbps > 0
        assert ratio > 0