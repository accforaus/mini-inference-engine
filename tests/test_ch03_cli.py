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


def test_cli_bandwidth_min_warmup_seconds_default_quick_and_explicit(monkeypatch, tmp_path):
    seen = []
    columns = ["bytes", "n", "median", "GB/s", "traffic GB/s"]

    def fake_table(*args, **kwargs):
        seen.append(kwargs)
        return {
            "columns": [{"name": name} for name in columns],
            "rows": [[1, 10, 1.0, 1.0, 2.0]],
            "meta": {},
        }

    monkeypatch.setattr(cli, "bandwidth_table", fake_table)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    scenarios = [
        ([], 1.0),
        (["--quick"], 0.05),
        (["--min-warmup-seconds", "0.2"], 0.2),
        (["--quick", "--min-warmup-seconds", "0.2"], 0.05),
    ]
    for index, (extra, expected) in enumerate(scenarios):
        assert cli.main([
            "bench", "bandwidth", "--size", "1", "--repeat", "10",
            *extra, "--table-out", f"bw-{index}.json",
        ]) == 0
        assert seen[-1]["min_warmup_s"] == expected


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "-inf"])
def test_cli_rejects_invalid_min_warmup_seconds_even_with_quick(monkeypatch, capsys, value):
    monkeypatch.setattr(
        cli, "bandwidth_table", lambda *args, **kwargs: pytest.fail("측정이 호출되면 안 된다")
    )
    with pytest.raises(SystemExit):
        cli.main([
            "bench", "bandwidth", "--quick", f"--min-warmup-seconds={value}",
        ])
    assert "유한한 음이 아닌" in capsys.readouterr().err


def test_cli_gemm_min_warmup_seconds_reaches_every_branch(monkeypatch, tmp_path, fake_llc):
    from bench import sysinfo

    seen = []
    llcs = [{
        "level": 3, "type": "Unified", "id": 0, "size": 4 * 1024 * 1024,
        "shared_cpu_list": "0-3",
    }]
    monkeypatch.setattr(sysinfo, "read_llcs", lambda root: (llcs, None))
    monkeypatch.setattr(sysinfo, "affinity_cpus", lambda: [0])
    monkeypatch.setattr(sysinfo, "llcs_for_affinity", lambda entries, cpus: entries)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    def fake_table(name, columns):
        def run(*args, **kwargs):
            seen.append((name, kwargs))
            return {
                "columns": [{"name": column} for column in columns],
                "rows": [[1] * len(columns)],
                "meta": {},
            }
        return run

    monkeypatch.setattr(
        cli, "gemm_sweep_table", fake_table("sweep", ["M", "GFLOP/s", "GB/s", "workset/llc"])
    )
    monkeypatch.setattr(
        cli, "gemm_m_sweep_table",
        fake_table("m-sweep", ["M", "연산 강도(모델)", "GFLOP/s", "GB/s", "workset/llc", "weight/llc"]),
    )
    monkeypatch.setattr(
        cli, "gemv_compare_table",
        fake_table("gemv", ["case", "M", "K", "N", "median_ns", "GFLOP/s", "GB/s", "workset/llc", "sets", "buffers/llc"]),
    )
    scenarios = [
        (["--sweep", "--size-mode", "resident", "--quick"], "sweep", 0.05),
        (["--size-mode", "resident", "--min-warmup-seconds", "0.2"], "sweep", 0.2),
        (["--m-sweep", "--size-mode", "resident", "--min-warmup-seconds", "0.3"], "m-sweep", 0.3),
        (["--gemv-compare", "--quick", "--min-warmup-seconds", "0.4"], "gemv", 0.05),
    ]
    for index, (extra, name, expected) in enumerate(scenarios):
        assert cli.main(["bench", "gemm", *extra, "--table-out", f"gemm-{index}.json"]) == 0
        assert seen[-1][0] == name
        assert seen[-1][1]["min_warmup_s"] == expected


def test_cli_warmup_by_time_and_legacy_branches_stay_separate(monkeypatch, tmp_path):
    from bench import sysinfo

    events = []

    def fake_repeat(parser, repeat, quick):
        events.append(("repeat", repeat, quick))
        return cli.QUICK_REPEAT if quick else repeat

    def fake_legacy(*args, **kwargs):
        events.append(("legacy", kwargs))
        return {
            "columns": [{"name": "iteration"}, {"name": "ns"}],
            "rows": [[index, 100] for index in range(10)],
            "meta": {},
        }

    def fake_time(llc_bytes, **kwargs):
        events.append(("time", llc_bytes, kwargs))
        return {
            "columns": [
                {"name": "warmup_s"}, {"name": "warmup_calls"},
                {"name": "median_us"}, {"name": "GFLOP/s"},
            ],
            "rows": [[index, 0, 1.0, 1.0] for index in range(7)],
            "meta": {},
        }

    def fake_read_llc(root):
        events.append(("llc", root))
        return dict(FAKE_LLC), None

    monkeypatch.setattr(cli, "_repeat_or_error", fake_repeat)
    monkeypatch.setattr(cli, "warmup_table", fake_legacy)
    monkeypatch.setattr(cli, "warmup_time_table", fake_time, raising=False)
    monkeypatch.setattr(sysinfo, "read_llc", fake_read_llc)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert cli.main([
        "bench", "warmup", "--quick", "--repeat", "99", "--table-out", "legacy.json",
    ]) == 0
    assert events[0] == ("repeat", 99, True)
    assert events[1][0] == "legacy"
    assert events[1][1]["repeat"] == 10
    assert not any(event[0] == "llc" for event in events)
    legacy = json.loads((tmp_path / "legacy.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in legacy["columns"]] == ["iteration", "ns"]
    assert len(legacy["rows"]) == 10

    events.clear()
    assert cli.main([
        "bench", "warmup", "--by-time", "--quick", "--repeat", "10",
        "--table-out", "time.json",
    ]) == 0
    assert [event[0] for event in events] == ["llc", "time"]
    assert events[1][2]["repeat"] == 30
    by_time = json.loads((tmp_path / "time.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in by_time["columns"]] == [
        "warmup_s", "warmup_calls", "median_us", "GFLOP/s",
    ]
    assert len(by_time["rows"]) == 7