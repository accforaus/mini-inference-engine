"""ch16 지표 오버헤드의 짝 비교 계약 시험."""

import json
from types import SimpleNamespace

import pytest

from bench import run_ch16_overhead as runner


COLUMNS = [
    "metrics", "round", "n", "completed", "errors", "throughput_req_s",
    "p50_ttft_ms", "p95_ttft_ms", "threads", "delta_metric",
    "delta_pct_median", "delta_pct_min", "delta_pct_max", "sign_flipped",
]
METRICS = ("throughput_req_s", "p50_ttft_ms", "p95_ttft_ms")


def _summary(throughput=100.0, p50=10.0, p95=20.0):
    return {
        "n": 10,
        "completed": 10,
        "errors": 0,
        "throughput_req_s": throughput,
        "p50_ttft_ms": p50,
        "p95_ttft_ms": p95,
    }


def _fake_runs(monkeypatch, summaries=None):
    """서버 대신 호출 순서와 요약을 고정하여 전용 루프를 검사한다."""
    started = []
    stopped = []
    calls = []
    current = {"metrics": None}
    summaries = list(summaries or [])

    def start_server(metrics, model, threads):
        process = SimpleNamespace(pid=1000 + len(started))
        started.append((process, metrics))
        current["metrics"] = metrics
        return process, f"http://127.0.0.1:{8000 + len(started)}"

    def replay(requests, url):
        index = len(calls)
        calls.append(current["metrics"])
        summary = summaries[index] if index < len(summaries) else _summary()
        return [{
            "id": 0, "ok": True, "ttft_s": 0.01, "e2e_s": 0.02,
            "error": None, "summary": summary,
        }], 1.0

    monkeypatch.setattr(runner, "_start_server", start_server)
    monkeypatch.setattr(runner, "_stop_mie", lambda process: stopped.append(process.pid))
    monkeypatch.setattr(runner.loadgen, "replay", replay)
    monkeypatch.setattr(
        runner.loadgen, "summarize_results",
        lambda results, elapsed: results[0]["summary"],
    )
    return started, stopped, calls


def _trace(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text(
        json.dumps({"generator": "test", "rate": 1.0}) + "\n"
        + json.dumps({"id": 0, "arrival": 0, "output_len": 1, "prompt_ids": [1]})
        + "\n",
        encoding="utf-8",
    )
    return path


def _read_table(directory, name="overhead.json"):
    document = json.loads((directory / name).read_text(encoding="utf-8"))
    meta = json.loads((directory / (name + ".meta.json")).read_text(encoding="utf-8"))
    return document, meta


def test_round_order_rotates(monkeypatch, tmp_path):
    _fake_runs(monkeypatch)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert runner.main([
        "--trace", str(_trace(tmp_path)), "--trials", "3",
        "--table-out", "overhead.json",
    ]) == 0
    _document, meta = _read_table(tmp_path)

    assert meta["round_order"] == [
        ["off", "on"], ["on", "off"], ["off", "on"],
    ]
    assert [run["metrics"] for run in meta["runs"]] == [
        False, True, True, False, False, True,
    ]
    assert [run["round"] for run in meta["runs"]] == [1, 1, 2, 2, 3, 3]


def test_warmup_runs_once_per_condition(monkeypatch, tmp_path):
    started, stopped, _calls = _fake_runs(monkeypatch)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert runner.main([
        "--trace", str(_trace(tmp_path)), "--table-out", "overhead.json",
    ]) == 0
    _document, meta = _read_table(tmp_path)

    assert len(meta["warmups"]) == 2
    assert [run["metrics"] for run in meta["warmups"]] == [False, True]
    assert all(run["warmup"] for run in meta["warmups"])
    assert len(meta["runs"]) == 2
    assert len(started) == 4
    assert stopped == [process.pid for process, _metrics in started]


def test_pair_delta_uses_each_pair(monkeypatch, tmp_path):
    # 준비 실행 두 번 뒤 측정 순서는 off→on, on→off다.
    valid_dir = tmp_path / "valid"
    valid_dir.mkdir()
    summaries = [
        _summary(), _summary(),
        _summary(100, 10, 20), _summary(110, 12, 24),
        _summary(180, 18, 36), _summary(200, 20, 40),
    ]
    _fake_runs(monkeypatch, summaries)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(valid_dir))

    assert runner.main([
        "--trace", str(_trace(tmp_path)), "--trials", "2",
        "--table-out", "overhead.json",
    ]) == 0
    document, meta = _read_table(valid_dir)
    delta_rows = {
        row[9]: row for row in document["rows"] if row[0] == "delta_pct"
    }

    # 조건별 중앙값을 빼면 throughput은 -3.333…이지만 쌍별 차이는 10와 -10이다.
    assert delta_rows["throughput_req_s"][10:14] == [0.0, -10.0, 10.0, 1]
    assert delta_rows["p50_ttft_ms"][10:14] == [5.0, -10.0, 20.0, 1]
    assert delta_rows["p95_ttft_ms"][10:14] == [5.0, -10.0, 20.0, 1]
    assert all(type(row[13]) is int for row in delta_rows.values())
    assert len(meta["pair_deltas"]) == 2

    # 분모 0과 null이 한 쌍이라도 있으면 그 지표만 요약과 부호 갈림을 null로 낸다.
    null_dir = tmp_path / "null"
    null_dir.mkdir()
    null_summaries = [
        _summary(), _summary(),
        _summary(0, None, 10), _summary(100, 12, 20),
    ]
    _fake_runs(monkeypatch, null_summaries)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(null_dir))
    assert runner.main([
        "--trace", str(_trace(tmp_path)), "--table-out", "overhead.json",
    ]) == 0
    null_document, null_meta = _read_table(null_dir)
    null_rows = {
        row[9]: row for row in null_document["rows"] if row[0] == "delta_pct"
    }
    assert null_rows["throughput_req_s"][10:14] == [None, None, None, None]
    assert null_rows["p50_ttft_ms"][10:14] == [None, None, None, None]
    assert null_rows["p95_ttft_ms"][10:14] == [100.0, 100.0, 100.0, 0]
    assert type(null_rows["p95_ttft_ms"][13]) is int
    assert null_meta["pair_delta_null_reasons"]["throughput_req_s"]
    assert null_meta["pair_delta_null_reasons"]["p50_ttft_ms"]
    assert null_meta["pair_delta_null_reasons"]["p95_ttft_ms"] == []


def test_metrics_labels_and_raw_rows(monkeypatch, tmp_path):
    summaries = [
        _summary(90, 9, 18), _summary(91, 9.1, 18.2),
        _summary(100, 10, 20), _summary(110, 12, 24),
    ]
    _fake_runs(monkeypatch, summaries)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert runner.main([
        "--trace", str(_trace(tmp_path)), "--table-out", "overhead.json",
    ]) == 0
    document, meta = _read_table(tmp_path)

    assert [column["name"] for column in document["columns"]] == COLUMNS
    assert {row[0] for row in document["rows"]} == {"off", "on", "delta_pct"}
    raw_rows = [row for row in document["rows"] if row[0] in {"off", "on"}]
    assert len(raw_rows) == 2
    assert all(row[9:] == [None, None, None, None, None] for row in raw_rows)
    assert [run["metrics"] for run in meta["runs"]] == [False, True]
    assert [run["summary"] for run in meta["runs"]] == summaries[2:]
    for run, row in zip(meta["runs"], raw_rows):
        summary = run["summary"]
        assert row[0] == ("on" if run["metrics"] else "off")
        assert row[1] == run["round"]
        assert row[2:8] == [
            summary["n"], summary["completed"], summary["errors"],
            summary["throughput_req_s"], summary["p50_ttft_ms"],
            summary["p95_ttft_ms"],
        ]
        assert row[8] == run["threads"]
    assert meta["round_order"] == [["off", "on"]]


def test_invalid_trials_is_rejected(monkeypatch, tmp_path):
    _fake_runs(monkeypatch)
    with pytest.raises(SystemExit):
        runner.main(["--trace", str(_trace(tmp_path)), "--trials", "0"])
