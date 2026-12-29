"""ch16 서버 부하 snapshot과 runner sidecar 계약 시험."""

import json
from contextlib import nullcontext

import pytest

from bench import run_ch16_overhead as overhead
from bench import run_ch16_saturation as saturation
from bench import sysinfo


def _snapshot(marker):
    return {
        "loadavg_1m": float(marker),
        "loadavg_5m": float(marker) + 0.1,
        "loadavg_15m": float(marker) + 0.2,
        "logical_cores": marker,
    }


def test_server_load_snapshot_format(monkeypatch):
    monkeypatch.setattr(sysinfo.os, "getloadavg", lambda: (0.1, 0.2, 0.3))
    monkeypatch.setattr(sysinfo.os, "cpu_count", lambda: 8)

    assert sysinfo.server_load_snapshot() == {
        "loadavg_1m": 0.1,
        "loadavg_5m": 0.2,
        "loadavg_15m": 0.3,
        "logical_cores": 8,
    }


def test_runner_meta_has_start_and_end(monkeypatch, tmp_path):
    snapshots = iter([_snapshot(1), _snapshot(2), _snapshot(3), _snapshot(4)])
    monkeypatch.setattr(sysinfo, "server_load_snapshot", lambda: next(snapshots))
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setattr(overhead, "pinned_threads", lambda threads: nullcontext())

    def fake_execute(metrics, round_number, warmup, args, requests):
        return {
            "round": round_number,
            "metrics": metrics,
            "warmup": warmup,
            "summary": {
                "n": 1,
                "completed": 1,
                "errors": 0,
                "throughput_req_s": 1.0,
                "p50_ttft_ms": None,
                "p95_ttft_ms": None,
            },
            "results": [],
            "threads": args.threads,
        }

    monkeypatch.setattr(overhead, "_execute", fake_execute)
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        json.dumps({"generator": "test", "rate": 1.0}) + "\n"
        + json.dumps({"id": 0, "arrival": 0, "output_len": 1, "prompt_ids": [1]})
        + "\n",
        encoding="utf-8",
    )
    assert overhead.main([
        "--trace", str(trace), "--table-out", "overhead.json",
    ]) == 0
    overhead_meta = json.loads(
        (tmp_path / "overhead.json.meta.json").read_text(encoding="utf-8")
    )
    assert overhead_meta["server_load"] == {
        "start": _snapshot(1),
        "end": _snapshot(2),
    }

    row = {name: 1 for name in saturation.SATURATION_COLUMNS}
    row.update({"rate": 1.0, "thread_env": {}, "p95_null_reasons": []})
    monkeypatch.setattr(saturation, "run_sweep", lambda *args, **kwargs: [row])
    assert saturation.main("unused.jsonl", "1", table_out="saturation.json") == 0
    saturation_meta = json.loads(
        (tmp_path / "saturation.json.meta.json").read_text(encoding="utf-8")
    )
    assert saturation_meta["server_load"] == {
        "start": _snapshot(3),
        "end": _snapshot(4),
    }


def test_snapshot_excludes_other_host_facts(monkeypatch):
    monkeypatch.setattr(sysinfo.os, "getloadavg", lambda: (1.0, 2.0, 3.0))
    monkeypatch.setattr(sysinfo.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(
        sysinfo, "collect", lambda: pytest.fail("전체 collect는 읽으면 안 된다")
    )

    snapshot = sysinfo.server_load_snapshot()
    assert set(snapshot) == {
        "loadavg_1m", "loadavg_5m", "loadavg_15m", "logical_cores",
    }
    assert not {"cpu", "hostname", "processes"}.intersection(snapshot)
