"""ch08 커밋 트레이스 재생성과 레코드/진입점 시험."""

import json
import os
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from bench.workload import load_trace, trace_from_header, trace_to_text

ROOT = Path(__file__).resolve().parent.parent


def _records():
    with open(ROOT / "bench" / "records.toml", "rb") as f:
        return {row["id"]: row for row in tomllib.load(f)["record"]}


def test_committed_traces_regenerate_from_first_line():
    traces = sorted((ROOT / "bench" / "traces").glob("*.jsonl"))
    assert traces, "커밋된 트레이스가 없다"
    names = {p.name for p in traces}
    assert "ch08.jsonl" in names
    for path in traces:
        doc = load_trace(path)
        regenerated = trace_from_header(doc["header"])
        assert trace_to_text(regenerated) == path.read_text(encoding="utf-8"), path.name


def test_cli_trace_make_recreates_committed_ch08_trace(tmp_path, capsys):
    from mie import cli

    out = tmp_path / "ch08.jsonl"
    rc = cli.main([
        "trace", "make", "--seed", "0", "--rate", "2", "--n", "64",
        "--len-dist", "lognormal", "--out", str(out),
    ])
    assert rc == 0
    assert out.read_text(encoding="utf-8") == (
        ROOT / "bench" / "traces" / "ch08.jsonl"
    ).read_text(encoding="utf-8")
    printed = capsys.readouterr().out
    assert "64" in printed
    assert "mean_output_len" in printed


def _run_record_command(record_id, tmp_path):
    rec = _records()[record_id]
    argv = shlex.split(rec["command"])
    if argv[0] == "mie":
        cmd = [sys.executable, "-m", "mie.cli", *argv[1:]]
    elif argv[0] == "python":
        cmd = [sys.executable, *argv[1:]]
    else:
        raise AssertionError(f"{record_id}: 시작 명령을 모른다: {argv[0]}")
    out_name = argv[argv.index("--table-out") + 1]
    env = {**os.environ, "EVIDENCE_TABLE_DIR": str(tmp_path)}
    result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, f"{record_id}: {result.stderr}"
    path = tmp_path / out_name
    assert path.is_file(), f"{record_id}: {out_name}이(가) 없다"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert set(doc) == {"columns", "rows"}
    assert [c["name"] for c in doc["columns"]] == rec["columns"]
    return doc


def test_ch08_static_waste_model_record_runs(tmp_path):
    doc = _run_record_command("ch08-static-waste-model", tmp_path)
    rows = doc["rows"]
    assert rows, "행이 없다"
    by_batch = {row[0]: row for row in rows}
    assert 1 in by_batch
    assert by_batch[1][3] == pytest.approx(0.0)
    assert max(row[3] for row in rows) > 0.0
    assert [row[0] for row in rows] == sorted(row[0] for row in rows)


def test_ch08_sim_example_record_runs(tmp_path):
    doc = _run_record_command("ch08-sim-example-illustrative", tmp_path)
    rows = doc["rows"]
    by_sched = {row[0]: row for row in rows}
    assert set(by_sched) == {"static", "continuous"}
    assert by_sched["continuous"][2] <= by_sched["static"][2]
    for row in rows:
        assert row[1] > 0
        assert row[3] <= row[4]


@pytest.mark.parametrize("argv", [
    ["--mode", "bogus"],
    ["--mode", "waste-model", "--n", "0"],
    ["--mode", "throughput", "--trace", "bench/traces/does-not-exist.jsonl"],
])
def test_bench_run_ch08_serving_failure_paths(argv):
    result = subprocess.run(
        [sys.executable, str(ROOT / "bench" / "run_ch08_serving.py"), *argv],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode != 0, result.stdout


@pytest.mark.parametrize("argv", [
    ["--n", "0"],
    ["--rate", "0"],
    ["--len-dist", "bogus"],
])
def test_sim_batching_main_failure_paths(argv):
    result = subprocess.run(
        [sys.executable, "-m", "sim.batching", *argv],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode != 0, result.stdout


def test_ch08_recording_tapes_use_known_cli():
    import importlib.util

    spec = importlib.util.spec_from_file_location("rec_meta", ROOT / "recordings" / "meta.py")
    meta = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(meta)
    from mie import cli

    parser = cli.build_parser()
    expected = {
        "ch08-offline-serving.tape": [
            "uv run mie trace make --seed 0 --rate 2 --n 64 --len-dist lognormal --out bench/traces/ch08.jsonl",
            "uv run mie serve --offline --trace bench/traces/ch08.jsonl --scheduler static --max-batch 8",
        ],
        "ch08-scheduler-compare.tape": [
            "uv run mie serve --offline --trace bench/traces/ch08.jsonl --scheduler static --max-batch 8",
            "uv run mie serve --offline --trace bench/traces/ch08.jsonl --scheduler continuous --max-batch 8",
        ],
    }
    checked = 0
    for name, want in expected.items():
        tape = ROOT / "recordings" / name
        assert tape.is_file(), tape
        _, commands = meta.parse_tape(tape.read_text(encoding="utf-8"))
        assert commands == want, (name, commands)
        for command in commands:
            tokens = shlex.split(command)
            if tokens[:3] == ["uv", "run", "mie"]:
                parser.parse_args(tokens[3:])
                checked += 1
            elif tokens[:3] == ["uv", "run", "pytest"]:
                for t in tokens[3:]:
                    if t.endswith(".py"):
                        assert (ROOT / t).is_file(), t
    assert checked >= 2
