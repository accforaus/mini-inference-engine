"""F147: 측정 스레드 고정·메타 기록과 ch01 예문 계약."""

import json
import os
import shlex
import subprocess
import sys
import tomllib
from contextlib import nullcontext
from pathlib import Path

import pytest

import bench.run_ch08_serving as ch08
from bench.run_ch01_tokens import SENTENCES
from mie import cli

ROOT = Path(__file__).resolve().parent.parent


def _run_cli(argv, tmp_path):
    env = {**os.environ, "EVIDENCE_TABLE_DIR": str(tmp_path)}
    return subprocess.run(
        [sys.executable, "-m", "mie.cli", *argv],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
        timeout=600,
    )


@pytest.mark.parametrize("threads", [2, 3])
def test_bench_threads_are_applied_and_recorded(threads, tmp_path):
    result = _run_cli(
        ["bench", "bandwidth", "--quick", "--threads", str(threads),
         "--table-out", "bandwidth.json"],
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    doc = json.loads((tmp_path / "bandwidth.json").read_text(encoding="utf-8"))
    # 메타는 표 파일 안에 넣지 않고 표 옆 형제 파일에 쓴다(F172).
    assert set(doc) == {"columns", "rows"}
    meta = json.loads((tmp_path / "bandwidth.json.meta.json").read_text(encoding="utf-8"))
    assert meta["requested_threads"] == threads
    assert meta["threads"] == threads
    assert meta["torch_threads"] == threads
    assert meta["blas_threads"]
    assert set(meta["blas_threads"]) == {threads}
    assert meta["env"]["OMP_NUM_THREADS"] == str(threads)
    assert meta["env"]["OPENBLAS_NUM_THREADS"] == str(threads)


@pytest.mark.parametrize(
    "argv",
    [
        ["bench", "bandwidth"],
        ["bench", "gemm"],
        ["bench", "warmup"],
        ["bench", "roofline"],
        ["generate"],
    ],
)
def test_measurement_parsers_default_to_four_threads(argv):
    args = cli.build_parser().parse_args(argv)
    assert getattr(args, "threads", None) == 4
    for extra_argv in (
        ["bench", "phases"],
        ["bench", "memory"],
        ["bench", "structured", "--trace", "bench/traces/ch08.jsonl"],
        ["bench", "attn-memory", "--seq", "8"],
    ):
        args = cli.build_parser().parse_args(extra_argv)
        assert getattr(args, "threads", None) == 4


@pytest.mark.parametrize(
    "script",
    [
        "run_ch01_tokens.py",
        "run_ch02_maxabs.py",
        "run_ch04_equivalence.py",
        "run_ch04_alloc_delta.py",
    ],
)
def test_script_entry_points_list_threads_option(script):
    result = subprocess.run(
        [sys.executable, str(ROOT / "bench" / script), "--help"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    assert "--threads" in result.stdout
    for extra_script in (
        "run_ch05_phases.py",
        "run_ch06_memory.py",
        "run_ch07_memory.py",
        "run_ch14_structured.py",
    ):
        result = subprocess.run(
            [sys.executable, str(ROOT / "bench" / extra_script), "--help"],
            capture_output=True,
            text=True,
            cwd=ROOT,
            timeout=600,
        )
        assert result.returncode == 0, result.stderr
        assert "--threads" in result.stdout


def test_ch08_script_entry_point_lists_threads_option():
    result = subprocess.run(
        [sys.executable, str(ROOT / "bench" / "run_ch08_serving.py"), "--help"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    assert "--threads" in result.stdout


@pytest.mark.parametrize("mode", ["throughput", "latency", "compare", "variance-sweep"])
def test_ch08_measured_mode_uses_common_thread_handling(mode, monkeypatch, tmp_path, capsys):
    calls = []

    def fake_pinned_threads(threads):
        calls.append(("pinned_threads", threads))
        return nullcontext()

    def fake_thread_metadata(threads):
        calls.append(("thread_metadata", threads))
        return {"requested_threads": threads, "torch_threads": threads}

    monkeypatch.setattr(ch08, "pinned_threads", fake_pinned_threads)
    monkeypatch.setattr(ch08, "thread_metadata", fake_thread_metadata)
    monkeypatch.setattr(ch08, "_serving_table", lambda args: {
        "columns": [{"name": "scheduler"}],
        "rows": [["static"]],
    })
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert ch08.main([
        "--mode", mode, "--threads", "2", "--table-out", "ch08.json",
    ]) == 0

    assert calls == [("pinned_threads", 2), ("thread_metadata", 2)]
    expected = {"requested_threads": 2, "torch_threads": 2}
    # 메타는 표 파일 안에 넣지 않고 표 옆 형제 파일에 쓴다(F172). stdout JSON은 meta를 유지한다.
    doc = json.loads((tmp_path / "ch08.json").read_text(encoding="utf-8"))
    assert set(doc) == {"columns", "rows"}
    meta = json.loads((tmp_path / "ch08.json.meta.json").read_text(encoding="utf-8"))
    assert meta == expected
    assert json.loads(capsys.readouterr().out)["meta"] == expected


def test_ch08_waste_model_keeps_computed_schema(monkeypatch, tmp_path, capsys):
    calls = []

    def fake_pinned_threads(threads):
        calls.append(("pinned_threads", threads))
        return nullcontext()

    def fake_thread_metadata(threads):
        calls.append(("thread_metadata", threads))
        return {"requested_threads": threads, "torch_threads": threads}

    monkeypatch.setattr(ch08, "pinned_threads", fake_pinned_threads)
    monkeypatch.setattr(ch08, "thread_metadata", fake_thread_metadata)
    monkeypatch.setattr(ch08, "_waste_table", lambda args: {
        "columns": [{"name": "batch_size"}],
        "rows": [[1]],
    })
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert ch08.main([
        "--mode", "waste-model", "--threads", "2", "--table-out", "waste.json",
    ]) == 0

    assert calls == [("pinned_threads", 2)]
    doc = json.loads((tmp_path / "waste.json").read_text(encoding="utf-8"))
    assert set(doc) == {"columns", "rows"}
    assert set(json.loads(capsys.readouterr().out)) == {"columns", "rows"}


def test_ch01_examples_are_same_meaning_pairs():
    expected = {
        "ko-1": "인공 지능은 텍스트를 토큰으로 나누어 처리한다.",
        "ko-2": "KV 캐시는 자기 회귀 디코딩을 빠르게 한다.",
        "ko-3": "서울에서 부산까지의 거리는 약 사백 킬로미터이다.",
        "en-1": "Artificial intelligence splits text into tokens for processing.",
        "en-2": "KV caching speeds up autoregressive decoding.",
        "en-3": "The distance from Seoul to Busan is approximately four hundred kilometers.",
    }
    assert dict(SENTENCES) == expected
    assert all(text.strip() for _name, text in SENTENCES)
    assert sum(name.startswith("ko-") for name, _text in SENTENCES) == \
        sum(name.startswith("en-") for name, _text in SENTENCES)


def test_measurement_record_commands_have_thread_options():
    with open(ROOT / "bench" / "records.toml", "rb") as stream:
        records = tomllib.load(stream)["record"]
    checked = 0
    for record in records:
        command = record["command"]
        if command == "없음":
            continue
        argv = shlex.split(command)
        targeted = (
            (argv[0] == "mie" and argv[1] in {"bench", "generate"})
            or (
                argv[0] == "python"
                and argv[1].startswith("bench/run_ch0")
                and argv[1] != "bench/run_ch07_computed.py"
            )
        )
        if not targeted:
            continue
        assert "--threads" in argv, f"{record['id']}: {command}"
        checked += 1
    assert checked > 0
    tokens = next(r for r in records if r["id"] == "ch01-tokens-per-sample-ko-en-cpu")
    assert "--table-out" in shlex.split(tokens["command"])
