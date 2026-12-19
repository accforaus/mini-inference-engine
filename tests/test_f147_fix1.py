"""F147 r1 수정: 진입점의 OS 스레드와 measured 명령 계약."""

import json
import os
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from bench.threads import THREAD_ENV_NAMES

ROOT = Path(__file__).resolve().parent.parent


def _records():
    with open(ROOT / "bench" / "records.toml", "rb") as stream:
        return {record["id"]: record for record in tomllib.load(stream)["record"]}


def _env(tmp_path):
    env = {**os.environ, "EVIDENCE_TABLE_DIR": str(tmp_path)}
    for name in THREAD_ENV_NAMES:
        env[name] = "64"
    env["OMP_DYNAMIC"] = "TRUE"
    return env


def _run_cli(argv, tmp_path):
    return subprocess.run(
        [sys.executable, "-m", "mie.cli", *argv],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=_env(tmp_path),
        timeout=600,
    )


def test_cli_pins_os_threads_before_numeric_imports(tmp_path):
    probe = r'''
import json
import sys
from pathlib import Path
from mie import cli
rc = cli.main(["bench", "bandwidth", "--quick", "--threads", "2", "--table-out", "threads.json"])
status = Path("/proc/self/status").read_text(encoding="utf-8")
os_threads = int(next(line.split()[1] for line in status.splitlines() if line.startswith("Threads:")))
print(json.dumps({"rc": rc, "os_threads": os_threads}))
sys.exit(rc)
'''
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=_env(tmp_path),
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    observed = json.loads(result.stdout.strip().splitlines()[-1])
    assert observed["rc"] == 0
    assert observed["os_threads"] <= 2 + 8, observed


@pytest.mark.parametrize(
    "argv",
    [
        ["bench", "bandwidth", "--quick", "--threads", "0"],
        ["bench", "gemm", "--quick", "--threads", "-1"],
        ["generate", "--threads", "0"],
    ],
)
def test_cli_rejects_invalid_threads_with_argparse_error(argv, tmp_path):
    result = _run_cli(argv, tmp_path)
    assert result.returncode == 2, result.stderr
    assert "Traceback" not in result.stderr
    assert "error:" in result.stderr


@pytest.mark.parametrize(
    "script,extra",
    [
        ("run_ch01_tokens.py", []),
        ("run_ch02_maxabs.py", []),
        ("run_ch04_equivalence.py", []),
        ("run_ch04_alloc_delta.py", ["--device", "cuda", "--seq", "1"]),
    ],
)
def test_script_rejects_invalid_threads_with_argparse_error(script, extra, tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "bench" / script), "--threads", "0", *extra],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=_env(tmp_path),
        timeout=600,
    )
    assert result.returncode == 2, result.stderr
    assert "Traceback" not in result.stderr
    assert "error:" in result.stderr


@pytest.mark.parametrize(
    "record_id",
    [
        "ch03-copy-bw-cpu",
        "ch03-gemm-sweep-llc-cpu",
        "ch03-warmup-effect-cpu",
    ],
)
def test_measured_table_commands_have_table_out(record_id):
    argv = shlex.split(_records()[record_id]["command"])
    assert "--table-out" in argv, _records()[record_id]["command"]


@pytest.mark.parametrize(
    "record_id",
    [
        "ch01-greedy-match-hf-smollm2-135m-cpu",
        "ch01-sampling-dist-test-cpu",
        "ch02-gqa-equivalence-cpu",
        "ch03-llc-size-cpu",
    ],
)
def test_unpinned_measured_entry_points_are_documented(record_id):
    note = _records()[record_id].get("note", "")
    assert "스레드" in note
    assert "고정" in note or "기록" in note
