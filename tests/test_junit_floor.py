import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_junit_count.py"


def xml(tests, failures=0, errors=0, skipped=0):
    return (f'<?xml version="1.0"?><testsuites><testsuite name="pytest" tests="{tests}" '
            f'failures="{failures}" errors="{errors}" skipped="{skipped}"></testsuite></testsuites>')


def run(tmp_path, text, floor="82"):
    f = tmp_path / "junit.xml"
    if text is not None:
        f.write_text(text)
    return subprocess.run([sys.executable, str(SCRIPT), str(f), floor], capture_output=True, text=True)


def test_passes_at_floor(tmp_path):
    r = run(tmp_path, xml(82))
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("kwargs", [
    {"tests": 59},                 # -k로 일부만 돌린 경우
    {"tests": 82, "failures": 1},
    {"tests": 82, "errors": 1},
    {"tests": 82, "skipped": 1},   # 건너뜀은 실패로 본다
])
def test_fails_below_floor_or_not_clean(tmp_path, kwargs):
    assert run(tmp_path, xml(**kwargs)).returncode == 1


def test_fails_when_report_missing_or_broken(tmp_path):
    assert run(tmp_path, None).returncode != 0
    assert run(tmp_path, "<not-xml").returncode != 0
