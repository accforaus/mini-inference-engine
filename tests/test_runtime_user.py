"""README 실행 서식(--user "$(id -u):$(id -g)" -e HOME=/tmp)으로 이미지가 동작하는지 확인한다.

호스트 uid가 1000이 아닐 수 있다(macOS 501 등). root로 돌 때는 uid 2000으로 바꿔 실행하고,
이미 비root라면 자기 uid 그대로 HOME=/tmp로 실행한다.
"""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OTHER_UID = 2000


def run_as_other_user(*cmd):
    env = {**os.environ, "HOME": "/tmp", "HF_HOME": "/tmp/hf"}
    kwargs = {}
    if os.geteuid() == 0:
        kwargs = {"user": OTHER_UID, "group": OTHER_UID, "extra_groups": []}
    return subprocess.run(list(cmd), cwd=ROOT, env=env, capture_output=True, text=True, **kwargs)


def test_tmp_is_writable_for_other_uid():
    r = run_as_other_user("sh", "-c", 'p=$(mktemp /tmp/probe.XXXXXX) && echo ok > "$p" && cat "$p"')
    assert r.returncode == 0, r.stderr
    assert r.stdout == "ok\n"


def test_uv_run_works_for_other_uid():
    r = run_as_other_user("uv", "run", "mie", "kv-bytes", "--layers", "30", "--kv-heads", "3",
                          "--head-dim", "64", "--seq", "2048", "--batch", "1", "--dtype", "bf16")
    assert r.returncode == 0, r.stderr
    assert r.stdout == "47185920\n"


def test_pytest_cache_is_writable_for_other_uid():
    # 소스 디렉터리(/app)는 root 소유라서 캐시를 거기에 쓰면 경고가 난다. 경고를 오류로 본다.
    r = run_as_other_user("uv", "run", "pytest", "-q", "-o", "cache_dir=/tmp/pytest-cache",
                          "-W", "error::pytest.PytestCacheWarning", "tests/test_prng.py")
    assert r.returncode == 0, r.stdout + r.stderr
