import re
from pathlib import Path

REC_PYTEST = re.compile(r"python3 -m pytest\b.*\brecordings\b")

ROOT = Path(__file__).resolve().parent.parent


def test_ci_runs_recording_tests_and_meta_check():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "fetch-depth: 0" in ci  # check_meta_commit.py는 모든 ref의 이력을 읽는다.
    assert "scripts/build-rec-image.sh mie-rec:ci" in ci
    assert REC_PYTEST.search(ci)
    assert "python3 -I recordings/check_meta_commit.py" in ci


def test_readme_documents_mount_rule_and_apt_record():
    readme = (ROOT / "README.md").read_text()
    # safe.directory는 /app, /workspace만 연다. 다른 경로에 root로 마운트하면 git이 거부한다.
    assert '-v "$PWD:/workspace"' in readme
    assert "apt_manifest_sha256" in readme.split("## 녹화")[0]


def test_readme_meta_check_runs_in_container():
    readme = (ROOT / "README.md").read_text()
    for line in readme.splitlines():
        if "check_meta_commit.py" in line and line.lstrip().startswith("python3"):
            raise AssertionError(f"호스트 실행 서식이 남아 있다: {line}")


def test_recording_pytest_overrides_cache_dir():
    # 녹화 이미지의 pytest(Debian 패키지)는 pyproject의 $HOME 기반 cache_dir를 쓰지 않게 /tmp로 덮는다.
    for path in (ROOT / ".github" / "workflows" / "ci.yml", ROOT / "README.md"):
        lines = [ln for ln in path.read_text().splitlines() if REC_PYTEST.search(ln)]
        assert lines, path
        for ln in lines:
            assert "-o cache_dir=/tmp/pytest-cache" in ln, (path, ln)
