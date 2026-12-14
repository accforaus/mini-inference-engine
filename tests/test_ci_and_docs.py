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
    # root 서식은 읽기 전용으로 마운트한다(호스트 저장소에 root 소유 파일을 남기지 않는다).
    assert '-v "$PWD:/workspace:ro" -w /workspace mie:stage0 git status' in readme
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
            # 같은 줄 주석(# ...) 안에 둔 옵션은 인정하지 않는다(리뷰 C05).
            code = ln.split(" #", 1)[0]
            assert "-o cache_dir=/tmp/pytest-cache" in code, (path, ln)


def test_ci_checks_recording_test_count_floor():
    # 경로를 좁히거나 -k로 0개를 선택해도 통과하지 않게 수집 수 하한을 본다(리뷰 C04, C08).
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert re.search(r"pytest -o cache_dir=/tmp/pytest-cache --co -q recordings", ci)
    assert re.search(r'test "\$n" -ge 75', ci)
    run_lines = [ln for ln in ci.splitlines() if REC_PYTEST.search(ln) and "--co" not in ln]
    assert run_lines and all(ln.rstrip().endswith(" recordings") for ln in run_lines), run_lines
