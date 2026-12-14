"""커밋된 meta.json 이 불변식을 지키는지 검사하는 check_meta_commit 의 시험. tmp 저장소를 쓴다."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import check_meta_commit as cmc  # noqa: E402

GIT_ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, env=GIT_ENV, check=True, capture_output=True, text=True).stdout.strip()


def meta_json(sha, dirty=False):
    return json.dumps({"lab_ref": {"sha": sha, "tag": None, "dirty": dirty}}) + "\n"


def commit(repo, files, msg):
    for name, text in files.items():
        p = Path(repo) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        git(repo, "add", name)
    git(repo, "commit", "-q", "-m", msg)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    commit(tmp_path, {"README.md": "a\n"}, "init")
    return tmp_path


def test_valid_pair_passes(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {"recordings/a.meta.json": meta_json(code)}, "meta")
    assert cmc.check(repo) == []


def test_no_meta_files_passes(repo):
    assert cmc.check(repo) == []


def test_meta_sha_not_parent_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {"mie.py": "y\n"}, "more code")
    commit(repo, {"recordings/a.meta.json": meta_json(code)}, "meta")
    errs = cmc.check(repo)
    assert len(errs) == 1 and "부모" in errs[0]


def test_meta_mixed_with_code_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {"recordings/a.meta.json": meta_json(code), "mie.py": "z\n"}, "mixed")
    errs = cmc.check(repo)
    assert len(errs) == 1 and "mie.py" in errs[0]


def test_dirty_meta_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {"recordings/a.meta.json": meta_json(code, dirty=True)}, "meta")
    errs = cmc.check(repo)
    assert len(errs) == 1 and "dirty" in errs[0]


def test_later_rerecord_is_also_checked(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {"recordings/a.meta.json": meta_json(code)}, "meta")
    commit(repo, {"mie.py": "y\n"}, "code2")
    commit(repo, {"recordings/a.meta.json": meta_json(code) + "\n"}, "stale re-record")
    assert len(cmc.check(repo)) == 1


def test_cli_exit_code(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {"recordings/a.meta.json": meta_json(code)}, "meta")
    script = str(Path(cmc.__file__))
    ok = subprocess.run([sys.executable, "-I", script, str(repo)], capture_output=True, text=True)
    assert ok.returncode == 0
    commit(repo, {"recordings/a.meta.json": meta_json("0" * 40)}, "bad")
    bad = subprocess.run([sys.executable, "-I", script, str(repo)], capture_output=True, text=True)
    assert bad.returncode == 1 and "a.meta.json" in bad.stderr
