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


def meta_blob(repo, sha="0" * 40, dirty=False):
    return meta_json(sha, dirty)


def diverge(repo):
    """main 과 갈라지는 브랜치 b 를 만든다. b 에는 올바른 코드·meta 쌍이 있다. main 으로 돌아와 있다."""
    base = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    git(repo, "checkout", "-q", "-b", "b")
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {"recordings/a.meta.json": meta_json(code)}, "meta")
    git(repo, "checkout", "-q", base)
    commit(repo, {"other.txt": "o\n"}, "main side")
    return code


def test_merge_that_takes_a_parent_meta_unchanged_passes(repo):
    diverge(repo)
    git(repo, "merge", "-q", "--no-ff", "-m", "merge b", "b")
    assert cmc.check(repo) == []


def test_merge_that_rewrites_meta_fails(repo):
    diverge(repo)
    git(repo, "merge", "-q", "--no-ff", "--no-commit", "b")
    (Path(repo) / "recordings/a.meta.json").write_text(meta_json("0" * 40, dirty=True))
    (Path(repo) / "mie.py").write_text("evil\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "evil merge")
    errs = cmc.check(repo)
    assert errs and any("merge" in e for e in errs)


def test_merge_that_deletes_meta_both_parents_have_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {"recordings/a.meta.json": meta_json(code)}, "meta")
    base = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    git(repo, "checkout", "-q", "-b", "b")
    commit(repo, {"b.txt": "b\n"}, "b side")
    git(repo, "checkout", "-q", base)
    commit(repo, {"other.txt": "o\n"}, "main side")
    git(repo, "merge", "-q", "--no-ff", "--no-commit", "b")
    git(repo, "rm", "-q", "-f", "recordings/a.meta.json")
    git(repo, "commit", "-q", "-m", "merge deletes meta")
    assert any("merge" in e for e in cmc.check(repo))


def test_delete_mixed_with_code_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {"recordings/a.meta.json": meta_json(code)}, "meta")
    git(repo, "rm", "-q", "recordings/a.meta.json")
    (Path(repo) / "mie.py").write_text("y\n")
    git(repo, "add", "mie.py")
    git(repo, "commit", "-q", "-m", "delete meta and change code")
    errs = cmc.check(repo)
    assert len(errs) == 1 and "mie.py" in errs[0]


def test_violation_hidden_on_side_branch_is_found(repo):
    base = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    git(repo, "checkout", "-q", "-b", "side")
    commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {"recordings/a.meta.json": meta_json("0" * 40)}, "bad meta")
    git(repo, "rm", "-q", "recordings/a.meta.json")
    git(repo, "commit", "-q", "-m", "remove it")
    git(repo, "checkout", "-q", base)
    commit(repo, {"other.txt": "o\n"}, "main side")
    git(repo, "merge", "-q", "--no-ff", "-m", "merge side", "side")
    assert any("a.meta.json" in e for e in cmc.check(repo))


def test_old_violation_under_valid_rerecord_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {"recordings/a.meta.json": meta_json("0" * 40)}, "bad meta")
    commit(repo, {"mie.py": "y\n"}, "code2")
    code2 = git(repo, "rev-parse", "HEAD")
    commit(repo, {"recordings/a.meta.json": meta_json(code2)}, "good re-record")
    assert len(cmc.check(repo)) == 1


def test_apt_manifest_alongside_meta_is_allowed(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {"recordings/a.meta.json": meta_json(code), "recordings/a.apt-manifest.txt": "p\t1\n"}, "meta")
    assert cmc.check(repo) == []


def test_violation_on_unmerged_branch_is_found(repo):
    base = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    git(repo, "checkout", "-q", "-b", "unmerged")
    commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {"recordings/a.meta.json": meta_json("0" * 40)}, "bad meta")
    git(repo, "checkout", "-q", base)
    assert len(cmc.check(repo)) == 1
