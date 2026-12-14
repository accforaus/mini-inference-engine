import os
import shutil
import subprocess

import pytest

# evidence run은 컨테이너 안에서 git rev-parse, git status로 lab 커밋과 작업 트리를 읽는다.


def git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


def test_git_is_installed():
    assert shutil.which("git"), "git이 이미지에 없다"
    r = subprocess.run(["git", "--version"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.startswith("git version")


@pytest.fixture
def repo(tmp_path):
    env_ok = git("init", "-q", str(tmp_path), cwd=tmp_path)
    assert env_ok.returncode == 0, env_ok.stderr
    (tmp_path / "a.txt").write_text("a\n")
    for args in (["add", "a.txt"],
                 ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "init"]):
        r = git(*args, cwd=tmp_path)
        assert r.returncode == 0, r.stderr
    return tmp_path


def test_git_status_and_rev_parse(repo):
    assert git("status", "--porcelain", cwd=repo).stdout == ""
    assert len(git("rev-parse", "HEAD", cwd=repo).stdout.strip()) == 40


def test_git_accepts_repo_owned_by_other_uid(repo):
    # 호스트 저장소를 root 컨테이너에 마운트하면 소유자가 달라 git이 거부한다(safe.directory).
    if os.geteuid() == 0:
        for root, dirs, files in os.walk(repo):
            for name in dirs + files:
                os.lchown(os.path.join(root, name), 4321, 4321)
        os.lchown(repo, 4321, 4321)
    r = git("status", "--porcelain", cwd=repo)
    assert r.returncode == 0, r.stderr
    assert r.stdout == ""
