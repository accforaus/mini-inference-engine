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


SAFE_DIRS = ["/app", "/workspace"]  # 이미지 소스 경로, dev container 작업 경로


def chown_tree(path, uid):
    for root, dirs, files in os.walk(path):
        for name in dirs + files:
            os.lchown(os.path.join(root, name), uid, uid)
    os.lchown(path, uid, uid)


def test_safe_directory_lists_exact_paths_only():
    r = subprocess.run(["git", "config", "--system", "--get-all", "safe.directory"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == SAFE_DIRS


def test_git_ownership_check_scoped_to_safe_dirs(repo, tmp_path):
    # 마운트한 저장소는 소유 uid가 컨테이너 사용자와 다를 수 있다. 정해 둔 경로만 허용한다.
    if os.geteuid() != 0:
        # 비root(dev container, --user 실행)는 자기 소유 저장소라서 검사 대상이 아니다.
        assert git("status", "--porcelain", cwd=repo).returncode == 0
        return
    chown_tree(repo, 4321)
    r = git("status", "--porcelain", cwd=repo)
    assert r.returncode == 128 and "dubious ownership" in r.stderr, r.stderr
    if os.path.exists("/workspace"):
        return  # 실제 작업 경로를 건드리지 않는다. 목록은 위 시험이 확인한다.
    shutil.move(repo, "/workspace")
    try:
        r = git("status", "--porcelain", cwd="/workspace")
        assert r.returncode == 0, r.stderr
        assert r.stdout == ""
    finally:
        shutil.move("/workspace", tmp_path / "moved-workspace")
