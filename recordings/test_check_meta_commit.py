"""커밋된 meta.json 이 불변식을 지키는지 검사하는 check_meta_commit 의 시험. tmp 저장소를 쓴다."""
import hashlib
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


APT = "ffmpeg\t1\n"


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def meta_json(sha, dirty=False, apt=APT):
    return json.dumps({"lab_ref": {"sha": sha, "tag": None, "dirty": dirty}, "apt_manifest_sha256": sha256(apt)}) + "\n"


def pair(sha, dirty=False, apt=APT, meta_apt=None):
    """meta.json 과 짝인 apt-manifest.txt. meta_apt 는 meta 에 적힌 해시의 원본 텍스트(기본은 apt 와 같음)."""
    return {"recordings/a.meta.json": meta_json(sha, dirty, apt if meta_apt is None else meta_apt),
            "recordings/a.apt-manifest.txt": apt}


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
    commit(repo, pair(code), "meta")
    assert cmc.check(repo) == []


def test_no_meta_files_passes(repo):
    assert cmc.check(repo) == []


def test_meta_sha_not_parent_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {"mie.py": "y\n"}, "more code")
    commit(repo, pair(code), "meta")
    errs = cmc.check(repo)
    assert len(errs) == 1 and "부모" in errs[0]


def test_meta_mixed_with_code_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {**pair(code), "mie.py": "z\n"}, "mixed")
    errs = cmc.check(repo)
    assert len(errs) == 1 and "mie.py" in errs[0]


def test_dirty_meta_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, pair(code, dirty=True), "meta")
    errs = cmc.check(repo)
    assert len(errs) == 1 and "dirty" in errs[0]


def test_later_rerecord_is_also_checked(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, pair(code), "meta")
    commit(repo, {"mie.py": "y\n"}, "code2")
    commit(repo, pair(code, apt=APT + "x\n"), "stale re-record")
    assert len(cmc.check(repo)) == 1


def test_cli_exit_code(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, pair(code), "meta")
    script = str(Path(cmc.__file__))
    ok = subprocess.run([sys.executable, "-I", script, str(repo)], capture_output=True, text=True)
    assert ok.returncode == 0
    commit(repo, pair("0" * 40), "bad")
    bad = subprocess.run([sys.executable, "-I", script, str(repo)], capture_output=True, text=True)
    assert bad.returncode == 1 and "a.meta.json" in bad.stderr


def meta_blob(repo, sha="0" * 40, dirty=False):
    return meta_json(sha, dirty)


def diverge(repo):
    """main 과 갈라지는 브랜치 b 를 만든다. b 에는 올바른 코드·meta 쌍이 있다. main 으로 돌아와 있다."""
    base = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    git(repo, "checkout", "-q", "-b", "b")
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, pair(code), "meta")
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
    commit(repo, pair(code), "meta")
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
    commit(repo, pair(code), "meta")
    git(repo, "rm", "-q", "recordings/a.meta.json", "recordings/a.apt-manifest.txt")
    (Path(repo) / "mie.py").write_text("y\n")
    git(repo, "add", "mie.py")
    git(repo, "commit", "-q", "-m", "delete meta and change code")
    errs = cmc.check(repo)
    assert len(errs) == 1 and "mie.py" in errs[0]


def test_violation_hidden_on_side_branch_is_found(repo):
    base = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    git(repo, "checkout", "-q", "-b", "side")
    commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, pair("0" * 40), "bad meta")
    git(repo, "rm", "-q", "recordings/a.meta.json")
    git(repo, "commit", "-q", "-m", "remove it")
    git(repo, "checkout", "-q", base)
    commit(repo, {"other.txt": "o\n"}, "main side")
    git(repo, "merge", "-q", "--no-ff", "-m", "merge side", "side")
    assert any("a.meta.json" in e for e in cmc.check(repo))


def test_old_violation_under_valid_rerecord_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, pair("0" * 40), "bad meta")
    commit(repo, {"mie.py": "y\n"}, "code2")
    code2 = git(repo, "rev-parse", "HEAD")
    commit(repo, pair(code2), "good re-record")
    assert len(cmc.check(repo)) == 1


def test_apt_manifest_alongside_meta_is_allowed(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, pair(code), "meta")
    assert cmc.check(repo) == []


def test_violation_on_unmerged_branch_is_found(repo):
    base = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    git(repo, "checkout", "-q", "-b", "unmerged")
    commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, pair("0" * 40), "bad meta")
    git(repo, "checkout", "-q", base)
    assert len(cmc.check(repo)) == 1


def test_apt_manifest_hash_mismatch_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, pair(code, apt="changed\n", meta_apt=APT), "meta with swapped manifest")
    errs = cmc.check(repo)
    assert len(errs) == 1 and "apt" in errs[0]


def test_missing_apt_manifest_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {"recordings/a.meta.json": meta_json(code)}, "meta without manifest")
    errs = cmc.check(repo)
    assert len(errs) == 1 and "apt" in errs[0]


def test_meta_without_apt_field_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    old = json.dumps({"lab_ref": {"sha": code, "tag": None, "dirty": False}}) + "\n"
    commit(repo, {"recordings/a.meta.json": old, "recordings/a.apt-manifest.txt": APT}, "old schema")
    assert any("apt_manifest_sha256" in e for e in cmc.check(repo))


def test_legacy_commit_skips_only_the_apt_check(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    old = json.dumps({"lab_ref": {"sha": code, "tag": None, "dirty": False}}) + "\n"
    c = commit(repo, {"recordings/a.meta.json": old}, "legacy meta")
    assert cmc.check(repo) != []
    assert cmc.check(repo, legacy={c}) == []
    # 레거시여도 부모 검사는 한다
    commit(repo, {"mie.py": "y\n"}, "code2")
    c2 = commit(repo, {"recordings/a.meta.json": old + "\n"}, "legacy meta 2")
    assert cmc.check(repo, legacy={c, c2}) != []


def test_apt_manifest_changed_with_code_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, pair(code), "meta")
    (Path(repo) / "recordings/a.apt-manifest.txt").write_text("other\n")
    (Path(repo) / "mie.py").write_text("y\n")
    git(repo, "add", "recordings/a.apt-manifest.txt", "mie.py")
    git(repo, "commit", "-q", "-m", "manifest and code")
    errs = cmc.check(repo)
    assert any("mie.py" in e for e in errs)


def test_apt_manifest_changed_alone_with_stale_meta_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, pair(code), "meta")
    commit(repo, {"recordings/a.apt-manifest.txt": "tampered\n"}, "tamper")
    assert any("apt" in e for e in cmc.check(repo))


def test_merge_that_rewrites_apt_manifest_fails(repo):
    diverge(repo)
    git(repo, "merge", "-q", "--no-ff", "--no-commit", "b")
    (Path(repo) / "recordings/a.apt-manifest.txt").write_text("evil\n")
    git(repo, "add", "recordings/a.apt-manifest.txt")
    git(repo, "commit", "-q", "-m", "merge rewrites manifest")
    assert any("merge" in e for e in cmc.check(repo))


@pytest.mark.parametrize("other", ["recordings/s.tape", "recordings/meta.py", "recordings/notes.txt"])
def test_meta_mixed_with_other_recordings_file_fails(repo, other):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, {**pair(code), other: "z\n"}, "mixed")
    errs = cmc.check(repo)
    assert len(errs) == 1 and other in errs[0]


def test_meta_in_root_commit_fails(tmp_path):
    git(tmp_path, "init", "-q")
    commit(tmp_path, pair("0" * 40), "root with meta")
    assert cmc.check(tmp_path) != []


def conflicting_pairs(repo):
    """두 브랜치가 각각 올바른 (meta, 목록) 쌍을 만들어 add/add 충돌이 나는 병합을 시작한 상태로 둔다."""
    base = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    git(repo, "checkout", "-q", "-b", "b")
    cb = commit(repo, {"b.py": "b\n"}, "code b")
    commit(repo, pair(cb, apt="b-list\n"), "meta b")
    git(repo, "checkout", "-q", base)
    cm = commit(repo, {"m.py": "m\n"}, "code m")
    commit(repo, pair(cm, apt="m-list\n"), "meta m")
    subprocess.run(["git", "merge", "--no-ff", "--no-commit", "b"], cwd=repo, env=GIT_ENV, capture_output=True)


def test_merge_mixing_ours_meta_and_theirs_list_fails(repo):
    conflicting_pairs(repo)
    git(repo, "checkout", "--ours", "recordings/a.meta.json")
    git(repo, "checkout", "--theirs", "recordings/a.apt-manifest.txt")
    git(repo, "add", "recordings")
    git(repo, "commit", "-q", "-m", "mixed resolution")
    errs = cmc.check(repo)
    assert errs and any("apt" in e and "merge" not in e.split("@")[0] for e in errs)


def test_merge_taking_ours_for_both_passes(repo):
    conflicting_pairs(repo)
    git(repo, "checkout", "--ours", "recordings/a.meta.json", "recordings/a.apt-manifest.txt")
    git(repo, "add", "recordings")
    git(repo, "commit", "-q", "-m", "ours resolution")
    assert cmc.check(repo) == []


def test_merge_taking_theirs_for_both_passes(repo):
    conflicting_pairs(repo)
    git(repo, "checkout", "--theirs", "recordings/a.meta.json", "recordings/a.apt-manifest.txt")
    git(repo, "add", "recordings")
    git(repo, "commit", "-q", "-m", "theirs resolution")
    assert cmc.check(repo) == []


def test_apt_manifest_without_meta_fails(repo):
    commit(repo, {"recordings/a.apt-manifest.txt": APT}, "orphan list")
    errs = cmc.check(repo)
    assert len(errs) == 1 and "meta" in errs[0] and "a.apt-manifest.txt" in errs[0]


def test_deleting_only_meta_leaves_orphan_list_and_fails(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, pair(code), "meta")
    git(repo, "rm", "-q", "recordings/a.meta.json")
    git(repo, "commit", "-q", "-m", "delete only meta")
    assert any("a.apt-manifest.txt" in e for e in cmc.check(repo))


def test_deleting_both_is_fine(repo):
    code = commit(repo, {"mie.py": "x\n"}, "code")
    commit(repo, pair(code), "meta")
    git(repo, "rm", "-q", "recordings/a.meta.json", "recordings/a.apt-manifest.txt")
    git(repo, "commit", "-q", "-m", "delete both")
    assert cmc.check(repo) == []


def test_merge_leaving_orphan_list_fails(repo):
    diverge(repo)  # b 에 올바른 쌍, main 에는 없음
    git(repo, "merge", "-q", "--no-ff", "--no-commit", "b")
    git(repo, "rm", "-q", "-f", "recordings/a.meta.json")
    git(repo, "commit", "-q", "-m", "merge drops meta only")
    assert any("a.apt-manifest.txt" in e for e in cmc.check(repo))
