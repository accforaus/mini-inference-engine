"""scripts/record.sh 시험. docker 와 vhs 는 PATH 앞의 가짜 스크립트로 흉내 낸다(실제 docker 는 쓰지 않는다)."""
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}
TAPE = """\
Output recordings/out/s.webm
Output recordings/out/s.mp4
Hide
Type "export PS1='lab$ '"
Enter
Show
Type "echo hi"
Enter
"""
FAKE_ID = "sha256:" + "c" * 64

# 가짜 docker: build/image inspect/rmi 는 기록만 하고, run 은 이미지 태그 뒤의 명령을 호스트에서 그대로 실행한다.
FAKE_DOCKER = f"""#!/usr/bin/env bash
printf '%s\t' "$@" >> "$FAKE_LOG"; echo >> "$FAKE_LOG"
case "$1" in
  build) for a in "$@"; do case "$a" in -t) next=1;; *) [ -n "${{next:-}}" ] && echo "$a" > "$FAKE_TAGFILE" && next=;; esac; done
         echo "{FAKE_ID}" ;;
  image) echo "{FAKE_ID}" ;;
  rmi|rm) ;;
  run) shift
       while [ $# -gt 0 ]; do
         case "$1" in
           -e) export "$2"; shift 2;;
           --rm) shift;; --network|--hostname|-u|-v|--name) shift 2;;
           *) break;;
         esac
       done
       shift   # 이미지 태그
       [ -z "${{FAKE_HANG:-}}" ] || sleep 5
       exec "$@" ;;
esac
"""
FAKE_VHS = """#!/usr/bin/env bash
size="${FAKE_VIDEO_BYTES:-100}"
for f in $(sed -n 's/^Output //p' "$1"); do head -c "$size" /dev/zero > "$f"; done
head -c 7 /dev/zero > "$(dirname "$(sed -n 's/^Output //p' "$1" | head -n1)")/s.png"
"""
FAKE_DPKG = "#!/usr/bin/env bash\nprintf 'ffmpeg\\t1\\n'\n"


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, env={**os.environ, **GIT_ENV}, check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture
def lab(tmp_path):
    repo = tmp_path / "lab"
    (repo / "scripts").mkdir(parents=True)
    (repo / "recordings").mkdir()
    for rel in ["scripts/record.sh", "scripts/build-rec-image.sh", "recordings/meta.py"]:
        shutil.copy(ROOT / rel, repo / rel)
    (repo / "recordings" / "s.tape").write_text(TAPE)
    (repo / "Dockerfile.rec").write_text("FROM scratch\n")
    (repo / ".gitignore").write_text("recordings/out/\n")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "init")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, body in {"docker": FAKE_DOCKER, "vhs": FAKE_VHS, "dpkg-query": FAKE_DPKG}.items():
        p = bindir / name
        p.write_text(body)
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return repo, bindir, tmp_path / "docker.log"


def record(lab, tape="recordings/s.tape", cwd=None, **extra):
    repo, bindir, log = lab
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "FAKE_LOG": str(log),
           "FAKE_TAGFILE": str(log) + ".tag", **GIT_ENV, **extra}
    return subprocess.run(["bash", str(repo / "scripts/record.sh"), tape], cwd=cwd or repo, env=env,
                          capture_output=True, text=True)


def calls(lab):
    """가짜 docker 가 받은 argv 를 (하위 명령, 인자 목록) 으로 돌려준다."""
    out = []
    for line in lab[2].read_text().splitlines():
        argv = line.rstrip("\t").split("\t")
        out.append((argv[0], argv))
    return out


def flag_value(argv, flag):
    return argv[argv.index(flag) + 1]


def read_meta(repo):
    return json.loads((repo / "recordings/s.meta.json").read_text(encoding="utf-8"))


def test_clean_tree_records_meta_with_dirty_false(lab):
    r = record(lab)
    assert r.returncode == 0, r.stderr
    m = read_meta(lab[0])
    assert m["lab_ref"]["sha"] == git(lab[0], "rev-parse", "HEAD")
    assert m["lab_ref"]["dirty"] is False
    assert m["lab_ref"]["tag"] is None
    assert m["image_id"] == FAKE_ID
    assert m["transcript"] == ["echo hi"]


def test_untracked_code_file_makes_dirty_true(lab):
    (lab[0] / "mie.py").write_text("x = 1\n")
    assert record(lab).returncode == 0
    assert read_meta(lab[0])["lab_ref"]["dirty"] is True


def test_modified_tracked_file_makes_dirty_true(lab):
    (lab[0] / "Dockerfile.rec").write_text("FROM scratch\n# changed\n")
    assert record(lab).returncode == 0
    assert read_meta(lab[0])["lab_ref"]["dirty"] is True


def test_changes_only_in_meta_and_out_do_not_make_dirty(lab):
    repo = lab[0]
    assert record(lab).returncode == 0
    git(repo, "add", "recordings/s.meta.json")
    git(repo, "commit", "-q", "-m", "meta")
    (repo / "recordings/s.meta.json").write_text((repo / "recordings/s.meta.json").read_text() + " ")
    assert record(lab).returncode == 0
    assert read_meta(repo)["lab_ref"]["dirty"] is False


def test_tag_on_head_is_recorded(lab):
    git(lab[0], "tag", "ch04")
    assert record(lab).returncode == 0
    assert read_meta(lab[0])["lab_ref"]["tag"] == "ch04"


def test_oversized_video_exits_1_and_writes_no_meta(lab):
    r = record(lab, FAKE_VIDEO_BYTES="3000001")
    assert r.returncode == 1
    assert "s.webm" in r.stderr
    assert not (lab[0] / "recordings/s.meta.json").exists()


def test_boundary_size_passes(lab):
    assert record(lab, FAKE_VIDEO_BYTES="3000000").returncode == 0


def test_every_run_uses_the_built_unique_tag(lab):
    assert record(lab).returncode == 0
    tag = Path(str(lab[2]) + ".tag").read_text().strip()
    sha12 = git(lab[0], "rev-parse", "--short=12", "HEAD")
    assert tag.startswith(f"mie-rec:{sha12}-")
    builds = [a for c, a in calls(lab) if c == "build"]
    assert len(builds) == 1 and "--provenance=false" in builds[0]
    runs = [a for c, a in calls(lab) if c == "run"]
    assert len(runs) == 4  # vhs, dpkg-query, meta check, meta make
    for a in runs:
        assert a.count(tag) == 1
    assert "mie-rec:local" not in " ".join(" ".join(a) for _, a in calls(lab))


def test_run_mounts_only_recordings(lab):
    assert record(lab).returncode == 0
    want = f"{lab[0].resolve()}/recordings:/work/recordings"
    for c, a in calls(lab):
        if c == "run":
            assert [a[i + 1] for i, x in enumerate(a) if x == "-v"] == [want]


def test_run_has_no_network(lab):
    assert record(lab).returncode == 0
    for c, a in calls(lab):
        if c == "run":
            assert flag_value(a, "--network") == "none"


def test_cleanup_removes_only_own_tag_and_container(lab):
    assert record(lab).returncode == 0
    tag = Path(str(lab[2]) + ".tag").read_text().strip()
    rmi = [a for c, a in calls(lab) if c == "rmi"]
    assert rmi == [["rmi", tag]]
    runs = [a for c, a in calls(lab) if c == "run"]
    names = {flag_value(a, "--name") for a in runs}
    assert len(names) == 1
    name = names.pop()
    assert name.startswith("mie-rec-run-")
    assert [a for c, a in calls(lab) if c == "rm"] == [["rm", "-f", name]]


def test_cleanup_happens_even_when_recording_fails(lab):
    assert record(lab, FAKE_VIDEO_BYTES="3000001").returncode == 1
    assert any(c == "rmi" for c, _ in calls(lab)) and any(c == "rm" for c, _ in calls(lab))


def test_sigterm_removes_the_running_container(lab):
    import signal
    import time
    repo, bindir, log = lab
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "FAKE_LOG": str(log),
           "FAKE_TAGFILE": str(log) + ".tag", "FAKE_HANG": "1", **GIT_ENV}
    p = subprocess.Popen(["bash", str(repo / "scripts/record.sh"), "recordings/s.tape"], cwd=repo, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        if log.exists() and any(c == "run" for c, _ in calls(lab)):
            break
        time.sleep(0.1)
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=20)
    assert p.returncode != 0
    assert any(c == "rm" and a[:2] == ["rm", "-f"] for c, a in calls(lab))
    assert any(c == "rmi" for c, _ in calls(lab))


def test_changing_tape_makes_dirty_true(lab):
    # recordings/ 안이라도 meta.json 과 out/ 이 아니면 dirty 다.
    (lab[0] / "recordings/s.tape").write_text(TAPE + "Sleep 1s\n")
    assert record(lab).returncode == 0
    assert read_meta(lab[0])["lab_ref"]["dirty"] is True


def test_changing_meta_py_makes_dirty_true(lab):
    (lab[0] / "recordings/meta.py").write_text((lab[0] / "recordings/meta.py").read_text() + "# x\n")
    assert record(lab).returncode == 0
    assert read_meta(lab[0])["lab_ref"]["dirty"] is True


def test_apt_manifest_is_written_next_to_meta(lab):
    assert record(lab).returncode == 0
    assert (lab[0] / "recordings/s.apt-manifest.txt").read_text() == "ffmpeg\t1\n"
    m = read_meta(lab[0])
    import hashlib
    assert m["apt_manifest_sha256"] == hashlib.sha256(b"ffmpeg\t1\n").hexdigest()


def test_apt_manifest_does_not_make_dirty(lab):
    repo = lab[0]
    assert record(lab).returncode == 0
    git(repo, "add", "recordings/s.apt-manifest.txt", "recordings/s.meta.json")
    git(repo, "commit", "-q", "-m", "meta")
    (repo / "recordings/s.apt-manifest.txt").write_text("changed\n")
    assert record(lab).returncode == 0
    assert read_meta(repo)["lab_ref"]["dirty"] is False


def test_relative_path_from_subdirectory_works(lab):
    r = record(lab, tape="../recordings/s.tape", cwd=lab[0] / "scripts")
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("bad", ["recordings/none.tape", "../outside.tape", "README.md"])
def test_bad_tape_path_exits_2(lab, bad):
    (lab[0].parent / "outside.tape").write_text(TAPE)
    assert record(lab, tape=bad).returncode == 2


def test_unrelated_recordings_file_makes_dirty_true(lab):
    (lab[0] / "recordings/notes.txt").write_text("n\n")
    assert record(lab).returncode == 0
    assert read_meta(lab[0])["lab_ref"]["dirty"] is True


def test_oversized_video_leaves_tracked_apt_manifest_untouched(lab):
    repo = lab[0]
    (repo / "recordings/s.apt-manifest.txt").write_text("old\n")
    git(repo, "add", "recordings/s.apt-manifest.txt")
    git(repo, "commit", "-q", "-m", "manifest")
    assert record(lab, FAKE_VIDEO_BYTES="3000001").returncode == 1
    assert (repo / "recordings/s.apt-manifest.txt").read_text() == "old\n"
    assert git(repo, "status", "--porcelain", "--", "recordings/s.apt-manifest.txt") == ""
