"""meta.json 스키마와 3MB 검사 시험. 컨테이너 안에서 `pytest recordings` 로 돌린다."""
import copy
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import meta  # noqa: E402

TAPE = """\
# 주석
Output recordings/out/x.webm
Output recordings/out/x.mp4
Set Shell "bash"
Hide
Type "export PS1='lab$ '"
Enter
Show
Type "echo hi"
Enter
Type "uname"
Type " -m"
Enter
Type "never-entered"
"""
ENV = {"LAB_SHA": "a" * 40, "IMAGE_ID": "sha256:" + "b" * 64, "LAB_DIRTY": "0"}
NOW = datetime(2026, 12, 14, 7, 30, 5, tzinfo=timezone.utc)
MANIFEST = b"ffmpeg\t7:5.1.9\nfonts-noto-cjk\t1:2022\n"


@pytest.fixture
def tape(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "recordings" / "out"
    out.mkdir(parents=True)
    (tmp_path / "recordings" / "x.tape").write_text(TAPE, encoding="utf-8")
    (out / "x.webm").write_bytes(b"w" * 10)
    (out / "x.mp4").write_bytes(b"m" * 20)
    (out / "x.png").write_bytes(b"p" * 5)
    (tmp_path / "recordings" / "x.apt-manifest.txt").write_bytes(MANIFEST)
    return Path("recordings/x.tape")


def test_limit_is_decimal_3mb():
    assert meta.MAX_VIDEO_BYTES == 3_000_000


def test_parse_tape_skips_hidden_and_unfinished_lines():
    outputs, transcript = meta.parse_tape(TAPE)
    assert outputs == ["recordings/out/x.webm", "recordings/out/x.mp4"]
    assert transcript == ["echo hi", "uname -m"]


def test_build_meta_is_valid_and_complete(tape):
    m = meta.build_meta(tape, env=ENV, now=NOW)
    assert meta.validate_meta(m) == []
    assert m["recorded_at"] == "2026-12-14T07:30:05Z"
    assert m["script"] == "recordings/x.tape"
    assert m["lab_ref"] == {"sha": "a" * 40, "tag": None, "dirty": False}
    assert m["image_id"] == ENV["IMAGE_ID"]
    assert "image_digest" not in m
    assert m["apt_manifest_sha256"] == hashlib.sha256(MANIFEST).hexdigest()
    assert [o["name"] for o in m["outputs"]] == ["x.webm", "x.mp4", "x.png"]
    assert [o["bytes"] for o in m["outputs"]] == [10, 20, 5]


def test_sha256_is_of_content_not_name(tape):
    m = meta.build_meta(tape, env=ENV, now=NOW)
    assert m["outputs"][0]["sha256"] == hashlib.sha256(b"w" * 10).hexdigest()
    assert m["outputs"][1]["sha256"] == hashlib.sha256(b"m" * 20).hexdigest()


def test_tag_is_recorded_when_present(tape):
    m = meta.build_meta(tape, env={**ENV, "LAB_TAG": "ch04"}, now=NOW)
    assert m["lab_ref"]["tag"] == "ch04"


def test_empty_tag_becomes_null(tape):
    # record.sh 는 태그가 없을 때 LAB_TAG="" 를 넘긴다.
    m = meta.build_meta(tape, env={**ENV, "LAB_TAG": ""}, now=NOW)
    assert m["lab_ref"]["tag"] is None


def test_dirty_flag_is_true_when_env_says_so(tape):
    m = meta.build_meta(tape, env={**ENV, "LAB_DIRTY": "1"}, now=NOW)
    assert m["lab_ref"]["dirty"] is True


def test_missing_manifest_is_an_error(tape):
    Path("recordings/x.apt-manifest.txt").unlink()
    with pytest.raises(FileNotFoundError):
        meta.build_meta(tape, env=ENV, now=NOW)


@pytest.mark.parametrize("mutate", [
    lambda m: m.pop("image_id"),
    lambda m: m.pop("apt_manifest_sha256"),
    lambda m: m.update(extra=1),
    lambda m: m["lab_ref"].update(sha="abc"),
    lambda m: m.update(image_id="b" * 64),
    lambda m: m.update(apt_manifest_sha256="zz"),
    lambda m: m.update(recorded_at="2026-12-14T07:30:05+00:00"),
    lambda m: m.update(recorded_at="2026-12-14t07:30:05z"),
    lambda m: m.update(script="recordings/x.sh"),
    lambda m: m.update(outputs=[]),
    lambda m: m["outputs"][0].update(bytes=0),
    lambda m: m["outputs"][0].update(bytes=True),
    lambda m: m["outputs"][0].update(sha256="zz"),
    lambda m: m.update(transcript=[]),
])
def test_validate_rejects_broken_meta(tape, mutate):
    m = meta.build_meta(tape, env=ENV, now=NOW)
    broken = copy.deepcopy(m)
    mutate(broken)
    assert meta.validate_meta(broken) != []


def test_size_check_boundary(tape):
    out = Path("recordings/out")
    (out / "x.webm").write_bytes(b"0" * 3_000_000)
    assert meta.oversized(meta.output_files(tape)) == []
    (out / "x.webm").write_bytes(b"0" * 3_000_001)
    assert meta.oversized(meta.output_files(tape)) == [("x.webm", 3_000_001)]


def test_size_check_ignores_poster(tape):
    Path("recordings/out/x.png").write_bytes(b"0" * 3_000_001)
    assert meta.oversized(meta.output_files(tape)) == []


def test_size_check_covers_outputs_in_other_dirs(tape):
    other = Path("recordings/out2")
    other.mkdir()
    Path(tape).write_text(TAPE + "Output recordings/out2/y.webm\n", encoding="utf-8")
    (other / "y.webm").write_bytes(b"0" * 3_000_001)
    assert meta.oversized(meta.output_files(tape)) == [("y.webm", 3_000_001)]


def test_cli_exit_codes_and_no_meta_on_oversize(tape):
    script = str(Path(meta.__file__))
    env = {**ENV, "PATH": "/usr/bin:/bin"}
    run = lambda *a: subprocess.run([sys.executable, "-I", script, *a], env=env, capture_output=True, text=True)
    assert run("check", str(tape)).returncode == 0
    assert run("make", str(tape)).returncode == 0
    written = json.loads(Path("recordings/x.meta.json").read_text(encoding="utf-8"))
    assert meta.validate_meta(written) == []
    Path("recordings/out/x.mp4").write_bytes(b"0" * 3_000_001)
    r = run("check", str(tape))
    assert r.returncode == 1 and "x.mp4" in r.stderr
    assert run("bogus", str(tape)).returncode == 2
