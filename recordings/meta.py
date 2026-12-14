"""녹화 메타데이터 생성과 크기 검사. 표준 라이브러리만 쓴다.

사용:
  python3 recordings/meta.py check <tape>  # 영상이 한도를 넘으면 종료 코드 1 (디스크의 실제 크기)
  python3 recordings/meta.py make <tape>   # <tape 이름>.meta.json 을 쓴다
환경 변수(record.sh 가 넘긴다): LAB_SHA, LAB_TAG(선택), LAB_DIRTY(0/1), IMAGE_ID
apt 목록은 <tape 이름>.apt-manifest.txt 에서 읽는다(record.sh 가 dpkg-query -W 로 만들고 meta.json 옆에 커밋한다).
"""
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

MAX_VIDEO_BYTES = 3_000_000  # ADR-0011: 영상 하나 3MB. 3MiB 가 아니라 10진 3MB 로 더 엄격하게 잡는다.
VIDEO_EXT = {".webm", ".mp4"}
META_FIELDS = {"lab_ref", "image_id", "apt_manifest_sha256", "recorded_at", "script", "outputs", "transcript"}
SHA40 = re.compile(r"^[0-9a-f]{40}$")
IMAGE_ID = re.compile(r"^sha256:[0-9a-f]{64}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
RECORDED_AT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def parse_tape(text):
    """tape 에서 (출력 경로 목록, 실행 명령 목록)을 뽑는다. Hide~Show 구간의 입력은 명령에서 뺀다."""
    outputs, transcript = [], []
    hidden, buf = False, ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        word, _, rest = line.partition(" ")
        rest = rest.strip()
        if word == "Output":
            outputs.append(rest)
        elif word == "Hide":
            hidden = True
        elif word == "Show":
            hidden = False
        elif word == "Type" and not hidden:
            m = re.match(r'^(["\'`])(.*)\1$', rest)
            buf += m.group(2) if m else rest
        elif word == "Enter" and not hidden:
            if buf:
                transcript.append(buf)
            buf = ""
    return outputs, transcript


def describe_file(path):
    data = Path(path).read_bytes()
    return {"name": Path(path).name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def output_files(tape_path):
    """tape 가 만드는 파일 경로 목록. Output 줄 + 같은 이름의 포스터 png(있으면)."""
    outputs, _ = parse_tape(Path(tape_path).read_text(encoding="utf-8"))
    files = [Path(o) for o in outputs]
    # 포스터는 Screenshot 으로 만들고 Output 줄에 없을 수 있으므로 같은 이름의 png 가 있으면 포함한다.
    for o in outputs:
        png = Path(o).with_suffix(".png")
        if png.exists() and png not in files:
            files.append(png)
    return files


def build_meta(tape_path, env=None, now=None):
    env = os.environ if env is None else env
    tape = Path(tape_path)
    _, transcript = parse_tape(tape.read_text(encoding="utf-8"))
    files = output_files(tape)
    manifest = tape.with_suffix(".apt-manifest.txt")
    now = now or datetime.now(timezone.utc)
    return {
        "lab_ref": {
            "sha": env["LAB_SHA"],
            "tag": env.get("LAB_TAG") or None,
            "dirty": env.get("LAB_DIRTY", "0") == "1",
        },
        "image_id": env["IMAGE_ID"],
        "apt_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "recorded_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": tape.as_posix(),
        "outputs": [describe_file(f) for f in files],
        "transcript": transcript,
    }


def validate_meta(meta):
    """스키마 위반 목록을 돌려준다. 비어 있으면 통과."""
    errs = []
    if not isinstance(meta, dict):
        return ["meta 가 객체가 아니다"]
    if set(meta) != META_FIELDS:
        errs.append(f"필드 불일치: {sorted(set(meta) ^ META_FIELDS)}")
    ref = meta.get("lab_ref")
    if not isinstance(ref, dict) or not SHA40.match(str(ref.get("sha", ""))):
        errs.append("lab_ref.sha 는 40자 소문자 16진수여야 한다")
    elif ref.get("tag") is not None and not isinstance(ref["tag"], str):
        errs.append("lab_ref.tag 는 문자열 또는 null")
    if not IMAGE_ID.match(str(meta.get("image_id", ""))):
        errs.append("image_id 는 sha256:<64 hex> 형식이어야 한다(레지스트리 digest 가 아니라 로컬 이미지 ID)")
    if not SHA256.match(str(meta.get("apt_manifest_sha256", ""))):
        errs.append("apt_manifest_sha256 은 64자 16진수여야 한다")
    if not RECORDED_AT.match(str(meta.get("recorded_at", ""))):
        errs.append("recorded_at 은 YYYY-MM-DDTHH:MM:SSZ 형식이어야 한다")
    if not isinstance(meta.get("script"), str) or not meta.get("script", "").endswith(".tape"):
        errs.append("script 는 .tape 경로여야 한다")
    outs = meta.get("outputs")
    if not isinstance(outs, list) or not outs:
        errs.append("outputs 는 비어 있지 않은 목록이어야 한다")
    else:
        for o in outs:
            if not (isinstance(o, dict) and set(o) == {"name", "bytes", "sha256"}
                    and isinstance(o["name"], str) and isinstance(o["bytes"], int)
                    and not isinstance(o["bytes"], bool) and o["bytes"] > 0
                    and re.match(r"^[0-9a-f]{64}$", str(o["sha256"]))):
                errs.append(f"outputs 항목 형식 오류: {o!r}")
    tr = meta.get("transcript")
    if not isinstance(tr, list) or not tr or not all(isinstance(c, str) and c for c in tr):
        errs.append("transcript 는 비어 있지 않은 문자열 목록이어야 한다")
    return errs


def oversized(files, limit=MAX_VIDEO_BYTES):
    """한도를 넘는 영상 (이름, 바이트) 목록. 디스크의 실제 크기를 잰다."""
    bad = []
    for f in files:
        if Path(f).suffix in VIDEO_EXT:
            size = Path(f).stat().st_size
            if size > limit:
                bad.append((Path(f).name, size))
    return bad


def _meta_path(tape):
    return Path(tape).with_suffix(".meta.json")


def main(argv):
    if len(argv) != 3 or argv[1] not in {"make", "check"}:
        print(__doc__, file=sys.stderr)
        return 2
    cmd, tape = argv[1], argv[2]
    if cmd == "check":
        bad = oversized(output_files(tape))
        for name, size in bad:
            print(f"FAIL {name}: {size} bytes > {MAX_VIDEO_BYTES}", file=sys.stderr)
        return 1 if bad else 0
    meta = build_meta(tape)
    errs = validate_meta(meta)
    if errs:
        print("\n".join(errs), file=sys.stderr)
        return 1
    _meta_path(tape).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {_meta_path(tape)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
