"""공개 저장소 독자가 따라갈 수 있는 문서인지 확인한다.

이 저장소 밖의 비공개 문서(결정 기록 번호, 설계 문서의 절, 리뷰 지적 번호)를 가리키는 주석을 남기지 않고,
없는 파일이나 산출물을 있는 것처럼 쓰지 않는다.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "out"}
SKIP_FILES = {"uv.lock"}
TEXT_SUFFIXES = {".py", ".md", ".toml", ".yml", ".yaml", ".sh", ".json", ".tape", ".txt", ".cfg", ""}

# 비공개 문서를 가리키는 표기. 이 파일은 검사 대상에서 뺀다(_text_files).
# 한글은 \w에 들므로 영문 낱말 경계는 \b 대신 영숫자 전후 조건으로 쓴다("kb의"도 잡는다).
# 일반 글에 나오는 낱말(D64 head dim, 128 kb, LOW 4 bits, INFO 로그, verifier 모델)은 잡지 않도록 문맥을 요구한다.
_NOT_ALNUM = r"(?<![A-Za-z0-9_])"
PRIVATE_REFS = [
    re.compile(r"(?i)(?<![a-z])adr(?:[_-]?\d{1,4}|\s\d{2,4})(?![0-9a-z])"),  # ADR-0011, ADR 11, ADR0011. "ADR 1st" 은 제외
    re.compile(r"결정 ?기록\s*(?:\d|에서|에 따)"),                      # 결정 기록 11번. "결정 기록을 남긴다" 는 제외
    re.compile(r"설계 ?(?:서|문서)"),
    re.compile(r"(?:\d\s*차\s*|r\d+\s*)리뷰"),                       # 3차 리뷰, r3 리뷰
    re.compile(r"리뷰\s*(?:[A-Z]\d+|MED|LOW|HIGH|INFO|r\d+|지적|결과|보고|반영)|리뷰어"),  # 리뷰 C05, 리뷰 MED, 리뷰 지적, 리뷰어
    re.compile(r"(?i)(?<![a-z])review\s+(?:[A-Z]\d+|round\b|r\d+)"),  # review C05, Review round 3. "code review is welcome" 는 제외
    # MED-6, HIGH_1, INFO-3. 공백으로 쓸 때는 뒤에 지적 문맥이 있어야 한다("LOW 4 bits", "INFO 3 files" 는 제외).
    re.compile(_NOT_ALNUM + r"(?:MED|LOW|HIGH|INFO)(?:[_-]\d+(?![0-9])|\s\d+(?![0-9])(?=\s*(?:사례|지적|반영|대응|항목|번|건|에서|에 따|[)\]:])))"),
    # 결정 번호 D22, D10-2. "D64"(head dim), "D1 데이터베이스", "D3.js" 는 뒤에 결정 문맥이 없어 제외
    re.compile(_NOT_ALNUM + r"D\d{1,2}(?:-\d+|(?=\s*(?:결정|에 따|기준|참고|항목|으로 |[)\]:,])))"),
    re.compile(r"(?i)reviewer(?:[-_]|\s*(?:지적|판정|보고))"),          # reviewer-lab 같은 역할 이름. "reviewer's" 는 제외
    re.compile(_NOT_ALNUM + r"kb(?![A-Za-z0-9])(?<!\d kb)(?!\s*[=*+/])"),  # 비공개 사이트 저장소 이름과 kb_tools. "128 kb", "kb = k * b" 는 제외
    re.compile(_NOT_ALNUM + r"KB(?:\s*저장소|\s*repo(?:sitory)?\b|의 |\s*tools?\b)"),  # "KB 저장소의 도구". "10 KB/s" 는 제외
    re.compile(r"(?i)kclee-blog"),                                    # 사이트 저장소 이름
    re.compile(r"docs/(?:phase1|series)/"),                           # 비공개 저장소의 문서 경로
    re.compile(r"(?i)" + _NOT_ALNUM + r"(?:verifier\s*(?:지적|판정|보고|검증|APPROVE|CHANGES)|(?:verifier|author|reviewer|editor)-[a-z]+|team-lead)"),
    re.compile(r"팀장"),
    re.compile(r"(?i)evidence\s+run"),                                # 이 저장소에 없는 비공개 도구
    re.compile(r"(?i)(?<![A-Za-z0-9_])stage0(?![A-Za-z0-9_])"),       # 내부 진행 단계 이름
    re.compile(r"src/sim/|사이트\s*(?:의\s*)?(?:TS|src/)|사이트\(TS"),    # 비공개 사이트 저장소의 경로와 구현
    re.compile(r"(?i)runifact"),
    re.compile(_NOT_ALNUM + r"r\d+ 시점"),
]

# 줄 끝에 `public-ok: <사유>` 를 단 줄은 검사에서 뺀다. 사유가 없으면 예외가 아니다.
# test_exempt_lines_are_counted 가 그런 줄의 수를 세어 EXPECTED_EXEMPT_LINES 와 다르면 실패하므로 예외가 조용히 늘지 않는다.
EXEMPT = re.compile(r"public-ok:\s*\S")


def _is_private_ref(line):
    if EXEMPT.search(line):
        return False
    return any(pat.search(line) for pat in PRIVATE_REFS)


def _text_files():
    me = Path(__file__).resolve()
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts) or not path.is_file():
            continue
        if path.name in SKIP_FILES or path.resolve() == me or path.suffix not in TEXT_SUFFIXES:
            continue
        if path.name.endswith(".apt-manifest.txt"):
            continue
        try:
            yield rel, path.read_text()
        except UnicodeDecodeError:
            continue


def test_no_private_document_references():
    hits = []
    for rel, text in _text_files():
        for no, line in enumerate(text.splitlines(), 1):
            if _is_private_ref(line):
                hits.append(f"{rel}:{no}: {line.strip()[:80]}")
    assert hits == [], "\n".join(hits)


@pytest.mark.parametrize("line", [
    "# 근거: ADR-0011", "# 근거: ADR 11", "# 근거: ADR0011", "# 근거: adr-0011",
    "# 결정 기록 11번", "# 설계서 4절 참고", "# 설계 문서 2.4절", "# 리뷰 MED 반영", "# 리뷰 C05",
    "# MED-6 사례", "# MED 6 사례", "# LOW-21 사례", "# HIGH-1 대응", "# D22 결정에 따름",
    "# 3차 리뷰에서 나온 지적", "# reviewer-lab 지적", "# kb tools/evidence.py 참고", "# kb의 도구",
    "# r1 시점의 값",
])
def test_private_ref_forms_are_caught(line):
    assert _is_private_ref(line)


@pytest.mark.parametrize("line", [
    "# 랩어라운드", "docker run mie:dev git status", "약 10KB", "3D 그림", "kv_bytes = 2 * L",
    "dtype bf16", "LOWER = 1", "head_dim=64", "# 마지막 줄의 JSON을 읽는 외부 수집 도구",
    "MEDIAN_MIN_N = 10", "D-type", "ADRESS",
    # 앞으로 lab 글에 나올 만한 줄(r2 리뷰 INFO-3). 예외 표시 없이 통과해야 한다.
    "head dim D64", "Cloudflare D1 데이터베이스", "D3.js로 그린 그림", "D2 다이어그램", "D7 화음",
    "L1 48 kb 캐시", "kv: 128 kb", "kb = k * b", "처리량 10 KB/s", "KB/s 단위", "128kb",
    "INFO 2026-12-14 started", "INFO 3 files", "LOW 4 bits", "HIGH 16 bits", "MED 3분",
    "PR 리뷰는 환영합니다", "for the reviewer's convenience", "결정 기록을 남긴다", "ADR 1st", "adr 1",
    "speculative decoding 에서 verifier 모델이 초안을 검증한다", "the verifier forward pass", "Authoring tools",
    "team leads", "runner", "Runtime fact", "docker run mie:dev git status", "stage 0 attention", "we run evidence-based tests",
    "사이트에는 WebM/MP4를 씁니다", "code review is welcome", "리뷰 부탁드립니다",
])
def test_ordinary_lines_are_not_flagged(line):
    assert not _is_private_ref(line)


@pytest.mark.parametrize("line", [
    # 비공개 도구·저장소 이름(r2 리뷰 LOW-4)
    "# tools/src/kb_tools/evidence.py", "# kb_tools/evidence.py 참고", "# import kb_tools", "# KB 저장소의 도구", "# KB의 도구",
    "# kclee-blog 저장소의 tools", "# KCLEE-BLOG", "# docs/phase1/lab-plan-ch01-04.md 참고", "# docs/phase1/ 아래",
    # 역할 이름
    "# verifier 지적", "# verifier 판정 APPROVE", "# verifier-lab 보고", "# author-lab 작업", "# author-evidence 가 만듦",
    "# team-lead 지시", "# 팀장 지시", "# 팀장이 정한", "# reviewer-devc 점검",
    # 서비스 이름
    "# Runifact 시안", "# runifact 로 공유", "# oc-runifact",
    "# evidence run 이 읽는다", "# Evidence  Run", "docker run mie:stage0 git status", "# stage0 이미지",
    "사이트 src/sim/prng.ts와 같은 수열", "# 사이트의 TS 구현", "# 사이트(TS number)에서", "`sim/`은 src/sim/ 의 기준 구현",
    # 좁힌 뒤에도 잡혀야 하는 번호 표기
    "# D22 결정에 따름", "# (D22)", "# D10-2 결정", "# MED 6 지적", "# INFO-3 반영", "# HIGH-1 대응", "# ADR-1", "# adr 11",
    "# 리뷰 C05 반영", "# 3차 리뷰", "# r3 리뷰", "# 리뷰어 지적", "# review C05", "# Review round 3", "# 결정 기록 11번", "# 결정 기록에 따라",
])
def test_more_private_ref_forms_are_caught(line):
    assert _is_private_ref(line)


# 줄 끝 `public-ok: <사유>` 표시가 있는 줄만 검사에서 뺀다. 시험이 그 줄 수를 세어 늘면 실패한다.
def test_exempt_marker_skips_only_its_line():
    assert not _is_private_ref("# ADR-0011 public-ok: 외부 문서의 공개된 ADR 번호")
    assert _is_private_ref("# ADR-0011")


@pytest.mark.parametrize("line", ["# ADR-0011 public-ok", "# ADR-0011 public-ok:", "# ADR-0011 public-ok:   "])
def test_exempt_marker_needs_a_reason(line):
    assert _is_private_ref(line)


EXPECTED_EXEMPT_LINES = 0


def test_exempt_lines_are_counted(record_property):
    exempt = [
        f"{rel}:{no}: {line.strip()[:80]}"
        for rel, text in _text_files()
        for no, line in enumerate(text.splitlines(), 1)
        if "public-ok" in line
    ]
    record_property("public_ok_lines", len(exempt))
    print(f"public-ok 예외 줄: {len(exempt)}")
    assert len(exempt) == EXPECTED_EXEMPT_LINES, "\n".join(exempt)


def test_gpu_image_reference_matches_repo():
    # GPU 이미지(Dockerfile.gpu)가 없으면 있는 것처럼도, 곧 생길 것처럼도 쓰지 않는다.
    if (ROOT / "Dockerfile.gpu").exists():
        return
    for name in ("pyproject.toml", "README.md"):
        text = (ROOT / name).read_text()
        assert "Dockerfile.gpu" not in text and "GPU 이미지" not in text and "추가 예정" not in text, name
    assert "GPU 시험은 아직 없습니다" in (ROOT / "README.md").read_text()


def test_readme_gif_claim_matches_repo():
    # README용 GIF가 저장소에 없으면 GIF를 만든다고 쓰지 않는다.
    readme = (ROOT / "README.md").read_text()
    has_gif = any(ROOT.rglob("*.gif"))
    if not has_gif:
        assert "GIF는 이 README용으로만 만든다" not in readme


def test_readme_has_no_history_justification():
    # 이력 정리 사실을 README 에서 해명하지 않는다(선제 해명).
    assert "이력을 정리했" not in (ROOT / "README.md").read_text()


# SPDX MIT 원문(spdx/license-list-data text/MIT.txt). 저작권자 줄만 자리표시다.
SPDX_MIT = """MIT License

Copyright (c) <year> <copyright holders>

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the
following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO
EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
COPYRIGHT_LINE = re.compile(r"^Copyright \(c\) \d{4} .+$")


def test_license_matches_spdx_mit_text():
    got = (ROOT / "LICENSE").read_text().split("\n")
    want = SPDX_MIT.split("\n")
    assert len(got) == len(want)
    for no, (g, w) in enumerate(zip(got, want), 1):
        if w.startswith("Copyright (c) <year>"):
            assert COPYRIGHT_LINE.match(g), (no, g)
        else:
            assert g == w, (no, g, w)


def test_readme_license_section_points_to_mit():
    readme = (ROOT / "README.md").read_text()
    section = readme.split("## 라이선스", 1)[1]
    assert "MIT" in section and "LICENSE" in section
    assert "미정" not in section


def test_pyproject_declares_mit_license():
    import tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]


# --- README 편집 검토(문체와 공개 독자 기준) ---
def _readme_prose():
    """코드 블록을 뺀 README 줄."""
    lines, fenced = [], False
    for line in (ROOT / "README.md").read_text().splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if not fenced:
            lines.append(line)
    return lines


def test_readme_sentences_end_with_seupnida():
    bad = []
    for no, line in enumerate(_readme_prose(), 1):
        for m in re.finditer(r"[가-힣]+다\.", line):
            if not m.group().endswith("니다."):
                bad.append(f"{no}: {m.group()}")
    assert bad == [], bad


def test_readme_paragraphs_stay_short():
    long = [(no, len(line)) for no, line in enumerate(_readme_prose(), 1) if len(line) > 300]
    assert long == [], long


def test_readme_uses_public_names_and_plain_terms():
    readme = (ROOT / "README.md").read_text()
    for banned in ("Series 01", "LLM Inference Engineering", "stage0", "evidence run", "회사 이름", "사내", "대본", "<Measured>", "사이트 브라우저", "2026-12-14"):
        assert banned not in readme, banned
    assert "연재 01" in readme
    assert "SmolLM2-135M" in readme
    assert "첫 태그는 ch01 글과 함께 겁니다" in readme
    assert "그 도구는 이 저장소에 없습니다" in readme
    first = readme.split("## 챕터 태그")[0]
    assert "호스트에서 docker를 부르는 명령은 예외" in first


def test_pyproject_description_uses_public_name():
    import tomllib

    desc = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["description"]
    assert "Series 01" not in desc and "연재 01" in desc


def test_build_rec_image_comment_names_the_flag():
    head = (ROOT / "scripts" / "build-rec-image.sh").read_text().splitlines()[:5]
    assert any("--provenance=false" in line and line.startswith("#") for line in head)
