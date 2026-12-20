"""공개 저장소 독자가 따라갈 수 있는 문서인지 확인한다.

비공개 저장소의 문서를 가리키는 번호, 문서 경로, 도구와 역할 이름을 남기지 않고,
없는 파일이나 산출물을 있는 것처럼 쓰지 않는다. 이 파일도 검사 대상이다.
시험용 예시 문자열은 비공개 표기에 걸리지 않도록 가운데에 ¦ 를 끼워 두고 _u()로 지운 뒤 쓴다.
"""

import hashlib
import re
import sys
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "out"}
SKIP_FILES = {"uv.lock"}
TEXT_SUFFIXES = {".py", ".md", ".toml", ".yml", ".yaml", ".sh", ".json", ".tape", ".txt", ".cfg", ".jsonl", ""}
# Dockerfile, Dockerfile.rec 처럼 확장자 대신 이름으로 고르는 파일
TEXT_NAME_PREFIXES = ("Dockerfile",)


def _u(text):
    """예시 문자열에 끼운 ¦ 를 지운다."""
    return text.replace("¦", "")


# 비공개 문서를 가리키는 표기. 정규식 안의 비공개 이름은 이 파일도 검사하므로 조각으로 나눠 쓴다.
# 한글은 \w에 들므로 영문 낱말 경계는 \b 대신 영숫자 전후 조건으로 쓴다.
# 일반 글에 나오는 낱말(D64 head dim, 128 kb, LOW 4 bits, INFO 로그, verifier 모델)은 잡지 않도록 문맥을 요구한다.
_NOT_ALNUM = r"(?<![A-Za-z0-9_])"
# 비공개 이름(저장소, 도구, 서비스, 역할, 경로)은 이 파일에 쓰지 않는다. tests/private_name_hashes.txt 의 해시로만 비교한다(아래).
# 여기에는 이름이 아닌 번호와 문맥 표기만 정규식으로 둔다.
PRIVATE_REFS = [
    re.compile(r"(?i)(?<![a-z])adr(?:[_-]?\d{1,4}|\s\d{2,4})(?![0-9a-z])"),  # 번호가 붙은 결정 기록. "1st" 는 제외
    re.compile(r"결정 ?기록\s*(?:\d|에서|에 따)"),                      # "결정 기록을 남긴다" 는 제외
    re.compile(r"설계 ?(?:서(?! 표 밖 보조 레코드)|문서)"),
    re.compile(r"(?:\d\s*차\s*|r\d+\s*)리뷰"),
    re.compile(r"리뷰\s*(?:[A-Z]\d+|MED|LOW|HIGH|INFO|r\d+|지적)|리뷰\s*반영(?!\s*PR)"),
    re.compile(r"(?i)(?<![a-z])review\s+(?:[A-Z]\d+|round\b|r\d+)"),  # "code review is welcome" 는 제외
    # 심각도 번호. 공백으로 쓸 때는 뒤에 지적 문맥이 있어야 한다("LOW 4 bits", "(LOW 4) 비트", "INFO 3 files" 는 제외).
    re.compile(_NOT_ALNUM + r"(?:MED|LOW|HIGH|INFO)(?:[_-]\d+(?![0-9])|\s\d+(?![0-9])(?=\s*(?:사례|지적|반영|대응|항목|번|건|에서|에 따)))"),
    re.compile(_NOT_ALNUM + r"(?:MED|LOW|HIGH)\s\d+\s*:"),             # 콜론이 바로 붙은 형태. INFO 는 로그 줄이라 뺀다
    # 결정 번호. "D64"(head dim), "D1, D2 데이터베이스", "D2: 다이어그램", "D3.js" 는 뒤에 결정 문맥이 없어 제외
    re.compile(_NOT_ALNUM + r"D\d{1,2}(?:-\d+|(?=\s*(?:결정|에 따|기준|참고|항목|으로 )))"),
    re.compile(r"^(?!.*(?i:dim|head|차원)).*\(D\d{1,2}\)"),               # "(D22)". "head dim (D64)" 는 제외
    # 보고 문맥의 역할 표기. verifier 모델, author-provided 같은 일반 낱말은 제외한다
    re.compile(r"(?i)" + _NOT_ALNUM + r"verifier\s*(?:지적|판정|보고|APPROVE|CHANGES|검증\s*(?:통과|결과|보고))"),
    re.compile(r"리뷰어\s*(?:지적|판정|보고)|(?i:reviewer)\s*(?:지적|판정|보고)"),
    # 비공개 사이트 저장소의 구현을 가리키는 표기
    re.compile(r"사이트\s*(?:의\s*)?(?:TS|src/)(?![A-Za-z])|사이트\(TS(?![A-Za-z])|(?i:site)['’]s\s+(?:TS|TypeScript)\b"),
    re.compile(_NOT_ALNUM + r"r\d+ 시점"),
]

# 이름 해시. 후보는 줄의 낱말과 이어진 낱말(최대 3개), 경로 두 마디를 NFKC 소문자로 정규화한 것이다.
# `_` 는 `-` 와 같고, 숫자 꼬리(prep3)는 뗀 형태도 본다. 한글 낱말은 앞부분(조사 앞)도 본다. 숫자 바로 뒤(4 kb의)에서 시작하는 후보는 건너뛴다.
NAME_SALT = "mie-public-docs:v1:"
NAME_HASH_FILE = ROOT / "tests" / "private_name_hashes.txt"
_TOKEN = re.compile(r"[a-z0-9]+|[가-힣]+")
_PATH = re.compile(r"[a-z0-9_.\-]+(?:/[a-z0-9_.\-]+)+")


def _h(name):
    return hashlib.sha256((NAME_SALT + name).encode()).hexdigest()


def _gap_separator(gap):
    if gap == "":
        return " "
    if gap.isspace():
        return " "
    if gap in ("-", "_"):
        return "-"
    return None


def _name_candidates(line):
    text = unicodedata.normalize("NFKC", line).lower()
    out = set()
    tokens = list(_TOKEN.finditer(text))
    for i, first in enumerate(tokens):
        if first.group().isdigit():
            continue
        if i > 0 and tokens[i - 1].group().isdigit() and _gap_separator(text[tokens[i - 1].end():first.start()]):
            continue
        built = ""
        for j in range(i, min(i + 3, len(tokens))):
            tok = tokens[j].group()
            if j > i:
                sep = _gap_separator(text[tokens[j - 1].end():tokens[j].start()])
                if sep is None:
                    break
                built += sep
            if "가" <= tok[0] <= "힣":
                low = 2 if j == i else 1
                for k in range(low, len(tok) + 1):
                    out.add(built + tok[:k])
            else:
                out.add(built + tok)
                if j > i:
                    stripped = tok.rstrip("0123456789")
                    if stripped and stripped != tok:
                        out.add(built + stripped)
            built += tok
    for m in _PATH.finditer(text):
        segs = [x.strip(".") for x in m.group().split("/")]
        out.update(f"{a}/{b}" for a, b in zip(segs, segs[1:]) if a and b)
    return out


def _name_hits(line, hashes):
    return [c for c in _name_candidates(line) if _h(c) in hashes]


PRIVATE_NAME_HASHES = frozenset(
    ln for ln in NAME_HASH_FILE.read_text().splitlines() if ln and not ln.startswith("#")
)

# 예외 표시: 줄 안에 EXEMPT 가 맞는 표시와 사유를 적은 줄은 검사에서 뺀다. 사유가 없으면 예외가 아니다.
# test_exempt_lines_are_counted 가 그런 줄의 수를 세어 EXPECTED_EXEMPT_LINES 와 다르면 실패하므로 예외가 조용히 늘지 않는다.
EXEMPT = re.compile(r"public" r"-ok:\s*\S")


def _is_private_ref(line):
    if EXEMPT.search(line):
        return False
    return any(pat.search(line) for pat in PRIVATE_REFS) or any(
        pattern.search(line) for _, pattern in PRIVATE_IDENTIFIER_PATTERNS
    ) or bool(_name_hits(line, PRIVATE_NAME_HASHES))


def _is_text_file(path):
    if path.name in SKIP_FILES or path.name.endswith(".apt-manifest.txt"):
        return False
    return path.suffix in TEXT_SUFFIXES or path.name.startswith(TEXT_NAME_PREFIXES)


def _all_files():
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts) or not path.is_file():
            continue
        yield rel, path


def _text_files():
    for rel, path in _all_files():
        if not _is_text_file(path):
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


ABSOLUTE_HOME_PREFIX = _u("/h¦ome/")
CONTAINER_HOME_PATHS = {
    ".devcontainer/devcontainer.json": {_u("/h¦ome/d¦ev")},
    "Dockerfile": {_u("/h¦ome/d¦ev")},
    "Dockerfile.gpu": {_u("/h¦ome/d¦ev")},
    "Dockerfile.rec": {_u("/h¦ome/l¦ab")},
    "tests/test_devcontainer.py": {_u("/h¦ome/d¦ev")},
}
ABSOLUTE_HOME_PATH = re.compile(re.escape(ABSOLUTE_HOME_PREFIX) + r"[A-Za-z0-9_.-]+")


def test_no_absolute_home_paths_outside_container_accounts():
    hits = []
    for rel, text in _text_files():
        for no, line in enumerate(text.splitlines(), 1):
            for match in ABSOLUTE_HOME_PATH.finditer(line):
                if match.group() in CONTAINER_HOME_PATHS.get(str(rel), set()):
                    continue
                hits.append(f"{rel}:{no}")
    assert hits == [], "\n".join(hits)


def test_absolute_home_path_checker_catches_a_user_path():
    line = _u("예시 /h¦ome/us¦er/tmp/를 쓴다")
    assert ABSOLUTE_HOME_PATH.search(line)


def test_scan_includes_this_file_and_dockerfile_variants():
    scanned = {str(rel) for rel, _ in _text_files()}
    assert str(Path(__file__).resolve().relative_to(ROOT)) in scanned
    for name in ("Dockerfile", "Dockerfile.rec", "Dockerfile.gpu"):
        if (ROOT / name).exists():
            assert name in scanned, name


PRIVATE_IDENTIFIER_PATTERNS = [
    ("private IPv4", re.compile(_u(r"192\.16¦8\."), re.IGNORECASE)),
    ("GPU UUID", re.compile(_u(r"GP¦U-[0-9a-f]{8}-"), re.IGNORECASE)),
    ("private handle", re.compile(_u(r"@all4¦land"), re.IGNORECASE)),
    ("absolute home path", re.compile(_u(r"/h¦ome/su¦per"), re.IGNORECASE)),
    ("company name", re.compile(_u(r"All4¦Land"), re.IGNORECASE)),
    ("server name", re.compile(_u(r"Eu¦ler"), re.IGNORECASE)),
    ("CPU vendor", re.compile(_u(r"EP¦YC"), re.IGNORECASE)),
    ("CPU model", re.compile(_u(r"Thread¦ripper"), re.IGNORECASE)),
    ("CPU model", re.compile(_u(r"Xe¦on"), re.IGNORECASE)),
]


AUTHORITATIVE_PRIVATE_IDENTIFIER_CASES = [
    _u("DUMMY 192.16¦8."),
    _u("DUMMY GP¦U-01234567-"),
    _u("DUMMY @all4¦land"),
    _u("DUMMY /h¦ome/su¦per"),
    _u("DUMMY All4¦Land"),
    _u("DUMMY Eu¦ler"),
    _u("DUMMY EP¦YC"),
    _u("DUMMY Thread¦ripper"),
    _u("DUMMY Xe¦on"),
]


def test_authoritative_private_identifier_forms_are_caught():
    missed = [
        index
        for index, line in enumerate(AUTHORITATIVE_PRIVATE_IDENTIFIER_CASES, 1)
        if not _is_private_ref(line)
    ]
    assert missed == [], f"uncaught cases: {missed}"


def test_no_authoritative_private_identifiers():
    hits = [
        f"{rel}:{no}: {kind}"
        for rel, text in _text_files()
        for no, line in enumerate(text.splitlines(), 1)
        for kind, pattern in PRIVATE_IDENTIFIER_PATTERNS
        if pattern.search(line)
    ]
    assert hits == [], "\n".join(hits)


BINARY_SUFFIXES = {".png", ".webm", ".mp4", ".gif", ".jpg"}


def _unknown_files(paths):
    """검사에서 빠지는데 이유도 없는 파일(이진 파일, 잠금 파일, 자동 생성 목록만 빠질 수 있다)."""
    return [
        str(p)
        for p in paths
        if not _is_text_file(p) and p.name not in SKIP_FILES and not p.name.endswith(".apt-manifest.txt")
        and p.suffix not in BINARY_SUFFIXES
    ]


def test_unscanned_files_are_known():
    assert _unknown_files(path for _, path in _all_files()) == []


def test_unknown_file_checker_flags_new_extensions():
    assert _unknown_files([Path("sim/x.ts"), Path("a.PNG".lower()), Path("uv.lock"), Path("Dockerfile.rec"), Path("x.apt-manifest.txt")]) == ["sim/x.ts"]


CASES_CAUGHT = [
    "# 근거: AD¦R-0011", "# 근거: AD¦R 11", "# 근거: AD¦R0011", "# 근거: ad¦r-0011",
    "# 결정 ¦기록 11번", "# 설¦계서 4절 참고", "# 설¦계 문서 2.4절", "# 리¦뷰 MED 반영", "# 리¦뷰 C05",
    "# M¦ED-6 사례", "# M¦ED 6 사례", "# L¦OW-21 사례", "# H¦IGH-1 대응", "# D¦22 결정에 따름",
    "# 3차 리¦뷰에서 나온 지적", "# r¦1 시점의 값",
]


@pytest.mark.parametrize("line", [_u(x) for x in CASES_CAUGHT])
def test_private_ref_forms_are_caught(line):
    assert _is_private_ref(line)


CASES_ORDINARY = [
    "# 랩어라운드", "docker run mie:dev git status", "약 10KB", "3D 그림", "kv_bytes = 2 * L",
    "dtype bf16", "LOWER = 1", "head_dim=64", "# 마지막 줄의 JSON을 읽는 외부 수집 도구",
    "MEDIAN_MIN_N = 10", "D-type", "ADRESS",
    # 앞으로 lab 글에 나올 만한 줄. 예외 표시 없이 통과해야 한다.
    "head dim D64", "head dim (D64)", "리뷰 반영 PR", "(D64) 헤드 차원", "INFO 3: 파일", "verifier 검증 단계", "Cloudflare D1 데이터베이스", "D1, D2 데이터베이스", "D2: 다이어그램",
    "D3.js로 그린 그림", "D2 다이어그램", "D7 화음", "# 설계¦서 표 밖 보조 레코드",
    "L1 48 kb 캐시", "kv: 128 kb", "kb = k * b", "처리량 10 KB/s", "KB/s 단위", "128kb", "kb 단위로 센다", "kb, mb, gb 단위",
    "1 KB의 메모리", "블록 크기 4 KB의 페이지", "16 kb의 블록", "L1 캐시는 32 KB의 용량입니다",
    "INFO 2026-12-14 started", "INFO 3 files", "LOW 4 bits", "HIGH 16 bits", "(LOW 4) 비트", "MED 3분",
    "PR 리뷰는 환영합니다", "코드 리뷰 결과를 반영합니다", "리뷰어를 기다립니다", "for the reviewer's convenience",
    "결정 기록을 남긴다", "ADR 1st", "adr 1",
    "speculative decoding 에서 verifier 모델이 초안을 검증한다", "the verifier forward pass", "verifier 검증 단계에서 draft 토큰을 받는다",
    "verifier-side 계산", "author-provided 값", "editor-friendly 서식", 
    "runner", "Runtime fact", 
    "사이트에는 WebM/MP4를 씁니다", "사이트의 TSV 파일", "사이트(TSMC 사례)", "code review is welcome", "리뷰 부탁드립니다",
]


@pytest.mark.parametrize("line", [_u(x) for x in CASES_ORDINARY])
def test_ordinary_lines_are_not_flagged(line):
    assert not _is_private_ref(line)


CASES_CAUGHT_MORE = [
    # 보고 문맥의 역할 표기와 사이트 구현 표기(이름 자체는 해시로만 비교하므로 여기에 두지 않는다)
    "# verifier 지¦적", "# verifier 판¦정 APPROVE", "# 리뷰어 지¦적", "# reviewer 판¦정",
    "# 사이트의 T¦S 구현", "# 사이트 T¦S 구현", "# 사이트(T¦S number)에서", "# the site's T¦S code",
    # 좁힌 뒤에도 잡혀야 하는 번호 표기
    "# D¦22 결정에 따름", "# D¦10-2 결정", "# M¦ED 6 지적", "# I¦NFO-3 반영", "# H¦IGH-1 대응", "# AD¦R-1", "# ad¦r 11",
    "# 리¦뷰 C05 반영", "# 3차 리¦뷰", "# r3 리¦뷰", "# review ¦C05", "# Review ¦round 3", "# 결정 ¦기록 11번", "# 결정 ¦기록에 따라",
    # 오탐이 늘지 않는 선에서 되살린 표기
    "# (D¦22)", "# M¦ED 6: 반영", "# verifier 검¦증 통과", "# verifier 검¦증 결과", "# 리¦뷰 반영",
]


@pytest.mark.parametrize("line", [_u(x) for x in CASES_CAUGHT_MORE])
def test_more_private_ref_forms_are_caught(line):
    assert _is_private_ref(line)


def test_exempt_marker_skips_only_its_line():
    marker = "public" "-ok: 외부 문서의 공개된 번호"
    assert not _is_private_ref(_u(f"# AD¦R-0011 {marker}"))
    assert _is_private_ref(_u("# AD¦R-0011"))


@pytest.mark.parametrize("tail", ["", ":", ":   "])
def test_exempt_marker_needs_a_reason(tail):
    assert _is_private_ref(_u("# AD¦R-0011 public" "-ok" + tail))


EXPECTED_EXEMPT_LINES = 0


def test_exempt_lines_are_counted(record_property):
    exempt = [
        f"{rel}:{no}: {line.strip()[:80]}"
        for rel, text in _text_files()
        for no, line in enumerate(text.splitlines(), 1)
        if EXEMPT.search(line)
    ]
    record_property("public_ok_lines", len(exempt))
    print(f"예외 표시 줄: {len(exempt)}")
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


# --- README 문체와 공개 독자 기준 ---
def _prose_lines(text):
    """코드 블록을 뺀 줄."""
    lines, fenced = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if not fenced:
            lines.append(line)
    return lines


def _readme_prose():
    return _prose_lines((ROOT / "README.md").read_text())


# 문장 끝이 아니라 명사로 끝나는 낱말(표 칸이나 목록 항목의 끝에 올 수 있다)
NOUN_ENDINGS = {"포함", "적합", "허용", "불일치", "일치", "없음"}


def _bad_endings(lines):
    """문장 끝이 「~습니다」 계열이 아닌 곳. 표의 칸과 목록 줄도 문장으로 본다. 코드 블록 안의 주석은 코드 관례를 따른다."""
    bad = []
    for no, line in enumerate(lines, 1):
        for cell in line.split("|"):
            for m in re.finditer(r"[가-힣]*(?:다|음|함)(?=\s*(?:[.)\]:!?]|$))", cell):
                word = m.group()
                if not word.endswith("니다") and word not in NOUN_ENDINGS:
                    bad.append(f"{no}: {word}")
    return bad


@pytest.mark.parametrize("text", [
    "않음.", "않는다", "않습니다(용량이 크다).", "않는다:", "한다.", "했다.", "기록함.", "쓴다)", "되지 않는다!",
    "| 쓴다 | 값 |", "| 항목 | 쓴다 |",
])
def test_sentence_ending_checker_flags(text):
    assert _bad_endings([text]) != []


@pytest.mark.parametrize("text", [
    "않습니다.", "합니다", "입니다)", "아직 없습니다:", "함수를 씁니다.", "포함", "| 항목 | 내용입니다. |", "이름 | 값",
])
def test_sentence_ending_checker_passes(text):
    assert _bad_endings([text]) == []


def test_readme_sentences_end_with_seupnida():
    assert _bad_endings(_readme_prose()) == []


def _without_inline_code(text):
    """백틱 인라인 코드(`...`)를 뺀 글. 코드는 문장이 아니므로 길이에서 세지 않는다."""
    return re.sub(r"`[^`]*`", "", text)


def _long_paragraphs(lines, limit=300):
    """빈 줄, 목록 항목, 표 줄, 제목을 경계로 묶은 문단 중 limit 자를 넘는 것."""
    out, buf, start = [], [], 0

    def flush():
        nonlocal buf
        if buf:
            plain = _without_inline_code("".join(buf))
            if len(plain) > limit:
                out.append((start, len(plain)))
        buf = []

    for no, line in enumerate(lines, 1):
        stripped = line.strip()
        boundary = not stripped or stripped.startswith(("-", "|", "#", "1.", "2.", "3.", "4.", "5.", "*"))
        if boundary:
            flush()
            if stripped:
                buf, start = [stripped], no
            continue
        if not buf:
            start = no
        buf.append(stripped)
    flush()
    return out


TABLE_UNIT_LIMIT = 300


def _long_table_units(lines, limit=TABLE_UNIT_LIMIT):
    """표 행의 '|' 셀과 '<br>'로 나눈 항목마다 limit 자를 넘는 것.

    문단과 마찬가지로 백틱 인라인 코드는 길이에서 세지 않는다.
    """
    out = []
    for no, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        for cell in stripped.strip("|").split("|"):
            for unit in cell.split("<br>"):
                text = _without_inline_code(unit).strip()
                if len(text) > limit:
                    out.append((no, len(text)))
    return out


def test_paragraph_checker_counts_joined_lines():
    three_lines = ["가" * 200, "나" * 200, "다" * 200]
    assert _long_paragraphs(three_lines) != []
    assert _long_paragraphs([three_lines[0], "", three_lines[1], "", three_lines[2]]) == []
    assert _long_paragraphs(["가" * 301]) != []
    assert _long_paragraphs(["가" * 300]) == []


def test_readme_paragraphs_stay_short():
    assert _long_paragraphs(_readme_prose()) == []


@pytest.mark.parametrize("row,size", [
    ("| " + "가" * 301 + " |", 305),
    ("| " + "가" * 200 + " | " + "나" * 200 + " |", 407),
])
def test_readme_paragraph_checker_flags_probe_rows(monkeypatch, row, size):
    assert len(row) == size
    module = sys.modules[test_readme_paragraphs_stay_short.__module__]
    monkeypatch.setattr(module, "_readme_prose", lambda: [row])
    with pytest.raises(AssertionError):
        test_readme_paragraphs_stay_short()


def test_table_unit_checker_flags_long_cell():
    assert _long_table_units(["| " + "가" * 301 + " |"]) != []
    assert _long_table_units(["| " + "가" * 300 + " |"]) == []
    assert _long_table_units(["| " + "가" * 150 + "<br>" + "나" * 150 + " |"]) == []
    assert _long_table_units(["| " + "가" * 301 + "<br>짧다 |"]) != []


def test_long_paragraph_checker_still_flags_table_rows():
    assert _long_paragraphs(["| " + "가" * 301 + " |"]) != []


def test_readme_table_units_stay_short():
    assert _long_table_units(_readme_prose()) == []


def test_inline_code_is_not_counted_in_paragraph_or_row_length():
    long_code = "`" + "가" * 350 + "`"
    assert _long_paragraphs([long_code]) == []
    assert _long_paragraphs(["| `" + "가" * 350 + "` |"]) == []
    assert _long_table_units(["| `" + "가" * 350 + "` |"]) == []
    assert _long_paragraphs(["가" * 301 + " " + long_code]) != []


def test_readme_ch08_row_passes_with_inline_code_excluded():
    rows = [line.strip() for line in _readme_prose() if "ch08 연속 배칭" in line]
    assert len(rows) == 1
    row = rows[0]
    assert len(row) > 300
    assert _long_paragraphs([row]) == []
    assert _long_table_units([row]) == []


def test_readme_ch12_row_marks_gpu_follow_up():
    rows = [line for line in _readme_prose() if "| 태그 전 | ch12 " in line]
    assert len(rows) == 1
    assert "없음(GPU 후속 작업)" in rows[0]


HISTORY_JUSTIFICATION = re.compile(r"(?:이력|히스토리|history).{0,12}(?:정리|재작성|rewrit)|(?:정리|재작성).{0,8}(?:이력|히스토리)", re.I)


@pytest.mark.parametrize("text", [
    "공개 전 한 번 이력을 정리했습니다.", "공개 전에 이력을 한 번 정리했습니다.", "공개 전 git 히스토리를 정리했습니다.",
    "이력을 재작성했습니다.", "The history was rewritten before release.", "정리한 이력입니다.",
])
def test_history_justification_checker_flags(text):
    assert HISTORY_JUSTIFICATION.search(text)


@pytest.mark.parametrize("text", ["이력을 rebase하거나 squash하면 SHA가 바뀝니다.", "정리 작업은 없습니다."])
def test_history_justification_checker_passes_plain_sentences(text):
    assert not HISTORY_JUSTIFICATION.search(text)


def test_readme_has_no_history_justification():
    # 이력 정리 사실을 README 에서 해명하지 않는다(선제 해명).
    assert not HISTORY_JUSTIFICATION.search((ROOT / "README.md").read_text())


def test_readme_uses_public_names_and_plain_terms():
    readme = (ROOT / "README.md").read_text()
    banned_parts = ("Ser¦ies 01", "LLM Inference Eng¦ineering", "회사 ¦이름", "사¦내", "대¦본", "사이트 브¦라우저", "2026-12-14")
    for banned in (_u(b) for b in banned_parts):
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


# --- 비공개 이름은 해시로만 둔다 ---
EXPECTED_NAME_HASH_COUNT = 784
EXPECTED_NAME_HASH_DIGEST = "fafdd8c87384029a594e740166bdb0004cd7415e08a6c7b74617ca13c6806e3f"  # 파일 전체의 sha256. 해시를 지우거나 바꾸면 실패한다


def test_name_hash_file_is_hex_sorted_unique_and_pinned():
    lines = [ln for ln in NAME_HASH_FILE.read_text().splitlines() if ln and not ln.startswith("#")]
    assert all(re.fullmatch(r"[0-9a-f]{64}", ln) for ln in lines)
    assert lines == sorted(set(lines))
    assert len(lines) == EXPECTED_NAME_HASH_COUNT
    assert hashlib.sha256(NAME_HASH_FILE.read_bytes()).hexdigest() == EXPECTED_NAME_HASH_DIGEST


SYNTH = ("zzwidget", "acme-gadget", "acme gadget", "qq/ww", "라마바", "unit 의", "aa-bb-cc", "라")


@pytest.mark.parametrize("line", [
    "# zzwidget 사용", "ZZWidget 이다", "# ＺＺＷＩＤＧＥＴ", "x zzwidget-core y", "zz-widget 이 아님 zzwidget",
    "# acme-gadget", "# acme_gadget", "# Acme-Gadget", "# acme  gadget", "# acme-gadget2", "# acme_gadget12 참고",
    "# qq/ww/x.py", "# ../qq/ww/", "# 라마바", "# 라마바가 한다", "unit 의 크기",
    "# aa-bb-cc", "# aa_bb_cc 참고", "x aa-bb-cc-dd y",
])
def test_name_detector_flags_synthetic_names(line):
    assert _name_hits(line, {_h(n) for n in SYNTH})


@pytest.mark.parametrize("line", [
    "# zzwidgets", "# zz widget", "# acmegadget", "# acme-gadgets", "# acme", "# qq/www", "# qq/x/ww", "# 라마", "# 마바",
    "3 unit의 크기", "3 unit 의 크기", "unit", "# 설명",
    "# aa-bb", "# bb-cc", "# aa bb cc", "# 라", "# 라 마",
])
def test_name_detector_ignores_near_misses(line):
    assert not _name_hits(line, {_h(n) for n in SYNTH})


def test_private_ref_uses_the_name_detector(monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "PRIVATE_NAME_HASHES", frozenset({_h("zzwidget")}))
    assert _is_private_ref("# zzwidget")
    assert not _is_private_ref("# plain")


# --- 해시 파일을 실제로 읽는지(카나리아)와 소금 고정 ---
CANARY = _u("zzcan¦ary")  # 비공개 이름이 아닌 의미 없는 합성 낱말. 목록 생성 쪽이 해시를 해시 파일에 넣는다


def test_salt_is_pinned():
    assert NAME_SALT == "mie-public-docs:v1:"


def test_real_hash_file_is_read_and_contains_the_canary():
    assert _h(CANARY) in PRIVATE_NAME_HASHES
    assert _is_private_ref(f"# {CANARY} 확인")
    assert not _is_private_ref("# zzcanaries 확인")


@pytest.mark.parametrize("line", ["kb에서 MB로 바꾼다", "의존성 kb 의 크기", "kb 의 크기를 센다"])
def test_unit_conversion_sentences_are_not_flagged(line):
    assert not _is_private_ref(line)
