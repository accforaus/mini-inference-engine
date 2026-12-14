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
PRIVATE_REFS = [
    re.compile(r"(?i)(?<![a-z])adr[\s_-]?\d+"),                       # ADR-0011, ADR 11, ADR0011, adr-0011
    re.compile(r"결정 ?기록"),
    re.compile(r"설계 ?(?:서|문서)"),
    re.compile(r"리뷰"),                                               # 리뷰 C05, 3차 리뷰, 리뷰 r5
    re.compile(r"(?<![A-Za-z0-9_])(?:MED|LOW|HIGH|INFO)[\s_-]?\d+(?![0-9])"),  # MED-6, MED 6, HIGH-1
    re.compile(r"(?<![A-Za-z0-9_])D\d{1,2}(?![0-9A-Za-z])"),           # 결정 번호 D22
    re.compile(r"(?i)reviewer"),                                       # reviewer-lab 같은 역할 이름
    re.compile(r"(?<![A-Za-z0-9_])kb(?![A-Za-z0-9_])"),                # 비공개 사이트 저장소 이름
    re.compile(r"(?<![A-Za-z0-9_])r\d+ 시점"),
]


def _is_private_ref(line):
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
    "# 랩어라운드", "docker run mie:stage0 git status", "약 10KB", "3D 그림", "kv_bytes = 2 * L",
    "dtype bf16", "LOWER = 1", "head_dim=64", "# 마지막 줄의 JSON을 읽는 외부 수집 도구",
    "MEDIAN_MIN_N = 10", "D-type", "ADRESS",
])
def test_ordinary_lines_are_not_flagged(line):
    assert not _is_private_ref(line)


def test_gpu_image_reference_matches_repo():
    # GPU 이미지(Dockerfile.gpu)가 없으면 있는 것처럼 쓰지 않고, 추가 예정이라고 쓴다.
    if (ROOT / "Dockerfile.gpu").exists():
        return
    pyproject = (ROOT / "pyproject.toml").read_text()
    readme = (ROOT / "README.md").read_text()
    for name, text in (("pyproject.toml", pyproject), ("README.md", readme)):
        for line in text.splitlines():
            if "Dockerfile.gpu" in line or "GPU 이미지" in line:
                assert "추가 예정" in line, (name, line)


def test_readme_gif_claim_matches_repo():
    # README용 GIF가 저장소에 없으면 GIF를 만든다고 쓰지 않는다.
    readme = (ROOT / "README.md").read_text()
    has_gif = any(ROOT.rglob("*.gif"))
    if not has_gif:
        assert "GIF는 이 README용으로만 만든다" not in readme


def test_readme_records_history_cleanup():
    assert "공개 전 한 번 이력을 정리했다" in (ROOT / "README.md").read_text()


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
