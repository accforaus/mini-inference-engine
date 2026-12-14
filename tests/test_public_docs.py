"""공개 저장소 독자가 따라갈 수 있는 문서인지 확인한다.

이 저장소 밖의 비공개 문서(결정 기록 번호, 설계 문서의 절, 리뷰 지적 번호)를 가리키는 주석을 남기지 않고,
없는 파일이나 산출물을 있는 것처럼 쓰지 않는다.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "out"}
SKIP_FILES = {"uv.lock"}
TEXT_SUFFIXES = {".py", ".md", ".toml", ".yml", ".yaml", ".sh", ".json", ".tape", ".txt", ".cfg", ""}

# 패턴은 조각으로 만들어 이 파일 자체가 걸리지 않게 한다.
PRIVATE_REFS = [
    re.compile("AD" + r"R-\d{4}"),
    re.compile("설계" + "서"),
    re.compile("리" + r"뷰 ?(?:[CQ]\d+|LOW|MED|HIGH|r\d)"),
    re.compile(r"\b(?:ME" + r"D|LO" + r"W)-\d+\b"),
    re.compile(r"\br\d+ " + "시점"),
]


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
            for pat in PRIVATE_REFS:
                if pat.search(line):
                    hits.append(f"{rel}:{no}: {line.strip()[:80]}")
                    break
    assert hits == [], "\n".join(hits)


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


def test_license_is_mit_and_readme_points_to_it():
    text = (ROOT / "LICENSE").read_text()
    assert text.startswith("MIT License\n")
    assert "Permission is hereby granted, free of charge" in text
    readme = (ROOT / "README.md").read_text()
    section = readme.split("## 라이선스", 1)[1]
    assert "MIT" in section and "LICENSE" in section
    assert "미정" not in section


def test_pyproject_declares_mit_license():
    import tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
