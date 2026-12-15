"""README 「챕터 태그」 표 고정(티켓 F76).

표는 ch00~ch04 행으로 준비 상태를 담는다. 각 행은 태그 칸(「태그 전」), 장 이름,
실습 명령, 녹화 대본 경로를 가진다. 실습 명령은 실제 CLI와 같은지 이 파일이 고정한다:

- 「mie …」 명령은 mie.cli.build_parser()의 하위 명령과 --옵션으로 오류 없이 해석된다.
- 「pytest …」 명령의 tests/…py 경로는 저장소에 있다.
- 녹화 대본 경로는 저장소에 있고 장 번호(chNN)가 행의 장과 같다.

표와 「태그 규칙」 절은 모순이 없게 둔다: 태그 칸은 태그를 거는 시점이 아니라
준비 상태이므로 모두 「태그 전」이다. 태그를 거는 때 이 표의 태그 칸과 함께 고친다.
"""

import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CHAPTERS = ("ch00", "ch01", "ch02", "ch03", "ch04")
NO_TAG = "태그 전"


def _chapter_rows():
    """README 「챕터 태그」 표에서 {장: [칸, …]}을 뽑는다. 칸은 태그, 장, 실습 명령, 녹화 대본 순."""
    readme = (ROOT / "README.md").read_text()
    assert "## 챕터 태그" in readme, "README에 「챕터 태그」 절이 없다"
    section = readme.split("## 챕터 태그", 1)[1].split("\n## ", 1)[0]
    rows = {}
    for line in section.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 4:
            continue
        if set(cells[0]) <= {"-", ":"} or cells[0] == "태그":
            continue  # 헤더와 구분 줄
        m = re.match(r"(ch\d\d)\b", cells[1])
        if m:
            rows[m.group(1)] = cells
    return rows


def test_table_has_a_row_for_each_chapter():
    rows = _chapter_rows()
    assert sorted(rows) == list(CHAPTERS), f"표에 없는 장: {set(CHAPTERS) - set(rows)}"


def test_tag_column_is_before_tag_for_every_row():
    # 태그는 대표가 거는 것이다. 표는 준비 상태만 적고 태그 이름을 지어 내세우지 않는다.
    for ch, cells in _chapter_rows().items():
        assert cells[0] == NO_TAG, (ch, cells[0])


def test_recording_scripts_exist_and_match_their_chapter():
    for ch, cells in _chapter_rows().items():
        tapes = re.findall(r"recordings/ch\d\d-[\w.-]+\.tape", cells[3])
        assert tapes, (ch, "녹화 대본 경로가 없다:", cells[3])
        for tape in tapes:
            assert tape.startswith(f"recordings/{ch}-"), (ch, tape)
            assert (ROOT / tape).is_file(), tape


def _commands(cell):
    return re.findall(r"`([^`]+)`", cell)


def test_exercise_commands_match_the_cli():
    from mie import cli

    parser = cli.build_parser()
    for ch, cells in _chapter_rows().items():
        cmds = _commands(cells[2])
        if ch == "ch00":
            # ch00은 책 장이 아닌 골격 확인 장면이라 mie 명령을 쓰지 않는다.
            assert not cmds, ("ch00에는 실습 명령이 없다", cmds)
            continue
        assert cmds, (ch, "실습 명령이 없다:", cells[2])
        for cmd in cmds:
            tokens = shlex.split(cmd)
            # 명령 앞의 환경 변수 할당(EVIDENCE_TABLE_DIR=… 처럼)은 빼고 명령만 검사한다.
            while tokens and re.match(r"^\w+=\S+$", tokens[0]):
                tokens = tokens[1:]
            assert tokens and tokens[0] in ("mie", "pytest"), (ch, cmd)
            if tokens[0] == "mie":
                try:
                    parser.parse_args(tokens[1:])
                except SystemExit as exc:
                    pytest.fail(f"{ch}: `{cmd}`이(가) 실제 CLI와 맞지 않는다(SystemExit {exc.code})")
            else:
                paths = re.findall(r"tests/[\w/.-]*", cmd)
                assert paths, (ch, "pytest 명령에 시험 경로가 없다:", cmd)
                for p in paths:
                    target = ROOT / p
                    if p.endswith(".py"):
                        assert target.is_file(), (ch, p)
                    else:
                        assert target.is_dir(), (ch, p)