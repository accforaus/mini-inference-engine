"""mie CLI 옵션 고정(티켓 F81 C3).

- 모든 파서(메인과 하위 명령 포함)는 argparse의 접두 축약을 끈다(allow_abbrev=False).
  옵션 `--layer`를 `--layer-x`로 개명해도 축약으로 통과하면 안 된다(C3 뮤턴트).
- README에 나오는 mie 옵션 토큰은 파서에 정확히 존재해야 한다.
"""

import argparse
import re
from pathlib import Path

import pytest

from mie import cli

ROOT = Path(__file__).resolve().parent.parent


def _walk_parsers(parser):
    """메인 파서와 모든 하위 파서(bench bandwidth처럼 겹친 형태 포함)."""
    yield parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                yield from _walk_parsers(sub)


def _mie_option_strings():
    """mie 파서 전부의 옵션 문자열(긴 것과 짧은 것)."""
    options = set()
    for parser in _walk_parsers(cli.build_parser()):
        for action in parser._actions:
            options.update(action.option_strings)
    return options


def _readme():
    return (ROOT / "README.md").read_text()


def test_every_mie_parser_disables_option_abbreviation():
    """메인 파서와 모든 하위 파서의 allow_abbrev가 False다. 하나라도 제거되면 실패한다."""
    for parser in _walk_parsers(cli.build_parser()):
        assert parser.allow_abbrev is False, f"{parser.prog}의 allow_abbrev가 켜져 있다"


@pytest.mark.parametrize(
    "argv",
    [
        ["attn-dump", "--lay", "0", "--head", "0"],
        ["generate", "--temp", "0"],
        ["kv-bytes", "--lay", "1"],
        ["bench", "bandwidth", "--quic"],
    ],
)
def test_abbreviated_long_options_are_rejected(argv):
    """긴 옵션의 축약(마지막 글자를 뺀 형태)은 SystemExit로 거부된다."""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(argv)


def test_readme_option_tokens_are_not_abbreviations():
    """README의 mie 명령에서 옵션 토큰의 접두사(축약)가 없다.

    bench나 pytest처럼 mie 명령이 아닌 구간의 옵션은 검사하지 않는다.
    """
    options = _mie_option_strings()
    spans = re.findall(r"`([^`\n]+)`", _readme())
    spans += [
        ln.strip()
        for ln in _readme().splitlines()
        if re.match(r"^\s*(uv run )?mie\b", ln)
    ]
    for span in spans:
        tokens = span.split()
        if "mie" not in tokens:
            continue
        command = " ".join(tokens[tokens.index("mie") + 1:])
        for token in re.findall(r"--[A-Za-z][A-Za-z0-9-]*", command):
            if token in options:
                continue
            prefixed = [o for o in sorted(options) if o.startswith(token)]
            assert not prefixed, f"README의 {token}은(는) mie 옵션의 축약이다: {prefixed}"


def test_readme_option_check_ignores_non_mie_bench_command(monkeypatch):
    monkeypatch.setitem(
        globals(),
        "_readme",
        lambda: "`python bench/run_ch10_chunked.py --mode budget-combined`",
    )
    test_readme_option_tokens_are_not_abbreviations()


def _resolve_subparser(parser, tokens):
    """토큰이 가리키는 하위 파서까지 내려간다(mie bench bandwidth 형태)."""
    tokens = list(tokens)
    while tokens:
        sub_action = None
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                sub_action = action
                break
        if sub_action is None or tokens[0] not in sub_action.choices:
            break
        parser = sub_action.choices[tokens.pop(0)]
    return parser


def test_readme_mie_commands_use_options_of_their_subparser():
    """README의 mie 명령 토막에서 --옵션이 그 하위 파서에 정확히 존재한다.

    옵션을 개명하면(예: --layer → --layer-x) README의 원래 이름이 그 하위 파서에서
    사라지므로 이 시험이 실패한다.
    """
    parser = cli.build_parser()
    # 인라인 백틱 토막만 본다(줄바꿈 포함 토막은 코드 펜스 사이 텍스트가므로 제외).
    spans = re.findall(r"`([^`\n]+)`", _readme())
    spans += [
        ln.strip()
        for ln in _readme().splitlines()
        if re.match(r"^\s*(uv run )?mie\b", ln)
    ]
    checked = 0
    for span in spans:
        tokens = span.split()
        if "mie" not in tokens:
            continue
        rest = tokens[tokens.index("mie") + 1:]
        # 명령 앞의 환경 변수 할당(EVIDENCE_TABLE_DIR=/tmp 등)은 빼고 명령만 본다.
        while rest and re.match(r"^\w+=\S+$", rest[0]):
            rest = rest[1:]
        if not rest:
            continue
        target = _resolve_subparser(parser, rest)
        own = set()
        for action in target._actions:
            own.update(action.option_strings)
        for tok in rest:
            if tok.startswith("--"):
                assert tok in own, f"README `{span}`의 {tok}이(가) {target.prog}에 없다"
                checked += 1
    assert checked > 0, "README에서 mie 명령 옵션을 하나도 못 찾았다"