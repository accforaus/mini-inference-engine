"""녹화 대본(.tape) 고정 시험(F72).

각 장(ch01~ch07, ch09, ch13, ch15)에 계획된 대본이 있고, 대본 안의 실행 명령이 다음을 지키는지 검사한다.
- `uv run mie …` 호출은 `mie.cli.build_parser()`에 있는 하위 명령과 --옵션만 쓴다(bench의 하위 명령 포함).
- `uv run pytest …` 호출의 .py 경로는 저장소에 있다.
- 각 대본에 mie 명령이 적어도 하나 있다(빈 검사로 통과하지 않게 한다).

tape 파싱은 recordings/meta.py의 parse_tape을 그대로 쓴다(Hide~Show 구간은 명령에서 이미 빠진다).
"""

import argparse
import importlib.util
import shlex
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHAPTERS = ("ch01", "ch02", "ch03", "ch04", "ch05", "ch06", "ch07", "ch09", "ch13", "ch15")
EXPECTED_TAPE_COUNTS = {
    "ch01": 1, "ch02": 1, "ch03": 1, "ch04": 1,
    "ch05": 1, "ch06": 1, "ch07": 1, "ch09": 1, "ch13": 1, "ch15": 2,
}

# 대본에서 허용하는 셸 준비·표시 명령. 이 밖의 명령은 오답으로 본다(오탈자를 잡으려고 좁게 둔다).
# ch04는 --timing 표가 파일로만 나와서(cat으로 화면에 낸다) cat을 허용한다.
SHELL_PREFIXES = ("export ", "cd ", "clear", "mkdir ", "echo ", "cat ")


def _load_meta():
    spec = importlib.util.spec_from_file_location("rec_meta", ROOT / "recordings" / "meta.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


meta = _load_meta()


def chapter_tapes():
    """{장: [tape 경로]}. ch00-hello.tape는 패키지 골격 예시라 검사 대상이 아니다."""
    tapes = {}
    for p in sorted((ROOT / "recordings").glob("ch*.tape")):
        chapter = p.name[:4]
        if chapter in CHAPTERS:
            tapes.setdefault(chapter, []).append(p)
    return tapes


def transcript(path):
    _, commands = meta.parse_tape(Path(path).read_text(encoding="utf-8"))
    return commands


def _validate_mie(tokens, errs, path, parser=None):
    """mie 하위 명령과 옵션을 build_parser()와 대조한다. tokens는 `mie` 뒤의 목록."""
    from mie import cli

    if parser is None:
        parser = cli.build_parser()
    sub_action = next(
        (a for a in parser._actions if isinstance(a, argparse._SubParsersAction)), None
    )
    opts = {o for a in parser._actions for o in a.option_strings}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("-"):
            name = tok.split("=", 1)[0]
            if name not in opts:
                errs.append(f"{' '.join(path)}: 없는 옵션 {name}")
                i += 1
                continue
            action = next(a for a in parser._actions if name in a.option_strings)
            # 옵션 값 하나를 옆에서 가져가는 형태면 그 값도 함께 넘긴다.
            if (action.nargs in (None, 1) and i + 1 < len(tokens)
                    and not tokens[i + 1].startswith("-")):
                i += 1
            i += 1
        elif sub_action is not None and tok in sub_action.choices:
            _validate_mie(tokens[i + 1:], errs, path + [tok], sub_action.choices[tok])
            return
        else:
            errs.append(f"{' '.join(path)}: 받지 않는 위치 인자 {tok!r}")
            i += 1


def test_validate_mie_checks_leaf_subcommand_options():
    """말단 하위 명령의 옵션 검사 회귀 시험(F72-fix1, 독립 확인 r1 뮤턴트 S2 원인).

    `_validate_mie`는 하위 명령을 만나면 자식 파서로 재귀한다. 자식 파서에
    `_SubParsersAction`이 없어도 옵션 검사를 해야 한다(예전에 여기서 조기 return 했다).
    """
    errs = []
    _validate_mie(["env", "--bogus-flag"], errs, ["t.tape", "mie"])
    assert any("--bogus-flag" in e for e in errs), "말단 하위 명령의 없는 옵션이 검사에서 빠졌다"

    errs = []
    _validate_mie(["bench", "gemm", "--bogus-flag"], errs, ["t.tape", "mie"])
    assert any("--bogus-flag" in e for e in errs), "두 단계 하위 명령의 없는 옵션이 검사에서 빠졌다"

    errs = []
    _validate_mie(["bogus-subcommand"], errs, ["t.tape", "mie"])
    assert errs, "없는 하위 명령이 오류로 잡히지 않았다"

    errs = []
    _validate_mie(["kv-bytes", "--config", "models.toml"], errs, ["t.tape", "mie"])
    assert not errs, f"올바른 명령이 오류로 잡혔다: {errs}"

    errs = []
    _validate_mie(["bench", "gemm", "--sweep", "--size-mode", "llc"], errs, ["t.tape", "mie"])
    assert not errs, f"올바른 두 단계 명령이 오류로 잡혔다: {errs}"


def test_each_chapter_has_exactly_one_tape():
    """대본이 하나인 기존 장의 개수를 고정하고, 다중 대본 장은 아래 시험이 검사한다."""
    tapes = chapter_tapes()
    chapters = tuple(c for c in CHAPTERS if EXPECTED_TAPE_COUNTS[c] == 1)
    missing = [c for c in chapters if c not in tapes]
    assert not missing, f"대본 없음: {missing}"
    dup = {c: [p.name for p in tapes[c]] for c in chapters if len(tapes[c]) > 1}
    assert not dup, f"장당 대본 하나가 아니다: {dup}"


def test_chapter_tape_counts_match_the_public_plan():
    tapes = chapter_tapes()
    missing = [c for c in CHAPTERS if c not in tapes]
    assert not missing, f"대본 없음: {missing}"
    counts = {c: len(tapes.get(c, [])) for c in CHAPTERS}
    assert counts == EXPECTED_TAPE_COUNTS, counts


def test_tape_commands_use_existing_cli():
    problems = []
    checked = 0
    for chapter in CHAPTERS:
        for tape in chapter_tapes().get(chapter, []):
            has_mie = False
            for command in transcript(tape):
                try:
                    tokens = shlex.split(command)
                except ValueError as e:
                    problems.append(f"{tape.name}: 따옴표가 닫히지 않음 {command!r}: {e}")
                    continue
                if not tokens:
                    continue
                if tokens[:3] == ["uv", "run", "mie"]:
                    has_mie = True
                    checked += 1
                    _validate_mie(tokens[3:], problems, [tape.name, "mie"])
                elif tokens[:3] == ["uv", "run", "pytest"]:
                    for t in tokens[3:]:
                        if t.endswith(".py") and not (ROOT / t).is_file():
                            problems.append(f"{tape.name}: 없는 시험 파일 {t}")
                elif command.startswith(SHELL_PREFIXES):
                    continue
                else:
                    problems.append(f"{tape.name}: 알 수 없는 명령 {command!r}")
            if not has_mie:
                problems.append(f"{tape.name}: mie 명령이 없다")
    assert not problems, "\n".join(problems)
    assert checked >= 4, f"검사한 mie 명령이 너무 적다: {checked}"


def test_ch15_kv_policy_tape_uses_eviction_length():
    commands = transcript(ROOT / "recordings" / "ch15-kv-policy.tape")
    assert (
        "uv run mie generate --threads 4 --kv-policy full,window,sink-window "
        "--window 16 --sinks 2 --max-new-tokens 63 --json"
    ) in commands


def test_ch16_saturation_tape_matches_record_command_and_nine_columns():
    tape_path = ROOT / "recordings" / "ch16-observe.tape"
    commands = [
        command for command in transcript(tape_path)
        if "bench/run_ch16_saturation.py" in command
        and "--table-out ch16_saturation.json" in command
    ]
    assert len(commands) == 1

    # tape의 mkdir·환경 변수·uv run wrapper를 제거하고 runner 인수만 비교한다.
    tape_tokens = shlex.split(commands[0])
    python_index = tape_tokens.index("python")
    assert tape_tokens[python_index + 1] == "bench/run_ch16_saturation.py"
    tape_argv = tape_tokens[python_index:]

    with (ROOT / "bench" / "records.toml").open("rb") as handle:
        records = tomllib.load(handle)["record"]
    record = next(
        row for row in records
        if row["id"] == "ch16-saturation-sweep-smollm2-135m-cpu"
    )
    official_argv = shlex.split(record["command"])

    assert "--trials" in tape_argv, (
        f"ch16 tape must use the official --trials 5 command: {commands[0]}"
    )
    assert tape_argv[tape_argv.index("--trials") + 1] == "5"
    assert tape_argv == official_argv, (
        f"tape runner {tape_argv!r} != official record {official_argv!r}"
    )
    assert record["columns"] == [
        "rate", "n", "completed", "errors", "throughput_req_s",
        "p95_ttft_ms_log", "p95_ttft_ms_hist", "queue_length_max", "threads",
    ]
    assert len(record["columns"]) == 9
