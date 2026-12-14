"""Dockerfile에서 apt 버전 고정을 찾는다. 시험 보조용.

apt 버전은 고정하지 않는다(ADR-0011 개정). 고정하면 Debian 미러에서 그 버전이 빠지는 순간
옛 태그를 다시 빌드할 수 없다. 정적 검사라 모든 우회를 막지는 못하지만, Dockerfile에서
흔한 표기(따옴표, 변수, apt/aptitude, 절대 경로, sh -c, exec 형식, 배포판 고정)는 잡는다.
"""

import json
import os
import re
import shlex

APT_COMMANDS = {"apt-get", "apt", "aptitude"}
SHELLS = {"sh", "bash", "dash"}
# 값을 따로 받는 apt 옵션. 그 값은 패키지 인자가 아니다.
VALUE_OPTIONS = {"-o", "--option", "-c", "--config-file"}
# 배포판을 고르는 옵션. 버전 고정과 같은 재빌드 문제를 만든다.
RELEASE_OPTIONS = {"-t", "--target-release", "--default-release"}
SEPARATORS = {"&&", "||", ";", "|", "&", "(", ")"}
ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")


def _logical_lines(text: str) -> list[str]:
    # 도커처럼 주석 줄을 먼저 버리고 `\` 줄 이음을 합친다.
    kept = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    return re.sub(r"\\\n", " ", "\n".join(kept)).splitlines()


def _check_apt(words: list[str]) -> list[str]:
    if "install" not in words[1:]:
        return []
    found, seen_install, i = [], False, 1
    while i < len(words):
        w = words[i]
        if w in VALUE_OPTIONS:
            i += 2
            continue
        if w in RELEASE_OPTIONS:
            found.append(" ".join(words[i:i + 2]))
            i += 2
            continue
        if w.startswith(("--target-release=", "--default-release=")):
            found.append(w)
        elif w.startswith("-"):
            pass
        elif not seen_install and w == "install":
            seen_install = True
        elif seen_install and ("$" in w or "=" in w or "/" in w):
            # 값을 알 수 없는 변수, 버전 고정(=), 배포판 고정(/)은 모두 실패로 본다.
            found.append(w)
        i += 1
    return found


def _check_argv(argv: list[str]) -> list[str]:
    words = list(argv)
    # 앞쪽의 환경 변수 대입과 실행 래퍼는 건너뛴다.
    while words and (ASSIGNMENT.match(words[0]) or os.path.basename(words[0]) in {"env", "sudo", "exec"}):
        words.pop(0)
    if not words:
        return []
    name = os.path.basename(words[0])
    if name in SHELLS and "-c" in words[1:]:
        k = words.index("-c", 1)
        return _check_shell(words[k + 1]) if k + 1 < len(words) else []
    if name in APT_COMMANDS:
        return _check_apt(words)
    return []


def _check_shell(line: str) -> list[str]:
    lex = shlex.shlex(line, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    try:
        tokens = list(lex)
    except ValueError:
        # 따옴표가 닫히지 않은 줄은 해석할 수 없으므로 실패로 드러낸다.
        return [f"<해석 불가: {line.strip()}>"] if re.search(r"\bapt", line) else []
    found, cmd = [], []
    for t in tokens + [";"]:
        if t in SEPARATORS or set(t) <= set("<>"):
            found += _check_argv(cmd)
            cmd = []
        else:
            cmd.append(t)
    return found


def apt_pins(text: str) -> list[str]:
    found = []
    for line in _logical_lines(text):
        m = re.match(r"\s*RUN\s+(\[.*\])\s*$", line, re.IGNORECASE)
        if m:
            try:
                found += _check_argv([str(a) for a in json.loads(m.group(1))])
                continue
            except json.JSONDecodeError:
                pass  # exec 형식이 아니면 셸 명령으로 읽는다.
        line = re.sub(r"^\s*RUN\s+", "", line, flags=re.IGNORECASE)
        found += _check_shell(line)
    return found
