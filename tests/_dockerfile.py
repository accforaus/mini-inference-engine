"""Dockerfile에서 apt 버전 고정을 찾는 최선 노력(best-effort) lint. 시험 보조용.

apt 버전은 고정하지 않는다(ADR-0011 개정). 고정하면 Debian 미러에서 그 버전이 빠지는 순간
옛 태그를 다시 빌드할 수 없다. 흔한 표기(따옴표, 변수, apt/aptitude, 절대 경로, sh -c,
exec 형식, RUN --mount 같은 플래그, sudo/env/nice/timeout/command/time 접두, if/then/do/{ 같은
셸 예약어 뒤, 배포판 고정)를 잡는다.

정적 검사로 막지 못하는 형태(한계):
- eval "apt-get install …" 처럼 eval로 감싼 명령
- ONBUILD RUN … (자식 이미지 빌드 때 실행되는 명령)
- xargs apt-get install < 목록 처럼 인자를 다른 곳에서 읽는 명령
- 셸 함수로 감싼 설치(inst() { apt-get install -y "$@"; }; inst git=1)
- 범위 밖 래퍼: env -S "…", stdbuf, ionice, nohup
- 하위 명령을 변수로 숨긴 설치(apt-get ${I:-install} -y git=1)
오탐으로 남는 것: ./ 없는 상대 경로의 로컬 패키지(pkgs/x.deb)는 배포판 고정처럼 잡힌다.
heredoc 데이터 본문의 따옴표 안 닫힌 문장(Don't apt-get install here)은 해석 불가로 잡힌다.
heredoc 본문은 데이터든 스크립트든 줄마다 셸 명령으로 검사한다(놓치는 것보다 오탐이 낫다).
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
# 패키지를 설치하는 하위 명령
INSTALL_VERBS = {"install", "reinstall"}
SEPARATORS = {"&&", "||", ";", "|", "&", "(", ")"}
ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
# 접두 명령: (값을 받는 옵션, 명령 앞에 오는 위치 인자 수)
WRAPPERS = {
    "env": ({"-u", "--unset", "-C", "--chdir"}, 0),
    "sudo": ({"-u", "--user", "-g", "--group", "-U", "--other-user", "-C", "--close-from",
              "-p", "--prompt", "-r", "--role", "-t", "--type", "-D", "--chdir", "-R", "--chroot",
              "-h", "--host", "-T", "--command-timeout"}, 0),
    "nice": ({"-n", "--adjustment"}, 0),
    "timeout": ({"-s", "--signal", "-k", "--kill-after"}, 1),
    "command": (set(), 0),
    "exec": ({"-a"}, 0),
    "time": (set(), 0),
}
# 명령 앞에 올 수 있는 셸 예약어. 접두 명령처럼 벗긴다.
RESERVED = {"if", "then", "else", "elif", "do", "while", "until", "{", "!"}
RUN_PREFIX = re.compile(r"^\s*RUN\s+((?:--\S+\s+)*)", re.IGNORECASE)
LOCAL_DEB = re.compile(r"^(\.{0,2}/).*\.deb$")


def _logical_lines(text: str) -> list[str]:
    # 도커처럼 주석 줄을 먼저 버리고 `\` 줄 이음을 합친다.
    kept = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    return re.sub(r"\\\n", " ", "\n".join(kept)).splitlines()


def _check_apt(words: list[str]) -> list[str]:
    if not INSTALL_VERBS & set(words[1:]):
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
        elif not seen_install and w in INSTALL_VERBS:
            seen_install = True
        elif seen_install and LOCAL_DEB.match(w) and "$" not in w:
            pass  # 로컬 .deb 파일 경로는 고정이 아니다.
        elif seen_install and ("$" in w or "=" in w or "/" in w):
            # 값을 알 수 없는 변수, 버전 고정(=), 배포판 고정(/)은 모두 실패로 본다.
            found.append(w)
        i += 1
    return found


def _strip_wrappers(words: list[str]) -> list[str]:
    words = list(words)
    while words:
        if ASSIGNMENT.match(words[0]) or words[0] in RESERVED:
            words.pop(0)
            continue
        name = os.path.basename(words[0])
        if name not in WRAPPERS:
            break
        value_opts, positional = WRAPPERS[name]
        words.pop(0)
        while words and words[0].startswith("-") and not ASSIGNMENT.match(words[0]):
            opt = words.pop(0)
            if opt == "--":
                break
            if opt in value_opts and words:
                words.pop(0)
        del words[:positional]
    return words


def _check_argv(argv: list[str]) -> list[str]:
    words = _strip_wrappers(argv)
    if not words:
        return []
    name = os.path.basename(words[0])
    if name in SHELLS and "-c" in words[1:]:
        k = words.index("-c", 1)
        return _check_shell(words[k + 1]) if k + 1 < len(words) else []
    if name in APT_COMMANDS:
        return _check_apt(words)
    return []


def _looks_like_apt(line: str) -> bool:
    # 해석할 수 없는 줄은 따옴표를 무시하고 단어 단위로 본다. sh -c "…" 안이나 여러 줄에 걸친
    # 따옴표도 잡도록 위치는 따지지 않는다. 일반 문장 오탐을 줄이려고 install/reinstall이 함께 있을 때만 본다.
    words = re.split(r"[\s;|&()'\"]+", line)
    return bool(INSTALL_VERBS & set(words)) and any(os.path.basename(w) in APT_COMMANDS for w in words)


def _check_shell(line: str) -> list[str]:
    lex = shlex.shlex(line, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    try:
        tokens = list(lex)
    except ValueError:
        # 따옴표가 닫히지 않은 줄은 해석할 수 없다. apt 명령으로 보이는 줄이면 실패로 드러낸다.
        return [f"<해석 불가: {line.strip()}>"] if _looks_like_apt(line) else []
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
        m = RUN_PREFIX.match(line)
        if m:
            # RUN 뒤의 BuildKit 플래그(--mount, --network, --security)를 벗긴다.
            line = line[m.end():]
            if line.lstrip().startswith("["):
                try:
                    found += _check_argv([str(a) for a in json.loads(line)])
                    continue
                except json.JSONDecodeError:
                    pass  # exec 형식이 아니면 셸 명령으로 읽는다.
        found += _check_shell(line)
    return found
