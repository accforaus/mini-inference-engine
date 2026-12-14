"""Dockerfile에서 apt 버전 고정을 찾는 최선 노력(best-effort) lint. 시험 보조용.

apt 버전은 고정하지 않는다(ADR-0011 개정). 고정하면 Debian 미러에서 그 버전이 빠지는 순간
옛 태그를 다시 빌드할 수 없다. 흔한 표기(따옴표, 변수, apt/aptitude, 절대 경로, sh -c,
exec 형식, RUN --mount 같은 플래그, sudo/env/nice/timeout/command 접두, 배포판 고정)를 잡는다.

정적 검사로 막지 못하는 형태(한계):
- eval "apt-get install …" 처럼 eval로 감싼 명령
- ONBUILD RUN … (자식 이미지 빌드 때 실행되는 명령)
- xargs apt-get install < 목록 처럼 인자를 다른 곳에서 읽는 명령
- 셸 함수로 감싼 설치(inst() { apt-get install -y "$@"; }; inst git=1)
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
}
RUN_PREFIX = re.compile(r"^\s*RUN\s+((?:--\S+\s+)*)", re.IGNORECASE)
HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
LOCAL_DEB = re.compile(r"^(\.{0,2}/).*\.deb$")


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
        if ASSIGNMENT.match(words[0]):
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
    lines = _logical_lines(text)
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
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
        heredocs = [h.group(2) for h in HEREDOC.finditer(line)]
        # `RUN <<EOF`처럼 RUN 바로 뒤의 heredoc은 셸 스크립트다. 명령 중간의 heredoc은 파일 내용이다.
        script_first = bool(m) and line.lstrip().startswith("<<")
        found += _check_shell(HEREDOC.sub(" ", line))
        for n, delim in enumerate(heredocs):
            while i < len(lines) and lines[i].strip() != delim:
                if n == 0 and script_first:
                    found += _check_shell(lines[i])
                i += 1
            i += 1  # 종료 구분자 줄
    return found
