"""Dockerfile에서 apt-get install의 버전 고정(pkg=ver)을 찾는다. 시험 보조용."""

import re


def apt_pins(text: str) -> list[str]:
    # `\` 줄 이음을 먼저 합쳐서, 다음 줄에 쓴 고정도 같은 명령으로 본다.
    joined = re.sub(r"\\\n", " ", text)
    pins = []
    for line in joined.splitlines():
        for cmd in re.split(r"&&|;|\|\|", line):
            words = cmd.split()
            if "apt-get" in words and "install" in words:
                after = words[words.index("install") + 1:]
                pins += [w for w in after if not w.startswith("-") and re.fullmatch(r"[\w.+-]+=\S+", w)]
    return pins
