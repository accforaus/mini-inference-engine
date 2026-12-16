import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load():
    # 주석 없는 순수 JSON으로 유지해 표준 json으로 읽는다.
    return json.loads((ROOT / ".devcontainer" / "devcontainer.json").read_text())


def test_builds_from_cpu_dockerfile():
    doc = load()
    assert doc["build"] == {"dockerfile": "../Dockerfile", "context": ".."}
    assert "image" not in doc


def test_workspace_and_hf_cache_volume():
    doc = load()
    assert doc["workspaceFolder"] == "/workspace"
    assert "target=/workspace" in doc["workspaceMount"]
    vols = [m for m in doc["mounts"] if "type=volume" in m]
    assert any("target=/home/dev/.cache/huggingface" in m for m in vols)


def test_non_root_user_and_post_create():
    doc = load()
    assert doc["remoteUser"] == "dev"
    assert doc["containerUser"] == "dev"
    assert doc["postCreateCommand"] == "uv sync --locked"


def test_dockerfile_default_user_stays_root():
    # CI와 docker run은 root 기본 사용자와 /app/.venv에 기대므로 USER를 바꾸지 않는다.
    lines = (ROOT / "Dockerfile").read_text().splitlines()
    assert not any(ln.strip().upper().startswith("USER ") for ln in lines)


def test_dev_container_fails_on_lock_mismatch():
    # uv run이 lock을 조용히 갱신하지 않게 한다. 의존성을 바꿀 때는 uv lock을 명시적으로 돌린다.
    env = load()["containerEnv"]
    assert env["UV_LOCKED"] == "1"
    assert env["UV_NO_SYNC"] == "0"


def test_apt_packages_not_version_pinned_but_recorded():
    # apt 버전은 고정하지 않고 dpkg-query -W 목록을 기록한다.
    from _dockerfile import apt_pins

    for name in ("Dockerfile", "Dockerfile.rec", "Dockerfile.gpu"):
        assert apt_pins((ROOT / name).read_text()) == [], name
    assert "dpkg-query -W > /etc/mie/apt-manifest.txt" in (ROOT / "Dockerfile").read_text()


PIN = "git=1:2.47.3"

# (입력, 잡아야 하는가). 고정을 숨기는 흔한 표기와 정상 사례.
DETECTOR_CASES = [
    ("RUN apt-get install -y git=1:2.47.3\n", True),
    ("RUN apt-get -y install git=1:2.47.3\n", True),
    ("RUN apt-get update \\\n && apt-get install -y \\\n    git=1:2.47.3 curl\n", True),
    ("RUN <<EOF\napt-get update\napt-get install -y git=1:2.47.3\nEOF\n", True),
    ("ARG GV=1\nRUN apt-get install -y git=${GV}\n", True),
    ("RUN apt-get install -y git=1 || true\n", True),
    ("RUN apt-get\tinstall\t-y\tgit=1\n", True),
    ('RUN apt-get install -y "git=1:2.47.3"\n', True),
    ("RUN apt-get install -y 'git=1:2.47.3'\n", True),
    ('ARG PKGS="git=1:2.47.3"\nRUN apt-get install -y $PKGS\n', True),
    ("RUN apt install -y git=1:2.47.3\n", True),
    ("RUN aptitude install -y git=1:2.47.3\n", True),
    ("RUN /usr/bin/apt-get install -y git=1:2.47.3\n", True),
    ('RUN bash -c "apt-get install -y git=1:2.47.3"\n', True),
    ("RUN sh -c 'apt-get update && apt-get install -y git=1'\n", True),
    ('RUN ["apt-get", "install", "-y", "git=1:2.47.3"]\n', True),
    ('RUN ["/bin/sh", "-c", "apt-get install -y git=1"]\n', True),
    ("RUN apt-get install -y git/trixie\n", True),
    ("RUN apt-get install -y -t trixie-backports git\n", True),
    ("RUN apt-get install -y git \\\n# 주석 줄은 도커가 먼저 버린다\n    curl=8\n", True),
    ("# RUN apt-get install -y git=1:2.47.3\n", False),
    ("# apt-get install 할 때 git=버전 고정 금지\n", False),
    ("RUN apt-get install -y git curl\n", False),
    ("RUN DEBIAN_FRONTEND=noninteractive apt-get install -y git\n", False),
    ("RUN apt-get -o Dpkg::Options::=--force-confold install -y git\n", False),
    ("RUN apt-get install -y -o Dpkg::Options::=--force-confold git\n", False),
    ("RUN apt-get install -y git && echo a=b && export X=1/2\n", False),
    ("ENV PKG_VERSION=1.2\nRUN apt-get update\n", False),
    # 옵션 붙은 접두 명령과 RUN 플래그
    ("RUN sudo -E apt-get install -y git=1\n", True),
    ("RUN sudo -u root -H apt-get install -y git=1\n", True),
    ("RUN env -i apt-get install -y git=1\n", True),
    ("RUN env -u FOO apt-get install -y git=1\n", True),
    ("RUN nice -n 5 apt-get install -y git=1\n", True),
    ("RUN timeout 600 apt-get install -y git=1\n", True),
    ("RUN timeout -s KILL 10m apt-get install -y git=1\n", True),
    ("RUN command apt-get install -y git=1\n", True),
    ("RUN --mount=type=cache,target=/var/lib/apt/lists apt-get install -y git=1\n", True),
    ("RUN --mount=type=cache,target=/var/cache/apt --network=none apt-get install -y git=1\n", True),
    ("RUN --network=none apt-get install -y git=1\n", True),
    ("RUN --security=insecure apt-get install -y git=1\n", True),
    ('RUN --mount=type=cache,target=/var/lib/apt/lists ["apt-get", "install", "-y", "git=1"]\n', True),
    # 오탐이면 안 되는 것: 로컬 .deb 경로, 데이터 heredoc 본문
    ("RUN apt-get install -y ./vhs.deb\n", False),
    ("RUN apt-get install -y /tmp/vhs.deb ../x.deb\n", False),
    ("RUN cat <<EOF > /etc/motd\nit's apt time\nEOF\n", False),
    # heredoc 본문은 건너뛰지 않는다. 놓치는 것보다 오탐이 낫다.
    ("RUN cat <<EOF > /etc/motd\napt-get install -y git=1\nEOF\n", True),
    ("RUN bash <<EOF\napt-get install -y git=1\nEOF\n", True),
    ("RUN bash -e <<EOF\nset -x\napt-get install -y git=1\nEOF\n", True),
    ("RUN sh -s <<'EOF'\napt-get install -y git=1\nEOF\n", True),
    ("RUN cat <<EOF | sh\napt-get install -y git=1\nEOF\n", True),
    ("RUN echo $((1<<FOO))\nRUN apt-get install -y git=1\n", True),
    ('RUN echo "use <<EOF"\nRUN apt-get install -y git=1\n', True),
    ("RUN cat <<<WORD\nRUN apt-get install -y git=1\n", True),
    ("RUN cat <<EOF > /tmp/x\nhello\nRUN apt-get install -y git=1\n", True),
    ("RUN apt-get install -y 'git=1\n", True),
    # 해석 불가 줄에서 셸 -c 안의 apt
    ('RUN bash -c "apt-get install -y git=1\n', True),
    ("RUN sh -c 'apt-get install -y git=1\n", True),
    ('RUN if true; then apt-get install -y "git=1\n', True),
    ('RUN <<EOF\nsh -c "apt-get install -y git=1\necho done"\nEOF\n', True),
    # 셸 예약어 뒤의 apt
    ("RUN if true; then apt-get install -y git=1; fi\n", True),
    ("RUN for p in a; do apt-get install -y git=1; done\n", True),
    ("RUN if false; then true; else apt-get install -y git=1; fi\n", True),
    ("RUN while false; do :; done; until apt-get install -y git=1; do :; done\n", True),
    ("RUN { apt-get install -y git=1; }\n", True),
    ("RUN ! apt-get install -y git=1\n", True),
    ("RUN time apt-get install -y git=1\n", True),
    ("RUN time -p apt-get install -y git=1\n", True),
    ('RUN ["bash", "-c", "if true; then apt-get install -y git=1; fi"]\n', True),
    ("RUN if true; then apt-get install -y git; fi\n", False),
    # reinstall도 설치 하위 명령이다
    ("RUN apt reinstall -y git=1\n", True),
    ("RUN apt-get reinstall -y git/trixie\n", True),
    ("RUN apt reinstall -y 'git=1\n", True),
    ("RUN apt-get reinstall -y git\n", False),
    ("RUN --mount=type=cache,target=/var/cache/apt apt-get install -y git\n", False),
]


@pytest.mark.parametrize("text,caught", DETECTOR_CASES)
def test_pin_detector_cases(text, caught):
    from _dockerfile import apt_pins

    assert bool(apt_pins(text)) is caught, apt_pins(text)


def _mutants():
    df = (ROOT / "Dockerfile").read_text()
    rec = (ROOT / "Dockerfile.rec").read_text()
    out = {
        "P01 따옴표 고정": df.replace("--no-install-recommends git \\", '--no-install-recommends "git=1:2.47.3-0+deb13u1" \\'),
        "P02 apt install 고정": df.replace("apt-get install -y --no-install-recommends git",
                                          "apt install -y --no-install-recommends git=1:2.47.3-0+deb13u1"),
        "P03 rec 따옴표 고정": rec.replace("bash ca-certificates", '"bash=5.2" ca-certificates'),
        "P04 맨 고정": df.replace("--no-install-recommends git \\", "--no-install-recommends git=1:2.47.3-0+deb13u1 \\"),
        "P07 RUN --mount": rec + "RUN --mount=type=cache,target=/var/lib/apt/lists apt-get install -y bash=5.2\n",
        "P08 env -i": rec + "RUN env -i apt-get install -y bash=5.2\n",
        "P09 sudo -E": rec + "RUN sudo -E apt-get install -y bash=5.2\n",
        "P10 bash heredoc": rec + "RUN bash <<EOF\napt-get install -y bash=5.2\nEOF\n",
        "P11 따옴표 안 <<EOF": rec.replace("RUN apt-get update", 'RUN echo "use <<EOF to start a heredoc"\nRUN apt-get update', 1)
                                  .replace("bash ca-certificates", '"bash=5.2" ca-certificates'),
        "P13 heredoc 여러 줄 따옴표": df.replace(
            "RUN apt-get update",
            'RUN <<EOF\nsh -c "apt-get install -y git=1:2.47.3-0+deb13u1\necho done"\nEOF\nRUN apt-get update', 1),
        "P14 if/then": df.replace(
            "RUN apt-get update", "RUN if true; then apt-get install -y git=1:2.47.3-0+deb13u1; fi\nRUN apt-get update", 1),
        "P15 중괄호": df.replace(
            "RUN apt-get update", "RUN { apt-get install -y git=1:2.47.3-0+deb13u1; }\nRUN apt-get update", 1),
        "P12 산술 시프트": df.replace("RUN apt-get update", "RUN echo $((1<<FOO)) > /tmp/x\nRUN apt-get update", 1)
                                .replace("--no-install-recommends git \\", "--no-install-recommends git=1:2.47.3-0+deb13u1 \\"),
    }
    return out, df, rec


def test_pin_detector_catches_real_dockerfile_mutants():
    from _dockerfile import apt_pins

    out, df, rec = _mutants()
    for name, text in out.items():
        assert text not in (df, rec), f"{name}: 치환이 적용되지 않았다"
        assert apt_pins(text), name

def test_apt_manifest_in_image_matches_dpkg():
    import subprocess

    manifest = Path("/etc/mie/apt-manifest.txt")
    assert manifest.is_file(), "이미지에 apt 목록이 없다"
    live = subprocess.run(["dpkg-query", "-W"], capture_output=True, check=True).stdout
    assert manifest.read_bytes() == live


def test_detector_limits_are_documented():
    # 정적 검사로 막지 못하는 형태는 한계로 적어 둔다.
    header = (ROOT / "tests" / "_dockerfile.py").read_text().split('"""')[1]
    readme = (ROOT / "README.md").read_text().split("## 태그 규칙")[0]
    for word in ("eval", "ONBUILD", "xargs", "셸 함수", "env -S", "stdbuf", "ionice", "nohup", "pkgs/x.deb",
                 "${I:-install}", "Don't apt-get install here"):
        assert word in header, word
    # README 는 목록을 되풀이하지 않고 그 파일의 머리 주석을 가리킨다.
    assert "tests/_dockerfile.py" in readme and "머리 주석" in readme
