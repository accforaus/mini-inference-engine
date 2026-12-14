import json
from pathlib import Path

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
    # ADR-0011 개정: apt 버전은 고정하지 않고 dpkg-query -W 목록을 기록한다.
    from tests._dockerfile import apt_pins

    for name in ("Dockerfile", "Dockerfile.rec"):
        assert apt_pins((ROOT / name).read_text()) == [], name
    assert "dpkg-query -W > /etc/mie/apt-manifest.txt" in (ROOT / "Dockerfile").read_text()


def test_pin_detector_sees_continued_lines():
    # `\` 다음 줄에 쓴 고정도 잡아야 한다(리뷰 Q02).
    from tests._dockerfile import apt_pins

    text = "RUN apt-get update \\\n    && apt-get install -y --no-install-recommends \\\n        git=1:2.47.3 curl\n"
    assert apt_pins(text) == ["git=1:2.47.3"]
    assert apt_pins("RUN apt-get install -y git curl\n") == []
    assert apt_pins("RUN apt-get install -y git=1 \\\n && echo a=b\n") == ["git=1"]


def test_apt_manifest_in_image_matches_dpkg():
    import subprocess

    manifest = Path("/etc/mie/apt-manifest.txt")
    assert manifest.is_file(), "이미지에 apt 목록이 없다"
    live = subprocess.run(["dpkg-query", "-W"], capture_output=True, check=True).stdout
    assert manifest.read_bytes() == live
