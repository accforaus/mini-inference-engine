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
