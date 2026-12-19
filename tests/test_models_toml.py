import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_smollm2_135m_pinned():
    doc = tomllib.loads((ROOT / "models.toml").read_text())
    m = doc["models"]["smollm2-135m"]
    assert m["repo"] == "HuggingFaceTB/SmolLM2-135M"
    assert re.fullmatch(r"[0-9a-f]{40}", m["revision"])
    assert m["license"] == "apache-2.0"
    assert m["gated"] is False


def test_qwen3_8b_pinned():
    # qwen3-8b는 GPU 단계에서 가중치를 받으므로 config_only를 두지 않는다.
    doc = tomllib.loads((ROOT / "models.toml").read_text())
    m = doc["models"]["qwen3-8b"]
    assert m["repo"] == "Qwen/Qwen3-8B"
    assert m["revision"] == "b968826d9c46dd6066d109eabc6255188de91218"
    assert m["license"] == "apache-2.0"
    assert m["gated"] is False
    assert "config_only" not in m


def test_qwen3_0_6b_pinned_config_only():
    doc = tomllib.loads((ROOT / "models.toml").read_text())
    m = doc["models"]["qwen3-0.6b"]
    assert m["repo"] == "Qwen/Qwen3-0.6B"
    assert m["revision"] == "c1899de289a04d12100db370d81485cdf75e47ca"
    assert m["license"] == "apache-2.0"
    assert m["gated"] is False
    assert m["config_only"] is True


def test_smollm2_360m_pinned():
    # ch11 투기적 디코딩의 대상 모델. 가중치를 받으므로 config_only를 두지 않는다.
    doc = tomllib.loads((ROOT / "models.toml").read_text())
    m = doc["models"]["smollm2-360m"]
    assert m["repo"] == "HuggingFaceTB/SmolLM2-360M"
    assert m["revision"] == "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
    assert m["license"] == "apache-2.0"
    assert m["gated"] is False
    assert "config_only" not in m
