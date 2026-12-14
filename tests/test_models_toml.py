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
