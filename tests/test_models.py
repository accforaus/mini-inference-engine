"""mie.models와 CI의 모델 내려받기 단계 확인.

models.toml의 revision 값을 시험 안에서 그대로 읽어 단언에 쓴다(값을 여기 적지 않는다).
"""

import tomllib
from pathlib import Path

import pytest

import mie.models as models

ROOT = Path(__file__).resolve().parent.parent


def _spec_doc(key: str) -> dict:
    doc = tomllib.loads((ROOT / "models.toml").read_text(encoding="utf-8"))
    return doc["models"][key]


def _revision_of(key: str) -> str:
    return _spec_doc(key)["revision"]


def test_resolve_accepts_key_and_repo():
    by_key = models.resolve("smollm2-135m")
    by_repo = models.resolve("HuggingFaceTB/SmolLM2-135M")
    assert by_key == by_repo
    assert by_key.key == "smollm2-135m"
    assert by_key.repo == "HuggingFaceTB/SmolLM2-135M"
    assert by_key.revision == _revision_of("smollm2-135m")
    assert by_key.config_only is False


def test_snapshot_uses_pinned_revision(monkeypatch, tmp_path):
    # huggingface_hub 호출을 가짜로 바꿔 인자를 확인한다(네트워크 없이 돈다).
    calls = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path / "snap")

    monkeypatch.setattr(models, "snapshot_download", fake_snapshot_download)
    got = models.snapshot("smollm2-135m")
    assert got == tmp_path / "snap"
    assert len(calls) == 1
    assert calls[0]["repo_id"] == "HuggingFaceTB/SmolLM2-135M"
    assert calls[0]["revision"] == _revision_of("smollm2-135m")


def test_unknown_model_is_error(monkeypatch):
    # 목록에 없는 모델은 내려받기를 시도하지 않고 실패한다.
    def fail(**kwargs):
        raise AssertionError("목록에 없는 모델의 내려받기를 시도했다")

    monkeypatch.setattr(models, "snapshot_download", fail)
    with pytest.raises(ValueError):
        models.resolve("no-such-model")
    with pytest.raises(ValueError):
        models.snapshot("no-such-model")


def test_ci_downloads_pinned_model():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    revision = _revision_of("smollm2-135m")
    # 내려받기 단계가 mie.models.snapshot(revision을 models.toml에서 읽는 코드)을 통과한다.
    assert "from mie.models import snapshot" in ci
    # revision을 ci.yml에 하드코딩하지 않는다(models.toml이 바뀌면 CI가 따라간다).
    assert revision not in ci
    # HF 캐시 키가 models.toml 변경을 따라간다.
    assert "hashFiles('models.toml')" in ci
    # 모델 내려받기는 pytest 단계보다 앞에 있다.
    assert ci.index("from mie.models import snapshot") < ci.index("uv run pytest")