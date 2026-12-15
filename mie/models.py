"""models.toml을 읽고 고정 revision으로 모델을 내려받는다.

models.toml은 저장소에 있는 공개 목록이다(사용 모델과 Hugging Face revision 고정).
가중치는 이 저장소에 두지 않고, 내려받으면 HF 캐시(HF_HOME)에 남긴다.
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS_TOML = Path(__file__).resolve().parent.parent / "models.toml"


@dataclass(frozen=True)
class ModelSpec:
    key: str            # models.toml 키 (예: "smollm2-135m")
    repo: str
    revision: str       # 40자 커밋
    config_only: bool   # 가중치 없이 config.json만 쓰는 모델


def load_specs(path: Path = MODELS_TOML) -> dict[str, ModelSpec]:
    """models.toml의 항목을 전부 ModelSpec으로 바꾸는다. 목록에 없는 키(license 등)는 담지 않는다."""
    doc = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return {
        key: ModelSpec(
            key=key,
            repo=m["repo"],
            revision=m["revision"],
            config_only=bool(m.get("config_only", False)),
        )
        for key, m in doc["models"].items()
    }


def resolve(name: str) -> ModelSpec:
    """models.toml 키 또는 repo 이름으로 찾는다. 목록에 없으면 내려받지 않고 오류다."""
    specs = load_specs()
    if name in specs:
        return specs[name]
    for spec in specs.values():
        if spec.repo == name:
            return spec
    raise ValueError(f"models.toml에 없는 모델이다: {name!r}")


def snapshot(name: str, *, config_only: bool = False, with_index: bool = False) -> Path:
    """고정 revision만 받아 캐시 경로를 돌려준다.

    config_only(인자 또는 models.toml 항목)이면 config.json만 받는다.
    with_index이면 config.json과 model.safetensors.index.json을 받는다(가중치는 받지 않는다).
    토큰을 쓰지 않는다(목록의 모델은 모두 공개).
    """
    spec = resolve(name)
    kwargs = {"repo_id": spec.repo, "revision": spec.revision}
    if config_only or spec.config_only:
        patterns = ["config.json"]
        if with_index:
            patterns.append("model.safetensors.index.json")
        kwargs["allow_patterns"] = patterns
    return Path(snapshot_download(**kwargs))