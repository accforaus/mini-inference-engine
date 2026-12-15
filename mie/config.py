"""HF 저장소의 config.json 읽기. 표준 라이브러리(json)만 쓴다.

두 가지 config 형식을 받는다.
- 최상위 `rope_theta`(HF 저장소의 SmolLM2-135M, Qwen3-8B `config.json`이 쓰는 형식)
- `rope_parameters: {"rope_type": "default", "rope_theta": …}`(transformers가 save_pretrained로 쓴 형식)

rope_theta 규칙:
- 두 형식이 모두 있으면 값이 같아야 한다.
- 둘 다 없으면 오류다. 기본값(10000)으로 채우지 않는다.
- `rope_type`이 "default"가 아니거나 층별로 나뉜 dict이면 오류다(범위 밖).
"""

import json
from dataclasses import dataclass
from pathlib import Path

__all__ = ["ModelConfig"]


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int  # 명시값 우선, 없으면 hidden_size // num_attention_heads
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    max_position_embeddings: int
    # Qwen3 최소 지원: 헤드별 q_norm/k_norm과 투영 바이어스 여부.
    qk_norm: bool
    attention_bias: bool

    @classmethod
    def from_hf(cls, path: Path | str) -> "ModelConfig":
        """path는 디렉터리 또는 config.json 파일."""
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"
        data = json.loads(p.read_text())
        if not isinstance(data, dict):
            raise ValueError(f"config.json이 객체가 아니다: {p}")
        return cls(
            vocab_size=_req_int(data, "vocab_size"),
            hidden_size=_req_int(data, "hidden_size"),
            intermediate_size=_req_int(data, "intermediate_size"),
            num_hidden_layers=_req_int(data, "num_hidden_layers"),
            num_attention_heads=_req_int(data, "num_attention_heads"),
            num_key_value_heads=_req_int(data, "num_key_value_heads"),
            head_dim=_head_dim(data),
            rms_norm_eps=float(_req(data, "rms_norm_eps")),
            rope_theta=_rope_theta(data),
            tie_word_embeddings=bool(data.get("tie_word_embeddings", False)),
            max_position_embeddings=_req_int(data, "max_position_embeddings"),
            qk_norm=data.get("model_type") == "qwen3",
            attention_bias=bool(data.get("attention_bias", False)),
        )


def _req(data: dict, key: str):
    if key not in data:
        raise ValueError(f"config에 {key}가 없다")
    return data[key]


def _req_int(data: dict, key: str) -> int:
    value = _req(data, key)
    if type(value) is not int:
        raise ValueError(f"config의 {key}는 int가 아니다: {value!r}")
    return value


def _head_dim(data: dict) -> int:
    if "head_dim" in data:
        value = data["head_dim"]
        if type(value) is not int or value < 1:
            raise ValueError(f"config의 head_dim은 1 이상의 int여야 한다: {value!r}")
        return value
    hidden = _req_int(data, "hidden_size")
    heads = _req_int(data, "num_attention_heads")
    return hidden // heads


def _rope_theta(data: dict) -> float:
    top = data.get("rope_theta")
    inner = None
    if "rope_parameters" in data:
        params = data["rope_parameters"]
        if not isinstance(params, dict):
            raise ValueError(f"rope_parameters가 객체가 아니다: {params!r}")
        if any(isinstance(v, dict) for v in params.values()):
            raise ValueError("층별로 나뉜 rope_parameters는 지원하지 않는다(범위 밖)")
        rope_type = params.get("rope_type", "default")
        if rope_type != "default":
            raise ValueError(f"rope_type이 default가 아니다: {rope_type!r}")
        if "rope_theta" in params:
            inner = params["rope_theta"]
    if top is not None and inner is not None and top != inner:
        raise ValueError(f"rope_theta 형식이 둘인데 값이 다르다: {top!r} vs {inner!r}")
    theta = top if top is not None else inner
    if theta is None:
        raise ValueError("rope_theta가 최상위에도 rope_parameters에도 없다")
    return float(theta)