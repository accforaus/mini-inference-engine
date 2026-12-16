"""safetensors 가중치 로딩.

키는 HF 저장소의 이름(model.embed_tokens.weight, model.layers.N.self_attn.q_proj.weight 등)을
그대로 쓴다. 설계 메모는 「HF 이름 → 우리 이름」이라고만 하고 우리 이름 표를 주지 않았으므로,
임의로 이름을 발명하지 않고 HF 이름을 그대로 쓰는 것이 가장 보수적인 선택이다.
바꾸려면 별칭 표를 별도 티켓에서 정한다.

Qwen3(model_type "qwen3")도 HF 이름을 그대로 쓴다. 레이어마다
self_attn.q_norm.weight, self_attn.k_norm.weight(크기 head_dim)가 있고,
tie_word_embeddings=false이므로 lm_head.weight가 파일에 따로 있다
(Qwen3-8B, Qwen3-0.6B 모두 그렇다. 묶인 임베딩 처리는 아래 규칙대로다).

묶인 임베딩(tie_word_embeddings)이면 파일에 lm_head.weight가 없을 수 있다.
이때 lm_head.weight는 model.embed_tokens.weight와 같은 저장소를 가리키는 항목으로 추가한다.
"""

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from mie.config import ModelConfig

__all__ = ["IGNORED_WEIGHT_KEYS", "load_weights"]

# 명시적 무시 목록. SmolLM2-135M(Llama 구조)의 safetensors 텐서는 전부 쓰므로 비어 있다.
# 시험 test_weights_all_keys_consumed가 이 목록 밖의 미사용 텐서를 실패로 본다.
IGNORED_WEIGHT_KEYS: frozenset[str] = frozenset()


def _safetensors_files(path: Path) -> list[Path]:
    """path가 디렉터리면 그 안의 *.safetensors(이름순), 파일이면 그 파일 하나."""
    if path.is_dir():
        files = sorted(path.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"safetensors 파일이 없다: {path}")
        return files
    return [path]


def load_weights(path: Path, cfg: ModelConfig, *, dtype: torch.dtype,
                 device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    """safetensors를 읽어 {HF 이름: dtype 텐서} 사전을 만든다.

    토큰을 쓰지 않는다(모델은 mie.models.snapshot이 고정 revision으로 받아 둔다).
    묶인 임베딩이면 lm_head.weight를 임베딩과 같은 저장소로 채워 넣는다.
    device를 주면 모든 텐서를 그 장치에 올린다(묶인 임베딩은 올린 뒤에도 같은 객체를 공유한다).
    """
    weights: dict[str, torch.Tensor] = {}
    for f in _safetensors_files(Path(path)):
        with safe_open(f, framework="pt") as handle:
            for key in handle.keys():
                if key in IGNORED_WEIGHT_KEYS:
                    continue
                weights[key] = handle.get_tensor(key).to(dtype).to(device)
    if "model.embed_tokens.weight" not in weights:
        raise KeyError("model.embed_tokens.weight가 safetensors에 없다")
    if cfg.tie_word_embeddings and "lm_head.weight" not in weights:
        # 같은 저장소(같은 객체)를 그대로 공유한다. dtype·장치 변환 뒤에도 공유가 유지된다.
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    return weights