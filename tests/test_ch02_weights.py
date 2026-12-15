"""ch02 가중치 로딩 시험: mie/weights.py.

SmolLM2-135M(고정 revision)의 safetensors를 읽어 모든 텐서가 쓰이거나 무시 목록에 있는지,
묶인 임베딩에서 lm_head가 임베딩과 같은 저장소를 쓰는지 확인한다.
"""

from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from mie.config import ModelConfig
from mie.models import snapshot
from mie.weights import IGNORED_WEIGHT_KEYS, load_weights

SMOLLM2_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "configs" / "smollm2-135m" / "config.json"


@pytest.fixture(scope="module")
def smollm2():
    path = snapshot("smollm2-135m")
    cfg = ModelConfig.from_hf(path)
    weights = load_weights(path, cfg, dtype=torch.float32)
    return path, cfg, weights


def test_weights_all_keys_consumed(smollm2):
    # safetensors의 모든 텐서가 쓰이거나 명시적으로 무시 목록에 있다.
    path, cfg, weights = smollm2
    files = sorted(path.glob("*.safetensors"))
    assert files, "safetensors 파일이 없다"
    on_disk = set()
    for f in files:
        with safe_open(f, framework="pt") as handle:
            on_disk.update(handle.keys())
    unused = on_disk - set(weights)
    assert unused <= IGNORED_WEIGHT_KEYS, f"무시 목록에도 없는 텐서: {sorted(unused)}"
    # dtype은 요청한 것으로 모두 바뀌어 있다.
    assert all(t.dtype == torch.float32 for t in weights.values())


def test_tied_embedding_shares_storage(smollm2):
    # 묶인 임베딩이면 LM head가 임베딩과 같은 텐서다(같은 저장소).
    path, cfg, weights = smollm2
    assert cfg.tie_word_embeddings
    assert "lm_head.weight" in weights
    assert "model.embed_tokens.weight" in weights
    assert weights["lm_head.weight"].data_ptr() == weights["model.embed_tokens.weight"].data_ptr()