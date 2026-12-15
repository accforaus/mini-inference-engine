"""mie/config.py의 ModelConfig 시험.

HF 저장소에서 받은 config.json 두 형식(최상위 rope_theta, rope_parameters)과
명시/파생 head_dim 규칙을 고정한다. HF transformers는 의존성이 아니므로
save_pretrained 경로의 시험은 두지 않는다(그 시험은 transformers가 들어오는 단계에서 추가한다).
"""

import json
from pathlib import Path

import pytest

from mie.config import ModelConfig

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "configs"
SMOLLM2 = FIXTURES / "smollm2-135m" / "config.json"
QWEN3_8B = FIXTURES / "qwen3-8b" / "config.json"
QWEN3_06B = FIXTURES / "qwen3-0.6b" / "config.json"


# from_hf가 요구하는 최소 구성. rope_theta 형식 시험은 이 구성에 rope 형태만 더해 바꾼다.
BASE_CONFIG = {
    "vocab_size": 1000,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "max_position_embeddings": 2048,
}


def write_config(tmp_path, doc):
    p = tmp_path / "config.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc))
    return p


def test_config_head_dim_explicit_wins():
    # Qwen3-0.6B fixture는 head_dim을 128로 명시한다. hidden_size // num_attention_heads(64)와 다르다.
    cfg = ModelConfig.from_hf(QWEN3_06B)
    assert cfg.head_dim == 128
    assert cfg.head_dim != cfg.hidden_size // cfg.num_attention_heads
    assert cfg.hidden_size // cfg.num_attention_heads == 64


def test_config_head_dim_derived():
    # SmolLM2-135M은 head_dim을 쓰지 않는다. 파생값이 구성값과 같아야 한다.
    cfg = ModelConfig.from_hf(SMOLLM2)
    assert cfg.head_dim == cfg.hidden_size // cfg.num_attention_heads == 64


def test_config_reads_directory_or_file(tmp_path):
    by_file = ModelConfig.from_hf(SMOLLM2)
    by_dir = ModelConfig.from_hf(SMOLLM2.parent)
    assert by_dir == by_file


def test_config_rope_theta_two_forms(tmp_path):
    top = write_config(tmp_path / "top", {**BASE_CONFIG, "rope_theta": 500000})
    nested = write_config(
        tmp_path / "nested",
        {**BASE_CONFIG, "rope_parameters": {"rope_type": "default", "rope_theta": 500000}},
    )
    assert ModelConfig.from_hf(top).rope_theta == 500000
    assert ModelConfig.from_hf(nested).rope_theta == 500000


def test_config_rope_theta_two_forms_must_agree(tmp_path):
    p = write_config(
        tmp_path,
        {**BASE_CONFIG,
         "rope_theta": 500000,
         "rope_parameters": {"rope_type": "default", "rope_theta": 10000}},
    )
    with pytest.raises(ValueError):
        ModelConfig.from_hf(p)


def test_config_rope_theta_missing_is_error(tmp_path):
    # 기본값 10000으로 채우지 않는다. 손으로 쓴 config 파일의 빈 칸은 오류다.
    p = write_config(tmp_path, BASE_CONFIG)
    with pytest.raises(ValueError):
        ModelConfig.from_hf(p)


def test_config_rope_theta_non_default_rope_type_is_error(tmp_path):
    p = write_config(tmp_path, {**BASE_CONFIG,
                                "rope_parameters": {"rope_type": "dynamic", "rope_theta": 500000}})
    with pytest.raises(ValueError):
        ModelConfig.from_hf(p)


def test_config_rope_theta_per_layer_dict_is_error(tmp_path):
    # 층별로 나뉜 rope_parameters는 범위 밖이다.
    p = write_config(
        tmp_path,
        {**BASE_CONFIG,
         "rope_parameters": {"0": {"rope_theta": 500000}, "1": {"rope_theta": 500000}}},
    )
    with pytest.raises(ValueError):
        ModelConfig.from_hf(p)


def test_config_smollm2_rope_theta_is_100000():
    # SmolLM2-135M의 밑은 100000이다(논문 예시 10000과 다르다). 코드에 기본값을 두지 않는 이유.
    cfg = ModelConfig.from_hf(SMOLLM2)
    assert cfg.rope_theta == 100000


def test_config_qk_norm_and_attention_bias():
    # Qwen3는 헤드별 q_norm/k_norm이 있다. attention_bias는 세 fixture 모두 false다.
    qwen = ModelConfig.from_hf(QWEN3_8B)
    assert qwen.qk_norm is True
    assert qwen.attention_bias is False
    smollm2 = ModelConfig.from_hf(SMOLLM2)
    assert smollm2.qk_norm is False
    assert smollm2.attention_bias is False


def test_config_tied_and_max_position():
    smollm2 = ModelConfig.from_hf(SMOLLM2)
    assert smollm2.tie_word_embeddings is True
    assert smollm2.max_position_embeddings == 8192
    qwen = ModelConfig.from_hf(QWEN3_8B)
    assert qwen.tie_word_embeddings is False
    assert qwen.max_position_embeddings == 40960