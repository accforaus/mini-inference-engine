"""ch02 config 시험: HF가 save_pretrained로 쓴 config를 from_hf가 읽는지.

test_config.py의 나머지 형식 시험은 transformers 의존성이 없어 여기서 분리했다.
메모 규칙: HF config 객체를 만들 때 rope_theta는 10000이 아닌 값으로 명시한다.
"""

from mie.config import ModelConfig
from transformers import LlamaConfig


def test_config_reads_hf_saved_config(tmp_path):
    # HF LlamaConfig(rope_parameters 형식)를 save_pretrained로 쓴 디렉터리를 from_hf가 읽어 500000을 낸다.
    cfg = LlamaConfig(
        vocab_size=1000,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-06,
        max_position_embeddings=2048,
        rope_parameters={"rope_type": "default", "rope_theta": 500000},
    )
    cfg.save_pretrained(tmp_path)
    got = ModelConfig.from_hf(tmp_path)
    assert got.rope_theta == 500000.0