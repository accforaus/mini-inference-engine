"""prefill·decode_step 반환 모양과 설명 일치 시험(티켓 F115).

모델 forward는 넣은 위치 전부의 로짓을 그대로 내므로 prefill()과 decode_step()도
마지막 위치만 자르지 않고 위치 전부의 로짓을 돌려준다. 설명이 실제 반환값과 맞는지
보고, 모양 시험은 마지막 위치만 잘라 돌려주는 뮤턴트를 막는다.
"""

import torch

from mie.config import ModelConfig
from mie.generate import decode_step, prefill
from mie.kv.contiguous import ContiguousKVCache


def tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=64, qk_norm=False, attention_bias=False,
    )


def _passthrough_model(seen: list):
    """넣은 위치 전부의 로짓을 그대로 내는 가짜 모델(id[1, S] -> [1, S, 16])."""
    def model(ids, *, cache=None, start_pos=0):
        seen.append((tuple(ids.shape), start_pos))
        return torch.zeros(1, ids.shape[1], 16)
    return model


def test_prefill_returns_logits_of_all_positions():
    # prefill은 프롬프트 전 위치 S개의 로짓을 돌려준다: (1, S, V)이지 (1, V)나 (S, V)가 아니다.
    cache = ContiguousKVCache(tiny_cfg(), batch=1, dtype=torch.float32,
                              impl="prealloc", max_seq=8)
    seen: list = []
    out = prefill(_passthrough_model(seen), torch.tensor([[1, 2, 3, 4, 5]]), cache)
    assert out.shape == (1, 5, 16)
    assert seen == [((1, 5), 0)]  # 프롬프트 전체는 start_pos=0부터


def test_decode_step_returns_logits_of_all_positions():
    # decode_step은 새 토큰 한 위치의 로짓을 돌려준다: (1, 1, V)이지 (1, V)나 (V,)가 아니다.
    cache = ContiguousKVCache(tiny_cfg(), batch=1, dtype=torch.float32,
                              impl="prealloc", max_seq=8)
    seen: list = []
    out = decode_step(_passthrough_model(seen), 7, cache)
    assert out.shape == (1, 1, 16)
    # start_pos는 cache.seq_len이다. 가짜 모델은 캐시에 붙이지 않으므로 0이다.
    assert seen == [((1, 1), 0)]


def test_docstrings_match_actual_return_shapes():
    # 설명이 실제 반환값과 맞아야 한다: 두 함수 모두 넣은 위치 전부의 로짓을 돌려준다.
    # 「마지막 위치 로짓을 돌려준다」는 실제 반환값과 어긋나므로 남아 있으면 안 된다.
    assert "[1, S, V]" in prefill.__doc__
    assert "[1, 1, V]" in decode_step.__doc__
    for fn in (prefill, decode_step):
        assert "마지막 위치" not in fn.__doc__, (
            f"{fn.__name__} 설명에 「마지막 위치」가 남아 있다: {fn.__doc__}")