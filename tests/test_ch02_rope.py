"""ch02 RoPE 시험: mie/model/layers.py의 rope_cos_sin·apply_rope가 HF 규약을 따르는지 고정한다.

HF 비교 대상은 transformers 5.25.0의 apply_rotary_pos_emb·rotate_half(modeling_llama.py)다.
규약: head 차원의 앞 절반과 뒤 절반을 짝짓는다(rotate_half). 논문 식의 인접 쌍 짝짓음이 아니다.
"""

from pathlib import Path

import torch

from mie.config import ModelConfig
from mie.model.layers import apply_rope, rope_cos_sin
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

SMOLLM2 = Path(__file__).resolve().parent / "fixtures" / "configs" / "smollm2-135m" / "config.json"
THETA = 100000.0


def _hf_cos_sin(positions, head_dim, theta):
    """HF LlamaRotaryEmbedding의 cos/sin 계산(modeling_llama.py 기준)을 직접 옮긴 것."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = positions[..., None].float() * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def test_rope_matches_hf():
    # 같은 입력에서 apply_rope와 HF apply_rotary_pos_emb의 출력이 같다(fp32).
    generator = torch.Generator().manual_seed(20261215)
    batch, heads, seq, dim = 2, 3, 5, 8
    q = torch.randn(batch, heads, seq, dim, generator=generator)
    k = torch.randn(batch, heads, seq, dim, generator=generator)
    positions = torch.arange(seq)
    cos, sin = rope_cos_sin(positions, dim, THETA, dtype=torch.float32)
    hf_cos, hf_sin = _hf_cos_sin(positions, dim, THETA)
    assert torch.equal(cos, hf_cos)
    assert torch.equal(sin, hf_sin)
    # HF apply_rotary_pos_emb는 cos·sin을 [B, S, d]로 받고 unsqueeze_dim=1로 확장한다.
    hf_q, hf_k = apply_rotary_pos_emb(q, k, hf_cos[None], hf_sin[None], unsqueeze_dim=1)
    our_q = apply_rope(q, cos, sin)
    our_k = apply_rope(k, cos, sin)
    assert torch.allclose(our_q, hf_q, atol=1e-6, rtol=1e-6)
    assert torch.allclose(our_k, hf_k, atol=1e-6, rtol=1e-6)


def test_rope_pairs_halves_not_adjacent():
    # head_dim=4, 위치 1에서 성분 0이 성분 2와 섞이고 성분 1과는 섞이지 않는다(규약 고정).
    # out[0] = x0*cos(1·f0) - x2*sin(1·f0), out[1] = x1*cos(1·f1) - x3*sin(1·f1) (f0는 inv_freq[0]=1).
    dim = 4
    positions = torch.tensor([1])
    cos, sin = rope_cos_sin(positions, dim, THETA, dtype=torch.float32)
    x = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])
    out = apply_rope(x, cos, sin)[0, 0, 0]
    f0 = THETA ** (-0.0 / 2)  # inv_freq[0] = 1.0
    expected_0 = 1.0 * torch.cos(torch.tensor(f0)) - 3.0 * torch.sin(torch.tensor(f0))
    assert abs(out[0].item() - expected_0.item()) <= 1e-6
    # 성분 1을 바꿔도 성분 0의 결과는 그대로다(인접 쌍이 아니다).
    x_b = torch.tensor([[[[1.0, 99.0, 3.0, 4.0]]]])
    out_b = apply_rope(x_b, cos, sin)[0, 0, 0]
    assert abs(out_b[0].item() - out[0].item()) <= 1e-7
    # 성분 2를 바꾸면 성분 0의 결과가 바뀐다(앞-뒤 절반이 실제로 섞인다).
    x_c = torch.tensor([[[[1.0, 2.0, 30.0, 4.0]]]])
    out_c = apply_rope(x_c, cos, sin)[0, 0, 0]
    assert abs(out_c[0].item() - out[0].item()) > 1e-3


def test_rope_theta_from_config():
    # SmolLM2-135M config로 만든 ModelConfig.rope_theta가 100000이고, rope_cos_sin이 이 값을 쓴다.
    cfg = ModelConfig.from_hf(SMOLLM2)
    assert cfg.rope_theta == 100000.0
    positions = torch.arange(4)
    cos, sin = rope_cos_sin(positions, cfg.head_dim, cfg.rope_theta, dtype=torch.float32)
    hf_cos, hf_sin = _hf_cos_sin(positions, cfg.head_dim, 100000.0)
    assert torch.equal(cos, hf_cos)
    assert torch.equal(sin, hf_sin)
    # 코드 기본값(10000)으로 만들면 다른 값이다. 10000을 쓰지 않음을 확인한다.
    cos_wrong, _ = rope_cos_sin(positions, cfg.head_dim, 10000.0, dtype=torch.float32)
    assert not torch.equal(cos, cos_wrong)