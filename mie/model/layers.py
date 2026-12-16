"""레이블 단위 구성 요소: RMSNorm, RoPE, SwiGLU. 규약은 HF transformers 5.25.0의
models/llama/modeling_llama.py(LlamaRMSNorm, rotate_half, apply_rotary_pos_emb, LlamaMLP)를 따른다.

RoPE 규약: head 차원의 앞 절반과 뒤 절반을 짝짓는다(rotate_half).
논문 식의 인접 쌍 짝짓음이 아니다. 시험 test_rope_matches_hf, test_rope_pairs_halves_not_adjacent가 고정한다.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["RMSNorm", "SwiGLU", "apply_rope", "rope_cos_sin", "rotate_half"]


class RMSNorm(nn.Module):
    """HF LlamaRMSNorm 규약: 제곱합은 float32로 계산하고 원 dtype으로 되돌린 뒤 가중치를 곱한다."""

    def __init__(self, weight: Tensor, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = weight

    def forward(self, x: Tensor) -> Tensor:
        input_dtype = x.dtype
        x32 = x.float()
        variance = x32.pow(2).mean(-1, keepdim=True)
        x32 = x32 * torch.rsqrt(variance + self.eps)
        return self.weight * x32.to(input_dtype)


def rope_cos_sin(positions: Tensor, head_dim: int, theta: float, *, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """HF LlamaRotaryEmbedding의 cos/sin. inv_freq = 1/(theta^(arange(0,d,2)/d)), 주파수는 float32로 계산한다.

    theta는 config에서 읽는다(코드에 10000을 기본값으로 두지 않는다).
    inv_freq는 항상 CPU float32로 계산한 뒤 positions.device로 옮긴다(CPU 결과는 비트 그대로다).
    cos·sin은 [S, d]로 반환하고 [B, H, S, d] 입력에 브로드캐스트된다.
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    inv_freq = inv_freq.to(positions.device)
    freqs = positions.to(torch.float32)[..., None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: Tensor) -> Tensor:
    """HF rotate_half: 앞 절반과 뒤 절반을 (뒤, 앞) 부호를 뒤집어 이어 붙인다."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """HF apply_rotary_pos_emb 한 번의 적용: x*cos + rotate_half(x)*sin. cos·sin은 브로드캐스트 가능해야 한다."""
    return x * cos + rotate_half(x) * sin


class SwiGLU(nn.Module):
    """HF LlamaMLP: down_proj(silu(gate_proj(x)) * up_proj(x)). 가중치는 HF 저장소 이름 그대로 받는다."""

    def __init__(self, gate_weight: Tensor, up_weight: Tensor, down_weight: Tensor):
        super().__init__()
        self.gate_weight = gate_weight
        self.up_weight = up_weight
        self.down_weight = down_weight

    def forward(self, x: Tensor) -> Tensor:
        gate = F.linear(x, self.gate_weight)
        up = F.linear(x, self.up_weight)
        return F.linear(F.silu(gate) * up, self.down_weight)