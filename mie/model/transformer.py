"""디코더 블록과 모델. ch01의 HF 순전파를 대신하는 우리 엔진 순전파다.

전체 구조는 HF LlamaModel과 같다: embed → (rms_norm → attention → residual,
rms_norm → SwiGLU → residual) × L → final norm → lm_head.
가중치 키는 HF 저장소 이름을 그대로 쓴다(mie/weights.py 참고).

forward는 (로짓, hidden 목록)을 돌려준다. hidden 목록은 비교 위치 그대로다:
임베딩 출력, 각 블록 출력, 최종 norm 뒤. 길이는 num_hidden_layers + 2다.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mie.config import ModelConfig
from mie.model.attention import attention_cached, attention_naive
from mie.model.layers import RMSNorm, SwiGLU, apply_rope, rope_cos_sin

__all__ = ["Transformer"]


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig, weights: dict[str, Tensor]):
        super().__init__()
        self.cfg = cfg
        self.embed_weight = weights["model.embed_tokens.weight"]
        self.final_norm = RMSNorm(weights["model.norm.weight"], cfg.rms_norm_eps)
        self.lm_head_weight = weights["lm_head.weight"]
        self.blocks = nn.ModuleList()
        for i in range(cfg.num_hidden_layers):
            prefix = f"model.layers.{i}."
            self.blocks.append(_Block(cfg, {
                key[len(prefix):]: value for key, value in weights.items() if key.startswith(prefix)
            }))

    def forward(self, ids: Tensor, *, cache=None, start_pos: int = 0,
                return_hidden: bool = False) -> Tensor | tuple[Tensor, list[Tensor]]:
        """cache를 주면 위치 start_pos부터의 새 토큰만 넣고 K, V를 캐시에 붙인다.

        cache=None이면 기존처럼 전체 문맥을 다시 계산한다(캐시 없는 판).
        """
        batch, seq = ids.shape
        x = self.embed_weight[ids]  # [B, S, H]
        positions = torch.arange(start_pos, start_pos + seq, device=x.device)
        cos, sin = rope_cos_sin(positions, self.cfg.head_dim, self.cfg.rope_theta, dtype=x.dtype)
        hidden = [x]
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, cache=cache, layer=i, start_pos=start_pos)
            hidden.append(x)
        x = self.final_norm(x)
        hidden.append(x)
        logits = F.linear(x, self.lm_head_weight)
        if return_hidden:
            return logits, hidden
        return logits

    @property
    def dtype(self) -> torch.dtype:
        """가중치 dtype. 캐시를 같은 dtype으로 만들 때 쓴다."""
        return self.embed_weight.dtype


class _Block(nn.Module):
    """디코더 블록 하나: attention 서브층과 SwiGLU 서브층, 각각 residual이 있다."""

    def __init__(self, cfg: ModelConfig, weights: dict[str, Tensor]):
        super().__init__()
        self.cfg = cfg
        self.input_norm = RMSNorm(weights["input_layernorm.weight"], cfg.rms_norm_eps)
        self.post_norm = RMSNorm(weights["post_attention_layernorm.weight"], cfg.rms_norm_eps)
        self.q_weight = weights["self_attn.q_proj.weight"]
        self.k_weight = weights["self_attn.k_proj.weight"]
        self.v_weight = weights["self_attn.v_proj.weight"]
        self.o_weight = weights["self_attn.o_proj.weight"]
        self.mlp = SwiGLU(weights["mlp.gate_proj.weight"], weights["mlp.up_proj.weight"], weights["mlp.down_proj.weight"])

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, *, cache=None,
                layer: int = 0, start_pos: int = 0) -> Tensor:
        batch, seq, _ = x.shape
        cfg = self.cfg
        h = self.input_norm(x)
        q = F.linear(h, self.q_weight).view(batch, seq, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)
        k = F.linear(h, self.k_weight).view(batch, seq, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        v = F.linear(h, self.v_weight).view(batch, seq, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if cache is not None:
            k_all, v_all = cache.append(layer, k, v)
            attn = attention_cached(q, k_all, v_all, q_start=start_pos)
        else:
            attn = attention_naive(q, k, v, causal=True)
        attn = attn.transpose(1, 2).reshape(batch, seq, cfg.num_attention_heads * cfg.head_dim)
        x = x + F.linear(attn, self.o_weight)
        return x + self.mlp(self.post_norm(x))