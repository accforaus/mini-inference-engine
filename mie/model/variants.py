"""ch05 모델 분기 표와 Qwen2 투영 bias 지원.

기존 ``Transformer``는 ch04의 bias 체크포인트 오류를 그대로 고정한다. 이 모듈의
Qwen2 경로만 q/k/v 투영 bias를 적용하고, 다른 경로는 기존 구현을 재사용한다.
"""


import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mie.config import ModelConfig
from mie.model.attention import attention_cached, attention_naive
from mie.model.layers import RMSNorm, SwiGLU, apply_rope
from mie.model.transformer import Transformer

__all__ = ["build_model"]


class _Qwen2Block(nn.Module):
    """Qwen2 attention 블록. q/k/v bias는 HF 저장소 키를 그대로 읽는다."""

    def __init__(self, cfg: ModelConfig, weights: dict[str, Tensor]):
        super().__init__()
        self.cfg = cfg
        self.input_norm = RMSNorm(weights["input_layernorm.weight"], cfg.rms_norm_eps)
        self.post_norm = RMSNorm(weights["post_attention_layernorm.weight"], cfg.rms_norm_eps)
        self.q_weight = weights["self_attn.q_proj.weight"]
        self.k_weight = weights["self_attn.k_proj.weight"]
        self.v_weight = weights["self_attn.v_proj.weight"]
        self.o_weight = weights["self_attn.o_proj.weight"]
        self.q_bias = weights.get("self_attn.q_proj.bias")
        self.k_bias = weights.get("self_attn.k_proj.bias")
        self.v_bias = weights.get("self_attn.v_proj.bias")
        allowed_biases = {
            "self_attn.q_proj.bias",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.bias",
        }
        unexpected = [key for key in weights if key.endswith(".bias") and key not in allowed_biases]
        if unexpected:
            raise NotImplementedError(f"지원하지 않는 attention bias 키: {unexpected}")
        if cfg.attention_bias:
            missing = [key for key in allowed_biases if key not in weights]
            if missing:
                raise KeyError(f"attention_bias=true인데 bias가 없다: {missing}")
        if cfg.qk_norm:
            self.q_norm = RMSNorm(weights["self_attn.q_norm.weight"], cfg.rms_norm_eps)
            self.k_norm = RMSNorm(weights["self_attn.k_norm.weight"], cfg.rms_norm_eps)
        self.mlp = SwiGLU(
            weights["mlp.gate_proj.weight"],
            weights["mlp.up_proj.weight"],
            weights["mlp.down_proj.weight"],
        )

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, *, cache=None,
                layer: int = 0, start_pos: int = 0,
                projection_inputs: list[Tensor] | None = None) -> Tensor:
        batch, seq, _ = x.shape
        cfg = self.cfg
        h = self.input_norm(x)
        if projection_inputs is not None:
            projection_inputs.append(h)
        q = F.linear(h, self.q_weight, self.q_bias).view(
            batch, seq, cfg.num_attention_heads, cfg.head_dim
        ).transpose(1, 2)
        k = F.linear(h, self.k_weight, self.k_bias).view(
            batch, seq, cfg.num_key_value_heads, cfg.head_dim
        ).transpose(1, 2)
        v = F.linear(h, self.v_weight, self.v_bias).view(
            batch, seq, cfg.num_key_value_heads, cfg.head_dim
        ).transpose(1, 2)
        if cfg.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if cache is not None:
            k_all, v_all = cache.append(layer, k, v)
            attn = attention_cached(q, k_all, v_all, q_start=start_pos)
        else:
            attn = attention_naive(q, k, v, causal=True)
        attn = attn.transpose(1, 2).reshape(
            batch, seq, cfg.num_attention_heads * cfg.head_dim
        )
        if projection_inputs is not None:
            projection_inputs.append(attn)
        x = x + F.linear(attn, self.o_weight)
        ffn_input = self.post_norm(x)
        if projection_inputs is not None:
            projection_inputs.append(ffn_input)
        return x + self.mlp(ffn_input)


class _Qwen2Transformer(Transformer):
    """기존 forward과 device·dtype 속성을 재사용하는 Qwen2 모델."""

    def __init__(self, cfg: ModelConfig, weights: dict[str, Tensor]):
        nn.Module.__init__(self)
        self.cfg = cfg
        self.embed_weight = weights["model.embed_tokens.weight"]
        self.final_norm = RMSNorm(weights["model.norm.weight"], cfg.rms_norm_eps)
        self.lm_head_weight = weights["lm_head.weight"]
        self.blocks = nn.ModuleList()
        for i in range(cfg.num_hidden_layers):
            prefix = f"model.layers.{i}."
            self.blocks.append(_Qwen2Block(cfg, {
                key[len(prefix):]: value
                for key, value in weights.items()
                if key.startswith(prefix)
            }))


_BUILDERS = {
    "llama": Transformer,
    "qwen3": Transformer,
    "qwen2": _Qwen2Transformer,
}


def _default_model_type(cfg: ModelConfig) -> str:
    if cfg.qk_norm:
        return "qwen3"
    if cfg.attention_bias:
        return "qwen2"
    return "llama"


def build_model(cfg: ModelConfig, weights: dict[str, Tensor], model_type: str | None = None):
    """모델 분기 표에서 모델을 만든다. model_type이 없으면 config 플래그로 고른다."""
    selected = model_type or _default_model_type(cfg)
    try:
        builder = _BUILDERS[selected]
    except KeyError as exc:
        raise ValueError(f"지원하지 않는 model_type이다: {selected!r}") from exc
    return builder(cfg, weights)
