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
from mie.model.attention import attention_cached, attention_cached_positions, attention_naive, attention_paged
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
                return_hidden: bool = False,
                return_projection_inputs: bool = False) -> Tensor | tuple[Tensor, list[Tensor]]:
        """cache를 주면 위치 start_pos부터의 새 토큰만 넣고 K, V를 캐시에 붙인다.

        cache=None이면 기존처럼 전체 문맥을 다시 계산한다(캐시 없는 판).
        정책 캐시는 토큰을 순서대로 처리해 축출 전에 필요한 과거 key를 잃지 않는다.
        return_projection_inputs는 LLM.int8() PDF 7쪽 §4.1의 대상 행렬 입력을 층별로 반환한다.
        각 층의 세 텐서는 q/k/v 입력, output projection 입력, FFN expansion 입력 순서다.
        attention function과 FFN contraction 입력은 제외한다.
        """
        if return_hidden and return_projection_inputs:
            raise ValueError("return_hidden과 return_projection_inputs를 함께 쓸 수 없다")
        if cache is not None and getattr(cache, "policy", None) is not None:
            return self._forward_policy(
                ids, cache=cache, start_pos=start_pos, return_hidden=return_hidden,
                return_projection_inputs=return_projection_inputs)
        batch, seq = ids.shape
        x = self.embed_weight[ids]  # [B, S, H]
        positions = torch.arange(start_pos, start_pos + seq, device=x.device)
        cos, sin = rope_cos_sin(positions, self.cfg.head_dim, self.cfg.rope_theta, dtype=x.dtype)
        hidden = [x]
        projection_hidden = [[] for _ in self.blocks] if return_projection_inputs else None
        for i, block in enumerate(self.blocks):
            block_kwargs = {"cache": cache, "layer": i, "start_pos": start_pos}
            if projection_hidden is not None:
                block_kwargs["projection_inputs"] = projection_hidden[i]
            x = block(x, cos, sin, **block_kwargs)
            hidden.append(x)
        x = self.final_norm(x)
        hidden.append(x)
        logits = F.linear(x, self.lm_head_weight)
        if return_projection_inputs:
            return logits, projection_hidden
        if return_hidden:
            return logits, hidden
        return logits

    def _forward_policy(self, ids: Tensor, *, cache, start_pos: int, return_hidden: bool,
                        return_projection_inputs: bool = False):
        """정책 캐시를 한 토큰씩 처리하고 원래 forms의 hidden 목록을 복원한다."""
        batch, seq = ids.shape
        if batch != 1 or seq < 1:
            raise ValueError("정책 캐시는 batch=1과 1개 이상의 토큰이 필요하다")
        hidden_tokens = []
        projection_tokens = []
        logit_tokens = []
        for index in range(seq):
            token_start = start_pos + index
            if cache.seq_len != token_start:
                raise ValueError(f"캐시 seq_len {cache.seq_len}과 start_pos {token_start}이 다르다")
            token_ids = ids[:, index:index + 1]
            x = self.embed_weight[token_ids]
            original_positions = [token_start]
            rope_positions = cache.scale_positions(original_positions)
            positions = torch.tensor(rope_positions, device=x.device)
            cos, sin = rope_cos_sin(positions, self.cfg.head_dim, self.cfg.rope_theta, dtype=x.dtype)
            hidden = [x]
            token_projection = [[] for _ in self.blocks] if return_projection_inputs else None
            for layer, block in enumerate(self.blocks):
                block_kwargs = {
                    "cache": cache, "layer": layer, "start_pos": token_start,
                }
                if token_projection is not None:
                    block_kwargs["projection_inputs"] = token_projection[layer]
                x = block(x, cos, sin, **block_kwargs)
                hidden.append(x)
            x = self.final_norm(x)
            hidden.append(x)
            hidden_tokens.append(hidden)
            if token_projection is not None:
                projection_tokens.append(token_projection)
            logit_tokens.append(F.linear(x, self.lm_head_weight))
        hidden = [torch.cat([token_hidden[i] for token_hidden in hidden_tokens], dim=1)
                  for i in range(len(hidden_tokens[0]))]
        logits = torch.cat(logit_tokens, dim=1)
        if return_projection_inputs:
            projection_hidden = [
                [torch.cat([token[layer][index] for token in projection_tokens], dim=1)
                 for index in range(3)]
                for layer in range(len(self.blocks))
            ]
            return logits, projection_hidden
        if return_hidden:
            return logits, hidden
        return logits

    @property
    def dtype(self) -> torch.dtype:
        """가중치 dtype. 캐시를 같은 dtype으로 만들 때 쓴다."""
        return self.embed_weight.dtype

    @property
    def device(self) -> torch.device:
        """가중치가 올라간 장치. 캐시·입력 텐서를 같은 장치에 만들 때 쓴다."""
        return self.embed_weight.device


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
        if any(key.endswith(".bias") for key in weights):
            # attention_bias=true 체크포인트의 투영 바이어스는 적용하지 않는다(F55 범위 밖, ch05에서 다룬다).
            # 조용히 빼고 계산하면 HF와 어긋난 값이 나오므로 여기서 끝낸다.
            raise NotImplementedError("attention_bias=true의 투영 바이어스는 지원하지 않는다")
        if cfg.qk_norm:
            # Qwen3 최소 지원(메모 6.2 L-4): 헤드별 q_norm/k_norm. 크기는 head_dim이고
            # HF Qwen3Attention과 같이 투영 뒤, RoPE 앞에 적용한다.
            self.q_norm = RMSNorm(weights["self_attn.q_norm.weight"], cfg.rms_norm_eps)
            self.k_norm = RMSNorm(weights["self_attn.k_norm.weight"], cfg.rms_norm_eps)
        self.mlp = SwiGLU(weights["mlp.gate_proj.weight"], weights["mlp.up_proj.weight"], weights["mlp.down_proj.weight"])

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, *, cache=None,
                layer: int = 0, start_pos: int = 0,
                projection_inputs: list[Tensor] | None = None) -> Tensor:
        batch, seq, _ = x.shape
        cfg = self.cfg
        h = self.input_norm(x)
        if projection_inputs is not None:
            # PDF 7쪽 §4.1: q/k/v 투영의 공통 입력이다.
            projection_inputs.append(h)
        q = F.linear(h, self.q_weight).view(batch, seq, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)
        k = F.linear(h, self.k_weight).view(batch, seq, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        v = F.linear(h, self.v_weight).view(batch, seq, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        if cfg.qk_norm:
            # 마지막 차원이 head_dim인 헤드별 정규화다. HF는 view 뒤(transpose 전)에
            # 적용하므로 마지막 차원 기준으로는 같은 자리다.
            q = self.q_norm(q)
            k = self.k_norm(k)
        if cache is not None and getattr(cache, "policy", None) is not None:
            original_q_positions = list(range(start_pos, start_pos + seq))
            if cache.raw_keys:
                # raw key를 저장한 뒤 남은 key와 q를 같은 위치에 회전한다.
                k_all, v_all = cache.append(layer, k, v)
                if cache.policy == "sink-window" and cache.reassign_positions:
                    q_rope_positions = cache.query_positions(start_pos, seq)
                    k_rope_positions = cache.position_ids(layer)
                else:
                    q_rope_positions = original_q_positions
                    k_rope_positions = cache.original_positions(layer)
                q_rope_positions = cache.scale_positions(q_rope_positions)
                k_rope_positions = cache.scale_positions(k_rope_positions)
                q_cos, q_sin = rope_cos_sin(
                    torch.tensor(q_rope_positions, device=x.device), cfg.head_dim, cfg.rope_theta, dtype=x.dtype
                )
                k_cos, k_sin = rope_cos_sin(
                    torch.tensor(k_rope_positions, device=x.device), cfg.head_dim, cfg.rope_theta, dtype=x.dtype
                )
                q = apply_rope(q, q_cos, q_sin)
                k_all = apply_rope(k_all, k_cos, k_sin)
                k_original_positions = cache.original_positions(layer)
            else:
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)
                k_all, v_all = cache.append(layer, k, v)
                k_original_positions = cache.original_positions(layer)
            attn = attention_cached_positions(
                q, k_all, v_all,
                q_positions=original_q_positions,
                k_positions=k_original_positions,
            )
        else:
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            if cache is not None:
                k_all, v_all = cache.append(layer, k, v)
                attn = attention_cached(q, k_all, v_all, q_start=start_pos)
            else:
                attn = attention_naive(q, k, v, causal=True)
        attn = attn.transpose(1, 2).reshape(batch, seq, cfg.num_attention_heads * cfg.head_dim)
        if projection_inputs is not None:
            # output projection 입력이다. attention function 자체는 분석 대상이 아니다.
            projection_inputs.append(attn)
        x = x + F.linear(attn, self.o_weight)
        ffn_input = self.post_norm(x)
        if projection_inputs is not None:
            # FFN expansion(first sub-layer) 입력이다. contraction 입력은 제외한다.
            projection_inputs.append(ffn_input)
        return x + self.mlp(ffn_input)