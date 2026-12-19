"""selective batching 단계 루프.

길이가 다른 요청은 어텐션을 요청마다 자기 KV 캐시로 따로 계산하고,
나머지 연산(정규화·투영·MLP·LM head)은 모든 요청의 새 토큰을 하나의 행렬로 펴서
패딩 없이 계산한다.
"""

import torch
import torch.nn.functional as F

from mie.engine.request import FINISHED
from mie.kv.contiguous import ContiguousKVCache
from mie.model.attention import attention_cached
from mie.model.layers import apply_rope, rope_cos_sin

__all__ = ["Engine"]


class Engine:
    def __init__(self, model):
        self.model = model
        self.cfg = model.cfg
        self.caches: dict[int, ContiguousKVCache] = {}

    def release(self, request_id: int) -> None:
        self.caches.pop(request_id, None)

    def _segments(self, requests):
        """요청마다 (id, 넣을 토큰, 시작 위치, 캐시)를 만든다."""
        segs = []
        for r in requests:
            cache = self.caches.get(r.id)
            if cache is None:
                cache = ContiguousKVCache(
                    self.cfg, batch=1, dtype=self.model.dtype, impl="prealloc",
                    max_seq=len(r.prompt_ids) + r.output_len,
                    device=self.model.device,
                )
                self.caches[r.id] = cache
                tokens = list(r.prompt_ids)
                start = 0
            else:
                if not r.generated:
                    raise ValueError(f"캐시는 있는데 생성 토큰이 없다: 요청 {r.id}")
                tokens = [r.generated[-1]]
                start = cache.seq_len
            segs.append((r.id, tokens, start, cache))
        return segs

    @torch.no_grad()
    def step_logits(self, requests) -> dict[int, torch.Tensor]:
        """요청 묶음을 한 iteration으로 돌려 요청별 로짓 [L, V]을 돌려준다."""
        if not requests:
            return {}
        model = self.model
        cfg = self.cfg
        segs = self._segments(requests)
        dev = model.device

        flat_ids: list[int] = []
        positions: list[torch.Tensor] = []
        for _rid, tokens, start, _cache in segs:
            flat_ids.extend(tokens)
            positions.append(torch.arange(start, start + len(tokens), device=dev))
        ids = torch.tensor(flat_ids, dtype=torch.long, device=dev)
        pos = torch.cat(positions, dim=0)

        x = model.embed_weight[ids]  # [T, H]
        cos, sin = rope_cos_sin(pos, cfg.head_dim, cfg.rope_theta, dtype=x.dtype)
        cos = cos.unsqueeze(1)  # [T, 1, d]
        sin = sin.unsqueeze(1)

        for layer, block in enumerate(model.blocks):
            total = x.shape[0]
            h = block.input_norm(x)
            q = F.linear(h, block.q_weight).view(total, cfg.num_attention_heads, cfg.head_dim)
            k = F.linear(h, block.k_weight).view(total, cfg.num_key_value_heads, cfg.head_dim)
            v = F.linear(h, block.v_weight).view(total, cfg.num_key_value_heads, cfg.head_dim)
            if cfg.qk_norm:
                q = block.q_norm(q)
                k = block.k_norm(k)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

            attn_parts = []
            offset = 0
            for _rid, tokens, start, cache in segs:
                length = len(tokens)
                q_seg = q[offset:offset + length].permute(1, 0, 2).unsqueeze(0)
                k_seg = k[offset:offset + length].permute(1, 0, 2).unsqueeze(0)
                v_seg = v[offset:offset + length].permute(1, 0, 2).unsqueeze(0)
                k_all, v_all = cache.append(layer, k_seg, v_seg)
                attn = attention_cached(q_seg, k_all, v_all, q_start=start)
                attn_parts.append(
                    attn[0].permute(1, 0, 2).reshape(length, cfg.num_attention_heads * cfg.head_dim)
                )
                offset += length
            attn_flat = torch.cat(attn_parts, dim=0)
            x = x + F.linear(attn_flat, block.o_weight)
            x = x + block.mlp(block.post_norm(x))

        x = model.final_norm(x)
        logits = F.linear(x, model.lm_head_weight)
        out: dict[int, torch.Tensor] = {}
        offset = 0
        for rid, tokens, _start, _cache in segs:
            length = len(tokens)
            out[rid] = logits[offset:offset + length]
            offset += length
        return out

    def step(self, requests) -> dict[int, int]:
        """한 iteration을 돌려 greedy 토큰 하나씩 붙이고 완료 요청 캐시를 놓는다."""
        logits = self.step_logits(requests)
        chosen: dict[int, int] = {}
        for r in requests:
            token = int(torch.argmax(logits[r.id][-1]).item())
            r.generated.append(token)
            chosen[r.id] = token
            if len(r.generated) >= r.output_len:
                r.status = FINISHED
                self.release(r.id)
        return chosen
