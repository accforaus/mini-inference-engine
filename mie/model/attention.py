"""Naive 어텐션(토치). MHA·GQA를 한 경로로 처리한다.

q [B, H, S, d], k·v [B, H_kv, S, d]. GQA는 H % H_kv == 0이고,
Q 헤드 h는 KV 헤드 h // (H // H_kv)를 본다(repeat_kv의 repeat_interleave 대응).
스케일은 1/sqrt(d_head)다(d_model로 나누지 않는다). softmax는 HF eager와 같이
float32로 계산한 뒤 q의 dtype으로 되돌린다.
"""

import torch
from torch import Tensor

__all__ = ["attention_naive", "repeat_kv"]


def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """[B, H_kv, S, d] → [B, H_kv*n_rep, S, d]. torch.repeat_interleave(x, dim=1, repeats=n_rep)와 같다(HF 규약)."""
    batch, n_kv, seq, dim = x.shape
    if n_rep == 1:
        return x
    expanded = x[:, :, None, :, :].expand(batch, n_kv, n_rep, seq, dim)
    return expanded.reshape(batch, n_kv * n_rep, seq, dim)


def attention_naive(q: Tensor, k: Tensor, v: Tensor, *, causal: bool = True) -> Tensor:
    batch, n_heads, seq, dim = q.shape
    n_kv = k.shape[1]
    if k.shape[0] != batch or v.shape[0] != batch or k.shape[2:] != q.shape[2:] or v.shape[2:] != q.shape[2:]:
        raise ValueError(f"q·k·v의 모양 불일치: q {q.shape}, k {k.shape}, v {v.shape}")
    if n_kv == 0 or n_heads % n_kv != 0:
        raise ValueError(f"GQA 조건 불만족: H={n_heads}, H_kv={n_kv}")
    group = n_heads // n_kv
    k_rep = repeat_kv(k, group)
    v_rep = repeat_kv(v, group)
    scores = torch.matmul(q, k_rep.transpose(-2, -1)) * (dim**-0.5)
    if causal:
        future = torch.triu(torch.ones(seq, seq, dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(weights, v_rep)