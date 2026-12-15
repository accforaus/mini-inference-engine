"""Naive 어텐션(토치). MHA·GQA를 한 경로로 처리한다.

q [B, H, S, d], k·v [B, H_kv, S, d]. GQA는 H % H_kv == 0이고,
Q 헤드 h는 KV 헤드 h // (H // H_kv)를 본다(repeat_kv의 repeat_interleave 대응).
스케일은 1/sqrt(d_head)다(d_model로 나누지 않는다). softmax는 HF eager와 같이
float32로 계산한 뒤 q의 dtype으로 되돌린다.
"""

import torch
from torch import Tensor

__all__ = ["attention_naive", "attention_cached", "repeat_kv"]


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


def attention_cached(q: Tensor, k_all: Tensor, v_all: Tensor, *, q_start: int) -> Tensor:
    """캐시가 있는 어텐션. q: [B, H, s_new, d], k_all·v_all: [B, H_kv, S, d].

    causal mask는 절대 위치 q_start 기준이다: q의 위치 i(q_start + i)는 k의 위치
    q_start + i 이하만 본다. S는 q_start + s_new 이상이어야 한다(캐시에 새 k, v를
    넣은 뒤의 전체 길이와 같다. 더 길면 그 뒤 위치는 causal mask에 자동 차단된다).
    attention_naive의 causal 행과 같은 값이다.
    """
    batch, n_heads, s_new, dim = q.shape
    if k_all.shape[0] != batch or v_all.shape[0] != batch:
        raise ValueError(f"배치 불일치: q {q.shape}, k {k_all.shape}, v {v_all.shape}")
    if k_all.shape != v_all.shape:
        raise ValueError(f"k·v 모양 불일치: {k_all.shape} vs {v_all.shape}")
    seq_all = k_all.shape[2]
    if seq_all < q_start + s_new:
        raise ValueError(f"k 전체 길이 {seq_all} < q_start {q_start} + s_new {s_new}")
    n_kv = k_all.shape[1]
    if n_kv == 0 or n_heads % n_kv != 0:
        raise ValueError(f"GQA 조건 불만족: H={n_heads}, H_kv={n_kv}")
    if q_start < 0:
        raise ValueError(f"q_start는 0 이상이어야 하다: {q_start}")
    group = n_heads // n_kv
    k_rep = repeat_kv(k_all, group)
    v_rep = repeat_kv(v_all, group)
    scores = torch.matmul(q, k_rep.transpose(-2, -1)) * (dim**-0.5)
    q_pos = torch.arange(q_start, q_start + s_new, device=q.device)
    k_pos = torch.arange(seq_all, device=q.device)
    future = k_pos[None, :] > q_pos[:, None]
    scores = scores.masked_fill(future, float("-inf"))
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(weights, v_rep)