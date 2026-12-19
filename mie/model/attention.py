"""Naive 어텐션(토치). MHA·GQA를 한 경로로 처리한다.

q [B, H, S, d], k·v [B, H_kv, S, d]. GQA는 H % H_kv == 0이고,
Q 헤드 h는 KV 헤드 h // (H // H_kv)를 본다(repeat_kv의 repeat_interleave 대응).
스케일은 1/sqrt(d_head)다(d_model로 나누지 않는다). softmax는 HF eager와 같이
float32로 계산한 뒤 q의 dtype으로 되돌린다.
"""

import torch
from torch import Tensor

__all__ = ["attention_cached_positions", "attention_naive", "attention_cached", "attention_paged", "repeat_kv"]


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


def attention_cached_positions(
    q: Tensor,
    k_all: Tensor,
    v_all: Tensor,
    *,
    q_positions: list[int],
    k_positions: list[int],
) -> Tensor:
    """축출된 캐시에 원문 위치 목록을 써서 causal mask를 만드는 어텐션.

    q_positions는 각 q 토큰의 원문 위치, k_positions는 남은 각 key의 원문 위치다.
    RoPE 위치와 인과 mask 위치는 다르므로 이 함수를 분리한다. sink-window의
    위치 재부여는 RoPE에만 적용하고, causal mask는 원문 순서를 유지한다.
    """
    batch, n_heads, s_new, dim = q.shape
    if k_all.shape != v_all.shape or k_all.shape[0] != batch:
        raise ValueError(f"k·v 모양 또는 배치가 q와 다르다: {k_all.shape} vs {v_all.shape}")
    if len(q_positions) != s_new or k_all.shape[2] != len(k_positions):
        raise ValueError("q_positions·k_positions 길이가 텐서 길이와 다르다")
    if any(type(position) is not int or position < 0 for position in q_positions + k_positions):
        raise ValueError("q_positions·k_positions는 0 이상의 정수여야 한다")
    seq_all = k_all.shape[2]
    n_kv = k_all.shape[1]
    if n_kv == 0 or n_heads % n_kv != 0:
        raise ValueError(f"GQA 조건 불만족: H={n_heads}, H_kv={n_kv}")
    group = n_heads // n_kv
    k_rep = repeat_kv(k_all, group)
    v_rep = repeat_kv(v_all, group)
    scores = torch.matmul(q, k_rep.transpose(-2, -1)) * (dim**-0.5)
    q_pos = torch.tensor(q_positions, device=q.device)
    k_pos = torch.tensor(k_positions, device=q.device)
    future = k_pos[None, :] > q_pos[:, None]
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

def _paged_table_ids(block_table) -> list[int]:
    if hasattr(block_table, "block_ids"):
        ids = block_table.block_ids
        if callable(ids):
            ids = ids()
        return list(ids)
    if hasattr(block_table, "blocks"):
        ids = block_table.blocks
        if callable(ids):
            ids = ids()
        return list(ids)
    return list(block_table)


def _gather_paged_pool(pool: Tensor, ids: list[int], *, batch: int,
                       block_size: int, length: int) -> Tensor:
    """물리 풀을 ``[B, H_kv, S, d]``로 gather한다."""
    if pool.ndim == 4:
        if batch != 1:
            raise ValueError("4차원 단일 시퀀스 풀은 배치 1만 지원한다")
        n_blocks, pool_block_size, n_kv, dim = pool.shape
        if pool_block_size != block_size:
            raise ValueError("풀의 block_size와 블록 표가 다르다")
        if len(ids) * block_size < length:
            raise ValueError("블록 표 용량이 q_start + s_new보다 작다")
        selected = ids[:(length + block_size - 1) // block_size]
        if not selected:
            return pool.new_empty(1, n_kv, 0, dim)
        gathered = pool[selected].reshape(-1, n_kv, dim)
        return gathered.transpose(0, 1).unsqueeze(0)[:, :, :length]
    if pool.ndim == 5:
        pool_batch, n_blocks, pool_block_size, n_kv, dim = pool.shape
        if pool_batch != batch:
            raise ValueError("풀과 q의 배치가 다르다")
        if pool_block_size != block_size:
            raise ValueError("풀의 block_size와 블록 표가 다르다")
        if len(ids) * block_size < length:
            raise ValueError("블록 표 용량이 q_start + s_new보다 작다")
        selected = ids[:(length + block_size - 1) // block_size]
        if not selected:
            return pool.new_empty(batch, n_kv, 0, dim)
        gathered = pool[:, selected].reshape(batch, -1, n_kv, dim)
        return gathered.permute(0, 2, 1, 3)[:, :, :length]
    raise ValueError(f"paged 풀은 4차원 또는 5차원 텐서여야 하다: {tuple(pool.shape)}")


def attention_paged(q: Tensor, k_pool: Tensor, v_pool: Tensor, *,
                    block_table, q_start: int) -> Tensor:
    """블록 표를 따라 단일 시퀀스 K, V 풀을 gather한 뒤 cached 어텐션을 계산한다.

    ``k_pool``·``v_pool``은 ``[num_blocks, block_size, H_kv, d]`` 모양의
    단일 시퀀스 풀이다. 배치 차원을 둔 ``[B, num_blocks, block_size, H_kv, d]``
    풀도 받는다. gather 길이는 ``q_start + q.shape[2]``로 정하고, 미래 위치는
    ``attention_cached``와 같은 절대 위치 causal mask로 처리한다.
    """
    if q.ndim != 4:
        raise ValueError(f"q는 [B, H, s_new, d] 모양이어야 한다: {tuple(q.shape)}")
    if type(q_start) is not int or q_start < 0:
        raise ValueError(f"q_start는 0 이상의 int여야 한다: {q_start!r}")
    if k_pool.shape != v_pool.shape:
        raise ValueError(f"k·v 풀 모양 불일치: {k_pool.shape} vs {v_pool.shape}")
    if k_pool.ndim not in (4, 5):
        raise ValueError(f"paged 풀은 4차원 또는 5차원 텐서여야 하다: {tuple(k_pool.shape)}")
    block_size = k_pool.shape[1] if k_pool.ndim == 4 else k_pool.shape[2]
    ids = _paged_table_ids(block_table)
    if any(type(bid) is not int or bid < 0 or bid >= k_pool.shape[0 if k_pool.ndim == 4 else 1]
           for bid in ids):
        raise ValueError(f"블록 표에 범위를 벗어난 ID가 있다: {ids}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"블록 표에 중복이 있다: {ids}")
    length = q_start + q.shape[2]
    k_all = _gather_paged_pool(k_pool, ids, batch=q.shape[0],
                               block_size=block_size, length=length)
    v_all = _gather_paged_pool(v_pool, ids, batch=q.shape[0],
                               block_size=block_size, length=length)
    return attention_cached(q, k_all, v_all, q_start=q_start)