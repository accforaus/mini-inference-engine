"""NumPy 기준 어텐션. mie/model/attention.py(토치 엔진)의 독립 대조 구현이다.

q [H, S, d], k·v [H_kv, S, d]. GQA는 H % H_kv == 0이고,
Q 헤드 h는 KV 헤드 h // (H // H_kv)를 본다(HF repeat_kv의 repeat_interleave 대응).
내부는 항상 float64로 계산하고 float64를 돌려준다.
"""

import numpy as np

__all__ = ["attention", "attention_tiled"]


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, *, causal: bool = True) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q·k·v는 [H, S, d] 3차원이어야 한다")
    n_heads, seq, dim = q.shape
    n_kv = k.shape[0]
    if k.shape != (n_kv, seq, dim) or v.shape != (n_kv, seq, dim):
        raise ValueError(f"k·v의 모양 불일치: q {q.shape}, k {k.shape}, v {v.shape}")
    if n_kv == 0 or n_heads % n_kv != 0:
        raise ValueError(f"GQA 조건 불만족: H={n_heads}, H_kv={n_kv}")
    group = n_heads // n_kv
    k_rep = np.repeat(k, group, axis=0)
    v_rep = np.repeat(v, group, axis=0)
    scores = q @ k_rep.transpose(0, 2, 1) / np.sqrt(np.float64(dim))
    if causal:
        future = np.triu(np.ones((seq, seq), dtype=bool), k=1)
        scores[:, future] = -np.inf
    shifted = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=-1, keepdims=True)
    return probs @ v_rep


def attention_tiled(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    block: int,
    *,
    causal: bool = True,
) -> np.ndarray:
    """키 블록마다 online softmax를 갱신하는 float64 NumPy 구현."""
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q·k·v는 [H, S, d] 3차원이어야 한다")
    n_heads, seq, dim = q.shape
    n_kv = k.shape[0]
    if n_heads < 1 or seq < 1 or dim < 1:
        raise ValueError("q의 헤드·시퀀스·헤드 차원은 1 이상이어야 한다")
    if k.shape[1:] != q.shape[1:] or v.shape != k.shape:
        raise ValueError(f"k·v의 모양 불일치: q {q.shape}, k {k.shape}, v {v.shape}")
    if n_kv == 0 or n_heads % n_kv != 0:
        raise ValueError(f"GQA 조건 불만족: H={n_heads}, H_kv={n_kv}")
    if type(block) is not int or block < 1:
        raise ValueError(f"block은 1 이상의 정수여야 한다: {block!r}")

    group = n_heads // n_kv
    k_rep = np.repeat(k, group, axis=0)
    v_rep = np.repeat(v, group, axis=0)
    m = np.full((n_heads, seq), -np.inf, dtype=np.float64)
    ell = np.zeros((n_heads, seq), dtype=np.float64)
    acc = np.zeros((n_heads, seq, dim), dtype=np.float64)
    scale = np.sqrt(np.float64(dim))
    query_pos = np.arange(seq)[:, None]

    for start in range(0, seq, block):
        end = min(start + block, seq)
        scores = q @ k_rep[:, start:end].transpose(0, 2, 1) / scale
        if causal:
            key_pos = np.arange(start, end)[None, :]
            scores = np.where(key_pos > query_pos, -np.inf, scores)

        block_max = scores.max(axis=-1)
        new_m = np.maximum(m, block_max)
        safe_m = np.where(np.isfinite(new_m), new_m, 0.0)
        old_scale = np.exp(m - safe_m)
        weights = np.exp(scores - safe_m[..., None])
        ell = ell * old_scale + weights.sum(axis=-1)
        acc = acc * old_scale[..., None] + weights @ v_rep[:, start:end]
        m = new_m

    return acc / ell[..., None]