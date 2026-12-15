"""사이트 attentionMatrix.ts의 Python 짝. float64, NumPy만 쓴다.

네 함수를 이어 부르면 인과 마스크 어텐션의 출력이 나온다:
    probs = softmax_rows(apply_causal_mask(scaled_dot_scores(q, k)))
    out = attention_output(probs, v)
q [H, S, d], k·v [H_kv, S, d]. GQA는 H % H_kv == 0이고, group_kv_heads가
Q 헤드 → KV 헤드 대응을 준다(Q 헤드 h는 KV 헤드 h // (H // H_kv)).
"""

import numpy as np

__all__ = ["apply_causal_mask", "attention_output", "group_kv_heads", "scaled_dot_scores", "softmax_rows"]


def _check_group(n_heads: int, n_kv_heads: int) -> int:
    if n_kv_heads == 0 or n_heads % n_kv_heads != 0:
        raise ValueError(f"GQA 조건 불만족: H={n_heads}, H_kv={n_kv_heads}")
    return n_heads // n_kv_heads


def scaled_dot_scores(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """QK^T/sqrt(d_head). GQA이면 KV 헤드를 그룹에 따라 반복한다. 결과는 [H, S, S]."""
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    if q.ndim != 3 or k.ndim != 3:
        raise ValueError("q·k는 [H, S, d] 3차원이어야 한다")
    n_heads, seq, dim = q.shape
    if k.shape != (k.shape[0], seq, dim):
        raise ValueError(f"q·k의 모양 불일치: q {q.shape}, k {k.shape}")
    group = _check_group(n_heads, k.shape[0])
    k_rep = np.repeat(k, group, axis=0)
    return q @ k_rep.transpose(0, 2, 1) / np.sqrt(np.float64(dim))


def apply_causal_mask(scores: np.ndarray) -> np.ndarray:
    """확률 행렬의 대각선 위를 정확히 0으로 만들려면 -inf를 더해 softmax가 0을 내게 한다."""
    scores = np.asarray(scores, dtype=np.float64)
    seq = scores.shape[-1]
    future = np.triu(np.ones((seq, seq), dtype=bool), k=1)
    out = scores.copy()
    out[..., future] = -np.inf
    return out


def softmax_rows(scores: np.ndarray) -> np.ndarray:
    """마지막 축 기준 softmax(float64). -inf 성분의 확률은 정확히 0이다."""
    x = np.asarray(scores, dtype=np.float64)
    shifted = x - x.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def attention_output(p: np.ndarray, v: np.ndarray) -> np.ndarray:
    """확률 행렬과 value의 곱. GQA이면 v의 KV 헤드를 p의 그룹에 따라 반복한다. 결과는 [H, S, d]."""
    p = np.asarray(p, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if p.ndim != 3 or v.ndim != 3:
        raise ValueError("p는 [H, S, S], v는 [H_kv, S, d]여야 한다")
    n_heads = p.shape[0]
    group = _check_group(n_heads, v.shape[0])
    v_rep = np.repeat(v, group, axis=0)
    return p @ v_rep


def group_kv_heads(n_heads: int, n_kv_heads: int) -> list[int]:
    """Q 헤드 → KV 헤드 번호. Q 헤드 h는 KV 헤드 h // (n_heads // n_kv_heads)를 본다."""
    group = _check_group(n_heads, n_kv_heads)
    return [head // group for head in range(n_heads)]