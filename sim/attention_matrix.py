"""사이트 attentionMatrix.ts의 Python 짝. float64, NumPy만 쓴다.

네 함수를 이어 부르면 인과 마스크 어텐션의 출력이 나온다:
    probs = softmax_rows(apply_causal_mask(scaled_dot_scores(q, k)))
    out = attention_output(probs, v)
q [H, S, d], k·v [H_kv, S, d]. GQA는 H % H_kv == 0이고, group_kv_heads가
Q 헤드 → KV 헤드 대응을 준다(Q 헤드 h는 KV 헤드 h // (H // H_kv)).

내적과 가중합은 NumPy 행렬곱(BLAS)이 아니라 math.fsum으로 순서를 고정해 계산한다.
BLAS는 CPU에 따라 다른 커널(합산 순서)을 골라 결과의 마지막 비트가 바뀌고,
그 차이는 vectors/attention_matrix.json의 바이트 대조를 깬다(GitHub Actions
러너 실패, F79). fsum은 입력 순서와 무관하게 항상 같은 값을 낸다.
"""

import math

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
    scale = math.sqrt(float(dim))
    out = np.empty((n_heads, seq, seq), dtype=np.float64)
    for h in range(n_heads):
        kv = h // group  # Q 헤드 h는 KV 헤드 h // group을 본다(np.repeat k와 같은 대응)
        for i in range(seq):
            qi = q[h, i]
            for j in range(seq):
                kj = k[kv, j]
                out[h, i, j] = math.fsum(float(qi[t]) * float(kj[t]) for t in range(dim)) / scale
    return out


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
    seq = p.shape[1]
    dim = v.shape[2]
    out = np.empty((n_heads, seq, dim), dtype=np.float64)
    for h in range(n_heads):
        kv = h // group  # Q 헤드 h는 KV 헤드 h // group의 v를 본다(np.repeat v와 같은 대응)
        for i in range(seq):
            pi = p[h, i]
            for t in range(dim):
                out[h, i, t] = math.fsum(float(pi[j]) * float(v[kv, j, t]) for j in range(seq))
    return out


def group_kv_heads(n_heads: int, n_kv_heads: int) -> list[int]:
    """Q 헤드 → KV 헤드 번호. Q 헤드 h는 KV 헤드 h // (n_heads // n_kv_heads)를 본다."""
    group = _check_group(n_heads, n_kv_heads)
    return [head // group for head in range(n_heads)]