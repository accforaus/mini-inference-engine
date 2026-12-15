"""사이트 attentionMatrix.ts의 Python 짝. float64 입출력은 NumPy, 계산은 math로 순서를 고정한다.

네 함수를 이어 부르면 인과 마스크 어텐션의 출력이 나온다:
    probs = softmax_rows(apply_causal_mask(scaled_dot_scores(q, k)))
    out = attention_output(probs, v)
q [H, S, d], k·v [H_kv, S, d]. GQA는 H % H_kv == 0이고, group_kv_heads가
Q 헤드 → KV 헤드 대응을 준다(Q 헤드 h는 KV 헤드 h // (H // H_kv)).

계산 순서를 파이썬으로 고정한다: 내적·가중합·softmax의 합은 math.fsum,
softmax의 지수함수는 math.exp, 최댓값은 내장 max를 쓴다. NumPy 행렬곱(BLAS)은
CPU에 따라 다른 커널을 골라(F79), NumPy의 float 유니버설 함수는 CPU의 SIMD
분기에 따라 마지막 비트가 바뀐다(NumPy 2.5.5의 벡터 exp는 AVX512 경로에서
다항식 근사를 써서 기저 libm 경로와 1 ulp 차이, F80 실측). 이 차이는
vectors/attention_matrix.json의 바이트 대조를 깬다(GitHub Actions 러너 실패).
fsum·math.exp·내장 max는 입력과 순서만 같으면 항상 같은 값을 낸다.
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
    """마지막 축 기준 softmax(float64). -inf 성분의 확률은 정확히 0이다.

    지수함수는 math.exp(기저 libm), 합은 math.fsum, 최댓값은 내장 max라
    NumPy의 SIMD 분기와 무관하게 같은 비트가 나온다(F80). ndarray의
    tolist()는 np.float64를 파이썬 float로 비트 그대로 옮긴다.
    """
    x = np.asarray(scores, dtype=np.float64)
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    rows = []
    for row in flat.tolist():
        m = max(row)
        exps = [math.exp(t - m) for t in row]  # math.exp(-inf) == 0.0
        total = math.fsum(exps)
        rows.append([e / total for e in exps])
    return np.array(rows, dtype=np.float64).reshape(shape)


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