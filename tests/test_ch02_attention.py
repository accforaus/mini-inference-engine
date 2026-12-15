"""ch02 어텐션 시험: mie/model/attention.py(토치)와 mie/ref/numpy_attention.py(NumPy 기준).

설계 메모 4.3절의 어텐션 단언을 고정한다. 무작위 입력은 seed를 고정해 매번 같은 값으로 만든다.
"""

import numpy as np
import torch

from mie.model.attention import attention_naive, repeat_kv
from mie.ref.numpy_attention import attention as numpy_attention
from sim import attention_matrix as sim_attn

SEED = 20261215


def _random_heads(h, h_kv, seq, dim, rng):
    q = rng.standard_normal((h, seq, dim))
    k = rng.standard_normal((h_kv, seq, dim))
    v = rng.standard_normal((h_kv, seq, dim))
    return q, k, v


def test_numpy_vs_torch_attention_fp32():
    # 무작위 입력(seed 고정)에서 attention_naive와 NumPy 기준의 최대 절대 오차가 허용 오차 이하.
    # GQA(H=4, H_kv=2)와 MHA(H_kv=H), causal과 non-causal 모두 본다.
    rng = np.random.default_rng(SEED)
    for (h, h_kv), causal in (((4, 2), True), ((4, 2), False), ((3, 3), True)):
        q_np, k_np, v_np = _random_heads(h, h_kv, 7, 8, rng)
        out_np = numpy_attention(q_np, k_np, v_np, causal=causal)
        assert out_np.dtype == np.float64
        q_t = torch.from_numpy(q_np)[None].float()  # [1, H, S, d]
        k_t = torch.from_numpy(k_np)[None].float()
        v_t = torch.from_numpy(v_np)[None].float()
        out_t = attention_naive(q_t, k_t, v_t, causal=causal)[0]
        max_abs = torch.max(torch.abs(out_t - torch.from_numpy(out_np).float())).item()
        assert max_abs <= 1e-5, f"causal={causal} H={h} H_kv={h_kv}: {max_abs}"


def test_gqa_with_hkv_equal_h_is_mha():
    # H_kv == H이면 GQA 경로(그룹 1:1)가 헤드별 독립 계산과 같다.
    rng = np.random.default_rng(SEED)
    h, seq, dim = 4, 5, 8
    q_np, k_np, v_np = _random_heads(h, h, seq, dim, rng)
    out_t = attention_naive(
        torch.from_numpy(q_np)[None].float(),
        torch.from_numpy(k_np)[None].float(),
        torch.from_numpy(v_np)[None].float(),
        causal=True,
    )[0]
    for head in range(h):
        scores = q_np[head] @ k_np[head].T / np.sqrt(dim)
        scores = np.where(np.triu(np.ones((seq, seq), dtype=bool), k=1), -np.inf, scores)
        shifted = scores - scores.max(axis=-1, keepdims=True)
        probs = np.exp(shifted)
        probs /= probs.sum(axis=-1, keepdims=True)
        expected = probs @ v_np[head]
        max_abs = torch.max(torch.abs(out_t[head] - torch.from_numpy(expected).float())).item()
        assert max_abs <= 1e-5, f"head {head}: {max_abs}"


def test_repeat_kv_axis():
    # repeat_kv 결과에서 Q 헤드 h가 KV 헤드 h // (H/H_kv)를 본다(repeat_interleave 대응).
    h_kv, n_rep, seq, dim = 2, 3, 4, 5
    x = torch.zeros(1, h_kv, seq, dim)
    for head in range(h_kv):
        x[0, head] = float(head + 1)  # KV 헤드마다 알아볼 수 있는 값
    out = repeat_kv(x, n_rep)
    assert out.shape == (1, h_kv * n_rep, seq, dim)
    for h in range(h_kv * n_rep):
        assert torch.all(out[0, h] == x[0, h // n_rep]), f"Q 헤드 {h}"
    # n_rep == 1이면 입력 그대로다.
    assert torch.equal(repeat_kv(x, 1), x)


def test_causal_mask_zeroes_future():
    # sim 기준: 인과 마스크를 지나 softmax한 확률 행렬의 대각선 위가 정확히 0.
    rng = np.random.default_rng(SEED)
    scores = rng.standard_normal((2, 6, 6))
    masked = sim_attn.apply_causal_mask(scores)
    probs = sim_attn.softmax_rows(masked)
    upper = np.triu(probs, k=1)
    assert np.all(upper == 0.0)
    # 대각선 아래·대각성은 0이 아니다(마스크가 전부 지우지 않았다).
    assert np.all(probs[:, np.tril(np.ones((6, 6), dtype=bool))] > 0.0)


def test_attention_rows_sum_to_one():
    # 확률 행의 합이 1(허용 오차 안). 인과 마스크와 무마스크 모두 본다.
    rng = np.random.default_rng(SEED)
    for mask in (True, False):
        scores = rng.standard_normal((3, 7, 7))
        if mask:
            scores = sim_attn.apply_causal_mask(scores)
        probs = sim_attn.softmax_rows(scores)
        sums = probs.sum(axis=-1)
        assert np.max(np.abs(sums - 1.0)) <= 1e-12


def test_scale_uses_head_dim():
    # 스케일이 1/sqrt(d_head)다. d_model로 나눈 판과 다름을 함께 확인한다.
    rng = np.random.default_rng(SEED)
    h, seq, dim, d_model = 2, 4, 6, 12
    q = rng.standard_normal((h, seq, dim))
    k = rng.standard_normal((h, seq, dim))
    scores = sim_attn.scaled_dot_scores(q, k)
    manual_head = q @ k.transpose(0, 2, 1) / np.sqrt(dim)
    manual_model = q @ k.transpose(0, 2, 1) / np.sqrt(d_model)
    assert np.max(np.abs(scores - manual_head)) <= 1e-12
    assert not np.allclose(scores, manual_model)