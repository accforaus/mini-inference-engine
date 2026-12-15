"""ch02 시뮬레이터 벡터 시험: sim/attention_matrix.py와 vectors/attention_matrix.json.

벡터의 정답은 mie/ref/numpy_attention.py(독립 구현)로 확인한다.
"""

import json
from pathlib import Path

import numpy as np
import torch

from mie.model.attention import repeat_kv
from mie.ref.numpy_attention import attention as numpy_attention
from sim import attention_matrix as sim_attn

VECTORS = Path(__file__).resolve().parent.parent / "vectors" / "attention_matrix.json"
SEED = 20261215


def _chain(q, k, v):
    scores = sim_attn.scaled_dot_scores(q, k)
    masked = sim_attn.apply_causal_mask(scores)
    probs = sim_attn.softmax_rows(masked)
    return probs, sim_attn.attention_output(probs, v)


def test_attention_matrix_vectors_match():
    # vectors/attention_matrix.json 재계산 일치.
    doc = json.loads(VECTORS.read_text())
    assert doc["generator"] == "sim/make_vectors.py"
    tol = doc["tolerance"]
    assert doc["cases"], "case가 없다"
    for case in doc["cases"]:
        inp, exp = case["input"], case["expected"]
        q = np.array(inp["q"], dtype=np.float64)
        k = np.array(inp["k"], dtype=np.float64)
        v = np.array(inp["v"], dtype=np.float64)
        probs, output = _chain(q, k, v)
        # 벡터 정답을 독립 구현(NumPy 기준 어텐션)으로도 확인한다.
        ref = numpy_attention(q, k, v, causal=True)
        assert np.max(np.abs(output - ref)) <= tol["abs"]
        assert np.max(np.abs(probs - np.array(exp["probs"], dtype=np.float64))) <= tol["abs"]
        assert np.max(np.abs(output - np.array(exp["output"], dtype=np.float64))) <= tol["abs"]


def test_sim_attention_matrix_matches_numpy_ref():
    # 같은 무작위 입력(float64)에서 sim의 네 함수를 이어 부른 결과가
    # mie/ref/numpy_attention.attention과 같다. GQA 입력도 포함한다.
    rng = np.random.default_rng(SEED)
    for h, h_kv in ((4, 2), (3, 3), (4, 1)):
        q = rng.standard_normal((h, 6, 8))
        k = rng.standard_normal((h_kv, 6, 8))
        v = rng.standard_normal((h_kv, 6, 8))
        _, output = _chain(q, k, v)
        ref = numpy_attention(q, k, v, causal=True)
        assert output.dtype == np.float64
        assert np.max(np.abs(output - ref)) <= 1e-12


def test_group_kv_heads_matches_repeat_kv():
    # group_kv_heads가 repeat_kv의 대응과 같다: Q 헤드 h는 KV 헤드 h // (H/H_kv)를 본다.
    for h, h_kv in ((4, 2), (3, 3), (4, 1), (6, 2)):
        groups = sim_attn.group_kv_heads(h, h_kv)
        assert groups == [head // (h // h_kv) for head in range(h)]
        # 토치 repeat_kv와도 같은 대응: KV 헤드를 알아볼 수 있는 값으로 채운 뒤 대조한다.
        x = torch.zeros(1, h_kv, 1, 1)
        for head in range(h_kv):
            x[0, head, 0, 0] = float(head + 1)
        repeated = repeat_kv(x, h // h_kv)
        for head in range(h):
            assert repeated[0, head, 0, 0].item() == float(groups[head] + 1)