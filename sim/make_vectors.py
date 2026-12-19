"""시험 벡터 생성기. --check는 재생성 결과와 커밋된 파일을 바이트 단위로 대조한다."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from mie.sampling import (
    SamplingConfig,
    apply_temperature,
    sample,
    sample_index,
    top_k_filter,
    top_p_filter,
)
from sim import memory_budget
from sim.attention_matrix import apply_causal_mask, attention_output, group_kv_heads, scaled_dot_scores, softmax_rows
from sim.constrained_decoding import ALLOWED_CASES, MASK_CASES, allowed_case, mask_case
from sim.batching import simulate_continuous, simulate_static, static_waste_rate, summarize_latency
from sim.kv_cache import kv_breakdown, kv_bytes_per_token, max_context_for_budget
from sim.kv_eviction import apply_sink_window, apply_window, block_indexes, heavy_hitter_scores
from sim.prng import Mulberry32
from sim.rope import rope_angles, rope_wavelengths, scaled_frequencies
from sim.roofline import attainable_flops, operational_intensity, ridge_point

GENERATOR = "sim/make_vectors.py"
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "vectors"

# 0과 2^31은 TS의 `| 0`, `>>> 0` 처리 차이가 드러나기 쉬운 경계값이다.
# 0x6D2B79F5는 첫 갱신에서 상태가 증분의 2배가 되는 seed다.
PRNG_SEEDS = [0, 1, 42, 0x6D2B79F5, 2**31, 2**32 - 1]
# 상태 갱신 오류는 수십 단계 뒤에 드러날 수 있어 100개를 담는다.
PRNG_COUNT = 100

# 정수 결과라서 정확히 같아야 한다.
EXACT = {"abs": 0, "rel": 0}

# 실수 벡터(sampling.json)의 기본 허용 오차. float64 두 구현 대조에 쓴다.
# 토큰 id처럼 정수인 case는 case별 tolerance 0을 쓴다.
FLOAT_TOLERANCE = {"abs": 1e-12, "rel": 1e-12}

# 어텐션 벡터는 float64 실수 계산이라 허용 오차를 둔다. 사이트는 이 값으로 대조한다.
ATTN_TOL = {"abs": 1e-12, "rel": 1e-12}

# 어텐션 입력의 무작위 seed. 입력은 (u32/2^32 - 0.5) * 2로 [-1,1) float64를 만든다(정확한 재현 가능).
ATTN_SEED = 20261215
# (이름, H, H_kv, S, d). MHA, GQA, MQA와 짧은 문맥을 담는다.
ATTN_CASES = [
    ("mha-h2-seq5-dim4", 2, 2, 5, 4),
    ("gqa-h4-hkv2-seq6-dim8", 4, 2, 6, 8),
    ("mqa-h4-hkv1-seq3-dim4", 4, 1, 3, 4),
]

ROPE_CASES = [
    ("small-theta", {"head_dim": 4, "theta": 100.0, "original_context": 4, "current_length": 16}),
    ("smollm2-shape", {"head_dim": 8, "theta": 100000.0, "original_context": 32, "current_length": 64}),
]

KV_EVICTION_CASES = [
    ("window-and-sinks", {"length": 10, "window": 3, "sinks": 2, "block_size": 2,
                           "scores": [0.1, 0.9, 0.5, 0.7, 0.2, 0.8, 0.4, 0.6, 0.3, 0.0], "k": 3}),
    ("overlap-boundary", {"length": 4, "window": 3, "sinks": 2, "block_size": 2,
                           "scores": [0.1, 0.9, 0.5], "k": 2}),
]

# (이름, 입력). 경계값(0, 1, 큰 값)과 MHA/GQA/MQA, dtype 차이를 담는다.
KV_CASES = [
    ("smollm2-135m-bf16-seq2048", dict(layers=30, kv_heads=3, head_dim=64, seq=2048, batch=1, dtype="bf16")),
    ("smollm2-135m-bf16-seq0", dict(layers=30, kv_heads=3, head_dim=64, seq=0, batch=1, dtype="bf16")),
    ("smollm2-135m-fp16-seq1", dict(layers=30, kv_heads=3, head_dim=64, seq=1, batch=1, dtype="fp16")),
    ("smollm2-135m-fp32-seq2048", dict(layers=30, kv_heads=3, head_dim=64, seq=2048, batch=1, dtype="fp32")),
    ("all-ones-fp32", dict(layers=1, kv_heads=1, head_dim=1, seq=1, batch=1, dtype="fp32")),
    ("all-ones-int4", dict(layers=1, kv_heads=1, head_dim=1, seq=1, batch=1, dtype="int4")),
    ("mha-12x12-fp32-batch4", dict(layers=12, kv_heads=12, head_dim=64, seq=1024, batch=4, dtype="fp32")),
    ("mqa-1kv-fp8-batch8", dict(layers=24, kv_heads=1, head_dim=128, seq=4096, batch=8, dtype="fp8")),
    ("gqa-8kv-int4-seq32768", dict(layers=36, kv_heads=8, head_dim=128, seq=32768, batch=1, dtype="int4")),
    ("gqa-8kv-bf16-large-batch", dict(layers=36, kv_heads=8, head_dim=128, seq=131072, batch=64, dtype="bf16")),
    # 결과가 정확히 2^53-1(허용 최대값). 6361 * 69431 * 20394401 = 2^53-1.
    ("max-safe-integer-int4", dict(layers=6361, kv_heads=69431, head_dim=20394401, seq=1, batch=1, dtype="int4")),
    # Qwen3-8B: L=36, KV 헤드 8, head_dim 128. seq 40960은 max_position_embeddings다.
    ("qwen3-8b-bf16-seq40960", dict(layers=36, kv_heads=8, head_dim=128, seq=40960, batch=1, dtype="bf16")),
    ("qwen3-8b-bf16-seq0", dict(layers=36, kv_heads=8, head_dim=128, seq=0, batch=1, dtype="bf16")),
    ("qwen3-8b-bf16-seq1", dict(layers=36, kv_heads=8, head_dim=128, seq=1, batch=1, dtype="bf16")),
    # Qwen3-0.6B: head_dim 128을 명시한다(hidden_size // heads = 64와 다름).
    ("qwen3-0.6b-bf16-seq2048-explicit-head-dim", dict(layers=28, kv_heads=8, head_dim=128, seq=2048, batch=1, dtype="bf16")),
]

# 토큰당 바이트(배치 없음) case. func가 없어 kv_breakdown으로 읽는 옛 case와 구분한다.
PER_TOKEN_CASES = [
    ("smollm2-135m-bf16-per-token", dict(layers=30, kv_heads=3, head_dim=64, dtype="bf16")),
    ("smollm2-135m-fp32-per-token", dict(layers=30, kv_heads=3, head_dim=64, dtype="fp32")),
    ("qwen3-8b-bf16-per-token", dict(layers=36, kv_heads=8, head_dim=128, dtype="bf16")),
    ("qwen3-0.6b-bf16-per-token-explicit-head-dim", dict(layers=28, kv_heads=8, head_dim=128, dtype="bf16")),
]

# 예산 경계 case. 토큰당 바이트는 2*36*8*128*2 = 147456(bf16)이므로
# weight 1_000_000에 7토큰을 더한 예산은 정확히 경계(7), 1 부족한 예산은 6을 낸다.
MAX_CONTEXT_CASES = [
    ("max-context-budget-below-weight", dict(layers=36, kv_heads=8, head_dim=128, batch=1, dtype="bf16",
                                             budget_bytes=1_000, weight_bytes=2_000)),
    ("max-context-budget-exact-boundary", dict(layers=36, kv_heads=8, head_dim=128, batch=1, dtype="bf16",
                                               budget_bytes=1_000_000 + 7 * 147_456, weight_bytes=1_000_000)),
    ("max-context-budget-one-short", dict(layers=36, kv_heads=8, head_dim=128, batch=1, dtype="bf16",
                                          budget_bytes=1_000_000 + 7 * 147_456 - 1, weight_bytes=1_000_000)),
]

# Roofline 결과는 float이라 상대 오차로 대조한다(정수 벡터와 달리 언어 간 정확 일치를 전제하지 않는다).
ROOFLINE_TOL = {"abs": 0, "rel": 1e-12}

# 메모리 예산 case용 설정값(구성 필드만). 135M은 묶인 임베딩, Qwen3-8B는 묶이지 않고 qk_norm을 쓴다.
SMOLLM2_MEM = dict(
    vocab_size=49152, hidden_size=576, intermediate_size=1536, num_hidden_layers=30,
    num_attention_heads=9, num_key_value_heads=3, head_dim=64,
    tie_word_embeddings=True, qk_norm=False, attention_bias=False,
)
QWEN3_8B_MEM = dict(
    vocab_size=151936, hidden_size=4096, intermediate_size=12288, num_hidden_layers=36,
    num_attention_heads=32, num_key_value_heads=8, head_dim=128,
    tie_word_embeddings=False, qk_norm=True, attention_bias=False,
)
# 메모리 예산 계산의 고정 항목값(B). 손계산과 같은 값이다.
QWEN3_8B_PLAN = dict(
    weight_bytes=16_381_470_720,
    activation_bytes=2_013_265_920,
    runtime_overhead_bytes=memory_budget.RUNTIME_OVERHEAD_BYTES,
    layers=36, kv_heads=8, head_dim=128, dtype="bf16",
)
SMOLLM2_PLAN = dict(
    weight_bytes=269_030_016,
    activation_bytes=50_331_648,
    runtime_overhead_bytes=memory_budget.RUNTIME_OVERHEAD_BYTES,
    layers=30, kv_heads=3, head_dim=64, dtype="bf16",
)
GIB = 2**30

# (이름, flops, bytes, peak_flops, bandwidth).
# 경계: I=0, 능선점 아래, I=I*(능선점), 능선점 위, 그리고 M=1(GEMV) 두 개.
# gemv case는 M=1, elem_bytes=2(bf16)·4(fp32)라 강도가 2/elem_bytes에 가깝다.
ROOFLINE_CASES = [
    ("zero-flops-intensity", 0, 8192, 1024.0, 64.0),
    ("below-ridge-stream", 512, 4096, 1024.0, 64.0),
    ("at-ridge-point", 65536, 4096, 1024.0, 64.0),
    ("above-ridge-compute-bound", 2**24, 4096, 1024.0, 64.0),
    ("gemv-m1-bf16-k4096", 2 * 4096 * 4096, (4096 + 4096 * 4096 + 4096) * 2, 1024.0, 64.0),
    ("gemv-m1-fp32-k2048", 2 * 2048 * 2048, (2048 + 2048 * 2048 + 2048) * 4, 1024.0, 64.0),
    ("large-powers-of-two", 2**40, 1024, 2.0**40, 2.0**27),
]


# ch11 투기적 디코딩 시뮬레이터 case. 경계: α=0, α=1 극한, γ=0.
# simulate는 Mulberry32(seed)에서 난수를 쓰므로 시드와 rounds를 입력에 넣는다.
SPEC_EXPECTED_CASES = [
    ("expected-alpha-0", 0.0, 4),
    ("expected-alpha-1", 1.0, 4),
    ("expected-gamma-0", 0.7, 0),
    ("expected-mid", 0.5, 1),
    ("expected-high-alpha", 0.8, 4),
    ("expected-near-one", 0.99, 7),
]
SPEC_SPEEDUP_CASES = [
    ("speedup-no-gain-c1", 1.0, 4, 1.0),
    ("speedup-alpha-0", 0.0, 4, 0.5),
    ("speedup-typical", 0.8, 4, 0.1),
    ("speedup-cpu-pair", 0.5, 2, 0.05),
]
SPEC_SIMULATE_CASES = [
    ("simulate-low-alpha", 20261219, 0.2, 4, 10000),
    ("simulate-mid-alpha", 20261219, 0.5, 4, 10000),
    ("simulate-high-alpha", 20261219, 0.8, 4, 10000),
    ("simulate-alpha-0", 7, 0.0, 4, 100),
    ("simulate-alpha-1", 7, 1.0, 4, 100),
]


def _spec_decode_doc() -> dict:
    from sim.spec_decode import expected_tokens_per_step, simulate_acceptance, speedup_estimate

    cases = []
    for name, alpha, gamma in SPEC_EXPECTED_CASES:
        cases.append({
            "name": name,
            "input": {"alpha": alpha, "gamma": gamma},
            "expected": {"tokens_per_verify": expected_tokens_per_step(alpha, gamma)},
        })
    for name, alpha, gamma, c in SPEC_SPEEDUP_CASES:
        cases.append({
            "name": name,
            "input": {"alpha": alpha, "gamma": gamma, "c": c},
            "expected": {"speedup": speedup_estimate(alpha, gamma, c)},
        })
    for name, seed, alpha, gamma, rounds in SPEC_SIMULATE_CASES:
        cases.append({
            "name": name,
            "input": {"seed": seed, "alpha": alpha, "gamma": gamma, "rounds": rounds},
            "expected": {"tokens_per_verify": simulate_acceptance(seed, alpha, gamma, rounds)},
        })
    # 실수 대조라 기본 FLOAT_TOLERANCE를 쓴다.
    return _doc(cases, FLOAT_TOLERANCE)


def _amdahl_cases() -> list[dict]:
    from sim.amdahl import amdahl_limit, amdahl_speedup, combine_stage_speedups

    fractions = [0.2, 0.3]
    speedups = [2.0, 5.0]
    stages = list(zip(fractions, speedups))
    return [
        {
            "name": "speedup-mixed-stages",
            "func": "amdahl_speedup",
            "input": {"fractions": fractions, "speedups": speedups},
            "expected": {"speedup": amdahl_speedup(fractions, speedups)},
        },
        {
            "name": "speedup-no-gain",
            "func": "amdahl_speedup",
            "input": {"fractions": [0.4, 0.6], "speedups": [1.0, 1.0]},
            "expected": {"speedup": amdahl_speedup([0.4, 0.6], [1.0, 1.0])},
        },
        {
            "name": "limit-partial-coverage",
            "func": "amdahl_limit",
            "input": {"fractions": [0.25, 0.5]},
            "expected": {"limit": amdahl_limit([0.25, 0.5])},
        },
        {
            "name": "limit-full-coverage",
            "func": "amdahl_limit",
            "input": {"fractions": [0.2, 0.8]},
            "expected": {"limit": amdahl_limit([0.2, 0.8])},
        },
        {
            "name": "combine-distinct-stages",
            "func": "combine_stage_speedups",
            "input": {"stages": stages},
            "expected": {"speedup": combine_stage_speedups(stages)},
        },
        {
            "name": "combine-empty-stages",
            "func": "combine_stage_speedups",
            "input": {"stages": []},
            "expected": {"speedup": combine_stage_speedups([])},
        },
    ]


def _dump(doc: dict) -> str:
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


def _doc(cases: list[dict], tolerance: dict = EXACT) -> dict:
    # 생성 커밋은 넣지 않는다. 넣으면 --check가 커밋마다 실패한다.
    return {"version": 1, "generator": GENERATOR, "tolerance": tolerance, "cases": cases}


def _attn_case(name: str, n_heads: int, n_kv: int, seq: int, dim: int) -> dict:
    rng = Mulberry32(ATTN_SEED)

    def block(heads, seq, dim):
        return [
            [[(rng.next_u32() / 2**32 - 0.5) * 2 for _ in range(dim)] for _ in range(seq)]
            for _ in range(heads)
        ]

    q = block(n_heads, seq, dim)
    k = block(n_kv, seq, dim)
    v = block(n_kv, seq, dim)
    q_np = np.asarray(q, dtype=np.float64)
    k_np = np.asarray(k, dtype=np.float64)
    v_np = np.asarray(v, dtype=np.float64)
    probs = softmax_rows(apply_causal_mask(scaled_dot_scores(q_np, k_np)))
    output = attention_output(probs, v_np)
    return {
        "name": name,
        "input": {"shape": {"q": [n_heads, seq, dim], "k": [n_kv, seq, dim], "v": [n_kv, seq, dim]},
                  "q": q, "k": k, "v": v},
        "expected": {"probs": probs.tolist(), "output": output.tolist()},
    }


def _roofline_doc(cases: list[dict]) -> dict:
    # roofline만 float 결과라서 tolerance가 다르다.
    return {"version": 1, "generator": GENERATOR, "tolerance": ROOFLINE_TOL, "cases": cases}


def _t64(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def _json_logits(logits: torch.Tensor) -> list:
    """float64 로짓을 JSON list로. -inf는 JSON에 못 넣으므로 null로 적는다."""
    return [None if v == float("-inf") else v for v in logits.tolist()]


def _sampling_cases() -> list[dict]:
    """mie/sampling.py의 표본 추출 벡터. 사이트 sampling.ts(applyTopK·applyTopP·sampleWithSeed)
    와 같은 수치를 대조하기 위한 것이다. case 키는 종류를 가른다:
    apply_temperature·top_k_filter·top_p_filter는 로짓(list, -inf는 null),
    sample_index·sample은 정수 index(허용 오차 0)를 expected로 둔다.
    sample의 난수는 sim/prng.py의 Mulberry32(seed)에서 나온다."""
    cases: list[dict] = []
    for temperature in (0.5, 2.0):
        logits = _t64(1.5, -2.0, 0.25, 3.0)
        cases.append({
            "name": f"apply-temperature-{temperature}",
            "case": "apply_temperature",
            "input": {"logits": logits.tolist(), "temperature": temperature},
            "expected": {"logits": _json_logits(apply_temperature(logits, temperature))},
        })
    for name, values, k in [
        ("top-k-2", (0.5, 3.0, 1.0, 2.0), 2),
        ("top-k-1-tie", (2.0, 2.0, 1.0), 1),   # k번째 값과 동점이면 함께 남는다(HF 규칙)
        ("top-k-all", (1.0, 2.0, 3.0), 3),
    ]:
        logits = _t64(*values)
        cases.append({
            "name": name,
            "case": "top_k_filter",
            "input": {"logits": logits.tolist(), "k": k},
            "expected": {"logits": _json_logits(top_k_filter(logits, k))},
        })
    for name, values, p in [
        ("top-p-half-uniform", (0.0, 0.0, 0.0, 0.0), 0.5),  # 누적이 경계(1-p)와 같은 토큰은 지워진다
        ("top-p-0.9", (0.0, 1.0, 2.0, 3.0), 0.9),
        ("top-p-tiny", (0.5, 3.0, 1.0, 2.0), 1e-9),
    ]:
        logits = _t64(*values)
        cases.append({
            "name": name,
            "case": "top_p_filter",
            "input": {"logits": logits.tolist(), "p": p},
            "expected": {"logits": _json_logits(top_p_filter(logits, p))},
        })
    probs = _t64(0.2, 0.3, 0.4, 0.1)
    for u in (0.0, 0.35, 0.9):
        # u=0.9는 누적값 경계(0.9)와 같은 경계 사례다.
        cases.append({
            "name": f"sample-index-u-{u}",
            "case": "sample_index",
            "input": {"probs": probs.tolist(), "u": u},
            "expected": {"index": sample_index(probs, u)},
            "tolerance": EXACT,
        })
    for name, temperature, top_k, top_p, seed in [
        ("sample-seed-0", 1.0, None, None, 0),
        ("sample-seed-42-top-k-2", 1.0, 2, None, 42),
        ("sample-seed-7-top-p-0.8", 0.8, None, 0.8, 7),
    ]:
        logits = _t64(0.0, 1.0, 2.0, 3.0)
        cfg = SamplingConfig(temperature=temperature, top_k=top_k, top_p=top_p, seed=seed)
        cases.append({
            "name": name,
            "case": "sample",
            "input": {
                "logits": logits.tolist(), "temperature": temperature,
                "top_k": top_k, "top_p": top_p, "seed": seed,
            },
            "expected": {"index": sample(logits, cfg, Mulberry32(seed))},
            "tolerance": EXACT,
        })
    return cases


def _memory_budget_cases() -> list[dict]:
    cases: list[dict] = []

    def add(name: str, func: str, inp: dict) -> None:
        fn = {
            "weight_bytes": memory_budget.weight_bytes,
            "kv_bytes_per_token": memory_budget.kv_bytes_per_token,
            "max_resident_tokens": memory_budget.max_resident_tokens,
            "max_concurrent_requests": memory_budget.max_concurrent_requests,
            "memory_breakdown": memory_budget.memory_breakdown,
        }[func]
        cases.append({"name": name, "func": func, "input": inp, "expected": fn(**inp)})

    # 가중치: 묶인 임베딩과 묶이지 않은 판, qk_norm 유무, dtype 차이.
    add("weight-smollm2-135m-bf16-tied", "weight_bytes", dict(SMOLLM2_MEM, dtype="bf16"))
    add("weight-smollm2-135m-fp32-tied", "weight_bytes", dict(SMOLLM2_MEM, dtype="fp32"))
    add("weight-smollm2-135m-bf16-untied", "weight_bytes",
        dict(SMOLLM2_MEM, dtype="bf16", tie_word_embeddings=False))
    add("weight-qwen3-8b-bf16", "weight_bytes", dict(QWEN3_8B_MEM, dtype="bf16"))
    add("weight-qwen3-8b-fp32", "weight_bytes", dict(QWEN3_8B_MEM, dtype="fp32"))
    add("weight-qwen3-8b-fp8-no-qk-norm", "weight_bytes",
        dict(QWEN3_8B_MEM, dtype="fp8", qk_norm=False))
    add("weight-all-ones-bf16", "weight_bytes",
        dict(vocab_size=1, hidden_size=1, intermediate_size=1, num_hidden_layers=1,
             num_attention_heads=1, num_key_value_heads=1, head_dim=1,
             tie_word_embeddings=True, qk_norm=False, attention_bias=False, dtype="bf16"))

    # 토큰당 KV 바이트.
    add("kv-per-token-smollm2-135m-bf16", "kv_bytes_per_token",
        dict(layers=30, kv_heads=3, head_dim=64, dtype="bf16"))
    add("kv-per-token-qwen3-8b-bf16", "kv_bytes_per_token",
        dict(layers=36, kv_heads=8, head_dim=128, dtype="bf16"))
    add("kv-per-token-qwen3-8b-fp32", "kv_bytes_per_token",
        dict(layers=36, kv_heads=8, head_dim=128, dtype="fp32"))
    add("kv-per-token-all-ones-int4", "kv_bytes_per_token",
        dict(layers=1, kv_heads=1, head_dim=1, dtype="int4"))

    # 최대 상주 토큰: 24GiB·2GiB, 경계(정확히 7토큰/1 부족), 예산 부족, util 0.
    per_token_qwen = 2 * 36 * 8 * 128 * 2
    fixed_qwen = (QWEN3_8B_PLAN["weight_bytes"] + QWEN3_8B_PLAN["activation_bytes"]
                  + QWEN3_8B_PLAN["runtime_overhead_bytes"])
    add("resident-qwen3-8b-24gib-0.9", "max_resident_tokens",
        dict(QWEN3_8B_PLAN, budget_bytes=24 * GIB, util=0.9))
    add("resident-qwen3-8b-exact-7-tokens", "max_resident_tokens",
        dict(QWEN3_8B_PLAN, budget_bytes=fixed_qwen + 7 * per_token_qwen, util=1.0))
    add("resident-qwen3-8b-one-byte-short", "max_resident_tokens",
        dict(QWEN3_8B_PLAN, budget_bytes=fixed_qwen + 7 * per_token_qwen - 1, util=1.0))
    add("resident-qwen3-8b-budget-too-small", "max_resident_tokens",
        dict(QWEN3_8B_PLAN, budget_bytes=fixed_qwen - 1, util=1.0))
    add("resident-qwen3-8b-util-zero", "max_resident_tokens",
        dict(QWEN3_8B_PLAN, budget_bytes=24 * GIB, util=0.0))
    add("resident-smollm2-135m-2gib-0.9", "max_resident_tokens",
        dict(SMOLLM2_PLAN, budget_bytes=2 * GIB, util=0.9))
    # util은 십진 소수(0.5)를 정확히 Fraction으로 읽는다.
    add("resident-qwen3-8b-24gib-util-half", "max_resident_tokens",
        dict(QWEN3_8B_PLAN, budget_bytes=24 * GIB, util=0.5))

    # 평균 길이별 동시 요청 수.
    add("requests-qwen-28898-over-128", "max_concurrent_requests",
        dict(max_tokens=28_898, avg_seq=128))
    add("requests-zero-tokens", "max_concurrent_requests", dict(max_tokens=0, avg_seq=128))
    add("requests-one-short", "max_concurrent_requests", dict(max_tokens=127, avg_seq=128))
    add("requests-exact-one", "max_concurrent_requests", dict(max_tokens=128, avg_seq=128))
    add("requests-smollm2-46723-over-2048", "max_concurrent_requests",
        dict(max_tokens=46_723, avg_seq=2048))

    # 항목별 분해.
    add("breakdown-qwen3-8b-24gib-0.9", "memory_breakdown",
        dict(QWEN3_8B_PLAN, budget_bytes=24 * GIB, util=0.9))
    add("breakdown-smollm2-135m-2gib-0.9", "memory_breakdown",
        dict(SMOLLM2_PLAN, budget_bytes=2 * GIB, util=0.9))
    add("breakdown-qwen3-8b-exact-boundary", "memory_breakdown",
        dict(QWEN3_8B_PLAN, budget_bytes=fixed_qwen + 7 * per_token_qwen, util=1.0))
    add("breakdown-qwen3-8b-budget-too-small", "memory_breakdown",
        dict(QWEN3_8B_PLAN, budget_bytes=fixed_qwen - 1, util=1.0))
    return cases


def _rope_cases() -> list[dict]:
    cases = []
    for name, inp in ROPE_CASES:
        angles = rope_angles(inp["head_dim"], inp["theta"])
        expected = {
            "angles": angles,
            "wavelengths": rope_wavelengths(inp["head_dim"], inp["theta"]),
        }
        for method in ("none", "linear", "yarn"):
            expected["scaled_" + method] = scaled_frequencies(
                angles, method,
                original_context=inp["original_context"],
                current_length=inp["current_length"],
            )
        cases.append({"name": name, "input": inp, "expected": expected})
    return cases


def _kv_eviction_cases() -> list[dict]:
    cases = []
    for name, inp in KV_EVICTION_CASES:
        positions = list(range(inp["length"]))
        window = apply_window(positions, inp["window"])
        sink_window = apply_sink_window(positions, inp["window"], inp["sinks"])
        cases.append({
            "name": name,
            "input": inp,
            "expected": {
                "window_positions": window,
                "sink_window_positions": sink_window,
                "window_blocks": block_indexes(window, inp["block_size"]),
                "sink_window_blocks": block_indexes(sink_window, inp["block_size"]),
                "heavy_hitter": heavy_hitter_scores(inp["scores"], inp["k"]),
            },
        })
    return cases


def _batching_cases() -> list[dict]:
    """sim/batching.py의 기준 계산 사례. 난수 부하는 벡터에 넣지 않는다."""
    cases: list[dict] = []
    for name, lengths in [
        ("waste-equal", [32, 32, 32]),
        ("waste-mixed", [8, 24, 40]),
        ("waste-single", [7]),
    ]:
        cases.append({
            "name": name,
            "case": "static_waste_rate",
            "input": {"lengths": lengths},
            "expected": {"waste_rate": static_waste_rate(lengths)},
        })
    for name, samples in [
        ("latency-n4", [10.0, 20.0, 30.0, 40.0]),
        ("latency-n1", [3.5]),
    ]:
        cases.append({
            "name": name,
            "case": "summarize_latency",
            "input": {"samples": samples},
            "expected": summarize_latency(samples),
        })
    requests = [
        {"id": 0, "arrival": 0.0, "output_len": 1},
        {"id": 1, "arrival": 0.0, "output_len": 4},
        {"id": 2, "arrival": 0.0, "output_len": 2},
    ]
    for name, fn, case in [
        ("simulate-static-b2", simulate_static, "simulate_static"),
        ("simulate-continuous-b2", simulate_continuous, "simulate_continuous"),
    ]:
        inp = {"requests": requests, "max_batch": 2, "step_cost": 1.0}
        cases.append({
            "name": name,
            "case": case,
            "input": inp,
            "expected": fn(requests, max_batch=2, step_cost=1.0),
        })
    return cases


def build() -> dict[str, str]:
    prng_cases = []
    for seed in PRNG_SEEDS:
        rng = Mulberry32(seed)
        u32 = [rng.next_u32() for _ in range(PRNG_COUNT)]
        prng_cases.append({
            "name": f"mulberry32-seed-{seed}",
            "input": {"seed": seed, "count": PRNG_COUNT},
            # float = u32 / 2^32. float64로 정확해서 tolerance 0으로 대조한다.
            "expected": {"u32": u32, "float": [u / 2**32 for u in u32]},
        })
    kv_cases = [
        {"name": name, "input": inp, "expected": kv_breakdown(**inp)}
        for name, inp in KV_CASES
    ]
    kv_cases += [
        {"name": name, "input": inp, "func": "kv_bytes_per_token",
         "expected": kv_bytes_per_token(**inp)}
        for name, inp in PER_TOKEN_CASES
    ]
    kv_cases += [
        {"name": name, "input": inp, "func": "max_context_for_budget",
         "expected": max_context_for_budget(**inp)}
        for name, inp in MAX_CONTEXT_CASES
    ]
    roofline_cases = []
    for name, flops, bytes_, peak_flops, bandwidth in ROOFLINE_CASES:
        intensity = operational_intensity(flops, bytes_)
        roofline_cases.append({
            "name": name,
            "input": {"flops": flops, "bytes": bytes_, "peak_flops": peak_flops, "bandwidth": bandwidth},
            "expected": {
                "intensity": intensity,
                "attainable_flops": attainable_flops(intensity, peak_flops, bandwidth),
                "ridge_point": ridge_point(peak_flops, bandwidth),
            },
        })
    sampling_doc = {
        "version": 1,
        "generator": GENERATOR,
        "tolerance": FLOAT_TOLERANCE,
        "cases": _sampling_cases(),
    }
    # ch14 제약 디코딩: allowed_tokens case는 정수(케이스별 tolerance 0),
    # apply_mask case는 float64 실수라 문서 기본 tolerance(FLOAT_TOLERANCE)를 쓴다.
    constrained_cases = [
        allowed_case(name, pattern, vocab, steps)
        for name, pattern, vocab, steps in ALLOWED_CASES
    ]
    constrained_cases += [
        mask_case(name, logits, allowed, _json_logits)
        for name, logits, allowed in MASK_CASES
    ]
    constrained_doc = {
        "version": 1,
        "generator": GENERATOR,
        "tolerance": FLOAT_TOLERANCE,
        "cases": constrained_cases,
    }
    return {
        "prng.json": _dump(_doc(prng_cases)),
        "kv_cache.json": _dump(_doc(kv_cases)),
        "sampling.json": _dump(sampling_doc),
        "constrained_decoding.json": _dump(constrained_doc),
        "roofline.json": _dump(_roofline_doc(roofline_cases)),
        "attention_matrix.json": _dump(_doc(
            [_attn_case(name, h, h_kv, seq, dim) for name, h, h_kv, seq, dim in ATTN_CASES],
            ATTN_TOL,
        )),
        "spec_decode.json": _dump(_spec_decode_doc()),
        "memory_budget.json": _dump(_doc(_memory_budget_cases())),
        "rope.json": _dump(_doc(_rope_cases(), FLOAT_TOLERANCE)),
        "kv_eviction.json": _dump(_doc(_kv_eviction_cases())),
        "batching.json": _dump(_doc(_batching_cases(), FLOAT_TOLERANCE)),
        "amdahl.json": _dump(_doc(_amdahl_cases(), FLOAT_TOLERANCE)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="make_vectors.py")
    parser.add_argument("--check", action="store_true", help="쓰지 않고 대조만 한다")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args(argv)

    files = build()
    if args.check:
        bad = []
        for name, text in files.items():
            path = args.dir / name
            if not path.is_file() or path.read_bytes() != text.encode():
                bad.append(str(path))
        # 생성기가 만들지 않는 낡은 파일도 실패로 본다(사이트가 디렉터리째 읽을 수 있다).
        if args.dir.is_dir():
            bad += [str(p) for p in sorted(args.dir.iterdir()) if p.name not in files]
        for path in bad:
            print(f"vectors mismatch: {path}", file=sys.stderr)
        return 1 if bad else 0

    args.dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (args.dir / name).write_bytes(text.encode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
