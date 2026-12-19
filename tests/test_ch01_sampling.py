"""ch01 표본 추출기(mie/sampling.py) 시험.

입력은 1차원 로짓(torch.Tensor, float64)이다. 난수는 torch.Generator가 아니라
sim/prng.py의 Mulberry32에서 받는다. 필터 순서는 온도 → top-k → top-p이고,
top-k·top-p 규칙은 HF transformers 5.25.0의 TopKLogitsWarper·TopPLogitsWarper
(transformers/generation/logits_process.py)와 같다.
"""

import json
from pathlib import Path

import pytest
import torch

from mie.sampling import (
    SamplingConfig,
    apply_temperature,
    greedy,
    sample,
    sample_index,
    top_k_filter,
    top_p_filter,
)
from sim.prng import Mulberry32

ROOT = Path(__file__).resolve().parent.parent


def _logits(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def _finite_indices(t: torch.Tensor) -> list[int]:
    return torch.nonzero(torch.isfinite(t)).flatten().tolist()


def test_greedy_is_argmax():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(16, generator=g, dtype=torch.float64)
    assert len(set(logits.tolist())) == 16  # 동점이 없다
    assert greedy(logits) == int(torch.argmax(logits))


def test_greedy_tie_takes_lowest_index():
    logits = _logits(1.0, 5.0, 2.0, 5.0, 0.5)
    assert greedy(logits) == 1
    # torch.argmax 규약과 같음을 확인한다.
    assert greedy(logits) == int(torch.argmax(logits))


def test_top_k_1_equals_greedy():
    g = torch.Generator().manual_seed(1)
    for _ in range(5):
        logits = torch.randn(12, generator=g, dtype=torch.float64)
        for seed in (0, 1, 2):
            cfg = SamplingConfig(temperature=1.0, top_k=1, seed=seed)
            assert sample(logits, cfg, Mulberry32(seed)) == greedy(logits)


def test_top_p_tiny_keeps_only_max():
    logits = _logits(0.5, 3.0, 1.0, 2.0)
    kept = top_p_filter(logits, 1e-9)
    assert _finite_indices(kept) == [1]  # argmax만 남는다


def test_top_p_boundary_matches_hf_rule():
    # HF 5.25.0 규칙: 오름차순 정렬 뒤 누적 확률이 1 - p 이하인 토큰을 지우고
    # 가장 큰 토큰(마지막)을 최소 1개 남긴다. 경계가 정확히 1 - p면 지워진다(<=).
    # 균일 로짓 4개: 확률이 각각 정확히 0.25, 누적이 정확히 0.25/0.5/0.75/1.0.
    logits = torch.zeros(4, dtype=torch.float64)
    # p=0.5: 1-p = 0.5. 누적 0.5가 경계 그대로 → 지워진다. 2개 남는다.
    assert _finite_indices(top_p_filter(logits, 0.5)) == [2, 3]
    # p=0.75: 1-p = 0.25. 누적 0.25가 경계 그대로 → 지워진다. 3개 남는다.
    assert _finite_indices(top_p_filter(logits, 0.75)) == [1, 2, 3]
    # 같은 로짓에서 HF TopPLogitsWarper와 남는 집합과 값이 같다.
    # HF warper는 (배치, 어휘) 2D 입력을 받으므로 한 행으로 감싼다.
    from transformers.generation.logits_process import TopPLogitsWarper

    batched = logits.unsqueeze(0)
    for p in (0.1, 0.5, 0.75, 0.9, 1.0):
        hf = TopPLogitsWarper(top_p=p)(None, batched)[0]
        ours = top_p_filter(logits, p)
        assert torch.equal(torch.isfinite(hf), torch.isfinite(ours))
        assert torch.equal(hf[torch.isfinite(hf)], ours[torch.isfinite(ours)])


def test_temperature_rejects_nonpositive():
    logits = _logits(1.0, 2.0)
    with pytest.raises(ValueError):
        apply_temperature(logits, 0)
    with pytest.raises(ValueError):
        apply_temperature(logits, -0.5)


@pytest.mark.parametrize("t", [0.5, 1.0, 2.0])
def test_apply_temperature_divides_logits(t):
    logits = _logits(1.5, -2.0, 0.25)
    assert torch.equal(apply_temperature(logits, t), logits / t)


def test_sample_index_inverse_cdf():
    probs = _logits(0.2, 0.3, 0.4, 0.1)
    assert sample_index(probs, 0.0) == 0  # u=0은 첫 양수 확률 원소
    cumulative = probs.cumsum(0)
    for i in range(len(probs)):
        u = float(cumulative[i]) - 1e-12  # 누적값 경계 바로 아래면 그 원소
        assert sample_index(probs, u) == i


def test_sample_index_fallback_stays_in_support():
    # 리뷰 2026-12-19-F153-r1 MEDIUM-1: 역누적분포의 fallback이 마스크 밖 index를
    # 고를 수 있다. 마스크로 제외된 위치는 확률이 정확히 0이므로, fallback은
    # 마지막 양의 확률 원소여야 한다.
    probs = _logits(*([0.1] * 8), 0.0, 0.0)
    # 누적합은 0.8에서 끝난다(부동소수점). u=0.9는 어떤 누적값도 넘지 못한다.
    assert sample_index(probs, 0.9) == 7  # 이전 코드는 9(확률 0, 마스크 밖)를 돌려준다


def test_sample_index_fallback_float32():
    # float32 반올림 경계 모양(리뷰 재현 시나리오): 마지막 원소가 마스크 밖이다.
    probs = torch.tensor([0.3, 0.0, 0.4, 0.2, 0.0], dtype=torch.float32)
    assert sample_index(probs, 0.95) == 3  # 이전 코드는 4(확률 0)


def test_sample_index_all_zero_keeps_last_index():
    # 전부 0이면 이전 동작(마지막 index)을 유지한다.
    assert sample_index(_logits(0.0, 0.0), 0.5) == 1


def test_sample_distribution_chi_square():
    # 유의수준 0.001, seed 고정 → 시험 결과는 결정적이다.
    logits = _logits(0.0, 1.0, 2.0, 3.0)
    probs = torch.softmax(logits, dim=0)
    n = 20000
    rng = Mulberry32(20261214)
    counts = [0, 0, 0, 0]
    for _ in range(n):
        counts[sample(logits, SamplingConfig(temperature=1.0), rng)] += 1
    chi2 = sum((o - n * p) ** 2 / (n * p) for o, p in zip(counts, probs.tolist()))
    # 카이제곱 자유도 3의 상방 0.001 임계값.
    assert chi2 < 16.266


def _vector_tolerance(case: dict, doc: dict) -> dict:
    return case.get("tolerance", doc["tolerance"])


def _assert_vector_close(got: float, expected: float | None, tol: dict) -> None:
    if expected is None:
        # -inf는 JSON에 못 넣으므로 null로 적었다.
        assert got == float("-inf"), got
        return
    assert expected != float("-inf")
    bound = max(tol["abs"], tol["rel"] * abs(expected))
    assert abs(got - expected) <= bound, (got, expected, bound)


def test_sampling_vectors_match():
    doc = json.loads((ROOT / "vectors" / "sampling.json").read_text(encoding="utf-8"))
    assert doc["version"] == 1
    assert doc["generator"] == "sim/make_vectors.py"
    assert len(doc["cases"]) >= 10
    for case in doc["cases"]:
        tol = _vector_tolerance(case, doc)
        inp, expected, kind = case["input"], case["expected"], case["case"]
        if kind == "apply_temperature":
            got = apply_temperature(
                torch.tensor(inp["logits"], dtype=torch.float64), inp["temperature"]
            ).tolist()
            assert len(got) == len(expected["logits"])
            for g, e in zip(got, expected["logits"]):
                _assert_vector_close(g, e, tol)
        elif kind == "top_k_filter":
            got = top_k_filter(
                torch.tensor(inp["logits"], dtype=torch.float64), inp["k"]
            ).tolist()
            for g, e in zip(got, expected["logits"]):
                _assert_vector_close(g, e, tol)
        elif kind == "top_p_filter":
            got = top_p_filter(
                torch.tensor(inp["logits"], dtype=torch.float64), inp["p"]
            ).tolist()
            for g, e in zip(got, expected["logits"]):
                _assert_vector_close(g, e, tol)
        elif kind == "sample_index":
            got = sample_index(
                torch.tensor(inp["probs"], dtype=torch.float64), inp["u"]
            )
            assert type(got) is int
            assert got == expected["index"]
        elif kind == "sample":
            cfg = SamplingConfig(
                temperature=inp["temperature"], top_k=inp["top_k"],
                top_p=inp["top_p"], seed=inp["seed"],
            )
            got = sample(
                torch.tensor(inp["logits"], dtype=torch.float64),
                cfg, Mulberry32(inp["seed"]),
            )
            assert type(got) is int
            assert got == expected["index"]
        else:
            raise AssertionError(f"모르는 case 종류: {kind!r}")


def test_sampling_matches_hf_warpers():
    # 같은 로짓에 온도 → top_k → top_p를 차례로 적용한 결과가
    # HF TemperatureLogitsWarper·TopKLogitsWarper·TopPLogitsWarper를
    # 차례로 적용한 결과와 같다. HF 쪽은 top_k를 명시한다(3.5절, U-8).
    from transformers.generation.logits_process import (
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    g = torch.Generator().manual_seed(3)
    logits = torch.randn(32, generator=g, dtype=torch.float64)
    temperature, top_k, top_p = 0.7, 5, 0.85
    # HF warper는 (배치, 어휘) 2D 입력을 받으므로 한 행으로 감싼다.
    batched = logits.unsqueeze(0)
    hf = TemperatureLogitsWarper(temperature=temperature)(None, batched)[0]
    hf = TopKLogitsWarper(top_k=top_k)(None, hf.unsqueeze(0))[0]
    hf = TopPLogitsWarper(top_p=top_p)(None, hf.unsqueeze(0))[0]
    ours = top_p_filter(top_k_filter(apply_temperature(logits, temperature), top_k), top_p)
    hf_finite = torch.isfinite(hf)
    ours_finite = torch.isfinite(ours)
    assert torch.equal(hf_finite, ours_finite)  # 남는 토큰 집합
    hf_probs = torch.softmax(hf[hf_finite], dim=0)
    ours_probs = torch.softmax(ours[ours_finite], dim=0)
    assert torch.allclose(hf_probs, ours_probs, rtol=0, atol=1e-12)  # 확률