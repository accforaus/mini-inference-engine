"""ch11 분포 보존 시험: 수용-거절 결과 분포 = 대상 분포 p(시드 고정 카이제곱).

Leviathan et al. 2022의 규칙: 초안 토큰 d를 min(1, p(d)/q(d)) 확률로 수용하고,
거절하면 norm(max(0, p-q))에서 다시 뽑는다. 규칙이 옳으면 최종 출력 토큰의
분포는 p와 같다. 가상 분포(어휘 4개)에서 큰 수로 뽑아 카이제곱 검정을 한다.
ch01의 test_sample_distribution_chi_square과 같은 관례다: 시드를 고정해
시험 결과는 결정적이고, 카이제곱 통계량은 임계값보다 작아야 한다.

이 파일의 test_spec_output_matches_target_distribution은
ch11-distribution-test-cpu 레코드의 진입점이다(-s로 chi2·p_value JSON 줄을 낸다).
"""

import json
import math

import pytest
import torch

from mie.sampling import sample_index
from mie.spec.verify import accept_reject, point_mass, residual_distribution
from sim.prng import Mulberry32

# 대상 분포 p와 초안 제안 분포 q. 둘이 다르므로 수용-거절이 실제로 일어난다.
P = torch.tensor([0.1, 0.2, 0.3, 0.4])
Q = torch.tensor([0.4, 0.3, 0.2, 0.1])

SEED = 20261219
N = 20000
DF = 3
# 카이제곱 자유도 3의 상방 0.001 임계값(ch01 시험과 같은 관례).
CHI2_CRITICAL_001 = 16.266


def _chi2_sf(x: float, df: int) -> float:
    """카이제곱 생존함수 P(X > x). 이 시험은 df=3만 쓴다.

    df=3은 Q(3/2, x/2) = erfc(√(x/2)) + 2√(x/2)·e^(-x/2)/√π 로 닫힌 형태가 있다.
    """
    assert df == 3, "이 도우는 df=3만 받는다"
    z = x / 2
    return math.erfc(math.sqrt(z)) + 2 * math.sqrt(z) * math.exp(-z) / math.sqrt(math.pi)


def test_spec_output_matches_target_distribution():
    # 초안 토큰을 q에서 뽑고 수용-거절을 거쳐 나온 토큰의 빈도 분포는 p와 구별되지 않는다.
    rng = Mulberry32(SEED)
    counts = [0, 0, 0, 0]
    for _ in range(N):
        d = sample_index(Q, rng.next_float())
        accepted, replacement = accept_reject([P], [Q], [d], rng)
        token = accepted[0] if accepted else replacement
        counts[token] += 1
    probs = P.tolist()
    chi2 = sum((o - N * p) ** 2 / (N * p) for o, p in zip(counts, probs))
    p_value = _chi2_sf(chi2, DF)
    print(json.dumps({"chi2": chi2, "p_value": p_value, "df": DF, "n": N, "counts": counts}))
    assert chi2 < CHI2_CRITICAL_001
    assert p_value > 0.001


def test_identical_distributions_always_accept():
    # p == q이면 수용 확률이 항상 1이다. 거절이면 버그다.
    rng = Mulberry32(SEED)
    for d in range(4):
        accepted, replacement = accept_reject([P], [P], [d], rng)
        assert accepted == [d]
        assert replacement is None


def test_zero_q_mass_is_rejected():
    # q(d) = 0인 토큰은 초안이 제안할 수 없지만, 들어오면 0으로 나누는 대신 거절로 막는다.
    p = torch.tensor([0.5, 0.5, 0.0, 0.0])
    q = torch.tensor([1.0, 0.0, 0.0, 0.0])
    rng = Mulberry32(SEED)
    accepted, replacement = accept_reject([p], [q], [1], rng)
    assert accepted == []
    # 잔여 분포 norm(max(0, p-q)): p > q인 원소는 index 1뿐 → replacement은 1뿐이다.
    assert replacement == 1


def test_empty_draft_tokens():
    rng = Mulberry32(SEED)
    assert accept_reject([P], [Q], [], rng) == ([], None)


def test_accept_reject_returns_prefix_and_single_replacement():
    # 두 위치: 첫 번째는 확정 수용되는 구성(p == q), 두 번째는 확실히 거절되는 구성.
    p0 = torch.tensor([1.0, 0.0])
    q0 = torch.tensor([1.0, 0.0])
    p1 = torch.tensor([0.0, 1.0])
    q1 = torch.tensor([1.0, 0.0])
    rng = Mulberry32(SEED)
    accepted, replacement = accept_reject([p0, p1], [q0, q1], [0, 0], rng)
    assert accepted == [0]
    assert replacement == 1


def test_shape_and_range_validation():
    rng = Mulberry32(SEED)
    p = torch.tensor([0.5, 0.5])
    q = torch.tensor([0.5, 0.5])
    with pytest.raises(ValueError):
        accept_reject([p], [q, q], [0, 0], rng)          # 행 개수 불일치
    with pytest.raises(ValueError):
        accept_reject([p, p], [q], [0, 0], rng)
    with pytest.raises(ValueError):
        accept_reject([torch.tensor([0.5, 0.5, 0.0])], [q], [0], rng)  # 차원 불일치
    with pytest.raises(ValueError):
        accept_reject([torch.tensor([0.5, 0.6])], [q], [0], rng)       # 합 1이 아님
    with pytest.raises(ValueError):
        accept_reject([p], [torch.tensor([0.5, -0.5])], [0], rng)      # 음수 확률


def test_greedy_point_masses():
    # greedy는 점 질량 분포로 같은 규칙을 탄다: 초안 토큰 == 대상 argmax면 수용.
    rng = Mulberry32(SEED)
    target = torch.tensor([0.0, 0.0, 1.0, 0.0])  # argmax = 2
    draft_same = torch.tensor([0.0, 0.0, 1.0, 0.0])
    draft_other = torch.tensor([0.0, 1.0, 0.0, 0.0])
    accepted, replacement = accept_reject([target], [draft_same], [2], rng)
    assert accepted == [2] and replacement is None
    accepted, replacement = accept_reject([target], [draft_other], [1], rng)
    assert accepted == [] and replacement == 2


def test_draft_probabilities_temperature_scaling():
    # 로짓 [0, 2]: 온도가 낮을수록 날카롭고, 높을수록 평평해진다.
    # 온도 0은 argmax의 점 질량이다. 이 시험은 온도 나눗셈의 부호와
    # greedy 경로의 상수화를 잡는다(온도 1에서는 /와 *가 같은 값이라 못 잡는다).
    from mie.spec.draft import draft_probabilities

    logits = torch.tensor([0.0, 2.0])
    sharp = draft_probabilities(logits, 0.5)
    flat = draft_probabilities(logits, 2.0)
    assert 0.5 < float(flat[1]) < float(sharp[1]) < 1.0
    assert torch.equal(draft_probabilities(logits, 0.0), point_mass(1, 2))
    with pytest.raises(ValueError):
        draft_probabilities(logits, -1.0)


def test_float32_softmax_drift_is_tolerated():
    # 실제 모델(fp32, 어휘 약 5만)의 softmax는 합이 1에서 ~1e-5 규모로 흔들린다
    # (관측값 1.0000088, SmolLM2 fp32). 합 검사는 float32 반올림 드리프트를
    # 허용하고, 정규화를 잊은 구조적 오용만 잡아야 한다.
    # p == q(수용 확률 1)라 시험 결과가 rng와 무관하게 결정적이다.
    rng = Mulberry32(SEED)
    p_high = q_high = torch.tensor([0.4000088, 0.3, 0.2, 0.1])  # 합 1.0000088
    p_low = q_low = torch.tensor([0.39999, 0.3, 0.2, 0.1])       # 합 0.99999
    accepted, _ = accept_reject([p_high], [q_high], [0], rng)    # 드리프트만으로 예외가 나면 실패
    assert accepted == [0]
    accepted, _ = accept_reject([p_low], [q_low], [0], rng)
    assert accepted == [0]
    # 잔여 분포 경로도 같은 관대함을 받는다(p > q인 원소가 있는 구성).
    q = torch.tensor([0.4, 0.3, 0.2, 0.1])
    r = residual_distribution(p_high, q)
    assert r.shape == q.shape


def test_residual_distribution_sums_to_one():
    r = residual_distribution(P, Q)
    # float32 나눗셈의 반올림 오차(1e-7 규모)를 둔다: 합과 정규화는 float32로 끝난다.
    assert float(r.sum()) == pytest.approx(1.0, rel=1e-6)
    assert torch.all(r >= 0)
    # max(0, p-q): p > q인 원소만 남는다.
    want = torch.clamp(P - Q, min=0.0)
    assert torch.allclose(r, want / want.sum(), atol=1e-6)


def test_residual_distribution_empty_raises():
    # p == q이면 max(0, p-q)가 전부 0이라 잔여 분포가 비어 있다.
    # reachable 상태에서는 거절이 없으므로(수용 확률 1) 이 호출은 버그를 잡는 방벽이다.
    p = torch.tensor([0.2, 0.3, 0.5])
    with pytest.raises(ValueError):
        residual_distribution(p, p.clone())