"""ch11 기대 토큰 수·속도 향상 모델(sim/spec_decode.py).

수식은 Leviathan et al. 2022의 식이다.
- 검증 한 번당 기대 생성 토큰 수: (1-α^(γ+1))/(1-α). α=1이면 0/0이라 극한값 γ+1, α=0이면 1.
- 속도 향상: (1-α^(γ+1))/((1-α)(γc+1)). c는 초안 모델 1회 실행 시간 / 대상 모델 1회 실행 시간.

경계값(α=0, α=1 극한, γ=0)을 직접 고정하고, 몬테카를로 시뮬레이션과 대조한다.
"""

import pytest

from sim.spec_decode import expected_tokens_per_step, simulate_acceptance, speedup_estimate

SEED = 20261219


def test_alpha_zero_is_one():
    # α=0이면 초안 토큰은 하나도 수용되지 않는다. 매 검증마다 replacement 하나씩.
    assert expected_tokens_per_step(0.0, 4) == 1.0
    assert expected_tokens_per_step(0.0, 0) == 1.0


def test_alpha_one_limit_is_gamma_plus_one():
    # α=1에서는 식이 0/0이므로 극한값 γ+1을 쓴다(모든 초안 토큰 수용 + bonus).
    for gamma in (0, 1, 2, 4, 8):
        assert expected_tokens_per_step(1.0, gamma) == float(gamma + 1)


def test_gamma_zero_is_one():
    # γ=0이면 추측이 없다. 대상 모델이 한 토큰씩 낸다.
    assert expected_tokens_per_step(0.7, 0) == 1.0


def test_formula_matches_closed_form():
    for alpha in (0.1, 0.3, 0.5, 0.8, 0.99):
        for gamma in (1, 3, 7):
            got = expected_tokens_per_step(alpha, gamma)
            want = (1 - alpha ** (gamma + 1)) / (1 - alpha)
            assert got == pytest.approx(want, rel=1e-12)


def test_formula_is_monotone_in_alpha_and_gamma():
    # α가 크면, γ가 크면 기대 토큰 수가 커진다.
    for gamma in (1, 4):
        values = [expected_tokens_per_step(a, gamma) for a in (0.2, 0.5, 0.8)]
        assert values == sorted(values), values
    for alpha in (0.3, 0.8):
        values = [expected_tokens_per_step(alpha, g) for g in (0, 2, 8)]
        assert values == sorted(values), values


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        expected_tokens_per_step(1.2, 4)
    with pytest.raises(ValueError):
        expected_tokens_per_step(-0.1, 4)
    with pytest.raises(ValueError):
        expected_tokens_per_step(0.5, -1)


def test_speedup_formula_and_boundaries():
    # α=1, c=1: (γ+1)/(γ+1) = 1. 검증이 공짜가 아니면 이득은 1을 넘지 않는다.
    assert speedup_estimate(1.0, 4, 1.0) == pytest.approx(1.0)
    # α=0: 초안은 완전히 틀린다. 매 검증 1토큰, 비용 γc+1 = 3 → 1/3(기준선보다 느리다).
    assert speedup_estimate(0.0, 4, 0.5) == pytest.approx(1.0 / 3.0)
    got = speedup_estimate(0.8, 4, 0.1)
    want = (1 - 0.8 ** 5) / (0.2 * (4 * 0.1 + 1))
    assert got == pytest.approx(want, rel=1e-12)


def test_speedup_invalid_inputs_raise():
    with pytest.raises(ValueError):
        speedup_estimate(0.5, 4, 0.0)
    with pytest.raises(ValueError):
        speedup_estimate(0.5, 4, -1.0)
    with pytest.raises(ValueError):
        speedup_estimate(1.5, 4, 0.5)


def test_simulate_matches_formula():
    # 몬테카를로 대조: 위치별 수용이 i.i.d. α이면 라운드당 평균 토큰 수는 식과 가깝다.
    for alpha in (0.2, 0.5, 0.8):
        got = simulate_acceptance(SEED, alpha, 4, rounds=20000)
        want = expected_tokens_per_step(alpha, 4)
        assert abs(got - want) < 0.05, (alpha, got, want)


def test_simulate_boundaries():
    # α=0: 매 라운드 replacement 하나. α=1: 매 라운드 γ+1개.
    assert simulate_acceptance(SEED, 0.0, 4, rounds=100) == 1.0
    assert simulate_acceptance(SEED, 1.0, 4, rounds=100) == 5.0


def test_simulate_gamma_zero_is_one():
    assert simulate_acceptance(SEED, 0.7, 0, rounds=100) == 1.0


def test_simulate_invalid_inputs_raise():
    with pytest.raises(ValueError):
        simulate_acceptance(SEED, 1.2, 4)
    with pytest.raises(ValueError):
        simulate_acceptance(SEED, 0.5, -1)
    with pytest.raises(ValueError):
        simulate_acceptance(SEED, 0.5, 4, rounds=0)