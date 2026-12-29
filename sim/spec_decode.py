"""ch11 투기적 디코딩 시뮬레이터: 기대 토큰 수, 속도 향상, 수용 시뮬레이션.

수식은 Leviathan et al. 2022를 따른다.
- expected_tokens_per_step: 검증 한 번당 기대 생성 토큰 수 (1-α^(γ+1))/(1-α).
  α=1에서는 0/0이므로 극한값 γ+1을 쓴다. α=0이면 1이다.
  가정: 위치별 수용이 i.i.d.(논문 3.1절 식 (1)).
- speedup_estimate: 속도 향상 (1-α^(γ+1))/((1-α)(γc+1)). c는 초안 모델 1회
  실행 시간 / 대상 모델 1회 실행 시간(논문 3.3절 Theorem 3.8).
  가정: γ개 검증을 병렬로 돌려도 벽시계 시간이 늘지 않고, 생성이 충분히 길다.
- simulate_acceptance: 위 가정을 몬테카를로로 풀어 라운드당 평균 토큰 수를 낸다.
  검증 벡터(vectors/spec_decode.json)의 생성기에서도 쓴다.
"""

from fractions import Fraction
from sim.prng import Mulberry32

__all__ = [
    "expected_tokens_per_step", "expected_tokens_per_step_positions",
    "speedup_estimate", "simulate_acceptance",
]


def _check_alpha(alpha: float) -> None:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"수용률 α는 0 이상 1 이하이어야 하다: {alpha}")


def expected_tokens_per_step(alpha: float, gamma: int) -> float:
    """검증 한 번당 기대 생성 토큰 수 (1-α^(γ+1))/(1-α).

    α=1(0/0)의 극한값은 γ+1(모두 수용 + bonus), α=0은 1이다.
    γ=0이면 추측이 없어 어떤 α에서든 1이다.
    """
    _check_alpha(alpha)
    if gamma < 0:
        raise ValueError(f"추측 길이 γ는 0 이상이어야 하다: {gamma}")
    if alpha == 1.0:
        return float(gamma + 1)
    if alpha == 0.0:
        return 1.0
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def expected_tokens_per_step_positions(
    reviewed: list[int], accepted: list[int], gamma: int,
) -> float:
    """위치별 심사·수용 카운트로 누적곱 예측을 계산한다.

    위치 j의 조건부 확률은 accepted[j]/reviewed[j]다. 심사한 라운드가
    없으면 그 위치 이후의 누적곱은 0이므로, 정의할 수 없는 p_j를 0으로
    대체하지 않고 곱 자체를 0으로 만든다. 잘리지 않은 라운드의 카운트를
    넣으면 1 + sum(누적곱)이 그 라운드들의 평균 생성 토큰 수와 같다.
    """
    if gamma < 0:
        raise ValueError(f"추측 길이 γ는 0 이상이어야 하다: {gamma}")
    if len(reviewed) < gamma or len(accepted) < gamma:
        raise ValueError("위치별 카운트가 γ보다 짧다")
    if gamma == 0:
        return 1.0
    if reviewed[0] == 0:
        raise ValueError("첫 위치의 심사가 없는 카운트는 예측할 수 없다")
    total = Fraction(1, 1)
    product = Fraction(1, 1)
    for position in range(gamma):
        reviewed_count = reviewed[position]
        accepted_count = accepted[position]
        if (
            type(reviewed_count) is not int or type(accepted_count) is not int
            or reviewed_count < 0 or accepted_count < 0
            or accepted_count > reviewed_count
        ):
            raise ValueError(f"위치 {position}의 카운트가 유효하지 않다")
        if reviewed_count == 0:
            if any(reviewed[position + 1:gamma]):
                raise ValueError("심사가 없는 위치 뒤에 심사가 있는 카운트다")
            product = Fraction(0, 1)
        else:
            product *= Fraction(accepted_count, reviewed_count)
        total += product
    return float(total)


def speedup_estimate(alpha: float, gamma: int, c: float) -> float:
    """속도 향상 (1-α^(γ+1))/((1-α)(γc+1)).

    c는 초안 모델 1회 실행 시간 / 대상 모델 1회 실행 시간이다.
    분모는 라운드 한 번의 비용(초안 γ단계 + 검증 1단계)이고,
    분자는 라운드 한 번이 기대대로 내는 토큰 수다.
    """
    if c <= 0:
        raise ValueError(f"비용 비 c는 0보다 커야 하다: {c}")
    return expected_tokens_per_step(alpha, gamma) / (gamma * c + 1.0)


def simulate_acceptance(seed: int, alpha: float, gamma: int, rounds: int = 10000) -> float:
    """i.i.d. 수용률 α로 라운드를 시뮬레이션해 라운드당 평균 토큰 수를 돌려준다.

    각 위치는 확률 α로 수용된다. 첫 거절에서 라운드는 i+1개(수용 i개 +
    replacement)를 내고, 전부 수용이면 γ+1개(제안 γ개 + bonus)를 낸다.
    rounds는 1 이상이어야 하다. 난수는 sim.prng.Mulberry32(seed)에서 나온다.
    """
    _check_alpha(alpha)
    if gamma < 0:
        raise ValueError(f"추측 길이 γ는 0 이상이어야 하다: {gamma}")
    if rounds < 1:
        raise ValueError(f"rounds는 1 이상이어야 하다: {rounds}")
    rng = Mulberry32(seed)
    total = 0
    for _ in range(rounds):
        emitted = 0
        rejected = False
        for _ in range(gamma):
            if rng.next_float() < alpha:
                emitted += 1
            else:
                emitted += 1  # replacement
                rejected = True
                break
        if not rejected:
            emitted += 1      # bonus
        total += emitted
    return total / rounds