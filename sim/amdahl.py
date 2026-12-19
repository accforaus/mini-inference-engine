"""Multi-stage Amdahl calculations for the ch12 record and simulator.

For stage fractions ``f_i`` and finite stage speedups ``s_i``, the predicted
speedup is ``1 / ((1 - sum(f_i)) + sum(f_i / s_i))``.  The limit is the
same expression when every selected stage speedup tends to infinity.

Multiplying two techniques' speedups when they affect the same stage is only
an optimistic estimate under the assumption that their gains are independent.
The ch12 record therefore uses the measured combined stage speedup by default;
this module does not silently multiply same-stage techniques.
"""

import math
from numbers import Real

__all__ = ["amdahl_speedup", "amdahl_limit", "combine_stage_speedups"]


def _number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name}는 유한한 숫자여야 한다: {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name}는 유한한 숫자여야 한다: {value!r}")
    return result


def _validated_fractions(fractions) -> tuple[list[float], float]:
    try:
        values = list(fractions)
    except TypeError as exc:
        raise TypeError("단계 비율은 반복 가능한 값이어야 한다") from exc
    result = []
    for index, value in enumerate(values):
        number = _number(value, f"f[{index}]")
        if not 0.0 <= number <= 1.0:
            raise ValueError(f"f[{index}]는 0과 1 사이에 있어야 한다: {number!r}")
        result.append(number)
    total = math.fsum(result)
    if total > 1.0:
        raise ValueError(f"단계 비율의 합은 1 이하여야 한다: {total!r}")
    return result, total


def _validated_speedups(speedups, count: int) -> list[float]:
    try:
        values = list(speedups)
    except TypeError as exc:
        raise TypeError("단계 배율은 반복 가능한 값이어야 한다") from exc
    if len(values) != count:
        raise ValueError(
            f"단계 비율과 배율의 개수가 다르다: {count} != {len(values)}"
        )
    result = []
    for index, value in enumerate(values):
        number = _number(value, f"s[{index}]")
        if number <= 0.0:
            raise ValueError(f"s[{index}]는 양수여야 한다: {number!r}")
        result.append(number)
    return result


def amdahl_speedup(fractions, speedups) -> float:
    """Return the finite multi-stage Amdahl speedup.

    Empty inputs describe no accelerated stage and return ``1.0``.  Fractions
    must be in ``[0, 1]`` and their sum must not exceed one; speedups must be
    positive and finite.  A speedup below one is allowed for a regression, but
    the ch12 record selects only stages that improved beyond repeat variance.
    """
    fractions, total = _validated_fractions(fractions)
    speedups = _validated_speedups(speedups, len(fractions))
    if not fractions:
        return 1.0
    denominator = math.fsum(
        [1.0 - total]
        + [fraction / speedup for fraction, speedup in zip(fractions, speedups)]
    )
    return 1.0 / denominator


def amdahl_limit(fractions):
    """Return the infinite-stage-speedup limit, or ``None`` at full coverage."""
    _fractions, total = _validated_fractions(fractions)
    if total == 1.0:
        return None
    return 1.0 / (1.0 - total)


def combine_stage_speedups(stages, speedups=None) -> float:
    """Combine ``(fraction, speedup)`` pairs from distinct stages.

    The two-argument form is also accepted as ``(fractions, speedups)`` for
    callers that already keep the axes separate.  No same-stage multiplication
    is performed here; see the module documentation for the independence
    assumption required by that optional comparison line.
    """
    if speedups is not None:
        return amdahl_speedup(stages, speedups)
    try:
        pairs = list(stages)
    except TypeError as exc:
        raise TypeError("단계 쌍은 반복 가능한 값이어야 한다") from exc
    fractions = []
    stage_speedups = []
    for index, pair in enumerate(pairs):
        try:
            values = tuple(pair)
        except TypeError as exc:
            raise TypeError(f"stages[{index}]는 (fraction, speedup) 쌍이어야 한다") from exc
        if len(values) != 2:
            raise ValueError(f"stages[{index}]는 정확히 두 값이어야 한다")
        fractions.append(values[0])
        stage_speedups.append(values[1])
    return amdahl_speedup(fractions, stage_speedups)
