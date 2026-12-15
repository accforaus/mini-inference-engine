"""Roofline 모델의 기준 구현: 작업 강도, 도달 가능 성능, 능선점."""

import math


def _check_int(name: str, value: object, minimum: int) -> int:
    # bool은 int의 하위형이라 따로 막는다.
    if type(value) is not int:
        raise TypeError(f"{name}는 int여야 한다: {value!r}")
    if value < minimum:
        raise ValueError(f"{name}는 {minimum} 이상이어야 한다: {value}")
    return value


def _check_number(name: str, value: object, *, minimum: float, exclusive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name}는 숫자여야 한다: {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name}는 유한한 숫자여야 한다: {value!r}")
    if value < minimum or (exclusive and value == minimum):
        relation = f"{minimum}보다 커야 한다" if exclusive else f"{minimum} 이상이어야 한다"
        raise ValueError(f"{name}는 {relation}: {value}")
    return float(value)


def operational_intensity(flops: int, bytes_: int) -> float:
    """작업 강도: 주 메모리와 오가는 바이트 수 대비 수행한 부동소수점 연산 수(FLOP/byte).

    flops는 수행한 부동소수점 연산 수, bytes_는 주 메모리와 계산 단위 사이에서
    움직인 바이트 수다. bytes_가 0이면 주 메모리와 오가는 것이 없으므로 오류다.
    """
    _check_int("flops", flops, 0)
    _check_int("bytes_", bytes_, 1)
    return flops / bytes_


def attainable_flops(intensity: float, peak_flops: float, bandwidth: float) -> float:
    """도달 가능 성능: min(π, βI). π는 peak_flops, β는 bandwidth, I는 작업 강도."""
    intensity = _check_number("intensity", intensity, minimum=0.0, exclusive=False)
    peak_flops = _check_number("peak_flops", peak_flops, minimum=0.0, exclusive=False)
    bandwidth = _check_number("bandwidth", bandwidth, minimum=0.0, exclusive=True)
    return min(peak_flops, bandwidth * intensity)


def ridge_point(peak_flops: float, bandwidth: float) -> float:
    """능선점: π/β. 계산 제한과 메모리 제한 성능이 같아지는 작업 강도."""
    peak_flops = _check_number("peak_flops", peak_flops, minimum=0.0, exclusive=False)
    bandwidth = _check_number("bandwidth", bandwidth, minimum=0.0, exclusive=True)
    return peak_flops / bandwidth