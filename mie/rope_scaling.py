"""RoPE 회전 각·파장과 ch15의 위치 스케일 계산."""

import math

__all__ = [
    "interpolate_positions",
    "position_scale",
    "rope_angles",
    "rope_wavelengths",
    "scaled_frequencies",
]


def _positive_int(name: str, value: int) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name}는 1 이상의 정수여야 한다: {value!r}")
    return value


def rope_angles(head_dim: int, theta: float = 10000.0) -> list[float]:
    """head_dim의 절반 개수에 대해 theta**(-2*i/head_dim)을 계산한다."""
    _positive_int("head_dim", head_dim)
    if head_dim % 2:
        raise ValueError(f"head_dim은 짝수여야 한다: {head_dim}")
    if not math.isfinite(theta) or theta <= 0:
        raise ValueError(f"theta는 양의 유한수여야 한다: {theta!r}")
    return [theta ** (-2.0 * i / head_dim) for i in range(head_dim // 2)]


def rope_wavelengths(head_dim: int, theta: float = 10000.0) -> list[float]:
    """각 각도의 회전 한 주기 2*pi/angle를 계산한다."""
    return [2.0 * math.pi / angle for angle in rope_angles(head_dim, theta)]


def position_scale(method: str, original_context: int, current_length: int) -> float:
    """위치 스케일을 반환한다.

    linear은 original_context/current_length이고, yarn은 개관 비교용으로
    이 선형 스케일의 제곱근을 쓴다. 전체 YaRN 알고리즘을 재현하지 않는다.
    학습 길이를 넘지 않는 위치는 어느 방식에서도 1.0을 쓴다.
    """
    _positive_int("original_context", original_context)
    _positive_int("current_length", current_length)
    if method == "none":
        return 1.0
    if method not in ("linear", "yarn"):
        raise ValueError(f"알 수 없는 rope scaling이다: {method!r}")
    if current_length <= original_context:
        return 1.0
    linear = original_context / current_length
    if method == "linear":
        return linear
    # 개관용 스케일이다. 전체 YaRN 알고리즘 재현이 아니다.
    return math.sqrt(linear)


def scaled_frequencies(
    frequencies: list[float], method: str, *, original_context: int, current_length: int
) -> list[float]:
    """각 주파수에 위치 스케일을 곱한다."""
    scale = position_scale(method, original_context, current_length)
    return [float(frequency) * scale for frequency in frequencies]


def interpolate_positions(
    positions: list[int], method: str, *, original_context: int, current_length: int
) -> list[float] | list[int]:
    """위치 인덱스에 위치 스케일을 적용한다."""
    scale = position_scale(method, original_context, current_length)
    if method == "none":
        return list(positions)
    return [position * scale for position in positions]
