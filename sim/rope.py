"""ch15 RoPE 시뮬레이터. mie 계산과 같은 입력을 독립적으로 계산한다."""

import math

__all__ = ["interpolate_positions", "position_scale", "rope_angles", "rope_wavelengths", "scaled_frequencies"]


def rope_angles(head_dim: int, theta: float = 10000.0) -> list[float]:
    if type(head_dim) is not int or head_dim < 1 or head_dim % 2:
        raise ValueError(f"head_dim은 양의 짝수여야 한다: {head_dim!r}")
    if not math.isfinite(theta) or theta <= 0:
        raise ValueError(f"theta는 양의 유한수여야 한다: {theta!r}")
    return [theta ** (-2.0 * i / head_dim) for i in range(head_dim // 2)]


def rope_wavelengths(head_dim: int, theta: float = 10000.0) -> list[float]:
    return [2.0 * math.pi / angle for angle in rope_angles(head_dim, theta)]


def position_scale(method: str, original_context: int, current_length: int) -> float:
    if original_context < 1 or current_length < 1:
        raise ValueError("original_context와 current_length는 1 이상이어야 한다")
    if method == "none" or current_length <= original_context:
        return 1.0
    if method == "linear":
        return original_context / current_length
    if method == "yarn":
        # 전체 YaRN이 아니라 개관용 스케일이다.
        return math.sqrt(original_context / current_length)
    raise ValueError(f"알 수 없는 rope scaling이다: {method!r}")


def scaled_frequencies(
    frequencies: list[float], method: str, *, original_context: int, current_length: int
) -> list[float]:
    scale = position_scale(method, original_context, current_length)
    return [frequency * scale for frequency in frequencies]


def interpolate_positions(
    positions: list[int], method: str, *, original_context: int, current_length: int
) -> list[float] | list[int]:
    scale = position_scale(method, original_context, current_length)
    if method == "none":
        return list(positions)
    return [position * scale for position in positions]
