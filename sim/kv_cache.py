"""KV 캐시 바이트 수의 기준 구현: 2 * L * H_kv * D * S * B * bytes(dtype)."""

from fractions import Fraction

# int4는 원소당 0.5바이트라서 Fraction으로 정확히 계산한다.
DTYPE_BYTES: dict[str, Fraction] = {
    "fp32": Fraction(4),
    "bf16": Fraction(2),
    "fp16": Fraction(2),
    "fp8": Fraction(1),
    "int4": Fraction(1, 2),
}


def _check_int(name: str, value: object, minimum: int) -> int:
    # bool은 int의 하위형이라 따로 막는다.
    if type(value) is not int:
        raise TypeError(f"{name}는 int여야 한다: {value!r}")
    if value < minimum:
        raise ValueError(f"{name}는 {minimum} 이상이어야 한다: {value}")
    return value


def kv_bytes(*, layers: int, kv_heads: int, head_dim: int, seq: int, batch: int, dtype: str) -> int:
    _check_int("layers", layers, 1)
    _check_int("kv_heads", kv_heads, 1)
    _check_int("head_dim", head_dim, 1)
    _check_int("seq", seq, 0)  # 빈 캐시(0토큰)는 유효한 경계값이다.
    _check_int("batch", batch, 1)
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"알 수 없는 dtype: {dtype!r} (허용: {', '.join(DTYPE_BYTES)})")
    total = 2 * layers * kv_heads * head_dim * seq * batch * DTYPE_BYTES[dtype]
    if total.denominator != 1:
        raise ValueError(f"바이트 수가 정수가 아니다: {total}")
    return int(total)
