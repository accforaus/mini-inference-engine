"""KV 캐시 바이트 수의 기준 구현: 2 * L * H_kv * D * S * B * bytes(dtype)."""

from fractions import Fraction

# 브라우저 계산기(JavaScript number)가 정확히 표현하는 최대 정수. 두 구현의 정의역을 맞춘다.
MAX_SAFE_INTEGER = 2**53 - 1

# int4는 원소당 0.5바이트라서 Fraction으로 정확히 계산한다.
DTYPE_BYTES: dict[str, Fraction] = {
    "fp32": Fraction(4),
    "bf16": Fraction(2),
    "fp16": Fraction(2),
    "fp8": Fraction(1),
    "int8": Fraction(1),
    "int4": Fraction(1, 2),
}


def _check_int(name: str, value: object, minimum: int) -> int:
    # bool은 int의 하위형이라 따로 막는다.
    if type(value) is not int:
        raise TypeError(f"{name}는 int여야 한다: {value!r}")
    if value < minimum:
        raise ValueError(f"{name}는 {minimum} 이상이어야 한다: {value}")
    return value


def _check(layers, kv_heads, head_dim, seq, batch, dtype) -> Fraction:
    _check_int("layers", layers, 1)
    _check_int("kv_heads", kv_heads, 1)
    _check_int("head_dim", head_dim, 1)
    _check_int("seq", seq, 0)  # 빈 캐시(0토큰)는 유효한 경계값이다.
    _check_int("batch", batch, 1)
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"알 수 없는 dtype: {dtype!r} (허용: {', '.join(DTYPE_BYTES)})")
    return DTYPE_BYTES[dtype]


def _exact(name: str, value: Fraction, *, allow_half: bool = False) -> int | float:
    if value > MAX_SAFE_INTEGER:
        raise ValueError(f"{name}가 2^53-1을 넘는다: {int(value)}")
    if value.denominator == 1:
        return int(value)
    # int4에서 K, V가 0.5바이트 단위가 될 수 있다. float64로 정확할 때만 허용한다(2^52 미만).
    if allow_half and value.denominator == 2 and float(value) == value:
        return float(value)
    raise ValueError(f"{name}가 정수가 아니다: {value}")


def kv_bytes(*, layers: int, kv_heads: int, head_dim: int, seq: int, batch: int, dtype: str) -> int:
    per_elem = _check(layers, kv_heads, head_dim, seq, batch, dtype)
    total = 2 * layers * kv_heads * head_dim * seq * batch * per_elem
    return _exact("바이트 수", total)


def kv_breakdown(*, layers: int, kv_heads: int, head_dim: int, seq: int, batch: int, dtype: str) -> dict:
    """전체와 K/V, 토큰당(한 시퀀스, 전 레이어), 레이어당(전 토큰, 전 배치) 바이트."""
    # 2^53-1 검사는 필드마다 한다. 그래서 seq=0이면 kv_bytes는 0을 돌려주지만,
    # per_token_bytes가 상한을 넘는 입력은 여기서 거부된다(정의역이 kv_bytes보다 좁다).
    per_elem = _check(layers, kv_heads, head_dim, seq, batch, dtype)
    total = 2 * layers * kv_heads * head_dim * seq * batch * per_elem
    return {
        "bytes": _exact("bytes", total),
        "k_bytes": _exact("k_bytes", total / 2, allow_half=True),
        "v_bytes": _exact("v_bytes", total / 2, allow_half=True),
        "per_token_bytes": _exact("per_token_bytes", 2 * layers * kv_heads * head_dim * per_elem),
        "per_layer_bytes": _exact("per_layer_bytes", 2 * kv_heads * head_dim * seq * batch * per_elem),
    }


def kv_bytes_per_token(*, layers: int, kv_heads: int, head_dim: int, dtype: str) -> int | float:
    """토큰 1개(한 시퀀스, 전 레이어)의 K+V 바이트. 2*L*H_kv*d*bytes. 배치는 곱하지 않는다."""
    per_elem = _check(layers, kv_heads, head_dim, 1, 1, dtype)
    return _exact("토큰당 바이트 수", 2 * layers * kv_heads * head_dim * per_elem)


def max_context_for_budget(*, layers: int, kv_heads: int, head_dim: int, batch: int, dtype: str,
                           budget_bytes: int, weight_bytes: int) -> int:
    """예산에서 가중치 바이트를 뺀 뒤 토큰당(전 배치) 바이트로 나눈 몫.

    floor((budget - weight) / (per_token * batch))이고, 가중치가 예산보다 크거나 같으면 0이다.
    활성값·오버헤드는 무시한다(설계 기준).
    """
    _check_int("budget_bytes", budget_bytes, 0)
    _check_int("weight_bytes", weight_bytes, 0)
    per_elem = _check(layers, kv_heads, head_dim, 1, batch, dtype)
    available = budget_bytes - weight_bytes
    if available <= 0:
        return 0
    per_token_batch = Fraction(2) * layers * kv_heads * head_dim * per_elem * batch
    return available // per_token_batch
