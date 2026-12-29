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


def _check_group_and_compute(group_size: int, compute_dtype: str) -> Fraction:
    _check_int("group_size", group_size, 1)
    if compute_dtype not in ("fp32", "bf16", "fp16"):
        raise ValueError(f"compute_dtype은 fp32·bf16·fp16 중 하나여야 한다: {compute_dtype!r}")
    return DTYPE_BYTES[compute_dtype]


def _int8_parts(*, layers: int, kv_heads: int, head_dim: int, seq: int, batch: int,
                group_size: int, compute_bytes: Fraction) -> dict[str, Fraction]:
    """완성된 K 묶음과 불완전한 K 잔여 버퍼를 따로 센다."""
    base = layers * kv_heads * head_dim * batch
    groups = seq // group_size
    residual = seq % group_size
    k_code = base * groups * group_size
    k_scale = layers * kv_heads * batch * groups * head_dim * 4
    k_residual = base * residual * compute_bytes
    v_code = base * seq
    v_scale = layers * kv_heads * batch * seq * 4
    return {
        "k_code_bytes": k_code,
        "k_scale_bytes": k_scale,
        "k_residual_bytes": k_residual,
        "v_code_bytes": v_code,
        "v_scale_bytes": v_scale,
        "bytes": k_code + k_scale + k_residual + v_code + v_scale,
    }


def kv_bytes(*, layers: int, kv_heads: int, head_dim: int, seq: int, batch: int, dtype: str,
             group_size: int = 32, compute_dtype: str = "fp32") -> int:
    per_elem = _check(layers, kv_heads, head_dim, seq, batch, dtype)
    if dtype != "int8":
        total = 2 * layers * kv_heads * head_dim * seq * batch * per_elem
        return _exact("바이트 수", total)
    compute_bytes = _check_group_and_compute(group_size, compute_dtype)
    parts = _int8_parts(
        layers=layers, kv_heads=kv_heads, head_dim=head_dim, seq=seq, batch=batch,
        group_size=group_size, compute_bytes=compute_bytes,
    )
    return _exact("바이트 수", parts["bytes"])


def kv_breakdown(*, layers: int, kv_heads: int, head_dim: int, seq: int, batch: int, dtype: str,
                 group_size: int = 32, compute_dtype: str = "fp32") -> dict:
    """전체와 K/V를 센다. int8은 코드·스케일·잔여 버퍼를 따로 센다.

    int8의 per_token_bytes와 per_layer_bytes는 길이에 따라 달라지는 저장량을
    한 값으로 표현할 수 없으므로, 기존 호환을 위해 원소당 1바이트 기준값을 그대로
    둔다. 실제 합계는 bytes와 세부 열을 사용한다.
    """
    per_elem = _check(layers, kv_heads, head_dim, seq, batch, dtype)
    if dtype != "int8":
        total = 2 * layers * kv_heads * head_dim * seq * batch * per_elem
        return {
            "bytes": _exact("bytes", total),
            "k_bytes": _exact("k_bytes", total / 2, allow_half=True),
            "v_bytes": _exact("v_bytes", total / 2, allow_half=True),
            "per_token_bytes": _exact("per_token_bytes", 2 * layers * kv_heads * head_dim * per_elem),
            "per_layer_bytes": _exact("per_layer_bytes", 2 * kv_heads * head_dim * seq * batch * per_elem),
        }
    compute_bytes = _check_group_and_compute(group_size, compute_dtype)
    parts = _int8_parts(
        layers=layers, kv_heads=kv_heads, head_dim=head_dim, seq=seq, batch=batch,
        group_size=group_size, compute_bytes=compute_bytes,
    )
    base = layers * kv_heads * head_dim * batch
    naive_total = 2 * base * seq * per_elem
    naive_per_token = 2 * layers * kv_heads * head_dim * per_elem
    naive_per_layer = 2 * kv_heads * head_dim * seq * batch * per_elem
    bf16_bytes = 2 * base * seq * DTYPE_BYTES["bf16"]
    result = {
        "bytes": _exact("bytes", parts["bytes"]),
        "k_bytes": _exact("k_bytes", parts["k_code_bytes"] + parts["k_scale_bytes"] + parts["k_residual_bytes"]),
        "v_bytes": _exact("v_bytes", parts["v_code_bytes"] + parts["v_scale_bytes"]),
        "per_token_bytes": _exact("per_token_bytes", naive_per_token),
        "per_layer_bytes": _exact("per_layer_bytes", naive_per_layer),
        "bf16_bytes": _exact("bf16_bytes", bf16_bytes),
        "per_element_bytes": _exact("per_element_bytes", naive_total),
    }
    for name in ("k_code_bytes", "k_scale_bytes", "k_residual_bytes", "v_code_bytes", "v_scale_bytes"):
        result[name] = _exact(name, parts[name])
    return result


def kv_bytes_per_token(*, layers: int, kv_heads: int, head_dim: int, dtype: str,
                       group_size: int = 32, compute_dtype: str = "fp32") -> int | float:
    """원소당 기준의 토큰당 바이트를 낸다.

    int8은 묶음 수와 잔여 길이에 따라 실제 바이트가 달라지므로 이 값은 비교용
    원소당 1바이트 기준값이다. 실제 길이별 값은 kv_bytes와 kv_breakdown을 쓴다.
    """
    per_elem = _check(layers, kv_heads, head_dim, 1, 1, dtype)
    if dtype == "int8":
        _check_group_and_compute(group_size, compute_dtype)
    return _exact("토큰당 바이트 수", 2 * layers * kv_heads * head_dim * per_elem)


def max_context_for_budget(*, layers: int, kv_heads: int, head_dim: int, batch: int, dtype: str,
                           budget_bytes: int, weight_bytes: int, group_size: int = 32,
                           compute_dtype: str = "fp32") -> int:
    """1부터 S까지 모든 길이가 예산에 들어가는 가장 큰 S를 낸다.

    양자화하지 않는 dtype은 기존 닫힌 식을 쓴다. int8은 스케일과 잔여 버퍼 때문에
    길이별 바이트가 단조 증가하지 않으므로, 앞 길이에서 한 번이라도 예산을 넘으면
    그 이후의 길이를 상한으로 받지 않는다.
    """
    _check_int("budget_bytes", budget_bytes, 0)
    _check_int("weight_bytes", weight_bytes, 0)
    per_elem = _check(layers, kv_heads, head_dim, 1, batch, dtype)
    available = budget_bytes - weight_bytes
    if dtype != "int8":
        if available <= 0:
            return 0
        per_token_batch = Fraction(2) * layers * kv_heads * head_dim * per_elem * batch
        return available // per_token_batch
    compute_bytes = _check_group_and_compute(group_size, compute_dtype)
    if available <= 0:
        return 0
    # 모든 int8 저장 형식은 코드만으로도 이 값보다 크거나 같다.
    naive_per_token_batch = Fraction(2) * layers * kv_heads * head_dim * per_elem * batch
    upper = available // naive_per_token_batch
    if upper <= 0:
        return 0

    def fits(seq: int) -> bool:
        return kv_bytes(
            layers=layers, kv_heads=kv_heads, head_dim=head_dim, seq=seq,
            batch=batch, dtype=dtype, group_size=group_size, compute_dtype=compute_dtype,
        ) <= available

    def prefix_fits(seq: int) -> bool:
        # 같은 묶음 안에서는 잔여 길이가 커질수록 바이트가 증가한다. 따라서
        # 앞 묶음의 마지막 길이와 현재 길이만 확인하면 1부터 seq까지 모두 맞는지 알 수 있다.
        group, _residual = divmod(seq, group_size)
        if group and not fits(group * group_size - 1):
            return False
        return fits(seq)

    # prefix_fits는 찾지 못한 길이가 한번 나타나면 그 뒤로 다시 True가 되지 않는다.
    low = 0
    high = upper
    while low < high:
        middle = (low + high + 1) // 2
        if prefix_fits(middle):
            low = middle
        else:
            high = middle - 1
    return int(low)
