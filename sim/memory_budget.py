"""GPU 메모리 예산 기준 구현: 가중치·KV·활성값·런타임 오버헤드와 상주 토큰·요청 수.

정수 결과만 낸다. util은 십진 문자열을 Fraction으로 읽어 부동소수점 오차 없이 내림한다.
"""

from fractions import Fraction

from sim.kv_cache import DTYPE_BYTES, MAX_SAFE_INTEGER
from sim.kv_cache import kv_bytes as _kv_bytes
from sim.kv_cache import kv_bytes_per_token as _kv_bytes_per_token
from sim.kv_cache import max_context_for_budget as _max_context_for_budget

__all__ = [
    "RUNTIME_OVERHEAD_BYTES",
    "kv_bytes_per_token",
    "max_concurrent_requests",
    "max_concurrent_requests_int8",
    "max_resident_tokens",
    "memory_breakdown",
    "quantization_plan_comparison",
    "weight_bytes",
]

# 런타임 오버헤드 가정값. CUDA 컨텍스트·할당기·프레임워크 작업 공간의 몫으로 512 MiB를 둔다.
RUNTIME_OVERHEAD_BYTES = 512 * 2**20


def _check_int(name: str, value: object, minimum: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{name}는 int여야 한다: {value!r}")
    if value < minimum:
        raise ValueError(f"{name}는 {minimum} 이상이어야 한다: {value}")
    return value


def _check_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name}는 bool이어야 한다: {value!r}")
    return value


def _util_fraction(util: object) -> Fraction:
    if isinstance(util, bool):
        raise ValueError(f"util은 0과 1 사이여야 한다: {util!r}")
    if isinstance(util, Fraction):
        u = util
    else:
        try:
            u = Fraction(str(util))
        except (ValueError, ZeroDivisionError) as e:
            raise ValueError(f"util을 수로 읽을 수 없다: {util!r}") from e
    if not (0 <= u <= 1):
        raise ValueError(f"util은 0과 1 사이여야 한다: {util!r}")
    return u


def weight_bytes(
    *,
    vocab_size: int,
    hidden_size: int,
    intermediate_size: int,
    num_hidden_layers: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    tie_word_embeddings: bool,
    qk_norm: bool,
    attention_bias: bool,
    dtype: str,
) -> int:
    """구성값으로 센 가중치 바이트. 묶인 임베딩은 한 번만 센다.

    레이어마다 q/k/v/o 투영(bias는 attention_bias), q_norm·k_norm(크기 head_dim,
    qk_norm이면), 레이어 norm 2개, MLP 3개. 그리고 임베딩, 최종 norm,
    묶이지 않았을 때의 LM head.
    """
    vocab_size = _check_int("vocab_size", vocab_size, 1)
    hidden_size = _check_int("hidden_size", hidden_size, 1)
    intermediate_size = _check_int("intermediate_size", intermediate_size, 1)
    num_hidden_layers = _check_int("num_hidden_layers", num_hidden_layers, 1)
    num_attention_heads = _check_int("num_attention_heads", num_attention_heads, 1)
    num_key_value_heads = _check_int("num_key_value_heads", num_key_value_heads, 1)
    head_dim = _check_int("head_dim", head_dim, 1)
    tie_word_embeddings = _check_bool("tie_word_embeddings", tie_word_embeddings)
    qk_norm = _check_bool("qk_norm", qk_norm)
    attention_bias = _check_bool("attention_bias", attention_bias)
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"알 수 없는 dtype: {dtype!r} (허용: {', '.join(DTYPE_BYTES)})")
    h = hidden_size
    v = vocab_size
    i = intermediate_size
    d = head_dim
    projection = h * num_attention_heads * d + 2 * h * num_key_value_heads * d + num_attention_heads * d * h
    bias = (num_attention_heads * d + 2 * num_key_value_heads * d + h) if attention_bias else 0
    qk_norm_elems = 2 * d if qk_norm else 0
    per_layer = projection + bias + qk_norm_elems + 2 * h + 3 * h * i
    elements = v * h + num_hidden_layers * per_layer + h
    if not tie_word_embeddings:
        elements += v * h
    total = Fraction(elements) * DTYPE_BYTES[dtype]
    if total > MAX_SAFE_INTEGER:
        raise ValueError(f"가중치 바이트가 2^53-1을 넘는다: {total}")
    if total.denominator != 1:
        raise ValueError(f"가중치 바이트가 정수가 아니다: {total}")
    return int(total)


def kv_bytes_per_token(*, layers: int, kv_heads: int, head_dim: int, dtype: str,
                       group_size: int = 32, compute_dtype: str = "fp32") -> int:
    return _kv_bytes_per_token(
        layers=layers, kv_heads=kv_heads, head_dim=head_dim, dtype=dtype,
        group_size=group_size, compute_dtype=compute_dtype,
    )


def max_resident_tokens(
    *,
    budget_bytes: int,
    util: float | int | Fraction,
    weight_bytes: int,
    activation_bytes: int,
    runtime_overhead_bytes: int,
    layers: int,
    kv_heads: int,
    head_dim: int,
    dtype: str,
    batch: int = 1,
    group_size: int = 32,
    compute_dtype: str = "fp32",
) -> int:
    """고정 비용을 뺀 예산에서 저장할 수 있는 최대 토큰 수를 낸다.

    int8은 묶음 수와 잔여 버퍼가 길이에 따라 달라지므로 실제 바이트 식으로 정수 탐색한다.
    """
    budget_bytes = _check_int("budget_bytes", budget_bytes, 0)
    weight_bytes = _check_int("weight_bytes", weight_bytes, 0)
    activation_bytes = _check_int("activation_bytes", activation_bytes, 0)
    runtime_overhead_bytes = _check_int("runtime_overhead_bytes", runtime_overhead_bytes, 0)
    batch = _check_int("batch", batch, 1)
    u = _util_fraction(util)
    per_token = kv_bytes_per_token(
        layers=layers, kv_heads=kv_heads, head_dim=head_dim, dtype=dtype,
        group_size=group_size, compute_dtype=compute_dtype,
    )
    usable = (u.numerator * budget_bytes) // u.denominator
    available = usable - weight_bytes - activation_bytes - runtime_overhead_bytes
    if available <= 0:
        return 0
    if dtype == "int8":
        tokens = _max_context_for_budget(
            layers=layers, kv_heads=kv_heads, head_dim=head_dim, batch=batch, dtype=dtype,
            budget_bytes=available, weight_bytes=0, group_size=group_size,
            compute_dtype=compute_dtype,
        )
    else:
        tokens = available // per_token
    if tokens > MAX_SAFE_INTEGER:
        raise ValueError(f"토큰 수가 2^53-1을 넘는다: {tokens}")
    return int(tokens)


def _reduction_fraction(name: str, value: object, *, allow_one: bool) -> Fraction:
    if isinstance(value, bool):
        raise ValueError(f"{name}은 0과 1 사이여야 한다: {value!r}")
    try:
        reduction = value if isinstance(value, Fraction) else Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"{name}을 수로 읽을 수 없다: {value!r}") from exc
    upper_ok = reduction <= 1 if allow_one else reduction < 1
    if reduction < 0 or not upper_ok:
        raise ValueError(f"{name}은 허용 범위를 벗어났다: {value!r}")
    return reduction


def _json_number(value: Fraction) -> int | float:
    if value.denominator == 1:
        return int(value)
    return float(value)


def quantization_plan_comparison(
    *,
    budget_bytes: int,
    util: float | int | Fraction,
    weight_bytes: int,
    activation_bytes: int,
    runtime_overhead_bytes: int,
    layers: int,
    kv_heads: int,
    head_dim: int,
    dtype: str,
    weight_reduction: float | int | Fraction = Fraction(1, 2),
    kv_reduction: float | int | Fraction = Fraction(1, 2),
) -> list[dict]:
    """Compare four fixed reduction plans without executing quantization.

    The available-byte value is deliberately not clamped before a weight
    reduction is added. Quantization scales and zero points are not inputs.
    """
    budget_bytes = _check_int("budget_bytes", budget_bytes, 0)
    weight_bytes = _check_int("weight_bytes", weight_bytes, 0)
    activation_bytes = _check_int("activation_bytes", activation_bytes, 0)
    runtime_overhead_bytes = _check_int("runtime_overhead_bytes", runtime_overhead_bytes, 0)
    u = _util_fraction(util)
    weight_reduction = _reduction_fraction("weight_reduction", weight_reduction, allow_one=True)
    kv_reduction = _reduction_fraction("kv_reduction", kv_reduction, allow_one=False)
    per_token = Fraction(str(kv_bytes_per_token(
        layers=layers, kv_heads=kv_heads, head_dim=head_dim, dtype=dtype,
    )))
    usable = (u.numerator * budget_bytes) // u.denominator
    base_available = usable - weight_bytes - activation_bytes - runtime_overhead_bytes
    rows = []
    for name, reduce_weights, reduce_kv in (
        ("baseline", False, False),
        ("weights_only", True, False),
        ("kv_only", False, True),
        ("both", True, True),
    ):
        planned_weights = weight_bytes * (1 - weight_reduction) if reduce_weights else weight_bytes
        planned_per_token = per_token * (1 - kv_reduction) if reduce_kv else per_token
        if planned_weights.denominator != 1:
            raise ValueError("계획 가중치 바이트가 정수가 아니다")
        if planned_per_token <= 0:
            raise ValueError("계획 토큰당 KV 바이트는 양수여야 한다")
        available = base_available + (weight_bytes * weight_reduction if reduce_weights else 0)
        tokens = max(0, available // planned_per_token)
        if tokens > MAX_SAFE_INTEGER:
            raise ValueError(f"토큰 수가 2^53-1을 넘는다: {tokens}")
        rows.append({
            "plan": name,
            "weights_bytes": int(planned_weights),
            "kv_bytes_per_token": _json_number(planned_per_token),
            "max_tokens": int(tokens),
        })
    return rows


def max_concurrent_requests(max_tokens: int, avg_seq: int) -> int:
    """최대 상주 토큰 수를 평균 문맥 길이로 나눈 몫."""
    max_tokens = _check_int("max_tokens", max_tokens, 0)
    avg_seq = _check_int("avg_seq", avg_seq, 1)
    return max_tokens // avg_seq


def max_concurrent_requests_int8(
    available_bytes: int,
    avg_seq: int,
    *,
    layers: int,
    kv_heads: int,
    head_dim: int,
    batch: int = 1,
    group_size: int = 32,
    compute_dtype: str = "fp32",
) -> int:
    """요청 하나가 avg_seq까지 갈 때의 최대 int8 캐시 바이트로 요청 수를 센다.

    토큰 합을 평균 길이로 나누지 않는다. 요청마다 캐시와 잔여 버퍼가 따로
    사용되므로 그 길이까지의 모든 seq에서 실제 저장량을 확인한다.
    """
    available_bytes = _check_int("available_bytes", available_bytes, 0)
    avg_seq = _check_int("avg_seq", avg_seq, 1)
    first = _kv_bytes(
        layers=layers, kv_heads=kv_heads, head_dim=head_dim, seq=1,
        batch=batch, dtype="int8", group_size=group_size, compute_dtype=compute_dtype,
    )
    if available_bytes == 0:
        return 0
    peak = first
    for seq in range(2, avg_seq + 1):
        peak = max(peak, _kv_bytes(
            layers=layers, kv_heads=kv_heads, head_dim=head_dim, seq=seq,
            batch=batch, dtype="int8", group_size=group_size,
            compute_dtype=compute_dtype,
        ))
    return available_bytes // peak


def memory_breakdown(
    *,
    budget_bytes: int,
    util: float | int | Fraction,
    weight_bytes: int,
    activation_bytes: int,
    runtime_overhead_bytes: int,
    layers: int,
    kv_heads: int,
    head_dim: int,
    dtype: str,
    batch: int = 1,
    group_size: int = 32,
    compute_dtype: str = "fp32",
) -> dict:
    """예산을 항목별로 나눈 값과 최대 상주 토큰 수, 남은 바이트."""
    budget_bytes = _check_int("budget_bytes", budget_bytes, 0)
    weight_bytes = _check_int("weight_bytes", weight_bytes, 0)
    activation_bytes = _check_int("activation_bytes", activation_bytes, 0)
    runtime_overhead_bytes = _check_int("runtime_overhead_bytes", runtime_overhead_bytes, 0)
    u = _util_fraction(util)
    per_token = kv_bytes_per_token(
        layers=layers, kv_heads=kv_heads, head_dim=head_dim, dtype=dtype,
        group_size=group_size, compute_dtype=compute_dtype,
    )
    usable = (u.numerator * budget_bytes) // u.denominator
    available = usable - weight_bytes - activation_bytes - runtime_overhead_bytes
    max_tokens = max_resident_tokens(
        budget_bytes=budget_bytes, util=u, weight_bytes=weight_bytes,
        activation_bytes=activation_bytes, runtime_overhead_bytes=runtime_overhead_bytes,
        layers=layers, kv_heads=kv_heads, head_dim=head_dim, dtype=dtype,
        batch=batch, group_size=group_size, compute_dtype=compute_dtype,
    )
    if available <= 0:
        kv_bytes = 0
        remaining = 0
    elif dtype == "int8":
        kv_bytes = _kv_bytes(
            layers=layers, kv_heads=kv_heads, head_dim=head_dim, seq=max_tokens,
            batch=batch, dtype=dtype, group_size=group_size, compute_dtype=compute_dtype,
        )
        remaining = available - kv_bytes
    else:
        kv_bytes = max_tokens * per_token
        remaining = available - kv_bytes
    return {
        "budget_bytes": budget_bytes,
        "usable_bytes": usable,
        "weights_bytes": weight_bytes,
        "activation_bytes": activation_bytes,
        "runtime_overhead_bytes": runtime_overhead_bytes,
        "kv_bytes_per_token": per_token,
        "kv_bytes": kv_bytes,
        "max_tokens": max_tokens,
        "remaining_bytes": remaining,
    }
