"""양자화 기준 구현(순수 Python): 그룹 단위 RTN, 역양자화, 오차, 히스토그램.

정의는 ch13의 RTN 정의를 그대로 따른다.
- 대칭: s = max|x| / qmax, q = clip(round(x/s), -qmax, qmax), xhat = q*s.
  qmax = 2^(bits-1) - 1.
- 비대칭: s = (xmax - xmin) / (qmax - qmin), z = round(qmin - xmin/s),
  q = clip(round(x/s) + z, qmin, qmax), xhat = (q - z)*s.
  qmin = -2^(bits-1), qmax = 2^(bits-1) - 1.
범위가 0인 그룹은 0 나눗셈을 피하려고 s=1로 둔다. 반올림은 Python round(짝수 반올림)다.
"""

import math

__all__ = [
    "dequantize",
    "error_histogram",
    "quant_error",
    "quantize_rtn",
    "value_distribution",
]


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name}는 int여야 한다: {value!r}")
    if value < minimum:
        raise ValueError(f"{name}는 {minimum} 이상이어야 한다: {value}")
    return value


def _check_values(values) -> list[float]:
    if isinstance(values, (str, bytes)):
        raise ValueError("값 목록은 숫자의 나열이어야 한다")
    try:
        items = list(values)
    except TypeError:
        raise ValueError("값 목록은 숫자의 나열이어야 한다")
    if not items:
        raise ValueError("값 목록이 비어 있다")
    out = []
    for value in items:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"값이 숫자가 아니다: {value!r}")
        f = float(value)
        if not math.isfinite(f):
            raise ValueError(f"값이 유한한 수가 아니다: {value!r}")
        out.append(f)
    return out


def _check_scheme(scheme: str) -> str:
    if scheme not in ("symmetric", "asymmetric"):
        raise ValueError(f"scheme은 symmetric 또는 asymmetric여야 한다: {scheme!r}")
    return scheme


def _clip(value: int, lo: int, hi: int) -> int:
    return lo if value < lo else hi if value > hi else value


def quantize_rtn(values, *, bits: int = 8, group_size: int = 128, scheme: str = "symmetric") -> dict:
    """그룹 단위 RTN 양자화. 반환은 q, scale, zero_point, dequantized, error, qmin, qmax."""
    _check_int("bits", bits, 2)
    if bits > 8:
        raise ValueError(f"bits는 2 이상 8 이하여야 한다: {bits}")
    _check_int("group_size", group_size, 1)
    _check_scheme(scheme)
    vals = _check_values(values)

    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax if scheme == "symmetric" else -(2 ** (bits - 1))
    scales: list[float] = []
    zero_points: list[int] | None = [] if scheme == "asymmetric" else None
    q_all: list[int] = []
    deq_all: list[float] = []

    for start in range(0, len(vals), group_size):
        chunk = vals[start:start + group_size]
        if scheme == "symmetric":
            max_abs = max(abs(x) for x in chunk)
            scale = max_abs / qmax if max_abs > 0 else 1.0
            scales.append(scale)
            for x in chunk:
                q = _clip(round(x / scale), qmin, qmax)
                q_all.append(q)
                deq_all.append(q * scale)
        else:
            xmin = min(chunk)
            xmax = max(chunk)
            rng = xmax - xmin
            scale = rng / (qmax - qmin) if rng > 0 else 1.0
            zp = round(qmin - xmin / scale)
            scales.append(scale)
            zero_points.append(zp)
            for x in chunk:
                q = _clip(round(x / scale) + zp, qmin, qmax)
                q_all.append(q)
                deq_all.append((q - zp) * scale)

    error = [xhat - x for xhat, x in zip(deq_all, vals)]
    return {
        "q": q_all,
        "scale": scales,
        "zero_point": zero_points,
        "dequantized": deq_all,
        "error": error,
        "qmin": qmin,
        "qmax": qmax,
    }


def dequantize(q, scale, zero_point=None, *, scheme: str = "symmetric", group_size: int = 128) -> list[float]:
    """양자화 코드와 그룹별 scale(, zero point)로 역양자화한다."""
    _check_scheme(scheme)
    _check_int("group_size", group_size, 1)
    if isinstance(q, (str, bytes)):
        raise ValueError("q는 정수의 나열이어야 한다")
    codes = list(q)
    if not codes:
        raise ValueError("q가 비어 있다")
    for code in codes:
        if isinstance(code, bool) or not isinstance(code, int):
            raise ValueError(f"q 원소가 정수가 아니다: {code!r}")
    scales = list(scale)
    expected_groups = (len(codes) + group_size - 1) // group_size
    if len(scales) != expected_groups:
        raise ValueError(f"scale 개수 {len(scales)}가 그룹 수 {expected_groups}와 다르다")
    if scheme == "asymmetric":
        if zero_point is None:
            raise ValueError("비대칭 역양자화에는 zero_point가 필요하다")
        zps = list(zero_point)
        if len(zps) != expected_groups:
            raise ValueError(f"zero_point 개수 {len(zps)}가 그룹 수 {expected_groups}와 다르다")
    else:
        zps = None
    out: list[float] = []
    for i, code in enumerate(codes):
        group = i // group_size
        s = scales[group]
        if scheme == "symmetric":
            out.append(code * s)
        else:
            out.append((code - zps[group]) * s)
    return out


def quant_error(original, reconstructed) -> list[float]:
    """재구성값 - 원본값(원소별)."""
    orig = _check_values(original)
    rec = _check_values(reconstructed)
    if len(orig) != len(rec):
        raise ValueError(f"원본 {len(orig)}개와 재구성 {len(rec)}개의 길이가 다르다")
    return [b - a for a, b in zip(orig, rec)]


def value_distribution(values, *, bins: int = 10) -> dict:
    """값 분포 히스토그램. edges는 bins+1개, counts는 bins개다. 최댓값은 마지막 bin에 든다."""
    _check_int("bins", bins, 1)
    vals = _check_values(values)
    lo = min(vals)
    hi = max(vals)
    if lo == hi:
        return {"edges": [lo - 0.5, lo + 0.5], "counts": [len(vals)]}
    span = hi - lo
    edges = [lo + span * i / bins for i in range(bins + 1)]
    edges[0] = lo
    edges[-1] = hi
    counts = [0] * bins
    for x in vals:
        idx = int((x - lo) / span * bins)
        if idx >= bins:
            idx = bins - 1
        elif idx < 0:
            idx = 0
        counts[idx] += 1
    return {"edges": edges, "counts": counts}


def error_histogram(values, *, bins: int = 10) -> dict:
    """오차 목록의 히스토그램. value_distribution과 같은 형식이다."""
    return value_distribution(values, bins=bins)
