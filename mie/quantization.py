"""그룹 단위 RTN 양자화(torch). 대칭·비대칭 스케일과 역양자화, 오차.

그룹은 마지막 차원에서 group_size개씩 끊는다. 마지막 부분 그룹은 실제 원소만으로
통계를 낸다. 범위가 0인 그룹은 0 나눗셈을 피하려고 scale=1로 둔다.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = [
    "CODE_BYTES",
    "QuantizedRTN",
    "SCALE_BYTES",
    "ZERO_POINT_BYTES",
    "dequantize",
    "quant_error",
    "quantize_rtn",
    "quantized_weight_bytes",
]

CODE_BYTES = 1
SCALE_BYTES = 4
ZERO_POINT_BYTES = 4


@dataclass
class QuantizedRTN:
    """한 텐서의 RTN 양자화 결과. q는 int8, scale은 float32, zero_point는 비대칭만 int32."""

    q: Tensor
    scale: Tensor
    zero_point: Tensor | None
    scheme: str
    group_size: int
    bits: int
    dtype: torch.dtype
    orig_shape: tuple[int, ...]


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name}는 int여야 한다: {value!r}")
    if value < minimum:
        raise ValueError(f"{name}는 {minimum} 이상이어야 한다: {value}")
    return value


def _scale_shape(x: Tensor, groups: int) -> tuple[int, ...]:
    if x.dim() == 1:
        return (1, groups)
    return tuple(x.shape[:-1]) + (groups,)


def quantize_rtn(x: Tensor, *, bits: int = 8, group_size: int = 128,
                 scheme: str = "symmetric") -> QuantizedRTN:
    """마지막 차원 그룹 단위 RTN 양자화."""
    _check_int("bits", bits, 2)
    if bits > 8:
        raise ValueError(f"bits는 2 이상 8 이하여야 한다: {bits}")
    _check_int("group_size", group_size, 1)
    if scheme not in ("symmetric", "asymmetric"):
        raise ValueError(f"scheme은 symmetric 또는 asymmetric여야 한다: {scheme!r}")
    if not isinstance(x, Tensor):
        raise ValueError("x는 torch.Tensor여야 한다")
    if x.dim() < 1 or x.numel() == 0:
        raise ValueError("x는 비어 있지 않은 1차원 이상 텐서여야 한다")

    orig_shape = tuple(x.shape)
    last = x.shape[-1]
    rows = x.numel() // last
    groups = -(-last // group_size)
    total = groups * group_size
    # 기준 구현(Python float64)과 같은 반올림 경계를 쓰려면 계산을 float64로 한다.
    work = x.reshape(rows, last).to(torch.float64)
    if not bool(torch.isfinite(work).all()):
        raise ValueError("x에 유한하지 않은 값이 있다")

    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax if scheme == "symmetric" else -(2 ** (bits - 1))

    if scheme == "symmetric":
        padded = torch.zeros((rows, total), dtype=torch.float64, device=x.device)
        padded[:, :last] = work
        max_abs = padded.reshape(rows, groups, group_size).abs().amax(dim=2)
        scale = torch.where(max_abs > 0, max_abs / qmax, torch.ones_like(max_abs))
        scale_exp = scale.repeat_interleave(group_size, dim=1)[:, :last]
        codes = torch.clamp(torch.round(work / scale_exp), qmin, qmax).to(torch.int8)
        zero_point = None
    else:
        padded_min = torch.full((rows, total), float("inf"), dtype=torch.float64, device=x.device)
        padded_max = torch.full((rows, total), float("-inf"), dtype=torch.float64, device=x.device)
        padded_min[:, :last] = work
        padded_max[:, :last] = work
        xmin = padded_min.reshape(rows, groups, group_size).amin(dim=2)
        xmax = padded_max.reshape(rows, groups, group_size).amax(dim=2)
        rng = xmax - xmin
        scale = torch.where(rng > 0, rng / (qmax - qmin), torch.ones_like(rng))
        zp = torch.round(qmin - xmin / scale)
        scale_exp = scale.repeat_interleave(group_size, dim=1)[:, :last]
        zp_exp = zp.repeat_interleave(group_size, dim=1)[:, :last]
        codes = torch.clamp(torch.round(work / scale_exp) + zp_exp, qmin, qmax).to(torch.int8)
        zero_point = zp.to(torch.int32)

    scale_shape = _scale_shape(x, groups)
    scale_out = scale.reshape(scale_shape).to(torch.float32)
    if zero_point is not None:
        zero_point = zero_point.reshape(scale_shape)
    return QuantizedRTN(
        q=codes.reshape(orig_shape),
        scale=scale_out,
        zero_point=zero_point,
        scheme=scheme,
        group_size=group_size,
        bits=bits,
        dtype=x.dtype,
        orig_shape=orig_shape,
    )


def dequantize(qt: QuantizedRTN) -> Tensor:
    """양자화 결과를 원래 dtype과 모양으로 되돌린다."""
    orig_shape = tuple(qt.orig_shape)
    last = orig_shape[-1]
    rows = 1
    for dim in orig_shape[:-1]:
        rows *= dim
    groups = -(-last // qt.group_size)
    total = groups * qt.group_size
    pad = total - last
    scale = qt.scale.reshape(rows, groups) if rows > 1 or len(orig_shape) != 1 else qt.scale.reshape(1, groups)
    scale_exp = scale.repeat_interleave(qt.group_size, dim=1)[:, :last]
    q = qt.q.reshape(rows, last).to(torch.float32)
    if qt.scheme == "symmetric":
        out = q * scale_exp
    else:
        zp = qt.zero_point.reshape(scale.shape).repeat_interleave(qt.group_size, dim=1)[:, :last]
        out = (q - zp.to(torch.float32)) * scale_exp
    return out.to(qt.dtype).reshape(orig_shape)


def quant_error(original: Tensor, reconstructed: Tensor) -> Tensor:
    """재구성값 - 원본값(원소별, float32). 모양이 다르면 오류다."""
    if tuple(original.shape) != tuple(reconstructed.shape):
        raise ValueError(
            f"모양 불일치: {tuple(original.shape)} vs {tuple(reconstructed.shape)}")
    orig = original.float()
    rec = reconstructed.float()
    if not bool(torch.isfinite(orig).all()) or not bool(torch.isfinite(rec).all()):
        raise ValueError("quant_error 입력에 유한하지 않은 값이 있다")
    return rec - orig


def quantized_weight_bytes(cfg, *, scheme: str, group_size: int) -> int:
    """가중치 양자화 바이트: 코드 + 그룹별 스케일(+ 비대칭 zero point)."""
    if scheme not in ("symmetric", "asymmetric"):
        raise ValueError(f"scheme은 symmetric 또는 asymmetric여야 한다: {scheme!r}")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError(f"group_size는 1 이상의 int여야 한다: {group_size!r}")
    from mie.cost.memory import weight_tensor_shapes

    elements = 0
    groups = 0
    for shape in weight_tensor_shapes(cfg).values():
        elements += _prod(shape)
        leading = _prod(shape[:-1]) if len(shape) > 1 else 1
        groups += leading * -(-shape[-1] // group_size)
    total = elements * CODE_BYTES + groups * SCALE_BYTES
    if scheme == "asymmetric":
        total += groups * ZERO_POINT_BYTES
    return total


def _prod(shape: tuple[int, ...]) -> int:
    out = 1
    for dim in shape:
        out *= dim
    return out
