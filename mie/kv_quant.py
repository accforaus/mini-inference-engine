"""KV 캐시 int8 양자화: 축별 대칭 RTN과 QuantizedKVCache.

K는 채널 축(dim=2), V는 토큰 축(dim=3)을 기본으로 한다. 축을 바꾼 판은 시험 대조용이다.
캐시는 compute dtype의 ContiguousKVCache에 원본 K, V를 저장하고, append/view에서
현재까지의 전체 K, V를 축별 양자화한 뒤 역양자화해 compute dtype 뷰로 돌려준다.
"""

import torch
from torch import Tensor

from mie.config import ModelConfig
from mie.kv.contiguous import ContiguousKVCache

__all__ = [
    "QuantizedKVCache",
    "dequantize_k",
    "dequantize_symmetric",
    "dequantize_v",
    "quantize_k",
    "quantize_symmetric",
    "quantize_v",
]

_AXES = {"channel": 2, "token": 3}


def _axis_dim(axis: str) -> int:
    if axis not in _AXES:
        raise ValueError(f"axis는 channel 또는 token이어야 한다: {axis!r}")
    return _AXES[axis]


def quantize_symmetric(x: Tensor, *, dim: int) -> tuple[Tensor, Tensor]:
    """dim을 따라 max|x|/127로 대칭 양자화한다. scale은 keepdim float32다."""
    if not isinstance(dim, int) or isinstance(dim, bool):
        raise ValueError(f"dim은 int여야 한다: {dim!r}")
    if x.dim() == 0 or not -x.dim() <= dim < x.dim():
        raise ValueError(f"dim {dim}이 텐서 차원 {x.dim()}과 맞지 않는다")
    work = x.to(torch.float32)
    max_abs = work.abs().amax(dim=dim, keepdim=True)
    scale = torch.where(max_abs > 0, max_abs / 127.0, torch.ones_like(max_abs))
    q = torch.clamp(torch.round(work / scale), -127, 127).to(torch.int8)
    return q, scale.to(torch.float32)


def dequantize_symmetric(q: Tensor, scale: Tensor, *, dtype=None) -> Tensor:
    """양자화 코드와 스케일을 곱해 역양자화한다. 기본 dtype은 float32다."""
    out = q.to(torch.float32) * scale.to(torch.float32)
    if dtype is not None:
        out = out.to(dtype)
    return out


def quantize_k(x: Tensor, axis: str = "channel") -> tuple[Tensor, Tensor]:
    if x.dim() != 4:
        raise ValueError(f"K는 4차원 [B, H_kv, S, d]여야 한다: {tuple(x.shape)}")
    return quantize_symmetric(x, dim=_axis_dim(axis))


def dequantize_k(q: Tensor, scale: Tensor, *, axis: str = "channel", dtype=torch.float32) -> Tensor:
    _axis_dim(axis)
    return dequantize_symmetric(q, scale, dtype=dtype)


def quantize_v(x: Tensor, axis: str = "token") -> tuple[Tensor, Tensor]:
    if x.dim() != 4:
        raise ValueError(f"V는 4차원 [B, H_kv, S, d]여야 한다: {tuple(x.shape)}")
    return quantize_symmetric(x, dim=_axis_dim(axis))


def dequantize_v(q: Tensor, scale: Tensor, *, axis: str = "token", dtype=torch.float32) -> Tensor:
    _axis_dim(axis)
    return dequantize_symmetric(q, scale, dtype=dtype)


class QuantizedKVCache:
    """compute dtype 캐시에 원본을 두고 축별 int8 양자화 뷰를 돌려주는 KV 캐시."""

    def __init__(self, cfg: ModelConfig, *, batch: int = 1, dtype: torch.dtype,
                 impl: str = "prealloc", max_seq: int | None = None,
                 device: str | torch.device = "cpu",
                 k_axis: str = "channel", v_axis: str = "token"):
        _axis_dim(k_axis)
        _axis_dim(v_axis)
        self.cfg = cfg
        self.batch = batch
        self.dtype = dtype
        self.impl = impl
        self._max_seq = max_seq
        self.k_axis = k_axis
        self.v_axis = v_axis
        self._inner = ContiguousKVCache(
            cfg, batch=batch, dtype=dtype, impl=impl, max_seq=max_seq, device=device,
        )

    @property
    def device(self) -> torch.device:
        return self._inner.device

    @property
    def seq_len(self) -> int:
        return self._inner.seq_len

    def _k_view(self, raw: Tensor) -> Tensor:
        q, scale = quantize_k(raw, axis=self.k_axis)
        return dequantize_k(q, scale, axis=self.k_axis, dtype=self.dtype)

    def _v_view(self, raw: Tensor) -> Tensor:
        q, scale = quantize_v(raw, axis=self.v_axis)
        return dequantize_v(q, scale, axis=self.v_axis, dtype=self.dtype)

    def append(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        k_all, v_all = self._inner.append(layer, k, v)
        return self._k_view(k_all), self._v_view(v_all)

    def view(self, layer: int) -> tuple[Tensor, Tensor]:
        k_all, v_all = self._inner.view(layer)
        return self._k_view(k_all), self._v_view(v_all)

    @property
    def nbytes(self) -> int:
        from mie.cost.memory import kv_bytes_for

        return kv_bytes_for(self.cfg, seq=self.seq_len, batch=self.batch, dtype="int8")

    @property
    def allocated_bytes(self) -> int:
        from mie.cost.memory import kv_bytes_for

        seq = self._max_seq if self.impl == "prealloc" else self.seq_len
        return kv_bytes_for(self.cfg, seq=seq, batch=self.batch, dtype="int8")
