"""KV 캐시 int8 양자화: 축별 대칭 RTN과 QuantizedKVCache.

K는 채널 축(dim=2), V는 토큰 축(dim=3)을 기본으로 한다. 축을 바꾼 판은 시험 대조용이다.
캐시는 append마다 새 K, V 청크를 int8 코드와 float32 스케일로만 저장하고,
view(append 반환)에서 청크별로 역양자화해 compute dtype으로 돌려준다.
"""

import torch
from torch import Tensor

from mie.config import ModelConfig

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
    """int8 코드와 스케일만 저장하고 view에서 역양자화하는 KV 캐시.

    impl="cat"과 impl="prealloc" 모두 append마다 새 청크를 int8로 저장한다.
    prealloc은 max_seq 초과를 저장 전에 막는 검사만 하고 미리 할당하지 않는다.
    """

    def __init__(self, cfg: ModelConfig, *, batch: int = 1, dtype: torch.dtype,
                 impl: str = "prealloc", max_seq: int | None = None,
                 device: str | torch.device = "cpu",
                 k_axis: str = "channel", v_axis: str = "token"):
        _axis_dim(k_axis)
        _axis_dim(v_axis)
        if impl not in ("cat", "prealloc"):
            raise ValueError(f"impl은 cat 또는 prealloc이어야 한다: {impl!r}")
        if batch < 1:
            raise ValueError(f"batch는 1 이상이어야 한다: {batch}")
        self.cfg = cfg
        self.batch = batch
        self.dtype = dtype
        self.impl = impl
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self._device = dev
        self._max_seq = max_seq
        if impl == "prealloc":
            if max_seq is None:
                raise ValueError("prealloc 구현에는 max_seq가 필요하다")
            if max_seq < 1:
                raise ValueError(f"max_seq는 1 이상이어야 한다: {max_seq}")
        self.k_axis = k_axis
        self.v_axis = v_axis
        self._k: list[list[tuple[Tensor, Tensor]]] = [
            [] for _ in range(cfg.num_hidden_layers)
        ]
        self._v: list[list[tuple[Tensor, Tensor]]] = [
            [] for _ in range(cfg.num_hidden_layers)
        ]
        self._len = 0

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def seq_len(self) -> int:
        return self._len

    def append(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        if not 0 <= layer < self.cfg.num_hidden_layers:
            raise ValueError(f"layer가 범위를 벗어났다: {layer}")
        if k.shape != v.shape:
            raise ValueError(f"k·v 모양 불일치: {k.shape} vs {v.shape}")
        if len(k.shape) != 4 or k.shape[0] != self.batch \
                or k.shape[1] != self.cfg.num_key_value_heads \
                or k.shape[3] != self.cfg.head_dim:
            raise ValueError(f"k 모양이 [B, H_kv, s_new, d] 규약과 다르다: {tuple(k.shape)}")
        if k.dtype != self.dtype or v.dtype != self.dtype:
            raise ValueError(
                f"k·v dtype 불일치: {k.dtype}·{v.dtype} vs {self.dtype}")
        if k.device != self._device or v.device != self._device:
            raise ValueError(
                f"k·v device 불일치: {k.device}·{v.device} vs {self._device}")
        s_new = k.shape[2]
        if layer == 0:
            end = self._len + s_new
            if self.impl == "prealloc" and end > self._max_seq:
                raise ValueError(
                    f"prealloc 캐시 초과: 필요한 길이 {end} > max_seq {self._max_seq}")
        else:
            if self._len - s_new < 0:
                raise ValueError("레이어 0보다 앞 레이어에 먼저 append했다")
        qk, sk = quantize_k(k, axis=self.k_axis)
        qv, sv = quantize_v(v, axis=self.v_axis)
        self._k[layer].append((qk, sk))
        self._v[layer].append((qv, sv))
        if layer == 0:
            self._len = end
        return self.view(layer)

    def view(self, layer: int) -> tuple[Tensor, Tensor]:
        if not 0 <= layer < self.cfg.num_hidden_layers:
            raise ValueError(f"layer가 범위를 벗어났다: {layer}")
        k_chunks, v_chunks = self._k[layer], self._v[layer]
        if not k_chunks or not v_chunks:
            raise ValueError(f"layer {layer}에 아직 append하지 않았다")
        k_parts = [
            dequantize_k(q, scale, axis=self.k_axis, dtype=self.dtype)
            for q, scale in k_chunks
        ]
        v_parts = [
            dequantize_v(q, scale, axis=self.v_axis, dtype=self.dtype)
            for q, scale in v_chunks
        ]
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

    @property
    def nbytes(self) -> int:
        """실제 저장한 int8 코드와 float32 스케일 텐서 바이트 합."""
        total = 0
        for chunks in (*self._k, *self._v):
            for q, scale in chunks:
                total += q.numel() * q.element_size()
                total += scale.numel() * scale.element_size()
        return total

    @property
    def allocated_bytes(self) -> int:
        return self.nbytes
