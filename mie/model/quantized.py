"""양자화 가중치 상태와 QuantizedTransformer.

역양자화는 모델을 만들 때 한 번만 하고, 순전파는 역양자화된 가중치를 그대로 쓴다.
묶인 임베딩처럼 같은 텐서 객체를 공유하는 항목은 양자화·역양자화 뒤에도 같은 객체를 쓴다.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from mie.model.transformer import Transformer
from mie.quantization import QuantizedRTN, dequantize, quantize_rtn

__all__ = [
    "QuantizedTensor",
    "QuantizedTransformer",
    "dequantize_state_dict",
    "quantize_state_dict",
]


@dataclass
class QuantizedTensor:
    q: Tensor
    scale: Tensor
    zero_point: Tensor | None
    scheme: str
    group_size: int
    bits: int
    orig_dtype: torch.dtype
    orig_shape: tuple[int, ...]

    def dequantize(self) -> Tensor:
        rt = QuantizedRTN(
            q=self.q, scale=self.scale, zero_point=self.zero_point,
            scheme=self.scheme, group_size=self.group_size, bits=self.bits,
            dtype=self.orig_dtype, orig_shape=self.orig_shape,
        )
        return dequantize(rt)


def quantize_state_dict(weights: dict[str, Tensor], *, scheme: str = "symmetric",
                        group_size: int = 128) -> dict[str, QuantizedTensor]:
    """모든 가중치 텐서를 양자화한다. 같은 텐서 객체는 같은 QuantizedTensor 객체를 쓴다."""
    out: dict[str, QuantizedTensor] = {}
    by_id: dict[int, QuantizedTensor] = {}
    for key, tensor in weights.items():
        qt = by_id.get(id(tensor))
        if qt is None:
            rt = quantize_rtn(tensor, scheme=scheme, group_size=group_size)
            qt = QuantizedTensor(
                q=rt.q, scale=rt.scale, zero_point=rt.zero_point,
                scheme=rt.scheme, group_size=rt.group_size, bits=rt.bits,
                orig_dtype=rt.dtype, orig_shape=rt.orig_shape,
            )
            by_id[id(tensor)] = qt
        out[key] = qt
    return out


def dequantize_state_dict(q: dict[str, QuantizedTensor]) -> dict[str, Tensor]:
    """같은 QuantizedTensor 객체는 한 번만 역양자화하고 결과 텐서를 공유한다."""
    out: dict[str, Tensor] = {}
    by_id: dict[int, Tensor] = {}
    for key, qt in q.items():
        tensor = by_id.get(id(qt))
        if tensor is None:
            tensor = qt.dequantize()
            by_id[id(qt)] = tensor
        out[key] = tensor
    return out


class QuantizedTransformer(nn.Module):
    """양자화 가중치를 초기화 때 한 번 역양자화한 Transformer 래퍼."""

    def __init__(self, cfg, weights: dict[str, Tensor], *, scheme: str = "symmetric",
                 group_size: int = 128):
        super().__init__()
        self.cfg = cfg
        self._quantized = quantize_state_dict(weights, scheme=scheme, group_size=group_size)
        self.model = Transformer(cfg, dequantize_state_dict(self._quantized))

    @property
    def dtype(self) -> torch.dtype:
        return self.model.dtype

    @property
    def device(self) -> torch.device:
        return self.model.device

    def forward(self, ids: Tensor, **kwargs):
        return self.model.forward(ids, **kwargs)
