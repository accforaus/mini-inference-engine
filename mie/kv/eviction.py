"""ch15 full·window·sink-window KV 캐시와 위치 재부여."""

import math

import torch
from torch import Tensor

from mie.config import ModelConfig
from sim.kv_cache import kv_bytes
from sim.kv_eviction import apply_sink_window, apply_window, block_indexes

__all__ = ["PolicyKVCache", "retained_positions"]

_POLICIES = ("full", "window", "sink-window")
_DTYPE_NAMES = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}


def _positive(name: str, value: int) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name}는 1 이상의 정수여야 한다: {value!r}")
    return value


def _retain(positions: list[int], policy: str, window: int, sinks: int) -> list[int]:
    if policy == "full":
        return list(positions)
    if policy == "window":
        return apply_window(positions, window)
    if policy == "sink-window":
        return apply_sink_window(positions, window, sinks)
    raise ValueError(f"알 수 없는 KV 정책이다: {policy!r}")


def retained_positions(length: int, policy: str, window: int, sinks: int) -> list[int]:
    """length개 토큰이 있을 때 남는 원문 위치 목록을 반환한다."""
    if type(length) is not int or length < 0:
        raise ValueError(f"length는 0 이상의 정수여야 한다: {length!r}")
    if policy not in _POLICIES:
        raise ValueError(f"알 수 없는 KV 정책이다: {policy!r}")
    _positive("window", window)
    _positive("sinks", sinks)
    return _retain(list(range(length)), policy, window, sinks)


class PolicyKVCache:
    """정책별 축출을 적용하는 레이어별 K/V 캐시.

    seq_len은 축출 전까지 본 총 토큰 수이고 cached_len은 남은 토큰 수다.
    sink-window와 위치 스케일을 쓴 판은 회전 전 raw key를 남겨 매 어텐션 때
    캐시 안 위치를 다시 회전한다. 다른 판은 입력 key를 회전한 뒤 저장한다.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        *,
        policy: str = "full",
        window: int = 512,
        sinks: int = 4,
        dtype: torch.dtype,
        block_size: int = 1,
        reassign_positions: bool = True,
        prefix_cache=None,
        device: str | torch.device = "cpu",
        rope_scaling: str = "none",
        original_context: int | None = None,
        current_length: int | None = None,
    ):
        if policy not in _POLICIES:
            raise ValueError(f"알 수 없는 KV 정책이다: {policy!r}")
        self.window = _positive("window", window)
        self.sinks = _positive("sinks", sinks)
        self.block_size = _positive("block_size", block_size)
        if policy == "sink-window" and prefix_cache is not None:
            raise ValueError("sink-window는 prefix cache와 함께 쓸 수 없다")
        if dtype not in _DTYPE_NAMES:
            raise ValueError(f"지원하지 않는 dtype이다: {dtype}")
        if rope_scaling not in ("none", "linear", "yarn"):
            raise ValueError(f"알 수 없는 rope scaling이다: {rope_scaling!r}")
        if original_context is not None:
            _positive("original_context", original_context)
        if current_length is not None:
            _positive("current_length", current_length)
        self.cfg = cfg
        # 정책 캐시는 append에서 batch=1인 K/V만 받는다. 기존 generate의
        # prefill/decode_step 배치 검사가 같은 불변식을 읽을 수 있게 보인다.
        self.batch = 1
        self.policy = policy
        self.dtype = dtype
        self.reassign_positions = bool(reassign_positions)
        self.prefix_cache = prefix_cache
        self.rope_scaling = rope_scaling
        self.original_context = original_context
        self.current_length = current_length
        self.raw_keys = policy == "sink-window" or rope_scaling != "none"
        self._device = torch.device(device)
        if self._device.type == "cuda" and self._device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())
        self._k: list[Tensor | None] = [None] * cfg.num_hidden_layers
        self._v: list[Tensor | None] = [None] * cfg.num_hidden_layers
        self._positions: list[list[int]] = [[] for _ in range(cfg.num_hidden_layers)]
        self._seq_len = 0
        self._last_new_positions: list[int] = []
        self._pending_next_layer: int | None = None

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def seq_len(self) -> int:
        return self._seq_len

    @property
    def cached_len(self) -> int:
        return len(self._positions[0])

    @property
    def remaining_tokens(self) -> int:
        return self.cached_len

    @property
    def remaining_blocks(self) -> int:
        return len(block_indexes(self.original_positions(0), self.block_size))

    @property
    def nbytes(self) -> int:
        return kv_bytes(
            layers=self.cfg.num_hidden_layers,
            kv_heads=self.cfg.num_key_value_heads,
            head_dim=self.cfg.head_dim,
            seq=self.cached_len,
            batch=1,
            dtype=_DTYPE_NAMES[self.dtype],
        )

    @property
    def allocated_bytes(self) -> int:
        return self.nbytes

    def _check_layer(self, layer: int) -> None:
        if not 0 <= layer < self.cfg.num_hidden_layers:
            raise ValueError(f"layer가 범위를 벗어났다: {layer}")

    def append(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """새 K/V를 넣고 정책에 따라 남긴 K/V를 반환한다."""
        self._check_layer(layer)
        if k.shape != v.shape or len(k.shape) != 4:
            raise ValueError(f"k·v 모양은 같은 4차원 텐서여야 한다: {k.shape} vs {v.shape}")
        if k.shape[0] != 1 or k.shape[1] != self.cfg.num_key_value_heads or k.shape[3] != self.cfg.head_dim:
            raise ValueError(f"k 모양이 [1, H_kv, s_new, d] 규약과 다르다: {tuple(k.shape)}")
        if k.dtype != self.dtype or v.dtype != self.dtype:
            raise ValueError(f"k·v dtype이 캐시와 다르다: {k.dtype}·{v.dtype} vs {self.dtype}")
        if k.device != self._device or v.device != self._device:
            raise ValueError(f"k·v device가 캐시와 다르다: {k.device}·{v.device} vs {self._device}")
        if layer == 0:
            if self._pending_next_layer is not None:
                raise ValueError("앞 레이어의 append가 끝나지 않았다")
            start = self._seq_len
            new_count = k.shape[2]
            self._last_new_positions = list(range(start, start + new_count))
            self._seq_len += new_count
            self._pending_next_layer = 1 if self.cfg.num_hidden_layers > 1 else None
        else:
            if self._pending_next_layer != layer:
                raise ValueError(f"layer 0부터 순서대로 append해야 한다: layer={layer}")
            new_count = k.shape[2]
            if len(self._last_new_positions) != new_count:
                raise ValueError("레이어별 새 토큰 수가 다르다")
            self._pending_next_layer = layer + 1 if layer + 1 < self.cfg.num_hidden_layers else None

        new_positions = self._last_new_positions
        combined = self._positions[layer] + new_positions
        kept = _retain(combined, self.policy, self.window, self.sinks)
        kept_set = set(kept)
        indexes = [i for i, position in enumerate(combined) if position in kept_set]
        index = torch.tensor(indexes, dtype=torch.long, device=k.device)
        previous_k, previous_v = self._k[layer], self._v[layer]
        all_k = k if previous_k is None else torch.cat([previous_k, k], dim=2)
        all_v = v if previous_v is None else torch.cat([previous_v, v], dim=2)
        self._k[layer] = all_k.index_select(2, index)
        self._v[layer] = all_v.index_select(2, index)
        self._positions[layer] = kept
        return self.view(layer)

    def view(self, layer: int) -> tuple[Tensor, Tensor]:
        self._check_layer(layer)
        if self._k[layer] is None or self._v[layer] is None:
            raise ValueError(f"layer {layer}에 아직 append하지 않았다")
        return self._k[layer], self._v[layer]

    def original_positions(self, layer: int) -> list[int]:
        self._check_layer(layer)
        return list(self._positions[layer])

    def position_ids(self, layer: int) -> list[int]:
        """어텐션 때 회전할 캐시 안 위치 또는 원문 위치를 반환한다."""
        positions = self.original_positions(layer)
        if self.policy == "sink-window" and self.reassign_positions:
            return list(range(len(positions)))
        return positions

    def query_positions(self, start_pos: int, count: int) -> list[int]:
        """새 q 위치를 캐시 안 위치 재부여 규칙에 맞춰 반환한다."""
        original = list(range(start_pos, start_pos + count))
        retained = self.original_positions(0)
        if self.policy == "sink-window" and self.reassign_positions:
            return [retained.index(position) if position in retained else position for position in original]
        return original

    def scale_positions(self, positions: list[int]) -> list[float] | list[int]:
        """설정한 RoPE scaling을 위치 목록에 적용한다."""
        if self.rope_scaling == "none":
            return list(positions)
        from mie.rope_scaling import interpolate_positions

        current = self.current_length
        if current is None:
            current = max(self.seq_len, max(positions, default=0) + 1)
        return interpolate_positions(
            positions,
            self.rope_scaling,
            original_context=self.original_context or current,
            current_length=current,
        )
