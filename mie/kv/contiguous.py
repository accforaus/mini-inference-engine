"""KV 캐시 구현: cat(매 단계 torch.cat)과 prealloc(미리 잡아 두고 채우기).

HF transformers 5.25.0 cache_utils.py의 DynamicLayer(keys = torch.cat([keys, key_states], dim=-2))와
StaticCache에 대응한다(메모 6.2절). 축 배치는 [B, H_kv, S, d]다.
"""

import torch
from torch import Tensor

from mie.config import ModelConfig

__all__ = ["CacheImpl", "Mode", "ContiguousKVCache"]

CacheImpl = str   # Literal["cat", "prealloc"]의 별칭. 런타임 검사로 제한한다.
Mode = str        # Literal["none", "cat", "prealloc"]. none은 캐시 없는 판.

_DTYPE_NAMES = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}


def _dtype_name(dtype: torch.dtype) -> str:
    if dtype not in _DTYPE_NAMES:
        raise ValueError(f"지원하지 않는 dtype이다: {dtype}")
    return _DTYPE_NAMES[dtype]


class ContiguousKVCache:
    """레이어별 K, V를 붙여 저장하는 캐시.

    - impl="cat": 매 append마다 torch.cat으로 늘린다(DynamicCache 대응).
    - impl="prealloc": max_seq만큼 미리 할당하고 채운다(StaticCache 대응). 넘으면 오류다.

    append는 한 단계에서 레이어 0부터 순서대로 한 번씩 호출된다고 전제한다
    (모델 순전파의 레이어 루프가 그 순서다). seq_len은 토큰 수다.
    """

    def __init__(self, cfg: ModelConfig, *, batch: int = 1, dtype: torch.dtype,
                 impl: CacheImpl = "prealloc", max_seq: int | None = None,
                 device: str | torch.device = "cpu"):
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
            # "cuda"는 할당하면 cuda:0에 잡히는데 장치 비교는 cuda != cuda:0이다.
            # 실제 장치 번호로 박아 append의 장치 검사가 깨지지 않게 한다.
            dev = torch.device("cuda", torch.cuda.current_device())
        self._device = dev
        layers = cfg.num_hidden_layers
        self._max_seq = max_seq
        if impl == "prealloc":
            if max_seq is None:
                raise ValueError("prealloc 구현에는 max_seq가 필요하다")
            if max_seq < 1:
                raise ValueError(f"max_seq는 1 이상이어야 한다: {max_seq}")
            self._k: list[Tensor | None] = [
                torch.empty(batch, cfg.num_key_value_heads, max_seq, cfg.head_dim,
                            dtype=dtype, device=self._device)
                for _ in range(layers)
            ]
            self._v: list[Tensor | None] = [
                torch.empty(batch, cfg.num_key_value_heads, max_seq, cfg.head_dim,
                            dtype=dtype, device=self._device)
                for _ in range(layers)
            ]
        else:
            self._k = [None] * layers
            self._v = [None] * layers
        self._len = 0

    @property
    def device(self) -> torch.device:
        """캐시가 잡은 장치. prealloc 저장소의 장치이고, cat은 들어온 K, V의 장치를 따른다."""
        return self._device

    def append(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """k, v: [B, H_kv, s_new, d]. 지금까지의 K, V 뷰 [B, H_kv, S, d]를 돌려준다."""
        if not 0 <= layer < self.cfg.num_hidden_layers:
            raise ValueError(f"layer가 범위를 벗어났다: {layer}")
        if k.shape != v.shape:
            raise ValueError(f"k·v 모양 불일치: {k.shape} vs {v.shape}")
        if len(k.shape) != 4 or k.shape[0] != self.batch or k.shape[1] != self.cfg.num_key_value_heads \
                or k.shape[3] != self.cfg.head_dim:
            raise ValueError(f"k 모양이 [B, H_kv, s_new, d] 규약과 다르다: {tuple(k.shape)}")
        if k.dtype != self.dtype:
            raise ValueError(f"k dtype 불일치: {k.dtype} vs {self.dtype}")
        if k.device != self._device or v.device != self._device:
            raise ValueError(
                f"k·v device 불일치: {k.device}·{v.device} vs {self._device}")
        s_new = k.shape[2]
        if self.impl == "cat":
            prev_k, prev_v = self._k[layer], self._v[layer]
            self._k[layer] = k if prev_k is None else torch.cat([prev_k, k], dim=2)
            self._v[layer] = v if prev_v is None else torch.cat([prev_v, v], dim=2)
        else:
            if layer == 0:
                start = self._len
                end = start + s_new
                if end > self._max_seq:
                    raise ValueError(
                        f"prealloc 캐시 초과: 필요한 길이 {end} > max_seq {self._max_seq}")
                self._k[layer][:, :, start:end] = k
                self._v[layer][:, :, start:end] = v
                self._len = end
            else:
                start = self._len - s_new
                if start < 0:
                    raise ValueError("레이어 0보다 앞 레이어에 먼저 append했다")
                self._k[layer][:, :, start:start + s_new] = k
                self._v[layer][:, :, start:start + s_new] = v
        return self.view(layer)

    def view(self, layer: int) -> tuple[Tensor, Tensor]:
        """현재까지의 K, V 뷰. 아직 append하지 않은 레이어는 오류다."""
        if not 0 <= layer < self.cfg.num_hidden_layers:
            raise ValueError(f"layer가 범위를 벗어났다: {layer}")
        if self._k[layer] is None or self._v[layer] is None:
            raise ValueError(f"layer {layer}에 아직 append하지 않았다")
        if self.impl == "prealloc":
            return self._k[layer][:, :, :self._len], self._v[layer][:, :, :self._len]
        return self._k[layer], self._v[layer]

    def truncate(self, seq_len: int) -> None:
        """캐시를 seq_len 토큰까지 되긴다(ch11 투기적 디코딩의 되감기).

        거절이 나면 검증 때 늘어난 초안 토큰의 K, V를 버리고 replacement
        위치로 되돌려야 한다. prealloc은 길이만 줄이고, cat은 저장 텐스를
        잘라 복사한다. seq_len이 현재 길이보다 크거나 0 미만이면 오류다.
        """
        if seq_len < 0 or seq_len > self.seq_len:
            raise ValueError(
                f"되길 수 없는 길이: {seq_len} (현재 {self.seq_len})")
        if self.impl == "prealloc":
            self._len = seq_len
            return
        for layer in range(self.cfg.num_hidden_layers):
            if self._k[layer] is not None:
                self._k[layer] = self._k[layer][:, :, :seq_len]
                self._v[layer] = self._v[layer][:, :, :seq_len]

    @property
    def seq_len(self) -> int:
        """저장된 토큰 수(캐시에 들어 있는 위치 수)."""
        if self.impl == "prealloc":
            return self._len
        return 0 if self._k[0] is None else self._k[0].shape[2]

    @property
    def nbytes(self) -> int:
        """실제 길이만큼의 K, V 바이트. 공식(sim.kv_cache)과 비교하는 값이다."""
        from sim.kv_cache import kv_bytes

        return kv_bytes(layers=self.cfg.num_hidden_layers,
                        kv_heads=self.cfg.num_key_value_heads,
                        head_dim=self.cfg.head_dim,
                        seq=self.seq_len, batch=self.batch,
                        dtype=_dtype_name(self.dtype))

    @property
    def allocated_bytes(self) -> int:
        """잡아 둔 저장소 바이트. prealloc은 max_seq 기준, cat은 현재 길이 기준이다."""
        from sim.kv_cache import kv_bytes

        seq = self._max_seq if self.impl == "prealloc" else self.seq_len
        return kv_bytes(layers=self.cfg.num_hidden_layers,
                        kv_heads=self.cfg.num_key_value_heads,
                        head_dim=self.cfg.head_dim,
                        seq=seq, batch=self.batch,
                        dtype=_dtype_name(self.dtype))