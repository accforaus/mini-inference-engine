"""고정 크기 물리 블록에 레이어별 K, V를 저장하는 paged KV 캐시다.

물리 풀은 레이어마다 ``[num_blocks, block_size, H_kv, d]`` 모양이다. 캐시가
가진 블록 표의 순서대로 gather하면 contiguous 캐시와 같은 ``[B, H_kv, S, d]``
뷰가 된다. ``from_pool``과 ``fork``는 풀을 공유하고 표와 길이만 분리한다.
"""

from __future__ import annotations

import torch
from torch import Tensor

from mie.config import ModelConfig
from mie.kv.block_allocator import BlockAllocator
from mie.kv.block_table import BlockTable

__all__ = ["PagedKVCache"]


class PagedKVCache:
    """블록 단위 KV 저장소. append/view 규약은 ContiguousKVCache와 같다.

    배치 1을 지원한다. 일반 ID 목록을 ``set_block_table``에 주면 그 블록을
    할당기의 소유로 등록하고, ``BlockTable``을 주면 그 표의 참조를 그대로
    사용한다. 공유 블록에 쓰기 전에 다른 레이어의 데이터까지 모두 복사하는
    copy-on-write를 적용한다.
    """

    impl = "paged"

    def __init__(self, cfg: ModelConfig, block_size: int, num_blocks: int,
                 dtype: torch.dtype, device: str | torch.device = "cpu",
                 batch: int = 1, *, block_table=None, allocator: BlockAllocator | None = None):
        if type(block_size) is not int or block_size < 1:
            raise ValueError(f"block_size는 1 이상의 int여야 한다: {block_size!r}")
        if type(num_blocks) is not int or num_blocks < 1:
            raise ValueError(f"num_blocks는 1 이상의 int여야 한다: {num_blocks!r}")
        if batch != 1:
            raise ValueError(f"paged 캐시는 배치 1만 지원한다(받은 것: {batch})")
        self.cfg = cfg
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.dtype = dtype
        self.batch = batch
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self._device = dev
        shape = (num_blocks, block_size, cfg.num_key_value_heads, cfg.head_dim)
        self._k = [torch.empty(shape, dtype=dtype, device=dev)
                   for _ in range(cfg.num_hidden_layers)]
        self._v = [torch.empty(shape, dtype=dtype, device=dev)
                   for _ in range(cfg.num_hidden_layers)]
        if allocator is not None:
            if allocator.num_blocks != num_blocks or allocator.block_size != block_size:
                raise ValueError("할당기의 블록 수·크기가 캐시와 다르다")
            self._allocator = allocator
        else:
            self._allocator = BlockAllocator(num_blocks, block_size)
        self._table_obj: BlockTable | None = None
        self._table: list[int] = []
        # 일반 ID 목록을 set_block_table으로 등록할 때 이 캐시가 소유한 참조다.
        self._managed_ids: list[int] = []
        self._len = 0
        if block_table is not None:
            self.set_block_table(block_table)

    @classmethod
    def from_pool(cls, pool: "PagedKVCache", block_table,
                  start_len: int | None = 0) -> "PagedKVCache":
        """다른 캐시의 풀을 공유하는 요청 뷰를 만든다.

        ``block_table``이 BlockTable이면 그 표를 그대로 쓴다. 일반 ID 목록이면
        새 표를 만들고 각 블록에 공유 참조를 하나씩 더한다.
        """
        obj = cls.__new__(cls)
        obj.cfg = pool.cfg
        obj.block_size = pool.block_size
        obj.num_blocks = pool.num_blocks
        obj.dtype = pool.dtype
        obj.batch = pool.batch
        obj._device = pool._device
        obj._k = pool._k
        obj._v = pool._v
        obj._allocator = pool._allocator
        obj._table_obj = None
        obj._table = []
        obj._managed_ids = []
        obj._len = 0
        acquired: list[int] = []
        try:
            if isinstance(block_table, BlockTable):
                if block_table.allocator is not pool._allocator:
                    raise ValueError("블록 표와 풀의 할당기가 다르다")
                obj._table_obj = block_table
                obj._table = block_table._block_ids
                obj._len = block_table.seq_len if start_len is None else start_len
            else:
                ids = list(block_table)
                table = BlockTable(pool._allocator, pool.block_size)
                for bid in ids:
                    pool._allocator.use(bid)
                    acquired.append(bid)
                    table._append_owned(bid)
                table.set_length(
                    len(ids) * pool.block_size if start_len is None else start_len
                )
                obj._table_obj = table
                obj._table = table._block_ids
                obj._len = table.seq_len
            if type(obj._len) is not int or not 0 <= obj._len <= len(obj._table) * obj.block_size:
                raise ValueError("start_len이 블록 표 용량을 넘는다")
        except Exception:
            for bid in reversed(acquired):
                pool._allocator.release(bid)
            raise
        return obj

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def seq_len(self) -> int:
        return self._len

    @property
    def allocator(self) -> BlockAllocator:
        return self._allocator

    @property
    def block_table(self) -> list[int]:
        """어텐션이 읽을 물리 블록 ID 목록의 사본이다."""
        return list(self._table)

    @property
    def table(self) -> list[int]:
        return self.block_table

    @property
    def k_pool(self) -> list[Tensor]:
        """레이어별 K 물리 풀 목록이다."""
        return self._k

    @property
    def v_pool(self) -> list[Tensor]:
        """레이어별 V 물리 풀 목록이다."""
        return self._v

    def set_block_table(self, block_ids, *, start_len: int | None = None) -> None:
        """블록 표를 설정한다. 일반 ID 목록은 할당기 소유 참조도 등록한다."""
        old_table = self._table_obj
        old_managed = self._managed_ids
        old_allocator = self._allocator
        if isinstance(block_ids, BlockTable):
            next_allocator = block_ids.allocator
            if next_allocator.num_blocks != self.num_blocks \
                    or next_allocator.block_size != self.block_size:
                raise ValueError("블록 표와 캐시의 할당기가 다르다")
            ids = block_ids.block_ids
            new_table = block_ids
            new_len = block_ids.seq_len if start_len is None else start_len
        else:
            next_allocator = old_allocator
            ids = list(block_ids)
            new_table = None
            new_len = 0 if start_len is None else start_len
        for bid in ids:
            next_allocator._check(bid)
        if len(set(ids)) != len(ids):
            raise ValueError(f"블록 표에 중복이 있다: {ids}")
        if type(new_len) is not int or not 0 <= new_len <= len(ids) * self.block_size:
            raise ValueError("start_len이 블록 표 용량을 넘는다")

        old_refs = (old_table.block_ids if old_table is not None
                    else list(old_managed))
        old_ref_allocator = (old_table.allocator if old_table is not None
                             else old_allocator)
        same_table = old_table is not None and old_table is new_table
        old_table_ids = old_table.block_ids if old_table is not None else []
        old_table_len = old_table.seq_len if old_table is not None else 0

        allocators = []
        for allocator in (old_allocator, old_ref_allocator, next_allocator):
            if all(allocator is not item for item in allocators):
                allocators.append(allocator)
        snapshots = [
            (allocator, allocator.refcounts, allocator.free_blocks,
             tuple(allocator._in_free))
            for allocator in allocators
        ]
        preserved = set(old_refs) if new_table is None \
            and old_ref_allocator is next_allocator else set()
        try:
            if new_table is None:
                for bid in ids:
                    if bid in preserved:
                        continue
                    # 겹치는 블록은 기존 참조를 유지하고 새 블록만 획득한다.
                    if next_allocator.is_free(bid):
                        next_allocator.use(bid)
            if not same_table:
                for bid in old_refs:
                    if new_table is not None or bid not in ids:
                        old_ref_allocator.release(bid)
                if old_table is not None:
                    old_table._block_ids.clear()
                    old_table._length = 0
        except Exception:
            for allocator, refcounts, free, in_free in snapshots:
                allocator._refcount[:] = refcounts
                allocator._free.clear()
                allocator._free.extend(free)
                allocator._in_free[:] = in_free
            if old_table is not None and not same_table:
                old_table._block_ids[:] = old_table_ids
                old_table._length = old_table_len
            raise

        self._allocator = next_allocator
        if new_table is None:
            self._table_obj = None
            self._table = list(ids)
            self._managed_ids = list(ids)
        else:
            self._table_obj = new_table
            self._table = new_table._block_ids
            self._managed_ids = []
        self._len = new_len

    def _ensure_capacity(self, n_blocks: int) -> None:
        if n_blocks <= len(self._table):
            return
        if self._table_obj is not None:
            self._table_obj.ensure_capacity(n_blocks)
            return
        new_ids: list[int] = []
        try:
            while len(self._table) < n_blocks:
                bid = self._allocator.allocate()
                new_ids.append(bid)
                self._table.append(bid)
                self._managed_ids.append(bid)
        except Exception:
            for bid in reversed(new_ids):
                self._table.remove(bid)
                self._managed_ids.remove(bid)
                self._allocator.release(bid)
            raise

    def _copy_block(self, old_bid: int, new_bid: int) -> None:
        # 한 블록을 여러 레이어가 공유하므로 모든 레이어를 함께 복사해야 한다.
        # layer 0만 복사하면 다음 레이어 append 때 이전 데이터가 남는다.
        for layer in range(self.cfg.num_hidden_layers):
            self._k[layer][new_bid].copy_(self._k[layer][old_bid])
            self._v[layer][new_bid].copy_(self._v[layer][old_bid])

    def _cow_if_needed(self, index: int) -> None:
        bid = self._table[index]
        if self._allocator.refcount(bid) <= 1:
            return
        new_bid = self._allocator.allocate()
        try:
            self._copy_block(bid, new_bid)
            if self._table_obj is not None:
                self._table_obj._replace(index, new_bid)
            else:
                self._allocator.release(bid)
                self._table[index] = new_bid
                self._managed_ids[index] = new_bid
        except Exception:
            # _replace가 성공한 뒤의 예외는 없도록 검증한다. 실패 전 단계에서는
            # 새 블록만 반환해 원래 표와 참조를 유지한다.
            if self._allocator.refcount(new_bid) > 0 and new_bid not in self._table:
                self._allocator.release(new_bid)
            raise

    @staticmethod
    def _vector(value: Tensor) -> Tensor:
        if value.ndim == 2:
            return value
        if value.ndim == 3 and value.shape[0] == 1:
            return value[0]
        if value.ndim == 4 and value.shape[0] == 1 and value.shape[2] == 1:
            return value[0, :, 0, :]
        raise ValueError(f"블록 한 칸에 넣을 K/V 모양이 아니다: {tuple(value.shape)}")

    def _write_one(self, layer: int, bid: int, offset: int, k: Tensor, v: Tensor) -> None:
        if not 0 <= offset < self.block_size:
            raise ValueError(f"블록 오프셋이 범위를 벗어났다: {offset}")
        self._allocator._check(bid)
        kv = self._vector(k)
        vv = self._vector(v)
        if kv.shape != vv.shape or kv.shape != (self.cfg.num_key_value_heads, self.cfg.head_dim):
            raise ValueError("K/V 벡터 모양이 cfg와 다르다")
        if kv.dtype != self.dtype or vv.dtype != self.dtype:
            raise ValueError("K/V dtype이 캐시와 다르다")
        if kv.device != self._device or vv.device != self._device:
            raise ValueError("K/V device가 캐시와 다르다")
        if bid in self._table:
            index = self._table.index(bid)
            self._cow_if_needed(index)
            bid = self._table[index]
        self._k[layer][bid, offset] = kv
        self._v[layer][bid, offset] = vv

    def write(self, layer: int, *args) -> None:
        """한 칸을 쓴다.

        ``write(layer, block_id, offset, k, v)``와
        ``write(layer, position, k, v)`` 두 형식을 받는다. 후자는 현재 블록
        표의 논리 위치로 물리 블록을 찾는다.
        """
        if not 0 <= layer < self.cfg.num_hidden_layers:
            raise ValueError(f"layer가 범위를 벗어났다: {layer}")
        if len(args) == 4:
            bid, offset, k, v = args
            self._write_one(layer, bid, offset, k, v)
            return
        if len(args) == 3:
            position, k, v = args
            if type(position) is not int or position < 0:
                raise ValueError(f"position은 0 이상이어야 한다: {position!r}")
            index = position // self.block_size
            self._ensure_capacity(index + 1)
            self._write_one(layer, self._table[index], position % self.block_size, k, v)
            if layer == 0:
                self._len = max(self._len, position + 1)
            return
        raise TypeError("write는 (layer, block_id, offset, k, v) 또는 (layer, position, k, v) 형식을 쓴다")

    def append(self, layer: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """k, v를 붙이고 현재 길이까지 gather한 K, V 뷰를 돌려준다.

        입력은 대상 풀과 겹치지 않아야 한다.
        """
        if not 0 <= layer < self.cfg.num_hidden_layers:
            raise ValueError(f"layer가 범위를 벗어났다: {layer}")
        if k.shape != v.shape:
            raise ValueError(f"k·v 모양 불일치: {k.shape} vs {v.shape}")
        if len(k.shape) != 4 or k.shape[0] != self.batch \
                or k.shape[1] != self.cfg.num_key_value_heads or k.shape[3] != self.cfg.head_dim:
            raise ValueError(f"k 모양이 [B, H_kv, s_new, d] 규약과 다르다: {tuple(k.shape)}")
        if k.dtype != self.dtype or v.dtype != self.dtype:
            raise ValueError("k·v dtype이 캐시와 다르다")
        if k.device != self._device or v.device != self._device:
            raise ValueError("k·v device가 캐시와 다르다")
        s_new = k.shape[2]
        old_len = self._len
        if layer == 0:
            start = old_len
        else:
            start = old_len - s_new
            if start < 0:
                raise ValueError("레이어 0보다 앞 레이어에 먼저 append했다")
        end = start + s_new
        self._ensure_capacity((end + self.block_size - 1) // self.block_size)
        if end > start:
            first_block = start // self.block_size
            last_block = (end - 1) // self.block_size
            for index in range(first_block, last_block + 1):
                self._cow_if_needed(index)
                bid = self._table[index]
                block_start = index * self.block_size
                segment_start = max(start, block_start)
                segment_end = min(end, block_start + self.block_size)
                offset = segment_start - block_start
                length = segment_end - segment_start
                source_start = segment_start - start
                source_end = source_start + length
                self._k[layer][bid, offset:offset + length].copy_(
                    k[0, :, source_start:source_end].transpose(0, 1)
                )
                self._v[layer][bid, offset:offset + length].copy_(
                    v[0, :, source_start:source_end].transpose(0, 1)
                )
        if layer == 0:
            self._len = end
        return self.view(layer)

    def gather(self, layer: int, block_table=None, seq_len: int | None = None
               ) -> tuple[Tensor, Tensor]:
        """블록 표 순서로 K, V를 gather한다."""
        if not 0 <= layer < self.cfg.num_hidden_layers:
            raise ValueError(f"layer가 범위를 벗어났다: {layer}")
        if block_table is None:
            ids = self._table
        elif isinstance(block_table, BlockTable):
            ids = block_table.block_ids
        elif hasattr(block_table, "block_ids"):
            ids = list(block_table.block_ids)
        else:
            ids = list(block_table)
        length = self._len if seq_len is None else seq_len
        if type(length) is not int or not 0 <= length <= len(ids) * self.block_size:
            raise ValueError("gather 길이가 블록 표 용량을 넘는다")
        n_blocks = (length + self.block_size - 1) // self.block_size
        selected = ids[:n_blocks]
        kv_shape = (self.cfg.num_key_value_heads, self.cfg.head_dim)
        if not selected:
            empty = torch.empty(1, self.cfg.num_key_value_heads, 0, self.cfg.head_dim,
                                dtype=self.dtype, device=self._device)
            return empty, empty.clone()
        k_all = self._k[layer][selected].reshape(-1, *kv_shape)
        v_all = self._v[layer][selected].reshape(-1, *kv_shape)
        k_view = k_all.transpose(0, 1).unsqueeze(0)[:, :, :length]
        v_view = v_all.transpose(0, 1).unsqueeze(0)[:, :, :length]
        return k_view, v_view

    def view(self, layer: int) -> tuple[Tensor, Tensor]:
        return self.gather(layer)

    def fork(self) -> "PagedKVCache":
        """같은 풀을 공유하지만 독립적인 블록 표와 길이를 갖는 캐시를 만든다."""
        if self._table_obj is not None:
            table = self._table_obj.fork()
        else:
            table = BlockTable(self._allocator, self.block_size)
            used: list[int] = []
            try:
                for bid in self._table:
                    self._allocator.use(bid)
                    used.append(bid)
                    table._append_owned(bid)
            except Exception:
                for bid in reversed(used):
                    self._allocator.release(bid)
                raise
            table.set_length(self._len)
        return self.from_pool(self, table, start_len=self._len)

    def free(self) -> None:
        """이 캐시가 소유한 블록 참조를 반환한다."""
        if self._table_obj is not None:
            self._table_obj.free()
        else:
            for bid in self._managed_ids:
                self._allocator.release(bid)
        self._table_obj = None
        self._table = []
        self._managed_ids = []
        self._len = 0
