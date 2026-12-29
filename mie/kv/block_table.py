"""요청 한 개의 논리 블록을 물리 블록 ID로 대응시키는 표다."""

from __future__ import annotations

from mie.kv.block_allocator import BlockAllocator

__all__ = ["BlockTable"]


class BlockTable:
    """할당기에서 소유권을 넘겨받은 물리 블록 ID 목록을 관리한다.

    ``append(block_id)``는 이미 ``allocate``로 얻은 블록의 소유권을 표에
    넣는다. ``append()``는 새 블록을 하나 할당하고, ``append_tokens(n)``는
    논리 길이를 ``n``토큰만큼 늘리며 필요한 블록만 할당한다.
    ``fork``는 같은 물리 블록을 공유하되 각 표가 참조를 하나씩 갖게 한다.
    """

    def __init__(self, allocator: BlockAllocator, block_size: int | None = None):
        if not isinstance(allocator, BlockAllocator):
            raise TypeError("allocator는 BlockAllocator여야 한다")
        self.allocator = allocator
        self.block_size = allocator.block_size if block_size is None else block_size
        if type(self.block_size) is not int or self.block_size < 1:
            raise ValueError(f"block_size는 1 이상의 int여야 한다: {self.block_size!r}")
        if self.block_size != allocator.block_size:
            raise ValueError("블록 표와 할당기의 block_size가 다르다")
        self._block_ids: list[int] = []
        self._length = 0

    @property
    def block_ids(self) -> list[int]:
        """물리 블록 ID 목록의 사본을 돌려준다."""
        return list(self._block_ids)

    @property
    def blocks(self) -> list[int]:
        """``block_ids``와 같은 별칭이다."""
        return self.block_ids

    @property
    def seq_len(self) -> int:
        """현재 저장한 논리 토큰 수다."""
        return self._length

    @property
    def length(self) -> int:
        return self._length

    @property
    def capacity(self) -> int:
        return len(self._block_ids) * self.block_size

    def __len__(self) -> int:
        return len(self._block_ids)

    def __iter__(self):
        return iter(self._block_ids)

    def _check_owned(self, bid: int) -> None:
        self.allocator._check(bid)
        if self.allocator.refcount(bid) < 1:
            raise ValueError(f"소유 참조가 없는 블록이다: {bid}")
        if bid in self._block_ids:
            raise ValueError(f"블록 표에 같은 블록이 중복됐다: {bid}")

    def _append_owned(self, bid: int) -> None:
        self._check_owned(bid)
        self._block_ids.append(bid)

    def append(self, block_id: int | None = None, *, tokens: int | None = None) -> int | list[int]:
        """블록 하나를 표에 추가하거나 ``tokens``개 분량만 늘린다.

        기존 블록 ID를 넘기면 그 소유 참조를 표가 이어받는다. 인자 없이
        호출하면 새 물리 블록을 할당한다. 토큰 수만 지정하려면 ``tokens=``를
        사용하거나 ``append_tokens``를 호출한다.
        """
        if tokens is not None:
            if block_id is not None:
                raise TypeError("block_id와 tokens를 함께 주지 않는다")
            return self.append_tokens(tokens)
        if block_id is None:
            bid = self.allocator.allocate()
            try:
                self._append_owned(bid)
            except Exception:
                self.allocator.release(bid)
                raise
            self._length = max(self._length, self.capacity)
            return bid
        self._append_owned(block_id)
        self._length = max(self._length, self.capacity)
        return block_id

    def append_block(self, block_id: int) -> int:
        """``append(block_id)``의 명시적 별칭이다."""
        return self.append(block_id)  # type: ignore[return-value]

    def append_tokens(self, n_tokens: int = 1) -> list[int]:
        """논리 길이를 늘리고 필요한 새 블록 ID 목록을 돌려준다.

        할당 중간에 free 블록이 부족해지면 방금 할당한 블록을 모두 반환하고
        원래 표와 길이를 유지한다.
        """
        if type(n_tokens) is not int or n_tokens < 0:
            raise ValueError(f"n_tokens는 0 이상의 int여야 한다: {n_tokens!r}")
        new_length = self._length + n_tokens
        required = (new_length + self.block_size - 1) // self.block_size
        new_ids: list[int] = []
        try:
            while len(self._block_ids) < required:
                bid = self.allocator.allocate()
                new_ids.append(bid)
                self._append_owned(bid)
        except Exception:
            for bid in reversed(new_ids):
                self._block_ids.remove(bid)
                self.allocator.release(bid)
            raise
        self._length = new_length
        return new_ids

    def ensure_capacity(self, n_blocks: int) -> list[int]:
        """총 블록 수가 ``n_blocks`` 이상이 되도록 할당한다."""
        if type(n_blocks) is not int or n_blocks < 0:
            raise ValueError(f"n_blocks는 0 이상의 int여야 한다: {n_blocks!r}")
        new_ids: list[int] = []
        try:
            while len(self._block_ids) < n_blocks:
                bid = self.allocator.allocate()
                new_ids.append(bid)
                self._append_owned(bid)
        except Exception:
            for bid in reversed(new_ids):
                self._block_ids.remove(bid)
                self.allocator.release(bid)
            raise
        return new_ids

    def set_length(self, length: int) -> None:
        """논리 길이를 현재 할당된 용량 안에서 바꾼다."""
        if type(length) is not int or not 0 <= length <= self.capacity:
            raise ValueError(f"length는 0부터 capacity까지여야 한다: {length!r}")
        self._length = length

    def _replace(self, index: int, new_bid: int) -> None:
        """CoW 중 한 표의 물리 블록만 바꾼다. 새 블록은 이미 할당된 상태다."""
        if not 0 <= index < len(self._block_ids):
            raise IndexError(f"블록 표 인덱스가 범위를 벗어났다: {index}")
        old_bid = self._block_ids[index]
        if new_bid == old_bid:
            return
        self.allocator._check(new_bid)
        if self.allocator.refcount(new_bid) < 1:
            raise ValueError(f"새 블록에 소유 참조가 없다: {new_bid}")
        if new_bid in self._block_ids:
            raise ValueError(f"새 블록이 표에 이미 있다: {new_bid}")
        self._block_ids[index] = new_bid
        self.allocator.release(old_bid)

    def fork(self) -> "BlockTable":
        """같은 물리 블록을 공유하는 독립 표를 만든다."""
        forked = BlockTable(self.allocator, self.block_size)
        used: list[int] = []
        try:
            for bid in self._block_ids:
                self.allocator.use(bid)
                used.append(bid)
                forked._block_ids.append(bid)
        except Exception:
            for bid in reversed(used):
                self.allocator.release(bid)
            raise
        forked._length = self._length
        return forked

    def free(self) -> None:
        """이 표가 보유한 참조를 뒤에서부터 반환하고 표를 비운다."""
        for bid in reversed(self._block_ids):
            self.allocator.release(bid)
        self._block_ids.clear()
        self._length = 0
