"""ch10 블록 할당기: prefix cache의 LRU 축출이 위에 얹힌다.

free 목록은 deque 하나다. 앞쪽(head)이 가장 먼저 release된 블록(LRU),
뒤쪽(tail)이 가장 나중에 release된 블록(MRU)이다. allocate는 head에서 뺀다.
참조 횟수(refcount)가 0이 된 블록만 free 목록에 들어가고, 할당하면 참조 1개를 받는다.
use는 참조를 하나 더 하고(공유), release는 참조를 하나 뺀다(0이 되면 free로).
"""

from collections import deque

__all__ = ["BlockAllocator", "NoFreeBlocksError"]


class NoFreeBlocksError(Exception):
    """free 목록이 빌 때(할당할 블록이 없을 때)."""


class BlockAllocator:
    """고정 개수의 블록을 할당·반환한다. 축출 정책 자체는 모르고 free 목록 순서만 지킨다.

    - allocate(): free 목록 앞(LRU)에서 하나를 꺼내 참조 1개를 받고 돌려준다. 없으면 오류.
    - use(bid): 참조를 하나 더한다. free 목록에 있으면 빼낸다(공유되는 블록).
    - release(bid): 참조를 하나 뺀다. 0이 되면 free 목록 뒤(MRU)에 넣는다.
    """

    def __init__(self, num_blocks: int, block_size: int):
        if num_blocks < 1:
            raise ValueError(f"num_blocks는 1 이상이어야 한다: {num_blocks}")
        if block_size < 1:
            raise ValueError(f"block_size는 1 이상이어야 한다: {block_size}")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free = deque(range(num_blocks))  # head = LRU(가장 먼저 반환), tail = MRU
        self._refcount = [0] * num_blocks
        self._in_free = [True] * num_blocks

    def _check(self, bid: int) -> None:
        if not 0 <= bid < self.num_blocks:
            raise ValueError(f"블록 id가 범위를 벗어났다: {bid}")

    def allocate(self) -> int:
        if not self._free:
            raise NoFreeBlocksError(
                f"free 블록이 없다(num_blocks={self.num_blocks})")
        bid = self._free.popleft()
        self._in_free[bid] = False
        self._refcount[bid] = 1
        return bid

    def use(self, bid: int) -> None:
        """참조 하나를 더한다. free 목록에 있는 블록이면 빼낸다."""
        self._check(bid)
        self._refcount[bid] += 1
        if self._in_free[bid]:
            self._free.remove(bid)
            self._in_free[bid] = False

    def release(self, bid: int) -> None:
        """참조 하나를 뺀다. 0이 되면 free 목록 뒤(MRU)에 넣는다."""
        self._check(bid)
        if self._refcount[bid] <= 0:
            raise ValueError(f"참조 0인 블록을 release했다: {bid}")
        self._refcount[bid] -= 1
        if self._refcount[bid] == 0 and not self._in_free[bid]:
            self._free.append(bid)
            self._in_free[bid] = True

    def refcount(self, bid: int) -> int:
        self._check(bid)
        return self._refcount[bid]

    def usage(self) -> dict[int, int]:
        """참조를 가진 블록들 {bid: refcount}."""
        return {bid: rc for bid, rc in enumerate(self._refcount) if rc > 0}