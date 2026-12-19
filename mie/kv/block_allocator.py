"""고정 크기의 물리 블록을 할당하고 참조 횟수를 관리한다.

``allocate``는 새로 하나의 요청이 블록을 차지할 때 호출하고, ``use``는 이미
사용 중인 블록을 다른 요청이 공유할 때 호출한다. 참조가 0이 된 블록만 free
목록에 돌아오므로 같은 블록을 두 요청에 동시에 할당하지 않는다.
"""

from collections import deque

__all__ = ["BlockAllocator", "NoFreeBlocksError"]


class NoFreeBlocksError(Exception):
    """할당할 수 있는 무료 물리 블록이 없다."""


class BlockAllocator:
    """블록 ID와 참조 횟수를 고정된 개수 안에서 관리한다.

    free 목록의 head는 가장 최근에 반환된 블록이 아니라 LRU 쪽이다. ch10의
    prefix cache가 같은 순서를 축출 후보로 사용하기 때문에 allocate는 head에서
    꺼내고 release는 tail에 넣는다.
    """

    def __init__(self, num_blocks: int, block_size: int):
        if type(num_blocks) is not int or num_blocks < 1:
            raise ValueError(f"num_blocks는 1 이상의 int여야 한다: {num_blocks!r}")
        if type(block_size) is not int or block_size < 1:
            raise ValueError(f"block_size는 1 이상의 int여야 한다: {block_size!r}")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free = deque(range(num_blocks))
        self._refcount = [0] * num_blocks
        self._in_free = [True] * num_blocks

    def _check(self, bid: int) -> None:
        if type(bid) is not int or not 0 <= bid < self.num_blocks:
            raise ValueError(f"블록 id가 범위를 벗어났다: {bid!r}")

    def allocate(self) -> int:
        """무료 블록 하나를 꺼내 참조 1개를 주고 그 ID를 돌려준다."""
        if not self._free:
            raise NoFreeBlocksError(f"free 블록이 없다(num_blocks={self.num_blocks})")
        bid = self._free.popleft()
        self._in_free[bid] = False
        self._refcount[bid] = 1
        return bid

    def use(self, bid: int) -> None:
        """블록에 참조 하나를 더한다.

        prefix cache가 release된 블록을 다시 고정할 수도 있으므로 참조 0인
        무료 블록도 허용한다. 이 경우 free 목록에서 빼낸다.
        """
        self._check(bid)
        self._refcount[bid] += 1
        if self._in_free[bid]:
            self._free.remove(bid)
            self._in_free[bid] = False

    def release(self, bid: int) -> None:
        """블록에서 참조 하나를 뺀다. 마지막 참조가 끝나면 free 목록에 넣는다."""
        self._check(bid)
        if self._refcount[bid] <= 0:
            raise ValueError(f"참조 0인 블록을 release했다: {bid}")
        self._refcount[bid] -= 1
        if self._refcount[bid] == 0 and not self._in_free[bid]:
            self._free.append(bid)
            self._in_free[bid] = True

    def refcount(self, bid: int) -> int:
        """특정 블록을 참조하는 요청 수를 돌려준다."""
        self._check(bid)
        return self._refcount[bid]

    def usage(self) -> dict[int, int]:
        """참조가 남아 있는 블록만 ``{block_id: refcount}``로 돌려준다."""
        return {bid: rc for bid, rc in enumerate(self._refcount) if rc > 0}

    @property
    def free_count(self) -> int:
        """아직 할당할 수 있는 물리 블록 수."""
        return len(self._free)

    @property
    def free_blocks(self) -> tuple[int, ...]:
        """free 목록을 LRU 순서로 돌려준다."""
        return tuple(self._free)

    @property
    def refcounts(self) -> tuple[int, ...]:
        """블록 ID 순서의 참조 횟수를 돌려준다."""
        return tuple(self._refcount)

    def is_free(self, bid: int) -> bool:
        self._check(bid)
        return self._in_free[bid]
