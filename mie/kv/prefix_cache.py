"""ch10 prefix cache: 블록 해시 체인, 블록 재사용, LRU 축출.

블록 해시는 체인다: h_j = hash(h_{j-1}, 블록 j의 토큰). 첫 블록의 부모는 없다(genesis).
앞부분이 통째로 같아야 같은 해시가 되고, 한 토큰이 달라지면 그 블록부터 해시가 전부 달라진다.
해시는 꽉 찬 블록에만 붙는다(뒤의 반쪽 블록은 다른 요청과 공유할 수 없다).

적중은 해시가 가리키는 블록을 그대로 쓰는 것이다. 블록 내용은 해시에 묶여 있으므로
(내용 해시) 같은 해시의 블록은 어느 요청이 썼든 같은 KV를 가진다. 참조 횟수가 0인
블록만 free 목록으로 돌아간다. 블록이 다른 내용으로 새로 할당되면 낡은 해시 항목을
잊는다(재사용에 의한 LRU 축출). 축출 후에도 같은 앞부분을 다시 물으면 재계산으로
정상 등록되고, 적중 경로는 깨지지 않는다.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

from mie.kv.block_allocator import BlockAllocator

__all__ = ["PrefillPlan", "PrefixCache", "block_hashes", "expected_hit_rate"]

# block_hashes 단독 호출의 기본 블록 크기. PrefixCache는 자기 block_size를 넘긴다.
DEFAULT_BLOCK_SIZE = 8


def block_hashes(parent_hash: str | None, tokens: Sequence[int],
                 block_size: int = DEFAULT_BLOCK_SIZE) -> list[str]:
    """꽉 찬 블록의 해시 목록. 첫 블록의 부모 해시는 parent_hash다(genesis면 None).

    h_j = sha256("이전 해시:쉼표로 잇은 블록 토큰"). 뒤의 반쪽 블록에는 해시를 붙이지 않는다.
    """
    if block_size < 1:
        raise ValueError(f"block_size는 1 이상이어야 한다: {block_size}")
    hashes: list[str] = []
    prev = parent_hash if parent_hash is not None else ""
    block: list[int] = []
    for token in tokens:
        block.append(int(token))
        if len(block) == block_size:
            payload = f"{prev}:{','.join(str(t) for t in block)}"
            prev = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            hashes.append(prev)
            block = []
    return hashes


def expected_hit_rate(shared: int, prompt: int, block: int) -> float:
    """기대 적중률 = floor(min(shared, prompt) / block) * block / prompt.

    해시는 꽉 찬 블록에만 붙으므로 공통 앞부분 길이를 블록 크기의 배수로 내린다.
    내림을 빼면 계산값과 실측 적중률이 블록 경계만큼 어긋난다.
    """
    if block < 1:
        raise ValueError(f"block는 1 이상이어야 한다: {block}")
    if prompt < 1:
        raise ValueError(f"prompt는 1 이상이어야 한다: {prompt}")
    covered = (min(shared, prompt) // block) * block
    return covered / prompt


@dataclass
class PrefillPlan:
    """lookup_and_allocate 결과: prefill에 쓸 블록과 시작 위치.

    - hit_block_ids: 해시 적중으로 그대로 쓰는 블록(연속 앞부분).
    - new_block_ids: 새로 할당한 블록(꽉 찬 블록들 + 뒤의 반쪽 블록 하나, 있을 때만).
    - block_ids: 요청이 쓰는 모든 블록(hit + new, 반쪽 블록 포함).
    - hashes: 꽉 찬 블록들의 해시(블록 순서대로). block_ids의 앞부분과 같은 개수다.
    - last_hash: 마지막 꽉 찬 블록의 해시. 꽉 찬 블록이 없으면 None.
    - start_pos: prefill 시작 위치 = len(hit_block_ids) * block_size.
    """

    hit_block_ids: list[int]
    new_block_ids: list[int]
    block_ids: list[int]
    hashes: list[str]
    last_hash: str | None
    start_pos: int


class PrefixCache:
    """블록 해시 → 블록 매핑과 LRU 축출을 가진 prefix cache.

    조회는 해시 체이의 연속-prefix 적중만 인정한다(중간 한 블록이라도 비면 그 뒤는
    전부 miss: KV 위치가 앞 블록에 묶이기 때문이다). 새 블록을 할당할 때는 그 블록의
    낡은 해시 항목을 잊는다. 참조 횟수로 보호된 블록(아직 쓰는 요청이 있는 블록)은
    free 목록에 없으므로 절대 다른 내용으로 재할당되지 않는다.
    """

    def __init__(self, num_blocks: int, block_size: int):
        if block_size < 1:
            raise ValueError(f"block_size는 1 이상이어야 한다: {block_size}")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks, block_size)
        self._hash_to_block: dict[str, int] = {}
        self._block_hash: dict[int, str] = {}

    @property
    def block_hashes(self) -> list[str]:
        """현재 등록된 블록 해시(등록 순서)."""
        return list(self._hash_to_block)

    def _forget(self, bid: int) -> None:
        """블록이 가진 hash 항목을 잊는다(새 내용으로 재할당될 때)."""
        h = self._block_hash.pop(bid, None)
        if h is not None and self._hash_to_block.get(h) == bid:
            del self._hash_to_block[h]

    def lookup_and_allocate(self, tokens: Sequence[int]) -> PrefillPlan:
        """프롬프트의 블록 해시를 조회하고, 필요한 블록을 할당해 계획을 돌려준다.

        적중 블록은 인용(refcount +1, free 목록에서 제거)하고, 새 블록은 free 목록
        앞(LRU)에서 꺼낸다. free 목록이 비면 NoFreeBlocksError가 난다.
        """
        tokens = list(tokens)
        hashes = block_hashes(None, tokens, self.block_size)
        allocator_snapshot = (
            self.allocator.refcounts,
            self.allocator.free_blocks,
            tuple(self.allocator._in_free),
        )
        hash_snapshot = dict(self._hash_to_block)
        block_hash_snapshot = dict(self._block_hash)
        try:
            hit_ids: list[int] = []
            for h in hashes:
                bid = self._hash_to_block.get(h)
                if bid is None:
                    break  # 해시 체인은 연속이다: 한 블록이 miss면 그 뒤도 전부 miss
                hit_ids.append(bid)
            n_new_full = len(hashes) - len(hit_ids)
            remainder = len(tokens) - len(hashes) * self.block_size
            n_new = n_new_full + (1 if remainder > 0 else 0)
            for bid in hit_ids:
                self.allocator.use(bid)  # 적중 블록은 인용한다(먼저: free 목록에서 빼야 한다)
            new_ids: list[int] = []
            for _ in range(n_new):
                bid = self.allocator.allocate()
                self._forget(bid)  # 낡은 해시 항목을 잊는다(재사용에 의한 LRU 축출)
                new_ids.append(bid)
            return PrefillPlan(
                hit_block_ids=hit_ids,
                new_block_ids=new_ids,
                block_ids=hit_ids + new_ids,
                hashes=hashes,
                last_hash=hashes[-1] if hashes else None,
                start_pos=len(hit_ids) * self.block_size,
            )
        except Exception:
            refcounts, free_blocks, in_free = allocator_snapshot
            self.allocator._refcount[:] = refcounts
            self.allocator._free.clear()
            self.allocator._free.extend(free_blocks)
            self.allocator._in_free[:] = in_free
            self._hash_to_block = hash_snapshot
            self._block_hash = block_hash_snapshot
            raise

    def register(self, plan: PrefillPlan) -> None:
        """prefill이 끝난 뒤 꽉 찬 블록들의 해시를 등록한다. 반쪽 블록은 등록하지 않는다."""
        for j, h in enumerate(plan.hashes):
            bid = plan.block_ids[j]
            old = self._hash_to_block.get(h)
            if old is not None and old != bid:
                self._forget(old)  # 같은 해시의 낡은 블록 엔트리는 하나만 남긴다
            self._hash_to_block[h] = bid
            self._block_hash[bid] = h

    def release(self, plan: PrefillPlan) -> None:
        """요청이 끝난 뒤 블록을 반환한다. 해시 항목은 남는다(블록을 다시 쓸 때 잊는다)."""
        for bid in reversed(plan.block_ids):
            self.allocator.release(bid)

    def allocate_extra(self, n: int) -> list[int]:
        """decode가 프리픽스 블록을 넘어 갈 때 쓰는 블록 n개를 할당한다.

        해시 표에 등록하지 않는다(생성 토큰의 블록은 다른 요청과 공유하지 않는다).
        낡은 해시 항목이 있으면 잊는다.
        """
        ids: list[int] = []
        for _ in range(n):
            bid = self.allocator.allocate()
            self._forget(bid)
            ids.append(bid)
        return ids