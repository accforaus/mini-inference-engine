"""PagedAttention 블록 풀·fork·단편화 계산의 작은 시뮬레이터다.

실제 텐서는 만들지 않고 ``BlockAllocator``와 ``BlockTable``의 상태만 조작한다.
``fragmentation_stats``는 연속 할당의 internal과 paged 마지막 블록 내부의
internal을 따로 계산한다.
"""

from __future__ import annotations

import math
from numbers import Real

from mie.kv.block_allocator import BlockAllocator
from mie.kv.block_table import BlockTable

__all__ = [
    "allocate_blocks",
    "append_token",
    "create_pool",
    "free_sequence",
    "fork_sequence",
    "fragmentation_stats",
    "current_fragmentation_stats",
    "time_weighted_fragmentation_stats",
]


def create_pool(num_blocks: int, block_size: int) -> BlockAllocator:
    """시뮬레이션에 쓸 고정 블록 풀을 만든다."""
    return BlockAllocator(num_blocks, block_size)


def allocate_blocks(pool: BlockAllocator, count: int) -> list[int]:
    """블록 ``count``개를 순서대로 할당한다. 중간에 실패하면 새 할당을 되돌린다."""
    if type(count) is not int or count < 0:
        raise ValueError(f"count는 0 이상의 int여야 한다: {count!r}")
    ids: list[int] = []
    try:
        for _ in range(count):
            ids.append(pool.allocate())
    except Exception:
        for bid in reversed(ids):
            pool.release(bid)
        raise
    return ids


def _table_arg(pool_or_table, table_or_token=None):
    if isinstance(pool_or_table, BlockTable):
        return pool_or_table
    if isinstance(table_or_token, BlockTable):
        return table_or_token
    raise TypeError("BlockTable이 필요하다")


def append_token(pool, table=None, token: int = 0) -> int:
    """시퀀스에 토큰 하나를 추가하고 그 토큰이 들어간 물리 블록 ID를 돌려준다.

    ``append_token(pool, table)``과 ``append_token(table)`` 형식을 모두 받는다.
    토큰 값은 시뮬레이션 상태에 영향을 주지 않는다.
    """
    del token  # 길이와 블록 표만 시뮬레이션한다.
    actual = _table_arg(pool, table)
    actual.append_tokens(1)
    return actual.block_ids[-1]


def fork_sequence(pool, table=None) -> BlockTable:
    """시퀀스의 블록 표를 공유 참조로 fork한다."""
    return _table_arg(pool, table).fork()


def free_sequence(pool, table=None) -> None:
    """시퀀스가 보유한 블록 참조를 모두 반환한다."""
    _table_arg(pool, table).free()


def _length_list(values, name: str) -> list[int]:
    if isinstance(values, dict):
        values = list(values.values())
    result = list(values)
    for value in result:
        if type(value) is not int or value < 0:
            raise ValueError(f"{name}은 0 이상의 int 목록이어야 한다: {values!r}")
    return result


def fragmentation_stats(lengths, block_size: int, *, max_lengths=None,
                        current_lengths=None) -> dict[str, int]:
    """요청 길이 목록에서 낭비 세 분류와 paged internal을 계산한다.

    - ``reserved``: 최종 길이에서 현재 길이를 뺀 미래 예약분.
    - ``internal``: 연속 할당이 최대 길이까지 예약하고 남은 칸.
    - ``paged_internal``: 각 요청의 마지막 블록 안에만 남은 칸.
    - ``external``: 같은 크기의 블록을 쓰므로 항상 0.

    ``max_lengths``를 생략하면 최종 길이와 같다고 보고 internal을 0으로 계산한다.
    ``current_lengths``를 생략하면 현재 길이가 최종 길이와 같다고 본다.
    """
    if type(block_size) is not int or block_size < 1:
        raise ValueError(f"block_size는 1 이상의 int여야 한다: {block_size!r}")
    final = _length_list(lengths, "lengths")
    maximum = final.copy() if max_lengths is None else _length_list(max_lengths, "max_lengths")
    current = final.copy() if current_lengths is None else _length_list(current_lengths, "current_lengths")
    if not (len(final) == len(maximum) == len(current)):
        raise ValueError("lengths·max_lengths·current_lengths의 길이가 다르다")
    if any(m < f for m, f in zip(maximum, final)):
        raise ValueError("max_lengths는 lengths보다 작을 수 없다")
    if any(c > f for c, f in zip(current, final)):
        raise ValueError("current_lengths는 lengths보다 클 수 없다")
    reserved = sum(f - c for f, c in zip(final, current))
    internal = sum(m - f for m, f in zip(maximum, final))
    paged_internal = sum(((f + block_size - 1) // block_size) * block_size - f
                         for f in final)
    return {
        "reserved": reserved,
        "internal": internal,
        "external": 0,
        "paged_internal": paged_internal,
    }


def current_fragmentation_stats(final_lengths, max_lengths, current_lengths, block_size: int) -> dict[str, int]:
    """한 단계의 논리 현재 길이로 낭비 세 분류와 paged 내부 빈칸을 계산한다."""
    if type(block_size) is not int or block_size < 1:
        raise ValueError(f"block_size는 1 이상의 int여야 한다: {block_size!r}")
    final = _length_list(final_lengths, "final_lengths")
    maximum = _length_list(max_lengths, "max_lengths")
    current = _length_list(current_lengths, "current_lengths")
    if not (len(final) == len(maximum) == len(current)):
        raise ValueError("final_lengths·max_lengths·current_lengths의 길이가 다르다")
    if any(m < f for m, f in zip(maximum, final)):
        raise ValueError("max_lengths는 final_lengths보다 작을 수 없다")
    if any(c > f for c, f in zip(current, final)):
        raise ValueError("current_lengths는 final_lengths보다 클 수 없다")
    return {
        "reserved": sum(f - c for f, c in zip(final, current)),
        "internal": sum(m - f for m, f in zip(maximum, final)),
        "external": 0,
        "paged_internal": sum(
            ((c + block_size - 1) // block_size) * block_size - c
            for c in current
        ),
    }


def time_weighted_fragmentation_stats(samples, block_size: int) -> dict[str, float | int]:
    """각 단계의 합을 duration_s로 가중해 평균과 최댓값을 낸다."""
    totals = {"reserved": 0.0, "internal": 0.0, "paged_internal": 0.0}
    maxima = {"reserved": 0, "internal": 0, "paged_internal": 0}
    total_duration = 0.0
    count = 0
    for sample in samples:
        duration = sample["duration_s"]
        if isinstance(duration, bool) or not isinstance(duration, Real) \
                or not math.isfinite(float(duration)) or duration <= 0:
            raise ValueError(f"duration_s는 양의 유한한 숫자여야 한다: {duration!r}")
        step = current_fragmentation_stats(
            sample["final_lengths"], sample["max_lengths"],
            sample["current_lengths"], block_size,
        )
        weight = float(duration)
        total_duration += weight
        for key in totals:
            totals[key] += step[key] * weight
            maxima[key] = max(maxima[key], step[key])
        count += 1
    if count == 0:
        raise ValueError("시간 가중 낭비 집계에 step sample이 없다")
    return {
        "reserved_avg": totals["reserved"] / total_duration,
        "reserved_max": maxima["reserved"],
        "internal_avg": totals["internal"] / total_duration,
        "internal_max": maxima["internal"],
        "paged_internal_avg": totals["paged_internal"] / total_duration,
        "paged_internal_max": maxima["paged_internal"],
        "external": 0,
    }


# ch09의 camelCase 이름을 Python에서도 찾아볼 수 있게 별칭을 둔다.
createPool = create_pool
allocateBlocks = allocate_blocks
appendToken = append_token
forkSequence = fork_sequence
freeSequence = free_sequence
fragmentationStats = fragmentation_stats
