"""ch09 블록 할당기와 블록 표의 불변식 시험.

새 모듈은 시험 함수 안에서 가져온다. 모듈이 아직 없는 RED 단계에서도 pytest가
수집 오류를 내지 않고 각 시험이 실패하도록 하기 위해서다.
"""

import pytest


def test_allocator_never_allocates_a_block_twice():
    from mie.kv.block_allocator import BlockAllocator, NoFreeBlocksError

    alloc = BlockAllocator(num_blocks=3, block_size=2)
    ids = [alloc.allocate() for _ in range(3)]
    assert ids == [0, 1, 2]
    assert len(set(ids)) == 3
    assert alloc.free_count == 0
    assert alloc.usage() == {0: 1, 1: 1, 2: 1}
    with pytest.raises(NoFreeBlocksError):
        alloc.allocate()

    alloc.release(ids[1])
    assert alloc.free_count == 1
    assert alloc.allocate() == ids[1]
    assert alloc.free_count + len(alloc.usage()) == alloc.num_blocks


def test_allocator_refcount_guards_free_and_usage():
    from mie.kv.block_allocator import BlockAllocator, NoFreeBlocksError

    alloc = BlockAllocator(num_blocks=1, block_size=4)
    bid = alloc.allocate()
    alloc.use(bid)
    assert alloc.refcount(bid) == 2
    alloc.release(bid)
    assert alloc.refcount(bid) == 1
    with pytest.raises(NoFreeBlocksError):
        alloc.allocate()
    alloc.release(bid)
    assert alloc.usage() == {}
    assert alloc.free_count == 1
    with pytest.raises(ValueError):
        alloc.release(bid)


def test_block_table_fork_shares_references_and_free_releases_them():
    from mie.kv.block_allocator import BlockAllocator
    from mie.kv.block_table import BlockTable

    alloc = BlockAllocator(num_blocks=4, block_size=2)
    table = BlockTable(alloc)
    bid = alloc.allocate()
    table.append(bid)
    assert table.block_ids == [bid]

    forked = table.fork()
    assert forked.block_ids == [bid]
    assert alloc.refcount(bid) == 2
    table.free()
    assert table.block_ids == []
    assert alloc.refcount(bid) == 1
    forked.free()
    assert alloc.refcount(bid) == 0
    assert alloc.free_count == 4


def test_block_table_append_tokens_allocates_only_needed_blocks():
    from mie.kv.block_allocator import BlockAllocator
    from mie.kv.block_table import BlockTable

    alloc = BlockAllocator(num_blocks=4, block_size=4)
    table = BlockTable(alloc)
    table.append_tokens(5)
    assert table.block_ids == [0, 1]
    assert table.seq_len == 5
    assert alloc.free_count == 2
    table.append_tokens(3)
    assert table.block_ids == [0, 1]
    assert table.seq_len == 8
    assert alloc.free_count == 2
    table.append_tokens(1)
    assert table.block_ids == [0, 1, 2]
    assert table.seq_len == 9
    assert alloc.free_count == 1


def test_block_table_fork_preserves_literal_length_and_references():
    from mie.kv.block_allocator import BlockAllocator
    from mie.kv.block_table import BlockTable

    alloc = BlockAllocator(num_blocks=5, block_size=4)
    table = BlockTable(alloc)
    table.append_tokens(5)
    forked = table.fork()
    assert forked.allocator is alloc
    assert forked.block_size == 4
    assert forked.block_ids == [0, 1]
    assert forked.seq_len == 5
    assert forked.capacity == 8
    assert alloc.refcounts == (2, 2, 0, 0, 0)
    forked.free()
    table.free()
    assert alloc.free_count == 5


def test_block_table_fork_failure_restores_reference_state(monkeypatch):
    from mie.kv.block_allocator import BlockAllocator
    from mie.kv.block_table import BlockTable

    alloc = BlockAllocator(num_blocks=5, block_size=4)
    table = BlockTable(alloc)
    table.append_tokens(5)
    original_use = alloc.use

    def fail_second_use(bid):
        if bid == 1:
            raise RuntimeError("DUMMY injected fork failure")
        original_use(bid)

    monkeypatch.setattr(alloc, "use", fail_second_use)
    with pytest.raises(RuntimeError):
        table.fork()
    assert table.block_ids == [0, 1]
    assert table.seq_len == 5
    assert alloc.usage() == {0: 1, 1: 1}
    assert alloc.free_count == 3


def test_allocator_release_appends_free_blocks_in_release_order():
    from mie.kv.block_allocator import BlockAllocator

    alloc = BlockAllocator(num_blocks=3, block_size=2)
    assert [alloc.allocate() for _ in range(3)] == [0, 1, 2]
    alloc.release(0)
    alloc.release(1)
    assert alloc.free_blocks == (0, 1)
    assert alloc.allocate() == 0
    assert alloc.free_blocks == (1,)


def test_block_table_append_tokens_zero_is_noop():
    from mie.kv.block_allocator import BlockAllocator
    from mie.kv.block_table import BlockTable

    alloc = BlockAllocator(num_blocks=2, block_size=4)
    table = BlockTable(alloc)
    before = (table.block_ids, table.seq_len, alloc.free_blocks, alloc.refcounts)
    assert table.append_tokens(0) == []
    assert (table.block_ids, table.seq_len, alloc.free_blocks, alloc.refcounts) == before


def test_block_table_ensure_capacity_literal_return():
    from mie.kv.block_allocator import BlockAllocator, NoFreeBlocksError
    from mie.kv.block_table import BlockTable

    alloc = BlockAllocator(num_blocks=3, block_size=4)
    table = BlockTable(alloc)
    assert table.ensure_capacity(0) == []
    assert table.ensure_capacity(2) == [0, 1]
    assert table.block_ids == [0, 1]
    assert table.seq_len == 0
    assert alloc.free_blocks == (2,)
    assert table.ensure_capacity(2) == []
    assert table.ensure_capacity(3) == [2]
    assert table.block_ids == [0, 1, 2]
    assert alloc.free_count == 0

    rollback_alloc = BlockAllocator(num_blocks=2, block_size=4)
    rollback = BlockTable(rollback_alloc)
    with pytest.raises(NoFreeBlocksError):
        rollback.ensure_capacity(3)
    assert rollback.block_ids == []
    assert rollback_alloc.refcounts == (0, 0)
    assert rollback_alloc.free_blocks == (1, 0)


def test_block_table_replace_literal_index_and_boundary():
    from mie.kv.block_allocator import BlockAllocator
    from mie.kv.block_table import BlockTable

    alloc = BlockAllocator(num_blocks=4, block_size=4)
    table = BlockTable(alloc)
    assert table.ensure_capacity(3) == [0, 1, 2]
    assert alloc.allocate() == 3
    table._replace(1, 3)
    assert table.block_ids == [0, 3, 2]
    assert alloc.refcounts == (1, 0, 1, 1)
    assert alloc.usage() == {0: 1, 2: 1, 3: 1}
    assert alloc.free_blocks == (1,)

    before = (table.block_ids, alloc.refcounts, alloc.free_blocks)
    with pytest.raises(IndexError) as exc:
        table._replace(len(table.block_ids), 3)
    assert str(exc.value) == "블록 표 인덱스가 범위를 벗어났다: 3"
    assert (table.block_ids, alloc.refcounts, alloc.free_blocks) == before


def test_block_table_fork_failure_releases_in_reverse_order(monkeypatch):
    from mie.kv.block_allocator import BlockAllocator
    from mie.kv.block_table import BlockTable

    alloc = BlockAllocator(num_blocks=4, block_size=4)
    table = BlockTable(alloc)
    assert table.ensure_capacity(3) == [0, 1, 2]
    original_use = alloc.use
    original_release = alloc.release
    released = []

    def fail_third_use(bid):
        if bid == 2:
            raise RuntimeError("DUMMY injected fork failure")
        original_use(bid)

    def record_release(bid):
        released.append(bid)
        original_release(bid)

    monkeypatch.setattr(alloc, "use", fail_third_use)
    monkeypatch.setattr(alloc, "release", record_release)
    with pytest.raises(RuntimeError):
        table.fork()
    assert released == [1, 0]
    assert table.block_ids == [0, 1, 2]
    assert alloc.usage() == {0: 1, 1: 1, 2: 1}
    assert alloc.free_blocks == (3,)
