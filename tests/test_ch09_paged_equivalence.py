"""ch09 paged KV 저장소·어텐션·시뮬레이터의 동등성 시험."""

import pytest
import torch

from mie.config import ModelConfig


def _cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=64, qk_norm=False, attention_bias=False,
    )


def test_paged_append_matches_contiguous_across_blocks_and_layers():
    from mie.kv.contiguous import ContiguousKVCache
    from mie.kv.paged_cache import PagedKVCache

    cfg = _cfg()
    contiguous = ContiguousKVCache(cfg, batch=1, dtype=torch.float32,
                                   impl="prealloc", max_seq=12)
    paged = PagedKVCache(cfg, 4, 8, torch.float32)
    paged.set_block_table([0, 1, 2])
    torch.manual_seed(9)
    for pos in range(12):
        for layer in range(cfg.num_hidden_layers):
            k = torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim)
            v = torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim)
            kc, vc = contiguous.append(layer, k, v)
            kp, vp = paged.append(layer, k, v)
            assert torch.equal(kc, kp)
            assert torch.equal(vc, vp)
            assert kp.shape == (1, cfg.num_key_value_heads, pos + 1, cfg.head_dim)


def test_attention_paged_gathers_blocks_in_table_order():
    from mie.model.attention import attention_paged

    # 물리 블록 1의 첫 값 2가 먼저 오고, 블록 0의 값 0은 뒤로 간다.
    pool = torch.arange(4, dtype=torch.float32).reshape(2, 2, 1, 1)
    q = torch.zeros(1, 1, 1, 1)
    out = attention_paged(q, pool, pool, block_table=[1, 0], q_start=0)
    assert out.shape == (1, 1, 1, 1)
    assert out.item() == 2.0


def test_attention_paged_matches_cached_for_reversed_physical_blocks():
    from mie.model.attention import attention_cached, attention_paged

    pool = torch.arange(4, dtype=torch.float32).reshape(2, 2, 1, 1)
    q = torch.zeros(1, 1, 4, 1)
    k_ref = torch.stack([pool[1], pool[0]]).reshape(1, 1, 4, 1)
    paged = attention_paged(q, pool, pool, block_table=[1, 0], q_start=0)
    contiguous = attention_cached(q, k_ref, k_ref, q_start=0)
    torch.testing.assert_close(paged, contiguous, rtol=0, atol=0)


def test_paged_cache_gather_and_view_keep_reversed_table_order():
    from mie.kv.paged_cache import PagedKVCache

    cfg = _cfg()
    cache = PagedKVCache(cfg, block_size=2, num_blocks=2, dtype=torch.float32)
    cache.set_block_table([1, 0], start_len=4)
    cache.k_pool[0][0].fill_(0.0)
    cache.k_pool[0][1].fill_(2.0)
    cache.v_pool[0][0].fill_(-1.0)
    cache.v_pool[0][1].fill_(-3.0)
    expected_k = torch.cat([
        torch.full((1, cfg.num_key_value_heads, 2, cfg.head_dim), 2.0),
        torch.full((1, cfg.num_key_value_heads, 2, cfg.head_dim), 0.0),
    ], dim=2)
    expected_v = torch.cat([
        torch.full((1, cfg.num_key_value_heads, 2, cfg.head_dim), -3.0),
        torch.full((1, cfg.num_key_value_heads, 2, cfg.head_dim), -1.0),
    ], dim=2)

    for read in (lambda: cache.gather(0), lambda: cache.view(0)):
        k, v = read()
        assert torch.equal(k, expected_k)
        assert torch.equal(v, expected_v)


def test_paged_attention_matches_contiguous_attention():
    from mie.kv.paged_cache import PagedKVCache
    from mie.model.attention import attention_cached, attention_paged

    cfg = _cfg()
    cache = PagedKVCache(cfg, block_size=4, num_blocks=8, dtype=torch.float32)
    cache.set_block_table([0, 1, 2])
    torch.manual_seed(11)
    for pos in range(10):
        for layer in range(cfg.num_hidden_layers):
            k = torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim)
            v = torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim)
            cache.append(layer, k, v)
    q = torch.randn(1, cfg.num_attention_heads, 3, cfg.head_dim)
    # 마지막 세 위치만 새 입력으로 보고, 캐시에는 이미 전체 10토큰이 있다.
    # attention_paged는 q_start+s_new까지 gather하면 미래 마스크와 같다.
    paged = attention_paged(q, cache.k_pool[0], cache.v_pool[0],
                            block_table=cache.block_table, q_start=7)
    k_all, v_all = cache.view(0)
    contiguous = attention_cached(q, k_all, v_all, q_start=7)
    torch.testing.assert_close(paged, contiguous, rtol=0, atol=1e-6)


def test_fork_copy_on_write_keeps_original_and_fork_data_separate():
    from mie.kv.block_allocator import BlockAllocator
    from mie.kv.block_table import BlockTable
    from mie.kv.paged_cache import PagedKVCache

    cfg = _cfg()
    alloc = BlockAllocator(num_blocks=8, block_size=4)
    table = BlockTable(alloc)
    table.ensure_capacity(1)
    original = PagedKVCache(cfg, 4, 8, torch.float32, block_table=table)
    torch.manual_seed(13)
    for layer in range(cfg.num_hidden_layers):
        k = torch.full((1, cfg.num_key_value_heads, 3, cfg.head_dim), float(layer + 1))
        v = torch.full((1, cfg.num_key_value_heads, 3, cfg.head_dim), float(layer + 11))
        original.append(layer, k, v)
    before = original.view(0)[0].clone()

    forked = original.fork()
    assert alloc.refcount(table.block_ids[0]) == 2
    k_fork = torch.full((1, cfg.num_key_value_heads, 1, cfg.head_dim), 99.0)
    v_fork = torch.full((1, cfg.num_key_value_heads, 1, cfg.head_dim), 98.0)
    forked.append(0, k_fork, v_fork)
    assert forked.block_table != original.block_table
    assert alloc.refcount(0) == 1
    assert alloc.refcount(1) == 1

    k_original = torch.full((1, cfg.num_key_value_heads, 1, cfg.head_dim), 77.0)
    v_original = torch.full((1, cfg.num_key_value_heads, 1, cfg.head_dim), 76.0)
    original.append(0, k_original, v_original)
    assert torch.equal(original.view(0)[0][:, :, :3], before)
    assert torch.equal(forked.view(0)[0][:, :, :3], before)
    assert original.view(0)[0][0, 0, 3, 0].item() == 77.0
    assert forked.view(0)[0][0, 0, 3, 0].item() == 99.0
    assert not torch.equal(original.view(0)[0], forked.view(0)[0])


def test_transformer_paged_cache_matches_contiguous_prefill_and_chunks():
    from mie.kv.contiguous import ContiguousKVCache
    from mie.kv.paged_cache import PagedKVCache
    from mie.model.transformer import Transformer

    cfg = ModelConfig(
        vocab_size=8, hidden_size=4, intermediate_size=8, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=2,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=16, qk_norm=False, attention_bias=False,
    )
    generator = torch.Generator().manual_seed(17)

    def rand(*shape):
        return torch.randn(*shape, generator=generator) * 0.2

    embed = rand(cfg.vocab_size, cfg.hidden_size)
    weights = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": embed,
        "model.layers.0.input_layernorm.weight": torch.ones(cfg.hidden_size),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(cfg.hidden_size),
        "model.layers.0.self_attn.q_proj.weight": rand(4, 4),
        "model.layers.0.self_attn.k_proj.weight": rand(2, 4),
        "model.layers.0.self_attn.v_proj.weight": rand(2, 4),
        "model.layers.0.self_attn.o_proj.weight": rand(4, 4),
        "model.layers.0.mlp.gate_proj.weight": rand(8, 4),
        "model.layers.0.mlp.up_proj.weight": rand(8, 4),
        "model.layers.0.mlp.down_proj.weight": rand(4, 8),
    }
    model = Transformer(cfg, weights).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5]])

    def contiguous():
        return ContiguousKVCache(cfg, batch=1, dtype=torch.float32,
                                 impl="prealloc", max_seq=5)

    def paged():
        cache = PagedKVCache(cfg, 4, 4, torch.float32)
        cache.set_block_table([0, 1])
        return cache

    with torch.no_grad():
        expected = model(ids, cache=contiguous(), start_pos=0)
        actual = model(ids, cache=paged(), start_pos=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)

        contiguous_chunks = contiguous()
        paged_chunks = paged()
        expected_parts = []
        actual_parts = []
        for start, end in ((0, 2), (2, 5)):
            part = ids[:, start:end]
            expected_parts.append(model(part, cache=contiguous_chunks, start_pos=start))
            actual_parts.append(model(part, cache=paged_chunks, start_pos=start))
        torch.testing.assert_close(torch.cat(actual_parts, dim=1),
                                   torch.cat(expected_parts, dim=1), rtol=0, atol=1e-6)


def test_simulator_fork_and_waste_have_literal_expectations():
    from mie.kv.block_table import BlockTable
    from sim.paged_kv import (append_token, create_pool, free_sequence,
                              fork_sequence, fragmentation_stats)

    pool = create_pool(num_blocks=6, block_size=4)
    table = BlockTable(pool)
    for _ in range(5):
        append_token(pool, table)
    assert table.block_ids == [0, 1]
    forked = fork_sequence(pool, table)
    assert forked.block_ids == [0, 1]
    assert pool.refcount(0) == pool.refcount(1) == 2
    free_sequence(pool, table)
    assert pool.refcount(0) == pool.refcount(1) == 1
    free_sequence(pool, forked)
    assert pool.free_count == 6

    stats = fragmentation_stats(
        [5, 8], block_size=4, max_lengths=[10, 12], current_lengths=[3, 8])
    assert stats["reserved"] == 2
    assert stats["internal"] == 9
    assert stats["external"] == 0
    assert stats["paged_internal"] == 3


def test_from_pool_invalid_start_len_restores_acquired_references():
    from mie.kv.paged_cache import PagedKVCache

    pool = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    bid = pool.allocator.allocate()
    before = (pool.allocator.refcount(bid), pool.allocator.free_count, pool.allocator.usage())
    with pytest.raises(ValueError):
        PagedKVCache.from_pool(pool, [bid], start_len=5)
    after = (pool.allocator.refcount(bid), pool.allocator.free_count, pool.allocator.usage())
    assert after == before


def test_from_pool_set_length_failure_restores_acquired_references(monkeypatch):
    from mie.kv.block_table import BlockTable
    from mie.kv.paged_cache import PagedKVCache

    pool = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    bid = pool.allocator.allocate()
    before = (pool.allocator.refcount(bid), pool.allocator.free_count, pool.allocator.usage())

    def fail_set_length(self, length):
        raise RuntimeError("DUMMY injected set_length failure")

    monkeypatch.setattr(BlockTable, "set_length", fail_set_length)
    with pytest.raises(RuntimeError):
        PagedKVCache.from_pool(pool, [bid], start_len=4)
    after = (pool.allocator.refcount(bid), pool.allocator.free_count, pool.allocator.usage())
    assert after == before


def test_fragmentation_stats_distribution_literal_and_failure_paths():
    from sim.paged_kv import fragmentation_stats

    stats = fragmentation_stats(
        [1, 4, 5], block_size=4,
        max_lengths=[8, 4, 9], current_lengths=[0, 2, 5],
    )
    assert stats == {
        "reserved": 3, "internal": 11, "external": 0, "paged_internal": 6,
    }
    with pytest.raises(ValueError):
        fragmentation_stats([1, 4, 5], 4, max_lengths=[8])
    with pytest.raises(ValueError):
        fragmentation_stats([1, 4, 5], 4, max_lengths=[0, 4, 9])
    with pytest.raises(ValueError):
        fragmentation_stats([1, 4, 5], 4, current_lengths=[0, 2, 6])
    with pytest.raises(ValueError):
        fragmentation_stats([1, -1, 5], 4)
    with pytest.raises(ValueError):
        fragmentation_stats([1, 4, 5], 0)


def _cache_state(cache):
    allocator = cache.allocator
    return (
        cache.block_table,
        cache.seq_len,
        list(cache._managed_ids),
        allocator.refcounts,
        allocator.usage(),
        allocator.free_count,
        allocator.free_blocks,
    )


def test_set_block_table_failure_preserves_existing_managed_state(monkeypatch):
    from mie.kv.paged_cache import PagedKVCache

    cache = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    cache.set_block_table([0], start_len=3)
    before = _cache_state(cache)
    original_use = cache.allocator.use

    def fail_new_block(bid):
        if bid == 1:
            raise RuntimeError("DUMMY injected set_block_table failure")
        original_use(bid)

    monkeypatch.setattr(cache.allocator, "use", fail_new_block)
    with pytest.raises(RuntimeError):
        cache.set_block_table([1], start_len=4)
    assert _cache_state(cache) == before


def test_set_block_table_overlap_failure_preserves_shared_reference(monkeypatch):
    from mie.kv.paged_cache import PagedKVCache

    cache = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    cache.set_block_table([0, 1], start_len=5)
    before = _cache_state(cache)
    original_use = cache.allocator.use

    def fail_new_block(bid):
        if bid == 2:
            raise RuntimeError("DUMMY injected overlapping acquisition failure")
        original_use(bid)

    monkeypatch.setattr(cache.allocator, "use", fail_new_block)
    with pytest.raises(RuntimeError):
        cache.set_block_table([0, 2], start_len=4)
    assert _cache_state(cache) == before
    assert cache.allocator.refcount(0) == 1


def test_set_block_table_success_preserves_overlap_and_releases_old_only():
    from mie.kv.paged_cache import PagedKVCache

    cache = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    cache.set_block_table([0, 1], start_len=5)
    cache.allocator.use(0)

    cache.set_block_table([0, 2], start_len=4)

    assert cache.block_table == [0, 2]
    assert cache.seq_len == 4
    assert cache._managed_ids == [0, 2]
    assert cache.allocator.refcount(0) == 2
    assert cache.allocator.refcount(1) == 0
    assert cache.allocator.refcount(2) == 1
    assert cache.allocator.usage() == {0: 2, 2: 1}
    assert cache.allocator.free_count == 2


def test_set_block_table_partial_acquire_failure_restores_free_order(monkeypatch):
    from mie.kv.paged_cache import PagedKVCache

    cache = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    cache.set_block_table([0], start_len=3)
    before = _cache_state(cache)
    original_use = cache.allocator.use

    def fail_second_new_block(bid):
        if bid == 2:
            raise RuntimeError("DUMMY injected partial acquisition failure")
        original_use(bid)

    monkeypatch.setattr(cache.allocator, "use", fail_second_new_block)
    with pytest.raises(RuntimeError):
        cache.set_block_table([1, 2], start_len=8)
    assert _cache_state(cache) == before


def test_simulator_allocate_blocks_literal_order():
    from mie.kv.block_allocator import NoFreeBlocksError
    from sim.paged_kv import allocate_blocks, create_pool

    pool = create_pool(num_blocks=2, block_size=4)
    assert allocate_blocks(pool, 0) == []
    assert pool.free_blocks == (0, 1)
    assert allocate_blocks(pool, 2) == [0, 1]
    assert pool.free_count == 0

    rollback = create_pool(num_blocks=2, block_size=4)
    with pytest.raises(NoFreeBlocksError):
        allocate_blocks(rollback, 3)
    assert rollback.refcounts == (0, 0)
    assert rollback.usage() == {}
    assert rollback.free_blocks == (1, 0)
    assert allocate_blocks(rollback, 2) == [1, 0]


def test_from_pool_literal_table_length_and_references():
    from mie.kv.block_table import BlockTable
    from mie.kv.paged_cache import PagedKVCache

    pool = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    view = PagedKVCache.from_pool(pool, [0, 1], start_len=None)
    assert view.block_table == [0, 1]
    assert view.seq_len == 8
    assert view._table_obj.block_ids == [0, 1]
    assert pool.allocator.refcounts == (1, 1, 0, 0)
    assert pool.allocator.free_blocks == (2, 3)

    table_pool = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    table = BlockTable(table_pool.allocator, block_size=4)
    assert table.ensure_capacity(2) == [0, 1]
    table.set_length(5)
    before = table_pool.allocator.refcounts
    table_view = PagedKVCache.from_pool(table_pool, table, start_len=None)
    assert table_view.seq_len == 5
    assert table_view.block_table == [0, 1]
    assert table_view._table_obj is table
    assert table_pool.allocator.refcounts == before
    assert table_pool.allocator.refcounts == (1, 1, 0, 0)


def test_from_pool_failure_restores_free_order():
    from mie.kv.paged_cache import PagedKVCache

    pool = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    with pytest.raises(ValueError):
        PagedKVCache.from_pool(pool, [0, 1], start_len=9)
    assert pool.allocator.refcounts == (0, 0, 0, 0)
    assert pool.allocator.free_blocks == (2, 3, 1, 0)


def test_set_block_table_literal_order_and_validation():
    from mie.kv.paged_cache import PagedKVCache

    cache = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    cache.set_block_table([2, 0, 1], start_len=5)
    assert cache.block_table == [2, 0, 1]
    assert cache.seq_len == 5
    assert cache._managed_ids == [2, 0, 1]
    assert cache.allocator.refcounts == (1, 1, 1, 0)
    assert cache.allocator.free_blocks == (3,)

    with pytest.raises(ValueError) as exc:
        cache.set_block_table([99, 100])
    assert str(exc.value) == "블록 id가 범위를 벗어났다: 99"


def test_managed_cache_expands_capacity_in_allocation_order():
    from mie.kv.paged_cache import PagedKVCache

    cache = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    cache._ensure_capacity(2)
    assert cache.block_table == [0, 1]
    assert cache._managed_ids == [0, 1]
    assert cache.seq_len == 0
    assert cache.allocator.refcounts == (1, 1, 0, 0)
    assert cache.allocator.free_blocks == (2, 3)
    cache._ensure_capacity(2)
    assert cache.block_table == [0, 1]
    assert cache.allocator.free_blocks == (2, 3)
    cache._ensure_capacity(3)
    assert cache.block_table == [0, 1, 2]
    assert cache._managed_ids == [0, 1, 2]
    assert cache.allocator.refcounts == (1, 1, 1, 0)
    assert cache.allocator.free_blocks == (3,)


def test_table_backed_cache_equal_capacity_is_noop(monkeypatch):
    from mie.kv.block_allocator import BlockAllocator
    from mie.kv.block_table import BlockTable
    from mie.kv.paged_cache import PagedKVCache

    allocator = BlockAllocator(num_blocks=3, block_size=4)
    table = BlockTable(allocator)
    assert table.ensure_capacity(2) == [0, 1]
    cache = PagedKVCache(
        _cfg(), block_size=4, num_blocks=3, dtype=torch.float32, block_table=table,
    )
    calls = []
    original = table.ensure_capacity

    def record_capacity(n_blocks):
        calls.append(n_blocks)
        return original(n_blocks)

    monkeypatch.setattr(table, "ensure_capacity", record_capacity)
    cache._ensure_capacity(2)
    assert calls == []
    assert cache.block_table == [0, 1]


def test_managed_cache_capacity_failure_restores_free_order(monkeypatch):
    from mie.kv.paged_cache import PagedKVCache

    cache = PagedKVCache(_cfg(), block_size=4, num_blocks=3, dtype=torch.float32)
    original_allocate = cache.allocator.allocate
    calls = 0

    def fail_third_allocate():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("DUMMY injected managed capacity failure")
        return original_allocate()

    monkeypatch.setattr(cache.allocator, "allocate", fail_third_allocate)
    with pytest.raises(RuntimeError):
        cache._ensure_capacity(3)
    assert calls == 3
    assert cache.block_table == []
    assert cache._managed_ids == []
    assert cache.allocator.refcounts == (0, 0, 0)
    assert cache.allocator.free_blocks == (2, 1, 0)


def test_managed_cow_replaces_one_slot_and_preserves_shared_block():
    from mie.kv.paged_cache import PagedKVCache

    cache = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    cache.set_block_table([0, 1], start_len=4)
    for layer in range(cache.cfg.num_hidden_layers):
        cache._k[layer][0].fill_(10 + layer)
        cache._v[layer][0].fill_(20 + layer)
        cache._k[layer][2].fill_(-999)
        cache._v[layer][2].fill_(-999)
    cache.allocator.use(0)
    assert cache.allocator.refcount(0) == 2

    cache._cow_if_needed(0)

    assert cache.block_table == [2, 1]
    assert cache._managed_ids == [2, 1]
    assert cache.allocator.refcounts == (1, 1, 1, 0)
    assert cache.allocator.usage() == {0: 1, 1: 1, 2: 1}
    for layer in range(cache.cfg.num_hidden_layers):
        assert torch.all(cache._k[layer][2] == 10 + layer)
        assert torch.all(cache._v[layer][2] == 20 + layer)
        assert torch.all(cache._k[layer][0] == 10 + layer)
        assert torch.all(cache._v[layer][0] == 20 + layer)


def test_paged_append_exact_block_boundary_allocates_one_block():
    from mie.kv.paged_cache import PagedKVCache

    cache = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    k = torch.full((1, 2, 4, 4), 3.0)
    v = torch.full((1, 2, 4, 4), 5.0)
    cache.append(0, k, v)
    assert cache.seq_len == 4
    assert cache.block_table == [0]
    assert cache._managed_ids == [0]
    assert cache.allocator.refcounts == (1, 0, 0, 0)
    assert cache.allocator.free_blocks == (1, 2, 3)


def test_paged_write_direct_exact_boundary_and_new_block_allocation():
    from mie.kv.paged_cache import PagedKVCache

    cache = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    for position in range(5):
        for layer in range(cache.cfg.num_hidden_layers):
            k = torch.full((2, 4), float(100 * layer + position), dtype=torch.float32)
            v = torch.full((2, 4), float(1000 + 100 * layer + position), dtype=torch.float32)
            cache.write(layer, position, k, v)
        if position == 3:
            assert cache.seq_len == 4
            assert cache.block_table == [0]
            assert cache.allocator.refcounts == (1, 0, 0, 0)

    assert cache.seq_len == 5
    assert cache.block_table == [0, 1]
    assert cache._managed_ids == [0, 1]
    assert cache.allocator.refcounts == (1, 1, 0, 0)
    assert cache.allocator.free_blocks == (2, 3)
    for layer in range(cache.cfg.num_hidden_layers):
        assert torch.all(cache._k[layer][0, 3] == 100 * layer + 3)
        assert torch.all(cache._v[layer][0, 3] == 1000 + 100 * layer + 3)
        assert torch.all(cache._k[layer][1, 0] == 100 * layer + 4)
        assert torch.all(cache._v[layer][1, 0] == 1000 + 100 * layer + 4)


def test_paged_gather_exact_boundary_does_not_touch_unused_block():
    from mie.kv.paged_cache import PagedKVCache

    cache = PagedKVCache(_cfg(), block_size=4, num_blocks=2, dtype=torch.float32)
    cache.set_block_table([0], start_len=4)
    cache._k[0][0].fill_(7)
    cache._v[0][0].fill_(9)
    k, v = cache.gather(0, block_table=[0, 999], seq_len=4)
    assert k.shape == (1, 2, 4, 4)
    assert v.shape == (1, 2, 4, 4)
    assert torch.all(k == 7)
    assert torch.all(v == 9)


def test_paged_fork_literal_table_length_and_references():
    from mie.kv.paged_cache import PagedKVCache

    cache = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    cache.set_block_table([0, 1], start_len=5)
    forked = cache.fork()
    assert forked.seq_len == 5
    assert forked._table_obj.seq_len == 5
    assert forked.block_table == [0, 1]
    assert cache.seq_len == 5
    assert cache.allocator.refcounts == (2, 2, 0, 0)
    assert cache.allocator.free_blocks == (2, 3)
    forked.free()
    assert cache.allocator.refcounts == (1, 1, 0, 0)
    cache.free()
    assert cache.allocator.free_count == 4


def test_paged_fork_failure_releases_in_reverse_order(monkeypatch):
    from mie.kv.paged_cache import PagedKVCache

    cache = PagedKVCache(_cfg(), block_size=4, num_blocks=4, dtype=torch.float32)
    cache.set_block_table([0, 1, 2], start_len=8)
    original_use = cache.allocator.use
    original_release = cache.allocator.release
    released = []

    def fail_third_use(bid):
        if bid == 2:
            raise RuntimeError("DUMMY injected paged fork failure")
        original_use(bid)

    def record_release(bid):
        released.append(bid)
        original_release(bid)

    monkeypatch.setattr(cache.allocator, "use", fail_third_use)
    monkeypatch.setattr(cache.allocator, "release", record_release)
    with pytest.raises(RuntimeError):
        cache.fork()
    assert released == [1, 0]
    assert cache.block_table == [0, 1, 2]
    assert cache.seq_len == 8
    assert cache.allocator.usage() == {0: 1, 1: 1, 2: 1}
    assert cache.allocator.free_blocks == (3,)


def test_gather_paged_pool_exact_boundary_does_not_touch_unused_block():
    from mie.model.attention import _gather_paged_pool

    pool = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2, 1)
    result = _gather_paged_pool(
        pool, [0, 999], batch=1, block_size=2, length=2,
    )
    assert result.shape == (1, 2, 2, 1)
    assert result[0, 0, :, 0].tolist() == [0.0, 2.0]
    assert result[0, 1, :, 0].tolist() == [1.0, 3.0]


def _gather_count_model():
    from mie.model.transformer import Transformer

    cfg = _cfg()
    generator = torch.Generator().manual_seed(29)

    def rand(*shape):
        return torch.randn(*shape, generator=generator) * 0.2

    embed = rand(cfg.vocab_size, cfg.hidden_size)
    weights = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": embed,
    }
    for layer in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{layer}."
        weights.update({
            prefix + "input_layernorm.weight": torch.ones(cfg.hidden_size),
            prefix + "post_attention_layernorm.weight": torch.ones(cfg.hidden_size),
            prefix + "self_attn.q_proj.weight": rand(
                cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size),
            prefix + "self_attn.k_proj.weight": rand(
                cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size),
            prefix + "self_attn.v_proj.weight": rand(
                cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size),
            prefix + "self_attn.o_proj.weight": rand(
                cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim),
            prefix + "mlp.gate_proj.weight": rand(cfg.intermediate_size, cfg.hidden_size),
            prefix + "mlp.up_proj.weight": rand(cfg.intermediate_size, cfg.hidden_size),
            prefix + "mlp.down_proj.weight": rand(cfg.hidden_size, cfg.intermediate_size),
        })
    return Transformer(cfg, weights).eval()


def _spy_paged_gathers(monkeypatch, module, cache_getter):
    from mie.kv.paged_cache import PagedKVCache

    events = []
    original_gather = PagedKVCache.gather
    original_paged = module.attention_paged

    def counting_gather(self, layer, *args, **kwargs):
        events.append((layer, "cache"))
        return original_gather(self, layer, *args, **kwargs)

    def counting_paged(q, k_pool, v_pool, **kwargs):
        cache = cache_getter()
        layer = next(
            index for index in range(cache.cfg.num_hidden_layers)
            if cache.k_pool[index] is k_pool
        )
        events.append((layer, "attention_paged"))
        return original_paged(q, k_pool, v_pool, **kwargs)

    monkeypatch.setattr(PagedKVCache, "gather", counting_gather)
    monkeypatch.setattr(module, "attention_paged", counting_paged)
    return events


def test_offline_paged_path_gathers_once_per_request_layer(monkeypatch):
    from mie.engine import offline
    from mie.engine.request import Request

    model = _gather_count_model()
    engine = offline._OfflineEngine(
        model, kv="paged", block_size=4, num_blocks=8,
    )
    request = Request(0, 0.0, [1, 2, 3], output_len=1)
    events = _spy_paged_gathers(
        monkeypatch, offline, lambda: engine.caches[request.id],
    )

    engine.step_logits([request])

    # append의 반환 gather와 attention_paged의 pool gather를 합쳐 레이어당 하나다.
    assert events == [(0, "cache"), (1, "cache")]


def test_transformer_paged_path_gathers_once_per_layer(monkeypatch):
    from mie.kv.paged_cache import PagedKVCache
    from mie.model import transformer as transformer_module

    model = _gather_count_model()
    cache = PagedKVCache(model.cfg, block_size=4, num_blocks=8, dtype=torch.float32)
    cache.set_block_table([0, 1])
    events = _spy_paged_gathers(
        monkeypatch, transformer_module, lambda: cache,
    )

    with torch.no_grad():
        model(torch.tensor([[1, 2, 3]]), cache=cache, start_pos=0)

    assert events == [(0, "cache"), (1, "cache")]


@pytest.mark.parametrize("start,length", [(2, 6), (1, 1), (1, 5), (3, 1), (3, 5)])
def test_paged_append_block_segments_match_contiguous(start, length):
    from mie.kv.contiguous import ContiguousKVCache
    from mie.kv.paged_cache import PagedKVCache

    cfg = _cfg()
    total = start + length
    contiguous = ContiguousKVCache(
        cfg, batch=1, dtype=torch.float32, impl="prealloc", max_seq=total,
    )
    paged = PagedKVCache(cfg, 4, 8, torch.float32)
    paged.set_block_table([0, 1, 2])
    generator = torch.Generator().manual_seed(1000 + start * 10 + length)

    for pos in range(start):
        for layer in range(cfg.num_hidden_layers):
            k = torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim,
                            generator=generator)
            v = torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim,
                            generator=generator)
            contiguous.append(layer, k, v)
            paged.append(layer, k, v)

    inputs = []
    for layer in range(cfg.num_hidden_layers):
        k = torch.randn(1, cfg.num_key_value_heads, length, cfg.head_dim,
                        generator=generator)
        v = torch.randn(1, cfg.num_key_value_heads, length, cfg.head_dim,
                        generator=generator)
        inputs.append((k, v))
        kc, vc = contiguous.append(layer, k, v)
        kp, vp = paged.append(layer, k, v)
        assert torch.equal(kc, kp)
        assert torch.equal(vc, vp)
        # 첫 칸과 마지막 칸을 포함한 새 구간의 값을 직접 단정한다.
        assert torch.equal(kp[:, :, start:start + length], k)
        assert torch.equal(vp[:, :, start:start + length], v)

    for layer, (k, v) in enumerate(inputs):
        kc, vc = contiguous.view(layer)
        kp, vp = paged.view(layer)
        assert torch.equal(kc, kp)
        assert torch.equal(vc, vp)
        assert torch.equal(kp[:, :, start:start + length], k)
        assert torch.equal(vp[:, :, start:start + length], v)


def test_paged_append_copy_count_is_per_affected_block(monkeypatch):
    from mie.kv.paged_cache import PagedKVCache

    cfg = _cfg()
    cache = PagedKVCache(cfg, 4, 8, torch.float32)
    cache.set_block_table([0, 1], start_len=2)
    original_copy = torch.Tensor.copy_
    copied_lengths = []

    def counting_copy(self, source, *args, **kwargs):
        copied_lengths.append(self.shape[0])
        return original_copy(self, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", counting_copy)
    for layer in range(cfg.num_hidden_layers):
        k = torch.zeros(1, cfg.num_key_value_heads, 6, cfg.head_dim)
        v = torch.zeros(1, cfg.num_key_value_heads, 6, cfg.head_dim)
        cache.append(layer, k, v)

    # 두 레이어 각각 블록 0의 2토큰과 블록 1의 4토큰을 K/V로 구간 복사한다.
    assert sorted(copied_lengths) == [2, 2, 2, 2, 4, 4, 4, 4]


def test_paged_append_cow_is_once_per_affected_block(monkeypatch):
    from mie.kv.paged_cache import PagedKVCache

    cfg = _cfg()
    original = PagedKVCache(cfg, 4, 8, torch.float32)
    original.set_block_table([0, 1, 2])
    # 공유 풀 전체를 고정 유한값으로 초기화해 미초기화 NaN을 비교하지 않는다.
    for layer in range(cfg.num_hidden_layers):
        original.k_pool[layer].fill_(0.125)
        original.v_pool[layer].fill_(-0.25)
    generator = torch.Generator().manual_seed(77)
    for pos in range(4):
        for layer in range(cfg.num_hidden_layers):
            k = torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim,
                            generator=generator)
            v = torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim,
                            generator=generator)
            original.append(layer, k, v)

    before = [tuple(t.clone() for t in original.view(layer))
              for layer in range(cfg.num_hidden_layers)]
    before_pools = [
        {bid: original.k_pool[layer][bid].clone() for bid in original.block_table}
        for layer in range(cfg.num_hidden_layers)
    ]
    forked = original.fork()
    cow_calls = []
    original_cow = forked._cow_if_needed

    def counting_cow(index):
        cow_calls.append(index)
        return original_cow(index)

    monkeypatch.setattr(forked, "_cow_if_needed", counting_cow)
    inputs = []
    for layer in range(cfg.num_hidden_layers):
        k = torch.randn(1, cfg.num_key_value_heads, 6, cfg.head_dim,
                        generator=generator)
        v = torch.randn(1, cfg.num_key_value_heads, 6, cfg.head_dim,
                        generator=generator)
        inputs.append((k, v))
        forked.append(layer, k, v)

    # 새 쓰기는 논리 블록 1과 2에만 영향을 주며, 레이어마다 한 번씩 COW한다.
    assert cow_calls == [1, 2, 1, 2]
    assert original.seq_len == 4
    assert forked.seq_len == 10
    assert forked.block_table[0] == original.block_table[0]
    assert forked.block_table[1] != original.block_table[1]
    assert forked.block_table[2] != original.block_table[2]
    for layer, (k, v) in enumerate(inputs):
        original_k, original_v = original.view(layer)
        fork_k, fork_v = forked.view(layer)
        assert torch.equal(original_k, before[layer][0])
        assert torch.equal(original_v, before[layer][1])
        assert torch.equal(fork_k[:, :, :4], before[layer][0])
        assert torch.equal(fork_v[:, :, :4], before[layer][1])
        assert torch.equal(fork_k[:, :, 4:], k)
        assert torch.equal(fork_v[:, :, 4:], v)
        for bid in original.block_table:
            assert torch.equal(original.k_pool[layer][bid], before_pools[layer][bid])
        assert torch.equal(forked.k_pool[layer][forked.block_table[0]],
                           before_pools[layer][0])
