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
    table.append_tokens(3)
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
