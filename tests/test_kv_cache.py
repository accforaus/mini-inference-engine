import pytest

from mie.cost.memory import kv_bytes as mie_kv_bytes
from sim.kv_cache import kv_bytes


def test_hand_smollm2_135m_bf16():
    # SmolLM2-135M: L=30, KV 헤드 3, head_dim 64. 2*30*3*64*2048*1*2
    assert kv_bytes(layers=30, kv_heads=3, head_dim=64, seq=2048, batch=1, dtype="bf16") == 47_185_920


def test_hand_mha_fp32_batch4():
    # 2*12*12*64*1024*4*4 = 301,989,888
    assert kv_bytes(layers=12, kv_heads=12, head_dim=64, seq=1024, batch=4, dtype="fp32") == 301_989_888


def test_hand_int4_half_byte():
    # 2*2*1*8*3*1*0.5 = 48
    assert kv_bytes(layers=2, kv_heads=1, head_dim=8, seq=3, batch=1, dtype="int4") == 48


def test_seq_zero_is_zero_bytes():
    assert kv_bytes(layers=30, kv_heads=3, head_dim=64, seq=0, batch=1, dtype="bf16") == 0


@pytest.mark.parametrize(
    "dtype,expected", [("fp32", 8), ("bf16", 4), ("fp16", 4), ("fp8", 2), ("int4", 1)]
)
def test_all_ones_per_dtype(dtype, expected):
    assert kv_bytes(layers=1, kv_heads=1, head_dim=1, seq=1, batch=1, dtype=dtype) == expected


def test_returns_int():
    assert type(kv_bytes(layers=1, kv_heads=1, head_dim=1, seq=1, batch=1, dtype="int4")) is int


def test_mie_reuses_reference():
    args = dict(layers=30, kv_heads=3, head_dim=64, seq=2048, batch=2, dtype="fp8")
    assert mie_kv_bytes(**args) == kv_bytes(**args)


@pytest.mark.parametrize(
    "override",
    [
        {"layers": 0},
        {"kv_heads": 0},
        {"head_dim": 0},
        {"batch": 0},
        {"layers": -1},
        {"seq": -1},
        {"seq": 1.0},
        {"head_dim": True},
        {"dtype": "int8"},
        {"dtype": "BF16"},
    ],
)
def test_rejects_bad_input(override):
    args = dict(layers=1, kv_heads=1, head_dim=1, seq=1, batch=1, dtype="bf16")
    args.update(override)
    with pytest.raises((ValueError, TypeError)):
        kv_bytes(**args)
