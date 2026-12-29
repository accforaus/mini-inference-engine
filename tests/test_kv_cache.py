import pytest

from mie.cost.memory import kv_bytes as mie_kv_bytes
from sim.kv_cache import kv_breakdown, kv_bytes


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
    "dtype,expected", [("fp32", 8), ("bf16", 4), ("fp16", 4), ("fp8", 2), ("int8", 9), ("int4", 1)]
)
def test_all_ones_per_dtype(dtype, expected):
    # int8 seq=1은 K 잔여 fp32 4 B + V 코드 1 B + V 스케일 4 B다.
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
        {"dtype": "BF16"},
    ],
)
def test_rejects_bad_input(override):
    args = dict(layers=1, kv_heads=1, head_dim=1, seq=1, batch=1, dtype="bf16")
    args.update(override)
    with pytest.raises((ValueError, TypeError)):
        kv_bytes(**args)


MAX_SAFE = 2**53 - 1  # JS Number.MAX_SAFE_INTEGER


def test_accepts_exactly_max_safe_integer():
    # 2^53-1 = 6361 * 69431 * 20394401. int4는 2*0.5라서 곱이 그대로 결과다.
    assert kv_bytes(layers=6361, kv_heads=69431, head_dim=20394401, seq=1, batch=1, dtype="int4") == MAX_SAFE


def test_rejects_result_above_max_safe_integer():
    with pytest.raises(ValueError):
        kv_bytes(layers=2**26, kv_heads=1, head_dim=2**27, seq=1, batch=1, dtype="int4")  # 2^53
    with pytest.raises(ValueError):
        kv_bytes(layers=200, kv_heads=128, head_dim=256, seq=10**7, batch=1024, dtype="fp32")


def test_rejects_batch_zero():
    # seq와 달리 batch 0은 구성 오류로 본다(벡터에는 넣지 않는다).
    with pytest.raises(ValueError):
        kv_bytes(layers=1, kv_heads=1, head_dim=1, seq=1, batch=0, dtype="bf16")
    with pytest.raises(ValueError):
        kv_breakdown(layers=1, kv_heads=1, head_dim=1, seq=1, batch=0, dtype="bf16")


def test_breakdown_hand_smollm2_135m_bf16():
    b = kv_breakdown(layers=30, kv_heads=3, head_dim=64, seq=2048, batch=1, dtype="bf16")
    assert b == {
        "bytes": 47_185_920,
        "k_bytes": 23_592_960,
        "v_bytes": 23_592_960,
        "per_token_bytes": 23_040,  # 2*30*3*64*2
        "per_layer_bytes": 1_572_864,  # 2*3*64*2048*1*2
    }


def test_breakdown_per_token_excludes_batch():
    # per_token = 2*L*H*D*bytes (배치와 무관), per_layer = 2*H*D*S*B*bytes
    b = kv_breakdown(layers=2, kv_heads=4, head_dim=8, seq=5, batch=3, dtype="fp32")
    assert b["per_token_bytes"] == 2 * 2 * 4 * 8 * 4
    assert b["per_layer_bytes"] == 2 * 4 * 8 * 5 * 3 * 4
    assert b["per_token_bytes"] * 5 * 3 == b["bytes"]
    assert b["per_layer_bytes"] * 2 == b["bytes"]


def test_breakdown_int4_half_byte_k_v():
    # 전체 1바이트면 K, V는 각각 0.5바이트다. float64로 정확하다.
    b = kv_breakdown(layers=1, kv_heads=1, head_dim=1, seq=1, batch=1, dtype="int4")
    assert b["bytes"] == 1
    assert b["k_bytes"] == b["v_bytes"] == 0.5
    assert type(b["per_token_bytes"]) is int


def test_breakdown_seq_zero():
    b = kv_breakdown(layers=30, kv_heads=3, head_dim=64, seq=0, batch=1, dtype="bf16")
    assert b["bytes"] == b["k_bytes"] == b["v_bytes"] == b["per_layer_bytes"] == 0
    assert b["per_token_bytes"] == 23_040


def test_breakdown_integral_values_are_int():
    b = kv_breakdown(layers=30, kv_heads=3, head_dim=64, seq=2048, batch=1, dtype="bf16")
    assert all(type(v) is int for v in b.values())
