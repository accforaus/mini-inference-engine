import numpy as np
import pytest

from sim.prng import Mulberry32

U32 = 2**32


def numpy_mulberry32(seed: int, n: int) -> list[int]:
    # 독립 구현: numpy uint32의 랩어라운드로 mod 2^32 연산을 표현한다.
    with np.errstate(over="ignore"):
        state = np.uint32(seed)
        out = []
        for _ in range(n):
            state = np.uint32(state + np.uint32(0x6D2B79F5))
            t = state
            t = np.uint32(np.uint32(t ^ (t >> np.uint32(15))) * np.uint32(t | np.uint32(1)))
            t = np.uint32(t ^ np.uint32(t + np.uint32(np.uint32(t ^ (t >> np.uint32(7))) * np.uint32(t | np.uint32(61)))))
            out.append(int(np.uint32(t ^ (t >> np.uint32(14)))))
        return out


def test_first_value_seed0_by_hand():
    # seed 0 첫 값을 단계별로 손계산한 값과 대조한다.
    s = 0x6D2B79F5
    t = ((s ^ (s >> 15)) * (s | 1)) % U32
    t ^= (t + ((t ^ (t >> 7)) * (t | 61)) % U32) % U32
    expected = (t ^ (t >> 14)) % U32
    assert Mulberry32(0).next_u32() == expected


@pytest.mark.parametrize("seed", [0, 1, 42, 12345, U32 - 1])
def test_matches_independent_numpy_impl(seed):
    rng = Mulberry32(seed)
    assert [rng.next_u32() for _ in range(64)] == numpy_mulberry32(seed, 64)


def test_values_are_uint32():
    rng = Mulberry32(7)
    for _ in range(1000):
        assert 0 <= rng.next_u32() < U32


def test_next_float_is_u32_over_2_32():
    a, b = Mulberry32(99), Mulberry32(99)
    for _ in range(100):
        f = a.next_float()
        assert f == b.next_u32() / U32
        assert 0.0 <= f < 1.0


def test_same_seed_same_sequence_different_seed_differs():
    a, b, c = Mulberry32(5), Mulberry32(5), Mulberry32(6)
    sa = [a.next_u32() for _ in range(10)]
    assert sa == [b.next_u32() for _ in range(10)]
    assert sa != [c.next_u32() for _ in range(10)]


@pytest.mark.parametrize("seed", [-1, U32, 1.5, True, "1"])
def test_rejects_bad_seed(seed):
    with pytest.raises((ValueError, TypeError)):
        Mulberry32(seed)


def test_rejects_negative_seed():
    # TS는 `>>> 0`으로 음수를 감싸지만, Python 기준 구현은 입력 오류로 본다.
    with pytest.raises(ValueError):
        Mulberry32(-1)
    with pytest.raises(ValueError):
        Mulberry32(-(2**31))
