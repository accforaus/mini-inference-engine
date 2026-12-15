"""ch03 행렬곱 비용(FLOPs·바이트) 손계산 대조 시험(메모 5.3)."""

import math

import pytest

from mie.cost.flops import matmul_bytes, matmul_flops
from mie.cost.roofline import operational_intensity


def test_matmul_flops_by_hand():
    # C(2x3) = A(2x4)·B(4x3): 곱셈-덧셈 하나를 2 FLOPs로 보면 2·M·N·K = 2·2·3·4 = 48.
    assert matmul_flops(2, 3, 4) == 48
    assert matmul_flops(1, 1, 1) == 2
    assert matmul_flops(7, 11, 13) == 2 * 7 * 11 * 13


def test_matmul_bytes_by_hand():
    # A(2x4)·B(4x3)·C(2x3), 원소 4바이트: (MK + KN + MN)·b = (8 + 12 + 6)·4 = 104.
    assert matmul_bytes(2, 3, 4, 4) == 104
    assert matmul_bytes(1, 1, 1, 1) == 3
    # M=1(GEMV)이면 MN = N이므로 (K + KN + N)·b와 같다.
    assert matmul_bytes(1, 4096, 4096, 2) == (4096 + 4096 * 4096 + 4096) * 2


def test_gemv_intensity_is_about_2_over_b():
    # M=1이고 K, N이 크면 (MK + KN + MN) ≈ KN이므로 산술 강도는 2/b에 수렴한다.
    b = 4
    m, n, k = 1, 10**6, 10**6
    intensity = operational_intensity(matmul_flops(m, n, k), matmul_bytes(m, n, k, b))
    assert math.isclose(intensity, 2.0 / b, rel_tol=1e-5)
    # b가 작을수록 수렴값이 커진다(2/2 = 1.0에 수렴).
    intensity_b2 = operational_intensity(matmul_flops(m, n, k), matmul_bytes(m, n, k, 2))
    assert math.isclose(intensity_b2, 1.0, rel_tol=1e-5)


@pytest.mark.parametrize(
    "fn,args",
    [
        (matmul_flops, (0, 4, 4)),
        (matmul_flops, (-1, 4, 4)),
        (matmul_flops, (4.0, 4, 4)),
        (matmul_flops, (True, 4, 4)),
        (matmul_bytes, (2, 3, 4, 0)),
        (matmul_bytes, (2, 3, 4, -1)),
        (matmul_bytes, (2, 3, 4, 2.5)),
    ],
)
def test_matmul_rejects_bad_input(fn, args):
    with pytest.raises((ValueError, TypeError)):
        fn(*args)