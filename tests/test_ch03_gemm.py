"""ch03 GEMM 모양 고르기 보충: rotate 모드 버퍼 합계(메모 5.3)."""

import pytest

from bench.run_ch03_gemm import rotate_sets_for_llc


@pytest.mark.parametrize(
    "llc_bytes,factor,elem_bytes,side",
    [
        (8 * 1024 * 1024, 2, 4, 512),
        (32 * 1024 * 1024, 4, 2, 1024),
        (1024 * 1024, 1, 1, 64),
        (13 * 1024 * 1024 + 7, 3, 2, 256),
        (8 * 1024 * 1024, 2, 4, 4096),  # 버퍼 하나면 합계가 이미 LLC를 넘어가는 경우
    ],
)
def test_rotate_mode_total_exceeds_llc(llc_bytes, factor, elem_bytes, side):
    n_sets = rotate_sets_for_llc(llc_bytes, factor=factor, elem_bytes=elem_bytes, side=side)
    # 버퍼 합계(세트 수 × A·B·C 정사각 버퍼)가 factor*LLC 이상이다.
    total = n_sets * 3 * side * side * elem_bytes
    assert total >= factor * llc_bytes
    # 세트를 하나 줄이면 조건을 못 채운다(가장 작은 세트 수).
    if n_sets > 1:
        assert (n_sets - 1) * 3 * side * side * elem_bytes < factor * llc_bytes


@pytest.mark.parametrize(
    "kwargs",
    [
        {"factor": 0, "elem_bytes": 4, "side": 64},
        {"factor": 2, "elem_bytes": 0, "side": 64},
        {"factor": 2, "elem_bytes": 4, "side": 0},
        {"factor": 2, "elem_bytes": 4, "side": True},
        {"factor": 2.5, "elem_bytes": 4, "side": 64},
    ],
)
def test_rotate_sets_rejects_bad_input(kwargs):
    with pytest.raises((ValueError, TypeError)):
        rotate_sets_for_llc(8 * 1024 * 1024, **kwargs)