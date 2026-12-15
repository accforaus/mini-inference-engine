"""ch03 GEMM 실험 진입점. 지금은 LLC 크기 정하기만 있고, 측정은 하네스가 들어온 뒤 이어 붙인다."""

import math


def _check_int(name: str, value: object, minimum: int) -> int:
    # bool은 int의 하위형이라 따로 막는다.
    if type(value) is not int:
        raise TypeError(f"{name}는 int여야 한다: {value!r}")
    if value < minimum:
        raise ValueError(f"{name}는 {minimum} 이상이어야 한다: {value}")
    return value


def gemm_shape_for_llc(llc_bytes: int, *, factor: int, elem_bytes: int) -> tuple[int, int]:
    """작업 집합이 LLC를 넘어가야 하는 GEMM의 (K, N)을 돌려준다.

    가중치 바이트는 K*N*elem_bytes다. 이 값이 factor*llc_bytes 이상인
    가장 작은 정사각 모양(K == N)을 돌려준다.
    """
    _check_int("llc_bytes", llc_bytes, 1)
    _check_int("factor", factor, 1)
    _check_int("elem_bytes", elem_bytes, 1)
    target = factor * llc_bytes            # 필요한 가중치 바이트
    per_side = -(-target // elem_bytes)    # ceil(target / elem_bytes): K*N의 최소값
    k = math.isqrt(per_side)
    if k * k < per_side:
        k += 1
    return k, k