"""ch03 GEMM 실험 진입점. LLC 기준 모양 고르기, rotate 모드 버퍼 세트, 측정 표.

측정은 bench.harness.measure(표본 ns)를 쓴다.
"""

import math

from bench import harness
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_metadata

ROTATE_FACTOR = 2        # rotate 모드: 버퍼 합계 >= ROTATE_FACTOR × LLC
ELEM_BYTES = 4           # 스윕은 fp32다(numpy에 bf16이 없다)
QUICK_MAX_SIDE = 512     # --quick일 때 스윕 변의 상한
MAX_SIDE = 4096          # 기본 스윕 변의 상한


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


def rotate_sets_for_llc(llc_bytes: int, *, factor: int, elem_bytes: int, side: int) -> int:
    """rotate 모드에서 버퍼 합계가 factor*llc_bytes 이상이 되는 최소 세트 수를 돌려준다.

    세트 하나는 side*side 정사각 버퍼 A·B·C 셋이다. 모든 세트를 돌면서 같은 모양의
    GEMM을 수행하면, 한 세트는 캐시에 머물러도 합계는 LLC를 넘어 주 메모리 트래픽이 난다.
    """
    _check_int("llc_bytes", llc_bytes, 1)
    _check_int("factor", factor, 1)
    _check_int("elem_bytes", elem_bytes, 1)
    _check_int("side", side, 1)
    set_bytes = 3 * side * side * elem_bytes
    return -(-(factor * llc_bytes) // set_bytes)


def gemm_callable(m: int, k: int, n: int, *, n_sets: int = 1):
    """fp32로 C = A·B 한 번을 수행하는 호출 가능한 값을 돌려준다.

    n_sets > 1이면 세트마다 버퍼를 하나씩 회전하며 수행한다(rotate 모드).
    """
    for name, value in (("m", m), ("k", k), ("n", n), ("n_sets", n_sets)):
        _check_int(name, value, 1)
    import numpy as np

    a = [np.zeros((m, k), dtype=np.float32) for _ in range(n_sets)]
    b = [np.zeros((k, n), dtype=np.float32) for _ in range(n_sets)]
    c = [np.zeros((m, n), dtype=np.float32) for _ in range(n_sets)]
    state = [0]

    def run():
        i = state[0] % n_sets
        np.matmul(a[i], b[i], out=c[i])
        state[0] += 1

    return run


def sweep_sides(llc_bytes: int, *, mode: str, elem_bytes: int = ELEM_BYTES,
                max_side: int = MAX_SIDE) -> list[int]:
    """--size-mode별 정사각 변(M = K = N) 목록.

    llc·rotate: 작업 집합(가중치만, K*N*b)이 2×LLC 이상인 가장 작은 정사각
                (gemm_shape_for_llc)을 못으로 삼고 그 변의 1/8·1/4·1/2를 함께 준다.
    resident:   작업 집합(A·B·C 버퍼 합계 3·M²·b)이 LLC보다 작은 변만 준다(없으면 8).
    """
    if mode not in ("llc", "rotate", "resident"):
        raise ValueError(f"size-mode는 llc·rotate·resident 중 하나여야 한다: {mode!r}")
    if mode == "resident":
        sides = []
        side = 8
        while side <= max_side and 3 * side * side * elem_bytes < llc_bytes:
            sides.append(side)
            side *= 2
        return sides or [8]
    k, _ = gemm_shape_for_llc(llc_bytes, factor=2, elem_bytes=elem_bytes)
    capped: list[int] = []
    for side in (k // 8, k // 4, k // 2, k):
        side = min(side, max_side)
        if side >= 8 and side not in capped:
            capped.append(side)
    return capped or [max(8, k)]


def gemm_sweep_table(llc_bytes: int, *, mode: str, quick: bool = False,
                     warmup: int = 3, repeat: int = 30,
                     sides: list[int] | None = None,
                     m: int | None = None,
                     threads: int = DEFAULT_THREADS) -> dict:
    """GEMM 스윕 표. 열은 M, GFLOP/s, GB/s, workset/llc다.

    m은 행 수 M이다. None이면 정사각(M = K = N = side), 1이면 GEMV다.
    quick이면 변을 QUICK_MAX_SIDE로 잘라 최대 두 개만 돌린다(CI용).
    GFLOP/s = 2·M·K·N/median(ns), GB/s = workset/median(ns): ns 단위에서 1e9이 약분된다.
    workset은 A·B·C 버퍼 합계((M·K + K·N + M·N)·b)다.
    """
    if m is not None:
        _check_int("m", m, 1)
    if sides is None:
        sides = sweep_sides(llc_bytes, mode=mode, elem_bytes=ELEM_BYTES)
    if quick:
        sides = sorted({min(side, QUICK_MAX_SIDE) for side in sides})[-2:]
    columns = [
        {"name": "M", "unit": "개"},
        {"name": "GFLOP/s", "unit": "GFLOP/s"},
        {"name": "GB/s", "unit": "GB/s"},
        {"name": "workset/llc", "unit": "비"},
    ]
    rows = []
    with pinned_threads(threads):
        for side in sides:
            row_m = side if m is None else m
            n_sets = (
                rotate_sets_for_llc(llc_bytes, factor=ROTATE_FACTOR,
                                    elem_bytes=ELEM_BYTES, side=side)
                if mode == "rotate" else 1
            )
            stats = harness.measure(
                gemm_callable(row_m, side, side, n_sets=n_sets), warmup=warmup, repeat=repeat
            )
            workset = (row_m * side + side * side + row_m * side) * ELEM_BYTES
            rows.append([
                row_m,
                round(2 * row_m * side * side / stats.median, 3),
                round(workset / stats.median, 3),
                round(workset / llc_bytes, 3),
            ])
        meta = thread_metadata(threads)
    return {"columns": columns, "rows": rows, "meta": meta}