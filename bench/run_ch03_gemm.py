"""ch03 GEMM 실험 진입점. LLC 기준 모양 고르기, rotate 모드 버퍼 세트, 측정 표.

측정은 bench.harness.measure(표본 ns)를 쓴다.
"""

import math
import time

from bench import harness
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_metadata

ROTATE_FACTOR = 2        # rotate 모드: 버퍼 합계 >= ROTATE_FACTOR × LLC
ELEM_BYTES = 4           # 스윕은 fp32다(numpy에 bf16이 없다)
QUICK_MAX_SIDE = 512     # --quick일 때 스윕 변의 상한
MAX_SIDE = 4096          # 기본 스윕 변의 상한
M_SWEEP_MS = (1, 2, 4, 8, 16, 32)   # M 스윕 행. M=1(GEMV)을 포함한다
M_SWEEP_QUICK_MS = (1, 2)           # --quick일 때 M 스윕 행
GEMV_CASES = ("resident", "rotate", "call-only")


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


def rotate_sets_for_shape(llc_bytes: int, *, factor: int, elem_bytes: int,
                          m: int, k: int, n: int) -> int:
    """모양 (M, K, N)의 세트로 버퍼 합계가 factor*llc_bytes 이상이 되는 최소 세트 수.

    세트 하나는 A(M·K), B(K·N), C(M·N) 버퍼이므로 (M·K + K·N + M·N)·b 바이트다.
    """
    _check_int("llc_bytes", llc_bytes, 1)
    _check_int("factor", factor, 1)
    _check_int("elem_bytes", elem_bytes, 1)
    _check_int("m", m, 1)
    _check_int("k", k, 1)
    _check_int("n", n, 1)
    set_bytes = (m * k + k * n + m * n) * elem_bytes
    return -(-(factor * llc_bytes) // set_bytes)


def rotate_sets_for_llc(llc_bytes: int, *, factor: int, elem_bytes: int, side: int) -> int:
    """정사각 GEMM(M = K = N = side)의 rotate 세트 수. 결과는 기존과 같다."""
    _check_int("side", side, 1)
    return rotate_sets_for_shape(
        llc_bytes, factor=factor, elem_bytes=elem_bytes, m=side, k=side, n=side
    )


def _warmup_for_sets(warmup: int, n_sets: int) -> int:
    """세트가 여러 개인 rotate면 측정 전에 모든 세트를 한 번 돌도록 워밍업을 올린다.

    세트가 하나면 주어진 warmup을 그대로 쓴다.
    """
    if n_sets > 1:
        return max(warmup, n_sets)
    return warmup


def gemm_callable(m: int, k: int, n: int, *, n_sets: int = 1):
    """fp32로 C = A·B 한 번을 수행하는 호출 가능한 값을 돌려준다.

    n_sets > 1이면 세트마다 버퍼를 하나씩 회전하며 수행한다(rotate 모드).
    """
    for name, value in (("m", m), ("k", k), ("n", n), ("n_sets", n_sets)):
        _check_int(name, value, 1)
    import numpy as np

    rng = np.random.default_rng(0)
    # 측정 버퍼가 주 메모리에 머물도록 0이 아닌 난수와 fill로 모두 쓴다.
    # c는 empty 후 fill(0)으로 모든 페이지를 한 번 쓴다.
    a = [
        rng.random((m, k), dtype=np.float32) + np.float32(0.5)
        for _ in range(n_sets)
    ]
    b = [
        rng.random((k, n), dtype=np.float32) + np.float32(0.5)
        for _ in range(n_sets)
    ]
    c = [np.empty((m, n), dtype=np.float32) for _ in range(n_sets)]
    for output in c:
        output.fill(0)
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
                     threads: int = DEFAULT_THREADS,
                     min_warmup_s: float = 0.0) -> dict:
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
    warmup_calls = {}
    with pinned_threads(threads):
        for side in sides:
            row_m = side if m is None else m
            n_sets = (
                rotate_sets_for_llc(llc_bytes, factor=ROTATE_FACTOR,
                                    elem_bytes=ELEM_BYTES, side=side)
                if mode == "rotate" else 1
            )
            row_warmup = _warmup_for_sets(warmup, n_sets)
            stats, actual_warmup = harness._measure_with_warmup_count(
                gemm_callable(row_m, side, side, n_sets=n_sets),
                warmup=row_warmup, repeat=repeat, min_warmup_s=min_warmup_s,
            )
            warmup_calls[str(side)] = actual_warmup
            workset = (row_m * side + side * side + row_m * side) * ELEM_BYTES
            rows.append([
                row_m,
                round(2 * row_m * side * side / stats.median, 3),
                round(workset / stats.median, 3),
                round(workset / llc_bytes, 3),
            ])
        meta = thread_metadata(threads)
        meta["warmup_calls"] = warmup_calls
        meta["min_warmup_s"] = float(min_warmup_s)
    return {"columns": columns, "rows": rows, "meta": meta}


def m_sweep_shape(llc_bytes: int, *, mode: str,
                  elem_bytes: int = ELEM_BYTES) -> tuple[int, int]:
    """M 스윕에서 고정할 (K, N).

    resident: 가중치(K*N*elem_bytes)가 LLC보다 작은 가장 큰 정사각 변을 쓴다.
    llc:      가중치가 2×LLC 이상인 가장 작은 정사각 변(gemm_shape_for_llc)을 쓴다.
    """
    _check_int("llc_bytes", llc_bytes, 1)
    _check_int("elem_bytes", elem_bytes, 1)
    if mode == "resident":
        side = sweep_sides(llc_bytes, mode="resident", elem_bytes=elem_bytes)[-1]
        return side, side
    if mode == "llc":
        return gemm_shape_for_llc(llc_bytes, factor=ROTATE_FACTOR, elem_bytes=elem_bytes)
    raise ValueError(f"M 스윕 size-mode는 resident·llc 중 하나여야 한다: {mode!r}")


def gemm_m_sweep_table(llc_bytes: int, *, mode: str, quick: bool = False,
                       warmup: int = 3, repeat: int = 30,
                       llc_total_bytes: int | None = None,
                       llc_count: int = 1,
                       threads: int = DEFAULT_THREADS,
                       min_warmup_s: float = 0.0) -> dict:
    """K·N을 고정하고 M만 바꾸는 GEMM 스윕 표.

    열은 M, 연산 강도(모델), GFLOP/s, GB/s, workset/llc, weight/llc다.
    resident는 가중치가 LLC 하나보다 작은 조건, llc는 가중치가 허용 CPU가 닿는
    LLC 크기 합계(llc_total_bytes)의 2배 이상인 조건이다.
    workset/llc와 weight/llc의 분모는 LLC 하나(llc_bytes)다.
    연산 강도(모델) = 2·M·K·N / workset, workset = (M·K + K·N + M·N)·b.
    """
    _check_int("llc_bytes", llc_bytes, 1)
    total_llc = llc_bytes if llc_total_bytes is None else llc_total_bytes
    _check_int("llc_total_bytes", total_llc, 1)
    _check_int("llc_count", llc_count, 1)
    shape_llc = llc_bytes if mode == "resident" else total_llc
    k, n = m_sweep_shape(shape_llc, mode=mode, elem_bytes=ELEM_BYTES)
    ms = M_SWEEP_QUICK_MS if quick else M_SWEEP_MS
    weight = k * n * ELEM_BYTES
    columns = [
        {"name": "M", "unit": "개"},
        {"name": "연산 강도(모델)", "unit": "FLOP/byte"},
        {"name": "GFLOP/s", "unit": "GFLOP/s"},
        {"name": "GB/s", "unit": "GB/s"},
        {"name": "workset/llc", "unit": "비"},
        {"name": "weight/llc", "unit": "비"},
    ]
    rows = []
    warmup_calls = {}
    with pinned_threads(threads):
        for m in ms:
            stats, actual_warmup = harness._measure_with_warmup_count(
                gemm_callable(m, k, n), warmup=warmup, repeat=repeat,
                min_warmup_s=min_warmup_s,
            )
            warmup_calls[str(m)] = actual_warmup
            flops = 2 * m * k * n
            workset = (m * k + k * n + m * n) * ELEM_BYTES
            rows.append([
                m,
                round(flops / workset, 3),
                round(flops / stats.median, 3),
                round(workset / stats.median, 3),
                round(workset / llc_bytes, 3),
                round(weight / llc_bytes, 3),
            ])
        meta = thread_metadata(threads)
        meta.update({
            "llc_bytes": llc_bytes,
            "llc_total_bytes": total_llc,
            "llc_count": llc_count,
            "warmup_calls": warmup_calls,
            "min_warmup_s": float(min_warmup_s),
            "note": "workset/llc와 weight/llc의 분모는 LLC 하나의 크기다(LLC 합계 아님).",
        })
    return {"columns": columns, "rows": rows, "meta": meta}


def gemv_compare_table(llc_bytes: int, *, warmup: int = 3, repeat: int = 30,
                       llc_total_bytes: int | None = None,
                       llc_count: int = 1,
                       threads: int = DEFAULT_THREADS,
                       min_warmup_s: float = 0.0) -> dict:
    """같은 모양의 resident·rotate GEMV 대조 표와 호출 부담 행.

    resident는 버퍼 세트 1개, rotate는 세트 버퍼 합계가 ROTATE_FACTOR×
    llc_total_bytes 이상인 세트 수다. 세트 크기는 실제 GEMV 모양
    (M·K + K·N + M·N)·b로 센다.
    모양(M=1, K=N)은 resident 조건(버퍼 합계 < LLC 하나)에서 고정해 두 조건이 같다.
    workset/llc와 buffers/llc의 분모는 LLC 하나(llc_bytes)다.
    call-only 행은 M=K=N=1로 호출만 하고 계산이 거의 없는 입력의 시간이다.
    """
    _check_int("llc_bytes", llc_bytes, 1)
    total_llc = llc_bytes if llc_total_bytes is None else llc_total_bytes
    _check_int("llc_total_bytes", total_llc, 1)
    _check_int("llc_count", llc_count, 1)
    side = sweep_sides(llc_bytes, mode="resident", elem_bytes=ELEM_BYTES)[-1]
    rotate_sets = rotate_sets_for_shape(
        total_llc, factor=ROTATE_FACTOR, elem_bytes=ELEM_BYTES,
        m=1, k=side, n=side,
    )
    cases = (
        ("resident", 1, side, side, 1),
        ("rotate", 1, side, side, rotate_sets),
        ("call-only", 1, 1, 1, 1),
    )
    columns = [
        {"name": "case", "unit": "문자열"},
        {"name": "M", "unit": "개"},
        {"name": "K", "unit": "개"},
        {"name": "N", "unit": "개"},
        {"name": "median_ns", "unit": "ns"},
        {"name": "GFLOP/s", "unit": "GFLOP/s"},
        {"name": "GB/s", "unit": "GB/s"},
        {"name": "workset/llc", "unit": "비"},
        {"name": "sets", "unit": "개"},
        {"name": "buffers/llc", "unit": "비"},
    ]
    rows = []
    warmup_calls = {}
    with pinned_threads(threads):
        for case, m, k, n, n_sets in cases:
            case_warmup = _warmup_for_sets(warmup, n_sets)
            stats, actual_warmup = harness._measure_with_warmup_count(
                gemm_callable(m, k, n, n_sets=n_sets),
                warmup=case_warmup, repeat=repeat, min_warmup_s=min_warmup_s,
            )
            warmup_calls[case] = actual_warmup
            flops = 2 * m * k * n
            workset = (m * k + k * n + m * n) * ELEM_BYTES
            rows.append([
                case,
                m,
                k,
                n,
                stats.median,
                round(flops / stats.median, 3),
                round(workset / stats.median, 3),
                round(workset / llc_bytes, 3),
                n_sets,
                round(n_sets * workset / llc_bytes, 3),
            ])
        meta = thread_metadata(threads)
        meta.update({
            "llc_bytes": llc_bytes,
            "llc_total_bytes": total_llc,
            "llc_count": llc_count,
            "warmup_calls": warmup_calls,
            "min_warmup_s": float(min_warmup_s),
            "note": "workset/llc와 buffers/llc의 분모는 LLC 하나의 크기다(LLC 합계 아님).",
        })
    return {"columns": columns, "rows": rows, "meta": meta}


def warmup_time_table(llc_bytes: int, *, repeat: int = 30,
                      threads: int = DEFAULT_THREADS) -> dict:
    """시간 조건별 GEMV 워밍업과 측정 중앙값을 낸다."""
    k, n = m_sweep_shape(llc_bytes, mode="resident", elem_bytes=ELEM_BYTES)
    warmup_seconds = (0, 0.01, 0.03, 0.1, 0.3, 1, 2)
    columns = [
        {"name": "warmup_s", "unit": "s"},
        {"name": "warmup_calls", "unit": "회"},
        {"name": "median_us", "unit": "µs"},
        {"name": "GFLOP/s", "unit": "GFLOP/s"},
    ]
    rows = []
    with pinned_threads(threads):
        for warmup_s in warmup_seconds:
            fn = gemm_callable(1, k, n)
            time.sleep(1.0)
            stats, actual_warmup = harness._measure_with_warmup_count(
                fn, warmup=0, repeat=repeat, min_warmup_s=warmup_s,
            )
            rows.append([
                warmup_s,
                actual_warmup,
                stats.median / 1000,
                round(2 * k * n / stats.median, 3),
            ])
        meta = thread_metadata(threads)
        meta.update({
            "llc_bytes": llc_bytes,
            "K": k,
            "N": n,
            "row_sleep_s": 1.0,
        })
    return {"columns": columns, "rows": rows, "meta": meta}
