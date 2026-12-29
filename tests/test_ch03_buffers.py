"""ch03 벤치마크 버퍼가 실제 메모리를 사용하는지 보는 회귀 시험."""

import ctypes
import os
import time
from inspect import getclosurevars

import numpy as np
import pytest

from bench.run_ch03_bandwidth import copy_callable
from bench.run_ch03_gemm import gemm_callable
from bench.threads import pinned_threads


def _rss_bytes() -> int:
    with open("/proc/self/status", encoding="ascii") as stream:
        for line in stream:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise AssertionError("VmRSS를 읽지 못했다")


def _nonlocals(fn) -> dict:
    return getclosurevars(fn).nonlocals


def _assert_copy_buffer_bytes(src, dst, nbytes: int) -> None:
    assert np.asarray(src).nbytes == nbytes
    assert np.asarray(dst).nbytes == nbytes


def _assert_pages_resident(value) -> None:
    array = np.ascontiguousarray(np.asarray(value))
    page_size = os.sysconf("SC_PAGE_SIZE")
    address = array.ctypes.data
    start = address - address % page_size
    length = address - start + array.nbytes
    page_count = (length + page_size - 1) // page_size
    vector = (ctypes.c_ubyte * page_count)()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    libc.mincore.restype = ctypes.c_int
    result = libc.mincore(ctypes.c_void_p(start), ctypes.c_size_t(length), vector)
    assert result == 0, f"mincore failed with errno {ctypes.get_errno()}"
    assert all(vector), "버퍼의 일부 페이지가 측정 전에 주 메모리에 올라와 있지 않다"


def test_gemm_read_buffers_are_nonzero_and_resident():
    m, k, n = 1, 4096, 2048
    n_sets = 3
    b_bytes = k * n * np.dtype(np.float32).itemsize
    assert b_bytes >= 32 * 1024 * 1024

    before = _rss_bytes()
    run = gemm_callable(m, k, n, n_sets=n_sets)
    after = _rss_bytes()
    buffers = _nonlocals(run)
    a, b, c = buffers["a"], buffers["b"], buffers["c"]
    expected_bytes = sum(
        array.nbytes for arrays in (a, b, c) for array in arrays
    )

    # 값을 읽기 전에 RSS와 mincore로 모든 세트의 페이지를 확인한다.
    assert after - before >= expected_bytes * 0.9
    for arrays in (a, b, c):
        for array in arrays:
            _assert_pages_resident(array)
    for i in range(n_sets):
        assert np.all(a[i] != 0)
        assert np.all(b[i] != 0)
        assert np.all(c[i] == 0)


def test_copy_buffers_are_nonzero_and_dst_pages_are_resident():
    import torch  # noqa: F401

    nbytes = 32 * 1024 * 1024
    before = _rss_bytes()
    run = copy_callable(nbytes)
    after = _rss_bytes()
    buffers = _nonlocals(run)
    src, dst = buffers["src"], buffers["dst"]
    _assert_copy_buffer_bytes(src, dst, nbytes)

    # torch import 후 기준선을 잡아 src와 dst의 준비 cost만 확인한다.
    assert after - before >= 2 * nbytes * 0.9
    _assert_pages_resident(src)
    _assert_pages_resident(dst)
    assert np.all(np.asarray(src) != 0)
    assert np.all(np.asarray(dst) != 0)
    assert not np.array_equal(np.asarray(src), np.asarray(dst))
    run()
    np.testing.assert_array_equal(np.asarray(dst), np.asarray(src))


def test_copy_result_matches_and_buffers_do_not_share_memory():
    run = copy_callable(1024)
    buffers = _nonlocals(run)
    src, dst = buffers["src"], buffers["dst"]
    _assert_copy_buffer_bytes(src, dst, 1024)

    assert not np.shares_memory(np.asarray(src), np.asarray(dst))
    assert np.all(np.asarray(src) != 0)
    assert np.all(np.asarray(dst) != 0)
    assert not np.array_equal(np.asarray(src), np.asarray(dst))
    run()
    np.testing.assert_array_equal(np.asarray(dst), np.asarray(src))


def test_copy_t2_values_and_pages_are_resident_before_measurement():
    import torch  # noqa: F401

    nbytes = 32 * 1024 * 1024
    before = _rss_bytes()
    run = copy_callable(nbytes)
    after = _rss_bytes()
    buffers = _nonlocals(run)
    src, dst = buffers["src"], buffers["dst"]
    _assert_copy_buffer_bytes(src, dst, nbytes)

    # 값을 읽기 전에 RSS와 mincore로 두 텐서의 페이지를 확인한다.
    assert after - before >= 2 * nbytes * 0.9
    _assert_pages_resident(src)
    _assert_pages_resident(dst)
    assert np.all(np.asarray(src) != 0)
    assert np.all(np.asarray(dst) != 0)
    assert not np.array_equal(np.asarray(src), np.asarray(dst))


def _max_copy_cpu_ratio(threads: int) -> float:
    nbytes = 256 * 1024 * 1024
    with pinned_threads(threads):
        run = copy_callable(nbytes)
        run()  # 스레드 풀과 첫 호출 준비를 측정 표본에서 뺀다.
        ratios = []
        for _ in range(5):
            wall_start = time.perf_counter()
            cpu_start = time.process_time()
            run()
            cpu_stop = time.process_time()
            wall_stop = time.perf_counter()
            ratios.append((cpu_stop - cpu_start) / (wall_stop - wall_start))
    return max(ratios)


def test_copy_t3_uses_requested_thread_count():
    one_thread = _max_copy_cpu_ratio(1)
    four_threads = _max_copy_cpu_ratio(4)

    assert one_thread < 1.3, one_thread
    assert four_threads > 2.0, four_threads


@pytest.mark.parametrize("requested", [1, 4])
def test_gemm_numpy_uses_requested_blas_threads(requested):
    with pinned_threads(requested):
        left = np.ones((128, 128), dtype=np.float32)
        right = np.ones((128, 128), dtype=np.float32)
        result = np.matmul(left, right)
        assert np.all(result != 0)

        from threadpoolctl import threadpool_info

        blas_threads = [
            entry.get("num_threads")
            for entry in threadpool_info()
            if entry.get("user_api") == "blas"
        ]

    assert blas_threads
    assert set(blas_threads) == {requested}, blas_threads


def test_gemm_sets_do_not_share_memory():
    run = gemm_callable(2, 3, 4, n_sets=3)
    buffers = _nonlocals(run)
    for name in ("a", "b", "c"):
        arrays = buffers[name]
        for i, left in enumerate(arrays):
            for right in arrays[i + 1:]:
                assert not np.shares_memory(left, right), (name, i)


def test_gemm_matmul_matches_reference():
    run = gemm_callable(2, 3, 4)
    buffers = _nonlocals(run)
    a, b, c = buffers["a"], buffers["b"], buffers["c"]
    run()
    expected = np.matmul(a[0], b[0])
    assert np.any(expected != 0)
    np.testing.assert_allclose(c[0], expected, rtol=1e-6, atol=1e-6)


def test_gemm_output_is_explicitly_filled_after_empty(monkeypatch):
    from bench import run_ch03_gemm as module

    real_empty = np.empty

    def empty_with_nonzero(shape, *args, **kwargs):
        array = real_empty(shape, *args, **kwargs)
        array.fill(1)
        return array

    def reject_full(*args, **kwargs):
        raise AssertionError("c는 np.empty 후 fill(0)으로 만들어야 한다")

    monkeypatch.setattr(np, "empty", empty_with_nonzero)
    monkeypatch.setattr(np, "full", reject_full)
    run = module.gemm_callable(2, 3, 4, n_sets=3)
    c = _nonlocals(run)["c"]
    assert len(c) == 3
    for output in c:
        assert np.all(output == 0)
