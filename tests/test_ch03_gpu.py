"""ch03 GPU 측정 시험(메모 5.4). GPU가 있어야 돌고 기본 선택(-m "not gpu")에서 빠진다.

CPU 이미에서는 돌리지 않는다. sync는 torch.cuda.synchronize를 쓴다.
"""

import pytest

pytestmark = pytest.mark.gpu


def test_gemm_measure_with_cuda_sync():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA 장치 없음")
    from bench import harness

    a = torch.randn(256, 256, device="cuda")
    b = torch.randn(256, 256, device="cuda")
    s = harness.measure(lambda: a @ b, warmup=3, repeat=30, sync=torch.cuda.synchronize)
    assert s.n == 30