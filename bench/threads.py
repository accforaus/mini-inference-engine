"""측정 명령의 torch·BLAS·OpenMP 스레드 고정과 메타 수집."""

import argparse
import os
from contextlib import contextmanager

DEFAULT_THREADS = 4
THREAD_ENV_NAMES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

__all__ = ["DEFAULT_THREADS", "THREAD_ENV_NAMES", "pinned_threads", "thread_count", "thread_metadata"]


def thread_count(value: str) -> int:
    """argparse가 1 이상의 스레드 수를 받도록 변환한다."""
    try:
        threads = int(value)
    except (TypeError, ValueError) as e:
        raise argparse.ArgumentTypeError(
            f"threads는 1 이상의 정수여야 한다: {value!r}"
        ) from e
    if threads < 1:
        raise argparse.ArgumentTypeError(f"threads는 1 이상의 정수여야 한다: {value!r}")
    return threads


@contextmanager
def pinned_threads(threads: int):
    """측정 범위에서 torch와 native pool의 스레드 수를 고정한다."""
    if type(threads) is not int or threads < 1:
        raise ValueError(f"threads는 1 이상의 정수여야 한다: {threads!r}")
    for name in THREAD_ENV_NAMES:
        os.environ[name] = str(threads)
    os.environ["OMP_DYNAMIC"] = "FALSE"

    # 환경 변수를 정한 뒤 numpy를 로드해야 OpenBLAS가 그 값을 읽는다.
    import numpy  # noqa: F401
    import torch
    from threadpoolctl import ThreadpoolController

    torch.set_num_threads(threads)
    # Controller는 이미 로드된 BLAS·OpenMP 라이브러리를 찾아 제한한다.
    with ThreadpoolController().limit(limits=threads):
        yield


def thread_metadata(threads: int) -> dict:
    """고정 범위 안에서 읽은 실제 스레드 수와 환경 변수를 돌려준다."""
    import torch
    from threadpoolctl import threadpool_info

    info = threadpool_info()
    return {
        "requested_threads": threads,
        "threads": torch.get_num_threads(),
        "torch_threads": torch.get_num_threads(),
        "blas_threads": [
            entry.get("num_threads") for entry in info if entry.get("user_api") == "blas"
        ],
        "openmp_threads": [
            entry.get("num_threads") for entry in info if entry.get("user_api") == "openmp"
        ],
        "env": {
            name: os.environ[name]
            for name in (*THREAD_ENV_NAMES, "OMP_DYNAMIC")
            if name in os.environ
        },
    }
