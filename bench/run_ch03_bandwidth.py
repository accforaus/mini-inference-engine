"""ch03 복사 대역폭·워밍업 실험 진입점.

측정은 bench.harness.measure(표본 ns)를 쓰고, 표는 메모 5.3의 열을 따른다.
"""

from bench import harness
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_metadata

__all__ = ["copy_callable", "bandwidth_table", "warmup_table"]

COPY_BYTES_DEFAULT = 64 * 1024 * 1024   # 기본 복사 크기
COPY_BYTES_QUICK = 4 * 1024 * 1024      # --quick일 때 복사 크기
WARMUP_BYTES = 1 * 1024 * 1024          # mie bench warmup의 워킹 덩어리 크기
TRAFFIC_FACTOR = 2                      # STREAM copy: 원본 읽기 + 대상 쓰기(쓰기 할당은 세지 않음)


def copy_callable(nbytes: int):
    """한 번 부를 때마다 nbytes를 복사하는 호출 가능한 값을 돌려준다."""
    if type(nbytes) is not int or nbytes < 1:
        raise ValueError(f"nbytes는 1 이상의 정수여야 한다: {nbytes!r}")
    import numpy as np

    src = np.empty(nbytes, dtype=np.uint8)
    dst = np.empty_like(src)

    def run():
        np.copyto(dst, src)

    return run


def bandwidth_table(nbytes: int, *, warmup: int = 3, repeat: int = 30,
                    threads: int = DEFAULT_THREADS) -> dict:
    """복사 대역폭 표. 열은 bytes, n, median(ms), GB/s, traffic GB/s다.

    GB/s = nbytes / median(ns): 복사한 크기만 센다(읽기 1배).
    traffic GB/s = TRAFFIC_FACTOR * nbytes / median(ns): STREAM copy 기준으로
    원본 읽기와 대상 쓰기를 모두 센다(쓰기 할당은 세지 않는다).
    """
    with pinned_threads(threads):
        stats = harness.measure(copy_callable(nbytes), warmup=warmup, repeat=repeat)
        meta = thread_metadata(threads)
    columns = [
        {"name": "bytes", "unit": "B"},
        {"name": "n", "unit": "개"},
        {"name": "median", "unit": "ms"},
        {"name": "GB/s", "unit": "GB/s"},
        {"name": "traffic GB/s", "unit": "GB/s"},
    ]
    rows = [[
        nbytes,
        stats.n,
        stats.median * 1e-6,
        round(nbytes / stats.median, 3),
        round(TRAFFIC_FACTOR * nbytes / stats.median, 3),
    ]]
    return {"columns": columns, "rows": rows, "meta": meta}


def warmup_table(*, warmup: int = 0, repeat: int = 30, nbytes: int = WARMUP_BYTES,
                 threads: int = DEFAULT_THREADS) -> dict:
    """워밍업 효과 표(책 확장안 ch03-warmup-effect-cpu). 열은 iteration, ns다.

    워밍업 호출을 표본에 섞지 않는다(warmup=0): 첫 반복의 느림이 그대로 드러난다.
    행 수는 repeat과 같고 iteration은 0부터 센다.
    """
    with pinned_threads(threads):
        stats = harness.measure(copy_callable(nbytes), warmup=warmup, repeat=repeat)
        meta = thread_metadata(threads)
    columns = [
        {"name": "iteration", "unit": "회"},
        {"name": "ns", "unit": "ns"},
    ]
    rows = [[i, ns] for i, ns in enumerate(stats.samples)]
    return {"columns": columns, "rows": rows, "meta": meta}