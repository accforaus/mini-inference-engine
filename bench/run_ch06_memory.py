"""ch06 어텐션의 CPU 최대 할당량·실행 시간과 CUDA SDPA 백엔드 측정을 한다."""

import argparse
import json
import math
import statistics
import sys
import time
import tracemalloc

import numpy as np

from bench import harness, trials
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from mie.ref.numpy_attention import attention, attention_tiled

__all__ = [
    "attention_memory_table", "main", "measure_attention", "measure_sdpa",
    "sdpa_memory_table",
]

SEED = 20261219
DIM = 4
DEFAULT_BLOCK = 32
IMPLS = ("naive", "tiled")
SDPA_DIM = 64
SDPA_WARMUP = 3
SDPA_REPEAT = 30
SDPA_BACKENDS = ("flash", "math")


def _check_seq(seq: int) -> int:
    if type(seq) is not int or seq < 1:
        raise ValueError(f"seq는 1 이상의 정수여야 한다: {seq!r}")
    return seq


def _check_block(block: int) -> int:
    if type(block) is not int or block < 1:
        raise ValueError(f"block은 1 이상의 정수여야 한다: {block!r}")
    return block


def _check_heads_dim(heads: int, dim: int) -> None:
    if type(heads) is not int or heads < 1:
        raise ValueError(f"heads는 1 이상의 정수여야 한다: {heads!r}")
    if type(dim) is not int or dim < 1:
        raise ValueError(f"dim는 1 이상의 정수여야 한다: {dim!r}")


def _positive_int_arg(value: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"1 이상의 정수여야 한다: {value!r}") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"1 이상의 정수여야 한다: {value!r}")
    return parsed


def _min_warmup_seconds_arg(value: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise argparse.ArgumentTypeError(
            f"--min-warmup-seconds는 유한한 음이 아닌 숫자여야 한다(받은 것: {value!r})"
        ) from error
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError(
            f"--min-warmup-seconds는 유한한 음이 아닌 숫자여야 한다(받은 것: {value!r})"
        )
    return parsed


def _inputs(seq: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED + seq)
    q = rng.standard_normal((1, seq, DIM))
    k = rng.standard_normal((1, seq, DIM))
    v = rng.standard_normal((1, seq, DIM))
    return q, k, v


def _callable(seq: int, impl: str, block: int):
    q, k, v = _inputs(seq)
    if impl == "naive":
        return lambda: attention(q, k, v, causal=False)
    if impl == "tiled":
        return lambda: attention_tiled(q, k, v, block, causal=False)
    raise ValueError(f"impl은 naive 또는 tiled여야 한다: {impl!r}")


def measure_attention(
    seq: int, impl: str, block: int = DEFAULT_BLOCK, *, min_warmup_s: float = 0.0
) -> dict:
    """추적을 끈 시간과 별도 traced memory 패스의 결과를 돌려준다."""
    was_tracing = tracemalloc.is_tracing()
    try:
        if was_tracing:
            tracemalloc.stop()
        _check_seq(seq)
        _check_block(block)
        fn = _callable(seq, impl, block)
        warmup_calls = harness.warmup_for_time(
            fn, warmup=1, min_warmup_s=min_warmup_s
        )
        start = time.perf_counter_ns()
        fn()
        stop = time.perf_counter_ns()
        tracemalloc.start()
        try:
            result = fn()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        # NumPy의 일부 할당은 tracemalloc이 보지 못할 수 있다. 결과
        # 배열 자체의 nbytes는 반드시 할당된 양이므로 해당 값을 하한으로 둔다.
        peak = max(int(peak), int(getattr(result, "nbytes", 0)))
        elapsed_ns = max(stop - start, 1)
        return {
            "peak_memory_bytes": peak,
            "time_ms": elapsed_ns * 1e-6,
            "warmup_calls": warmup_calls,
        }
    finally:
        if was_tracing:
            tracemalloc.start()
        elif tracemalloc.is_tracing():
            tracemalloc.stop()


def attention_memory_table(seqs, impls, *, block: int = DEFAULT_BLOCK,
                           threads: int = DEFAULT_THREADS,
                           min_warmup_s: float = 0.0) -> dict:
    """seq와 impl 조합마다 메모리·시간 행을 만든다."""
    seqs = list(seqs)
    impls = list(impls)
    if not seqs or not impls:
        raise ValueError("seq와 impl 목록은 비어 있으면 안 된다")
    for seq in seqs:
        _check_seq(seq)
    for impl in impls:
        if impl not in IMPLS:
            raise ValueError(f"impl은 naive 또는 tiled여야 한다: {impl!r}")
    _check_block(block)
    minimum_s = harness._normalize_min_warmup_s(min_warmup_s)
    columns = [
        {"name": "seq", "unit": "token"},
        {"name": "impl"},
        {"name": "peak_memory_bytes", "unit": "B"},
        {"name": "time_ms", "unit": "ms"},
    ]
    rows = []
    warmup_calls = {}
    with pinned_threads(threads):
        for seq in seqs:
            for impl in impls:
                measured = measure_attention(
                    seq, impl, block, min_warmup_s=minimum_s
                )
                warmup_calls[f"{seq}:{impl}"] = measured["warmup_calls"]
                rows.append([seq, impl, measured["peak_memory_bytes"], measured["time_ms"]])
        meta = thread_metadata(threads)
        meta["min_warmup_s"] = minimum_s
        meta["warmup_calls"] = warmup_calls
    return {"columns": columns, "rows": rows, "meta": meta}


def measure_sdpa(
    seq: int,
    backend: str,
    *,
    heads: int = 1,
    dim: int = SDPA_DIM,
    warmup: int = SDPA_WARMUP,
    repeat: int = SDPA_REPEAT,
    min_warmup_s: float = 0.0,
) -> dict:
    """CUDA SDPA 한 백엔드의 시간 중앙값과 측정 구간 최대 할당량을 잰다.

    입력 텐서는 측정 구간 전에 만들고, 워밍업도 peak에서 제외한다.
    flash가 사용할 수 없는 GPU에서는 math로 떨어지지 않고 오류로 끝낸다.
    """
    _check_seq(seq)
    _check_heads_dim(heads, dim)
    if backend not in SDPA_BACKENDS:
        raise ValueError(f"backend는 flash 또는 math여야 한다: {backend!r}")
    if type(warmup) is not int or warmup < 0:
        raise ValueError(f"warmup은 0 이상의 정수여야 한다: {warmup!r}")
    if type(repeat) is not int or repeat < 1:
        raise ValueError(f"repeat은 1 이상의 정수여야 한다: {repeat!r}")
    minimum_s = harness._normalize_min_warmup_s(min_warmup_s)

    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if not torch.cuda.is_available():
        raise ValueError("CUDA를 쓸 수 없다: torch.cuda.is_available()이 거짓이다")
    backend_enum = {
        "flash": SDPBackend.FLASH_ATTENTION,
        "math": SDPBackend.MATH,
    }[backend]
    torch.manual_seed(SEED + seq)
    q = torch.randn((1, heads, seq, dim), device="cuda", dtype=torch.float16)
    k = torch.randn((1, heads, seq, dim), device="cuda", dtype=torch.float16)
    v = torch.randn((1, heads, seq, dim), device="cuda", dtype=torch.float16)

    def call():
        return F.scaled_dot_product_attention(q, k, v)

    samples = []
    with sdpa_kernel(backend_enum), torch.no_grad():
        warmup_calls = harness.warmup_for_time(
            call, warmup=warmup, min_warmup_s=minimum_s
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(repeat):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = call()
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))
            del result
    return {
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "time_ms": statistics.median(samples),
        "warmup_calls": warmup_calls,
    }


def sdpa_memory_table(seqs, backends, *, heads: int = 1, dim: int = SDPA_DIM,
                      warmup: int = SDPA_WARMUP, repeat: int = SDPA_REPEAT,
                      threads: int = DEFAULT_THREADS,
                      min_warmup_s: float = 0.0) -> dict:
    """seq와 SDPA 백엔드 조합마다 시간·최대 할당량 행을 만든다."""
    seqs = list(seqs)
    backends = list(backends)
    if not seqs or not backends:
        raise ValueError("seq와 backend 목록은 비어 있으면 안 된다")
    for seq in seqs:
        _check_seq(seq)
    _check_heads_dim(heads, dim)
    for backend in backends:
        if backend not in SDPA_BACKENDS:
            raise ValueError(f"backend는 flash 또는 math여야 한다: {backend!r}")
    minimum_s = harness._normalize_min_warmup_s(min_warmup_s)
    columns = [
        {"name": "seq", "unit": "token"},
        {"name": "backend"},
        {"name": "peak_memory_bytes", "unit": "B"},
        {"name": "time_ms", "unit": "ms"},
    ]
    rows = []
    warmup_calls = {}
    with pinned_threads(threads):
        for seq in seqs:
            for backend in backends:
                measured = measure_sdpa(
                    seq, backend, heads=heads, dim=dim, warmup=warmup, repeat=repeat,
                    min_warmup_s=minimum_s,
                )
                warmup_calls[f"{seq}:{backend}"] = measured["warmup_calls"]
                rows.append([seq, backend, measured["peak_memory_bytes"], measured["time_ms"]])
        meta = thread_metadata(threads)
        meta["min_warmup_s"] = minimum_s
        meta["warmup_calls"] = warmup_calls
    return {"columns": columns, "rows": rows, "meta": meta}


def _parse_list(text: str, name: str) -> list[str]:
    values = text.split(",")
    if not values or any(not value for value in values):
        raise ValueError(f"{name}는 쉼표로 끊은 비어 있지 않은 목록이어야 한다")
    return values


def main(argv=None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="ch06 어텐션 메모리·시간 측정", allow_abbrev=False
    )
    parser.add_argument("--seq", required=True, help="쉼표로 끊은 시퀀스 길이")
    parser.add_argument("--impl", default="naive,tiled", help="CPU 측정: naive,tiled 중 하나 이상")
    parser.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="측정 장치. 기본값은 cpu")
    parser.add_argument(
        "--sdpa-backend", default=None,
        help="CUDA SDPA 백엔드 목록(flash,math). --device cuda에서 필요하다",
    )
    parser.add_argument("--heads", type=_positive_int_arg, default=1,
                        help="CUDA SDPA 헤드 수(기본값: 1)")
    parser.add_argument("--dim", type=_positive_int_arg, default=SDPA_DIM,
                        help="CUDA SDPA 헤드 차원(기본값: 64)")
    parser.add_argument("--table-out", default=None)
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                        help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    parser.add_argument(
        "--min-warmup-seconds", type=_min_warmup_seconds_arg, default=1.0,
        help="조합마다 시간 측정 전에 적용할 최소 워밍업 시간(초, 기본값: 1.0)",
    )
    parser.add_argument("--json", action="store_true")
    trials.add_argument(parser)
    args = parser.parse_args(raw_argv)
    if args.trials != 1:
        return trials.run_command(main, argv, args, parser)
    try:
        seqs = [int(value) for value in _parse_list(args.seq, "--seq")]
        if args.device == "cuda":
            if args.sdpa_backend is None:
                raise ValueError("--device cuda에는 --sdpa-backend flash,math가 필요하다")
            backends = _parse_list(args.sdpa_backend, "--sdpa-backend")
            table = sdpa_memory_table(
                seqs, backends, heads=args.heads, dim=args.dim, threads=args.threads,
                min_warmup_s=args.min_warmup_seconds,
            )
        else:
            if args.sdpa_backend is not None:
                raise ValueError("--sdpa-backend는 --device cuda에서만 쓴다")
            if any(
                arg == option or arg.startswith(option + "=")
                for arg in raw_argv
                for option in ("--heads", "--dim")
            ):
                raise ValueError("--heads와 --dim은 --device cuda에서만 쓴다")
            impls = _parse_list(args.impl, "--impl")
            table = attention_memory_table(
                seqs, impls, block=args.block, threads=args.threads,
                min_warmup_s=args.min_warmup_seconds,
            )
    except (TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    if args.table_out:
        from mie.report import write_table

        try:
            write_table(args.table_out, table["columns"], table["rows"], table.get("meta"))
        except ValueError as error:
            parser.error(str(error))
    if args.json:
        print(json.dumps(table, ensure_ascii=False))
    else:
        print("  ".join(column["name"] for column in table["columns"]))
        for row in table["rows"]:
            print("  ".join(str(value) for value in row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
