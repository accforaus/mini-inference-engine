"""ch06 순진·타일 어텐션의 CPU 최대 할당량과 실행 시간을 측정한다."""

import argparse
import json
import time
import tracemalloc

import numpy as np

from mie.ref.numpy_attention import attention, attention_tiled

__all__ = ["attention_memory_table", "main", "measure_attention"]

SEED = 20261219
DIM = 4
DEFAULT_BLOCK = 32
IMPLS = ("naive", "tiled")


def _check_seq(seq: int) -> int:
    if type(seq) is not int or seq < 1:
        raise ValueError(f"seq는 1 이상의 정수여야 한다: {seq!r}")
    return seq


def _check_block(block: int) -> int:
    if type(block) is not int or block < 1:
        raise ValueError(f"block은 1 이상의 정수여야 한다: {block!r}")
    return block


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


def measure_attention(seq: int, impl: str, block: int = DEFAULT_BLOCK) -> dict:
    """한 호출의 tracemalloc peak과 perf_counter_ns 경과 시간을 돌려준다."""
    _check_seq(seq)
    _check_block(block)
    fn = _callable(seq, impl, block)
    fn()  # 측정에 첫 호출 오버헤드를 섞지 않는다.
    tracemalloc.start()
    try:
        start = time.perf_counter_ns()
        result = fn()
        stop = time.perf_counter_ns()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # NumPy의 일부 할당은 tracemalloc이 보지 못할 수 있다. 결과
    # 배열 자체의 nbytes는 반드시 할당된 양이므로 해당 값을 하한으로 둔다.
    peak = max(int(peak), int(getattr(result, "nbytes", 0)))
    elapsed_ns = max(stop - start, 1)
    return {"peak_memory_bytes": peak, "time_ms": elapsed_ns * 1e-6}


def attention_memory_table(seqs, impls, *, block: int = DEFAULT_BLOCK) -> dict:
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
    columns = [
        {"name": "seq", "unit": "token"},
        {"name": "impl"},
        {"name": "peak_memory_bytes", "unit": "B"},
        {"name": "time_ms", "unit": "ms"},
    ]
    rows = []
    for seq in seqs:
        for impl in impls:
            measured = measure_attention(seq, impl, block)
            rows.append([seq, impl, measured["peak_memory_bytes"], measured["time_ms"]])
    return {"columns": columns, "rows": rows}


def _parse_list(text: str, name: str) -> list[str]:
    values = text.split(",")
    if not values or any(not value for value in values):
        raise ValueError(f"{name}는 쉼표로 끊은 비어 있지 않은 목록이어야 한다")
    return values


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="ch06 어텐션 메모리·시간 측정")
    parser.add_argument("--seq", required=True, help="쉼표로 끊은 시퀀스 길이")
    parser.add_argument("--impl", default="naive,tiled", help="naive,tiled 중 하나 이상")
    parser.add_argument("--block", type=int, default=DEFAULT_BLOCK)
    parser.add_argument("--table-out", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        seqs = [int(value) for value in _parse_list(args.seq, "--seq")]
        impls = _parse_list(args.impl, "--impl")
        table = attention_memory_table(seqs, impls, block=args.block)
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    if args.table_out:
        from mie.report import write_table

        write_table(args.table_out, table["columns"], table["rows"])
    if args.json:
        print(json.dumps(table, ensure_ascii=False))
    else:
        print("  ".join(column["name"] for column in table["columns"]))
        for row in table["rows"]:
            print("  ".join(str(value) for value in row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
