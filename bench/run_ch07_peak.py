"""Measure CUDA peak memory separately for prefill and decode.

The model-loading path is intentionally separate from run_ch07_memory.py so the
existing stage table and its measurement path remain unchanged.
"""

import argparse
import json
import sys

from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata


__all__ = [
    "PEAK_COLUMNS",
    "PEAK_STAGES",
    "build_peak_table",
    "main",
    "measure_peak_stages",
    "peak_memory_table",
]

PEAK_STAGES = ("prefill", "decode")
PEAK_COLUMNS = [
    {"name": "stage"},
    {"name": "prev_allocated_bytes", "unit": "B"},
    {"name": "max_allocated_bytes", "unit": "B"},
    {"name": "max_reserved_bytes", "unit": "B"},
    {"name": "requested_bytes", "unit": "B"},
]
REQUESTED_BYTES_KEY = "requested_bytes.all.current"
REQUESTED_BYTES_DEFINITION = "torch.cuda.memory_stats()['requested_bytes.all.current']"


def _requested_bytes(stats):
    if REQUESTED_BYTES_KEY in stats:
        return int(stats[REQUESTED_BYTES_KEY])
    # Keep the fake-statistics path small while preferring the installed API key.
    if "requested_bytes" in stats:
        return int(stats["requested_bytes"])
    raise KeyError(f"memory_stats에 {REQUESTED_BYTES_KEY}가 없다")


def measure_peak_stages(torch_module, prefill, decode):
    """Run each stage after saving allocated bytes and resetting its peak stats."""
    readings = []
    for stage, operation in (("prefill", prefill), ("decode", decode)):
        torch_module.cuda.synchronize()
        previous = int(torch_module.cuda.memory_allocated())
        torch_module.cuda.reset_peak_memory_stats()
        operation()
        torch_module.cuda.synchronize()
        stats = torch_module.cuda.memory_stats()
        readings.append({
            "stage": stage,
            "prev_allocated_bytes": previous,
            "max_allocated_bytes": int(torch_module.cuda.max_memory_allocated()),
            "max_reserved_bytes": int(torch_module.cuda.max_memory_reserved()),
            "requested_bytes": _requested_bytes(stats),
        })
    return readings


def build_peak_table(readings, meta=None):
    if [reading["stage"] for reading in readings] != list(PEAK_STAGES):
        raise ValueError(f"peak 행은 {PEAK_STAGES} 순서여야 한다")
    rows = [[
        reading["stage"],
        reading["prev_allocated_bytes"],
        reading["max_allocated_bytes"],
        reading["max_reserved_bytes"],
        reading["requested_bytes"],
    ] for reading in readings]
    table = {"columns": PEAK_COLUMNS, "rows": rows}
    if meta is not None:
        table["meta"] = meta
    return table


def _allocator_metadata(torch_module):
    stats = torch_module.cuda.memory_stats()
    get_backend = getattr(torch_module.cuda, "get_allocator_backend", None)
    backend = get_backend() if get_backend is not None else "unknown"
    settings = {key: stats[key] for key in ("max_split_size",) if key in stats}
    return {
        "torch_version": torch_module.__version__,
        "allocator_backend": backend,
        "allocator_settings": settings,
        "allocator_settings_source": "torch.cuda.memory_stats()",
        "requested_bytes_definition": REQUESTED_BYTES_DEFINITION,
        "tensor_attribution": "확정하지 못함: 최대치를 만든 텐서를 할당 기록으로 확인하지 못했다",
    }


def peak_memory_table(model_name: str, *, seq: int = 1024, dtype: str = "bf16",
                      device: str = "cuda", threads: int = DEFAULT_THREADS) -> dict:
    if type(seq) is not int or seq < 1:
        raise ValueError(f"seq는 1 이상이어야 한다: {seq!r}")
    if dtype not in ("fp32", "bf16"):
        raise ValueError(f"dtype은 fp32 또는 bf16이어야 한다: {dtype!r}")
    if device != "cuda":
        raise ValueError(f"peak 측정은 cuda 장치만 지원한다: {device!r}")

    with pinned_threads(threads):
        import torch

        if not torch.cuda.is_available():
            raise ValueError("CUDA를 쓸 수 없다: torch.cuda.is_available()이 거짓이다")

        from mie.config import ModelConfig
        from mie.kv.contiguous import ContiguousKVCache
        from mie.model.transformer import Transformer
        from mie.models import snapshot
        from mie.weights import load_weights

        torch_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype]
        path = snapshot(model_name)
        cfg = ModelConfig.from_hf(path)
        weights = load_weights(path, cfg, dtype=torch_dtype, device=device)
        model = Transformer(cfg, weights).eval()
        del weights
        cache = ContiguousKVCache(
            cfg, batch=1, dtype=torch_dtype, impl="prealloc", max_seq=seq + 1, device=device,
        )
        ids = torch.zeros((1, seq), dtype=torch.long, device=device)
        next_id = torch.zeros((1, 1), dtype=torch.long, device=device)

        def prefill():
            with torch.no_grad():
                model(ids, cache=cache, start_pos=0)

        def decode():
            with torch.no_grad():
                model(next_id, cache=cache, start_pos=seq)

        readings = measure_peak_stages(torch, prefill, decode)
        meta = thread_metadata(threads)
        meta.update(_allocator_metadata(torch))
        meta.update({"device": device, "seq": seq, "dtype": dtype})
        return build_peak_table(readings, meta)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="run_ch07_peak.py")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="models.toml 키 또는 repo 이름")
    parser.add_argument("--seq", type=int, default=1024, help="prefill 입력 토큰 수(1 이상)")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--table-out", default=None, help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--main", default=None, help="--json과 함께 첫 행의 이 열 값을 value로 출력한다")
    args = parser.parse_args(argv)
    if args.main is not None and not args.json:
        parser.error("--main은 --json과 함께만 쓸 수 있다")
    if args.seq < 1:
        parser.error(f"--seq는 1 이상이어야 한다(받은 것: {args.seq})")

    import torch

    if not torch.cuda.is_available():
        print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)",
              file=sys.stderr)
        return 1
    try:
        table = peak_memory_table(
            args.model, seq=args.seq, dtype=args.dtype, device=args.device, threads=args.threads,
        )
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.table_out:
        from mie import report

        try:
            report.write_table(args.table_out, table["columns"], table["rows"], table.get("meta"))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.json:
        output = dict(table)
        if args.main is not None:
            names = [column["name"] for column in table["columns"]]
            if args.main not in names:
                parser.error(f"--main은 {names} 중 하나여야 한다: {args.main}")
            if not table["rows"]:
                parser.error("value를 출력할 행이 없다")
            output["value"] = table["rows"][0][names.index(args.main)]
        print(json.dumps(output, ensure_ascii=False, allow_nan=False))
        return 0
    names = [column["name"] for column in table["columns"]]
    print("  ".join(names))
    for row in table["rows"]:
        print("  ".join(str(value) for value in row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
