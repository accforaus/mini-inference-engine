"""ch07 단계별 메모리 실측과 계획값 비교 진입점.

우리 엔진(Transformer)으로 모델을 적재한 뒤, prefill 전과 decode 한 토큰 뒤의
프로세스 RSS와 CUDA 할당량(memory_allocated·memory_reserved)을 기록한다.
각 단계의 계획값은 가중치·KV·활성값·런타임 오버헤드의 합이다.

CPU에서는 RSS가 공유 라이브러리와 페이지 캐시 등을 함께 세므로 계획값과 잘 맞지
않을 수 있다. cuda 장치인데 CUDA를 쓸 수 없으면 모델을 읽기 전에 이유 한 줄로 끝난다.

사용법(컨테이너 안에서):
    uv run python bench/run_ch07_memory.py --model Qwen/Qwen3-8B --device cuda --dtype bf16 --seq 1024 --json
"""

import argparse
import gc
import json
import os
import sys
from pathlib import Path

from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from mie.cost.memory import (
    RUNTIME_OVERHEAD_BYTES,
    activation_peak_estimate,
    kv_bytes_for,
    weight_bytes,
)

__all__ = [
    "build_memory_table",
    "main",
    "memory_table",
    "plan_bytes_for_stage",
]

STAGES = ("loaded", "prefill", "decode")
MEMORY_COLUMNS = [
    {"name": "stage"},
    {"name": "rss_bytes", "unit": "B"},
    {"name": "allocated_bytes", "unit": "B"},
    {"name": "reserved_bytes", "unit": "B"},
    {"name": "plan_bytes", "unit": "B"},
    {"name": "diff_bytes", "unit": "B"},
]


def plan_bytes_for_stage(cfg, stage: str, *, seq: int, dtype: str) -> int:
    """단계별 계획 바이트.

    loaded: 가중치 + 런타임 오버헤드.
    prefill: 가중치 + KV(seq) + 활성값(seq) + 오버헤드.
    decode: 가중치 + KV(seq+1) + 활성값(seq+1) + 오버헤드.
    """
    if stage not in STAGES:
        raise ValueError(f"알 수 없는 단계: {stage!r} (허용: {', '.join(STAGES)})")
    weights = weight_bytes(cfg, dtype=dtype)
    if stage == "loaded":
        return weights + RUNTIME_OVERHEAD_BYTES
    tokens = seq if stage == "prefill" else seq + 1
    return (
        weights
        + kv_bytes_for(cfg, seq=tokens, batch=1, dtype=dtype)
        + activation_peak_estimate(cfg, seq=tokens, batch=1, dtype=dtype)
        + RUNTIME_OVERHEAD_BYTES
    )


def build_memory_table(cfg, *, seq: int, dtype: str, device: str, readings: dict) -> dict:
    """단계별 실측 읽기와 계획값을 한 표로 묶는다.

    diff_bytes는 cuda면 allocated_bytes - plan_bytes, cpu면 rss_bytes - plan_bytes다.
    """
    if device not in ("cpu", "cuda"):
        raise ValueError(f"device는 cpu 또는 cuda여야 한다: {device!r}")
    rows = []
    for stage in STAGES:
        r = readings[stage]
        plan = plan_bytes_for_stage(cfg, stage, seq=seq, dtype=dtype)
        observed = r["allocated"] if device == "cuda" else r["rss"]
        rows.append([
            stage,
            r["rss"],
            r["allocated"],
            r["reserved"],
            plan,
            observed - plan,
        ])
    return {"columns": MEMORY_COLUMNS, "rows": rows}


def _rss_bytes() -> int:
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
    except (OSError, ValueError, IndexError):
        return 0
    return pages * os.sysconf("SC_PAGE_SIZE")


def _read(device: str) -> dict:
    import torch

    gc.collect()
    if device == "cuda":
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
    else:
        allocated = 0
        reserved = 0
    return {"rss": _rss_bytes(), "allocated": allocated, "reserved": reserved}


def memory_table(model_name: str, *, seq: int, dtype: str, device: str,
                 threads: int = DEFAULT_THREADS) -> dict:
    """모델을 적재하고 prefill·decode를 거치며 단계별 메모리를 잰다."""
    if type(seq) is not int or seq < 1:
        raise ValueError(f"seq는 1 이상이어야 한다: {seq!r}")
    if dtype not in ("fp32", "bf16"):
        raise ValueError(f"dtype은 fp32 또는 bf16이어야 한다: {dtype!r}")
    if device not in ("cpu", "cuda"):
        raise ValueError(f"device는 cpu 또는 cuda여야 한다: {device!r}")

    with pinned_threads(threads):
        import torch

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
        readings = {"loaded": _read(device)}
        cache = ContiguousKVCache(
            cfg, batch=1, dtype=torch_dtype, impl="prealloc", max_seq=seq + 1, device=device,
        )
        ids = torch.zeros((1, seq), dtype=torch.long, device=device)
        with torch.no_grad():
            model(ids, cache=cache, start_pos=0)
        readings["prefill"] = _read(device)
        next_id = torch.zeros((1, 1), dtype=torch.long, device=device)
        with torch.no_grad():
            model(next_id, cache=cache, start_pos=seq)
        readings["decode"] = _read(device)
        table = build_memory_table(cfg, seq=seq, dtype=dtype, device=device, readings=readings)
        meta = thread_metadata(threads)
    table["meta"] = meta
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_ch07_memory.py")
    parser.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    parser.add_argument("--seq", type=int, default=1024, help="prefill 입력 토큰 수(1 이상)")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--table-out", default=None, help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                        help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    parser.add_argument("--json", action="store_true", help="표 한 줄 JSON(columns·rows·meta)을 출력한다")
    parser.add_argument("--main", default=None,
                        help="--json과 함께 첫 행의 이 열 값을 value로 출력한다")
    args = parser.parse_args(argv)
    if args.main is not None and not args.json:
        parser.error("--main은 --json과 함께만 쓸 수 있다")
    if args.seq < 1:
        parser.error(f"--seq는 1 이상이어야 한다(받은 것: {args.seq})")
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)",
                  file=sys.stderr)
            return 1
    try:
        table = memory_table(args.model, seq=args.seq, dtype=args.dtype, device=args.device,
                             threads=args.threads)
    except (TypeError, ValueError) as e:
        parser.error(str(e))
    if args.table_out:
        from mie import report

        try:
            report.write_table(args.table_out, table["columns"], table["rows"], table.get("meta"))
        except ValueError as e:
            parser.error(str(e))
    if args.json:
        if args.main is not None:
            names = [column["name"] for column in table["columns"]]
            if args.main not in names:
                parser.error(f"--main은 {names} 중 하나여야 한다: {args.main}")
            if not table["rows"]:
                parser.error("value를 출력할 행이 없다")
            table["value"] = table["rows"][0][names.index(args.main)]
        print(json.dumps(table, ensure_ascii=False))
        return 0
    names = [column["name"] for column in table["columns"]]
    print("  ".join(names))
    for row in table["rows"]:
        print("  ".join(str(value) for value in row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
