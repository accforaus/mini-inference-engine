"""Measure CPU RSS and its anonymous, file, and shared-memory components."""

import argparse
import json
import sys
from pathlib import Path

from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata


__all__ = [
    "RSS_COLUMNS",
    "STAGES",
    "build_rss_split_table",
    "main",
    "read_rss_split",
    "rss_split_table",
]

STAGES = ("loaded", "prefill", "decode")
RSS_COLUMNS = [
    {"name": "stage"},
    {"name": "rss_bytes", "unit": "B"},
    {"name": "rss_anon_bytes", "unit": "B"},
    {"name": "rss_file_bytes", "unit": "B"},
    {"name": "rss_shmem_bytes", "unit": "B"},
]
_STATUS_FIELDS = ("VmRSS", "RssAnon", "RssFile", "RssShmem")


def _read_kb(path, fields):
    values = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        key, separator, raw_value = line.partition(":")
        if not separator or key not in fields:
            continue
        parts = raw_value.split()
        if len(parts) != 2 or parts[1] != "kB":
            raise ValueError(f"{path}의 {key} 값을 kB로 읽을 수 없다: {raw_value.strip()!r}")
        values[key] = int(parts[0]) * 1024
    missing = [field for field in fields if field not in values]
    if missing:
        raise ValueError(f"{path}에 필수 항목이 없다: {missing!r}")
    return values


def read_rss_split(status_path="/proc/self/status", smaps_path="/proc/self/smaps_rollup"):
    """Read status values in bytes and optionally cross-check smaps_rollup."""
    status = _read_kb(status_path, _STATUS_FIELDS)
    result = {
        "rss_bytes": status["VmRSS"],
        "rss_anon_bytes": status["RssAnon"],
        "rss_file_bytes": status["RssFile"],
        "rss_shmem_bytes": status["RssShmem"],
    }
    smaps_path = Path(smaps_path)
    if not smaps_path.is_file():
        result.update({
            "smaps_rollup_available": False,
            "smaps_rollup": None,
            "rss_delta_bytes": None,
            "anonymous_delta_bytes": None,
        })
        return result

    smaps = _read_kb(smaps_path, ("Rss", "Anonymous"))
    result.update({
        "smaps_rollup_available": True,
        "smaps_rollup": {
            "rss_bytes": smaps["Rss"],
            "anonymous_bytes": smaps["Anonymous"],
        },
        "rss_delta_bytes": result["rss_bytes"] - smaps["Rss"],
        "anonymous_delta_bytes": result["rss_anon_bytes"] - smaps["Anonymous"],
    })
    return result


def build_rss_split_table(readings, meta=None):
    if set(readings) != set(STAGES):
        raise ValueError(f"RSS 행은 {STAGES} 단계여야 한다")
    rows = []
    for stage in STAGES:
        reading = readings[stage]
        rows.append([
            stage,
            reading["rss_bytes"],
            reading["rss_anon_bytes"],
            reading["rss_file_bytes"],
            reading["rss_shmem_bytes"],
        ])
    table = {"columns": RSS_COLUMNS, "rows": rows}
    if meta is not None:
        table["meta"] = meta
    return table


def _proc_metadata(readings):
    missing = [stage for stage in STAGES if not readings[stage]["smaps_rollup_available"]]
    return {
        "proc_status": "VmRSS·RssAnon·RssFile·RssShmem의 kB 값을 1024배로 변환",
        "smaps_rollup": "Rss와 Anonymous를 status와 교차 검사하고 차이를 바이트 단위 delta로 남긴다",
        "smaps_rollup_available": not missing,
        "smaps_rollup_missing_stages": missing,
        "rss_delta_definition": "status VmRSS - smaps_rollup Rss",
        "anonymous_delta_definition": "status RssAnon - smaps_rollup Anonymous",
    }


def rss_split_table(model_name: str, *, seq: int = 1024, dtype: str = "bf16",
                    device: str = "cpu", threads: int = DEFAULT_THREADS,
                    status_path="/proc/self/status", smaps_path="/proc/self/smaps_rollup") -> dict:
    if type(seq) is not int or seq < 1:
        raise ValueError(f"seq는 1 이상이어야 한다: {seq!r}")
    if dtype not in ("fp32", "bf16"):
        raise ValueError(f"dtype은 fp32 또는 bf16이어야 한다: {dtype!r}")
    if device != "cpu":
        raise ValueError(f"RSS 분할 측정은 cpu 장치만 지원한다: {device!r}")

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
        readings = {"loaded": read_rss_split(status_path, smaps_path)}
        cache = ContiguousKVCache(
            cfg, batch=1, dtype=torch_dtype, impl="prealloc", max_seq=seq + 1, device=device,
        )
        ids = torch.zeros((1, seq), dtype=torch.long, device=device)
        with torch.no_grad():
            model(ids, cache=cache, start_pos=0)
        readings["prefill"] = read_rss_split(status_path, smaps_path)
        next_id = torch.zeros((1, 1), dtype=torch.long, device=device)
        with torch.no_grad():
            model(next_id, cache=cache, start_pos=seq)
        readings["decode"] = read_rss_split(status_path, smaps_path)
        table = build_rss_split_table(readings)
        meta = thread_metadata(threads)
        meta.update(_proc_metadata(readings))
        meta.update({"device": device, "seq": seq, "dtype": dtype})
        table["meta"] = meta
        return table


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="run_ch07_rss_split.py")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M", help="models.toml 키 또는 repo 이름")
    parser.add_argument("--seq", type=int, default=1024, help="prefill 입력 토큰 수(1 이상)")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--table-out", default=None, help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--main", default=None, help="--json과 함께 첫 행의 이 열 값을 value로 출력한다")
    args = parser.parse_args(argv)
    if args.main is not None and not args.json:
        parser.error("--main은 --json과 함께만 쓸 수 있다")
    if args.seq < 1:
        parser.error(f"--seq는 1 이상이어야 한다(받은 것: {args.seq})")
    try:
        table = rss_split_table(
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
