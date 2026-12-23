"""ch08 서빙 비교: 정적 배칭과 연속 배칭을 같은 트레이스에서 잰다.

명령이 돌고 표(--table-out)를 내는 것이 목적이다. 측정값 자체는 글 티켓에서 만든다.
"""

import argparse
import json
import sys

from bench import trials
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from sim.batching import (
    LENGTH_DISTS,
    generate_workload,
    static_waste_rate,
)

MODES = ("throughput", "latency", "compare", "variance-sweep", "waste-model")
WASTE_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ch08 정적·연속 배칭 비교")
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    p.add_argument("--trace", default=None, help="입력 트레이스(jsonl)")
    p.add_argument("--max-batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rate", type=float, default=2.0)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--len-dist", choices=list(LENGTH_DISTS), default="lognormal")
    p.add_argument("--prompt-len", type=int, default=8)
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                   help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    p.add_argument("--table-out", default=None,
                   help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    trials.add_argument(p)
    return p


def _table_columns(names_and_units):
    return [
        {"name": name, **({"unit": unit} if unit else {})}
        for name, unit in names_and_units
    ]


def _load_requests(trace_path):
    from bench.workload import load_trace

    return load_trace(trace_path)["requests"]


def _run(model, rows, scheduler_name, max_batch):
    from mie.engine.offline import replay_offline
    from mie.engine.request import Request
    from mie.engine.scheduler import ContinuousScheduler, StaticScheduler

    cls = StaticScheduler if scheduler_name == "static" else ContinuousScheduler
    requests = [
        Request(int(row["id"]), float(row["arrival"]), list(row["prompt_ids"]),
                int(row["output_len"]))
        for row in rows
    ]
    return replay_offline(model, requests, cls(max_batch))


def _load_model(args):
    import torch

    from mie.cli import _load_engine_and_tokenizer

    if args.device == "cuda" and not torch.cuda.is_available():
        print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)",
              file=sys.stderr)
        return None
    model, _cfg, _tokenizer = _load_engine_and_tokenizer(args.model, args.dtype, args.device)
    return model


def _waste_table(args):
    if args.n < 1:
        raise ValueError(f"--n은 1 이상이어야 하다(받은 것: {args.n})")
    if args.prompt_len < 1:
        raise ValueError(f"--prompt-len은 1 이상이어야 하다(받은 것: {args.prompt_len})")
    workload = generate_workload(
        args.seed, args.rate, args.len_dist, n=args.n, prompt_len=args.prompt_len
    )
    lengths = [int(row["output_len"]) for row in workload]
    sizes = sorted({b for b in WASTE_BATCH_SIZES if b <= len(lengths)} | {len(lengths)})
    mean_len = sum(lengths) / len(lengths)
    max_len = max(lengths)
    rows = []
    for batch_size in sizes:
        chunks = [lengths[i:i + batch_size] for i in range(0, len(lengths), batch_size)]
        waste = sum(static_waste_rate(chunk) for chunk in chunks) / len(chunks)
        rows.append([batch_size, mean_len, max_len, waste])
    columns = _table_columns([
        ("batch_size", "count"),
        ("mean_output_len", "token"),
        ("max_output_len", "token"),
        ("waste_rate", "ratio"),
    ])
    return {"columns": columns, "rows": rows}


def _serving_table(args):
    if args.max_batch < 1:
        raise ValueError(f"--max-batch는 1 이상이어야 하다(받은 것: {args.max_batch})")
    if args.prompt_len < 1:
        raise ValueError(f"--prompt-len은 1 이상이어야 하다(받은 것: {args.prompt_len})")
    if args.n < 1:
        raise ValueError(f"--n은 1 이상이어야 하다(받은 것: {args.n})")

    if args.mode == "variance-sweep":
        workloads = {
            length_dist: generate_workload(
                args.seed, args.rate, length_dist, n=args.n, prompt_len=args.prompt_len
            )
            for length_dist in LENGTH_DISTS
        }
        model = _load_model(args)
        if model is None:
            return None
        columns = _table_columns([
            ("len_dist", None),
            ("scheduler", None),
            ("throughput_req_s", "req/s"),
            ("p95_e2e_s", "s"),
        ])
        rows = []
        for length_dist in LENGTH_DISTS:
            workload = workloads[length_dist]
            for scheduler_name in ("static", "continuous"):
                summary = _run(model, workload, scheduler_name, args.max_batch)["summary"]
                rows.append([
                    length_dist, scheduler_name,
                    summary["throughput_req_s"], summary["p95_e2e_s"],
                ])
        return {"columns": columns, "rows": rows}

    if args.trace is None:
        raise ValueError(f"--mode {args.mode}에는 --trace가 필요하다")
    workload = _load_requests(args.trace)
    model = _load_model(args)
    if model is None:
        return None

    if args.mode == "throughput":
        columns = _table_columns([
            ("scheduler", None),
            ("time_s", "s"),
            ("throughput_req_s", "req/s"),
            ("utilization", "ratio"),
        ])
        rows = []
        for scheduler_name in ("static", "continuous"):
            summary = _run(model, workload, scheduler_name, args.max_batch)["summary"]
            rows.append([
                scheduler_name, summary["time_s"],
                summary["throughput_req_s"], summary["utilization"],
            ])
        return {"columns": columns, "rows": rows}
    if args.mode == "latency":
        columns = _table_columns([
            ("scheduler", None),
            ("p50_e2e_s", "s"),
            ("p95_e2e_s", "s"),
            ("p95_ttft_s", "s"),
        ])
        rows = []
        for scheduler_name in ("static", "continuous"):
            summary = _run(model, workload, scheduler_name, args.max_batch)["summary"]
            rows.append([
                scheduler_name, summary["p50_e2e_s"],
                summary["p95_e2e_s"], summary["p95_ttft_s"],
            ])
        return {"columns": columns, "rows": rows}
    if args.mode == "compare":
        columns = _table_columns([
            ("scheduler", None),
            ("throughput_req_s", "req/s"),
            ("p50_e2e_s", "s"),
            ("p95_e2e_s", "s"),
            ("p95_ttft_s", "s"),
            ("utilization", "ratio"),
        ])
        rows = []
        for scheduler_name in ("static", "continuous"):
            summary = _run(model, workload, scheduler_name, args.max_batch)["summary"]
            rows.append([
                scheduler_name, summary["throughput_req_s"],
                summary["p50_e2e_s"], summary["p95_e2e_s"],
                summary["p95_ttft_s"], summary["utilization"],
            ])
        return {"columns": columns, "rows": rows}
    raise ValueError(f"알 수 없는 mode다: {args.mode}")


def main(argv=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.trials != 1:
        return trials.run_command(main, argv, args, parser)
    if args.rate <= 0:
        print(f"오류: --rate는 양수여야 하다(받은 것: {args.rate})", file=sys.stderr)
        return 2
    if args.max_batch < 1:
        print(f"오류: --max-batch는 1 이상이어야 하다(받은 것: {args.max_batch})",
              file=sys.stderr)
        return 2
    if args.n < 1:
        print(f"오류: --n은 1 이상이어야 하다(받은 것: {args.n})", file=sys.stderr)
        return 2
    if args.table_out is not None:
        from mie import report

        try:
            report.table_path(args.table_out)
        except ValueError as e:
            print(f"오류: {e}", file=sys.stderr)
            return 1
    try:
        with pinned_threads(args.threads):
            if args.mode == "waste-model":
                table = _waste_table(args)
                meta = None
            else:
                table = _serving_table(args)
                if table is None:
                    return 1
                meta = thread_metadata(args.threads)
    except (OSError, TypeError, ValueError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1
    if meta is not None:
        table["meta"] = meta
    if args.table_out is not None:
        from mie import report

        try:
            report.write_table(args.table_out, table["columns"], table["rows"], meta)
        except ValueError as e:
            print(f"오류: {e}", file=sys.stderr)
            return 1
    print(json.dumps(table, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
