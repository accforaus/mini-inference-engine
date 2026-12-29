"""ch08 서빙 비교: 정적 배칭과 연속 배칭을 같은 트레이스에서 잰다.

명령이 돌고 표(--table-out)를 내는 것이 목적이다. 측정값 자체는 글 티켓에서 만든다.
"""

import argparse
import json
import math
import statistics
import sys

from bench import trials
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from sim.batching import (
    LENGTH_DISTS,
    generate_fixed_mean_workload,
    generate_workload,
    simulate_continuous,
    simulate_static,
    static_waste_rate,
)

MODES = (
    "throughput", "latency", "compare", "variance-sweep", "waste-model",
    "fixed-mean-variance", "fixed-mean-steps-model", "little-law", "queue-breakdown",
)
WASTE_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ch08 정적·연속 배칭 비교")
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    p.add_argument("--trace", default=None, help="입력 트레이스(jsonl)")
    p.add_argument("--max-batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rate", type=float, default=2.0)
    p.add_argument("--arrival", choices=["poisson", "burst"], default="poisson")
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
    p.add_argument("--warmup", type=int, default=0,
                   help="결과 표본에서 뺀 워밍업 재생 수")
    p.add_argument("--seeds", default=None,
                   help="고정 평균 스윕의 시드 목록(포함 범위 start-end 또는 쉼표로 구분한 정수 목록)")
    p.add_argument("--mean-output-len", type=int, default=32,
                   help="고정 평균 스윕의 목표 평균 출력 길이")
    p.add_argument("--observation-start", type=float, default=None)
    p.add_argument("--observation-end", type=float, default=None)
    p.add_argument("--scheduler", choices=["static", "continuous"], default=None)
    p.add_argument("--trial-index", type=int, default=0, help=argparse.SUPPRESS)
    return p


def _table_columns(names_and_units):
    return [
        {"name": name, **({"unit": unit} if unit else {})}
        for name, unit in names_and_units
    ]


def _load_requests(trace_path):
    from bench.workload import load_trace

    return load_trace(trace_path)["requests"]


def _apply_arrival(args, workload):
    if getattr(args, "arrival", "poisson") == "burst":
        return [{**row, "arrival": 0.0} for row in workload]
    return workload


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


def _scheduler_order(trial_index: int) -> tuple[str, str]:
    if trial_index % 2:
        return "continuous", "static"
    return "static", "continuous"


def _run_pair(
    model, workload, max_batch: int, *, warmup: int = 0,
    trial_index: int = 0, scheduler_names=None,
) -> dict:
    names = tuple(scheduler_names or _scheduler_order(trial_index))
    for scheduler_name in names:
        for _ in range(warmup):
            _run(model, workload, scheduler_name, max_batch)
    results = {}
    for scheduler_name in names:
        results[scheduler_name] = _run(model, workload, scheduler_name, max_batch)
    return results


def _parse_seeds(args) -> list[int]:
    text = getattr(args, "seeds", None)
    if text is None:
        return [args.seed]
    if not isinstance(text, str):
        raise ValueError(f"--seeds는 포함 범위나 쉼표 목록이어야 한다: {text!r}")

    stripped = text.strip()
    if "," not in stripped and "-" in stripped:
        bounds = stripped.split("-")
        if len(bounds) != 2:
            raise ValueError(f"--seeds 범위는 start-end 형식이어야 한다: {text!r}")
        try:
            start, end = (int(part.strip()) for part in bounds)
        except ValueError as error:
            raise ValueError(f"--seeds 범위는 정수 두 개여야 한다: {text!r}") from error
        if start < 0 or end < 0 or start > end:
            raise ValueError(f"--seeds 범위는 0 이상의 오름차순이어야 한다: {text!r}")
        return list(range(start, end + 1))

    try:
        seeds = [int(part.strip()) for part in stripped.split(",")]
    except ValueError as error:
        raise ValueError(f"--seeds는 포함 범위나 쉼표로 구분한 정수 목록이어야 한다: {text!r}") from error
    if not seeds or any(part.strip() == "" for part in stripped.split(",")):
        raise ValueError("--seeds에 빈 시드가 있다")
    duplicates = sorted({seed for seed in seeds if seeds.count(seed) > 1})
    if duplicates:
        raise ValueError(f"--seeds에 중복된 시드가 있다: {duplicates}")
    return seeds


def _steps_model(workload, max_batch: int) -> dict:
    static = simulate_static(workload, max_batch=max_batch, step_cost=1.0)
    continuous = simulate_continuous(workload, max_batch=max_batch, step_cost=1.0)

    def summarize(result):
        steps = float(result["makespan"])
        occupied = sum(
            float(row["finish"]) - float(row["start"])
            for row in result["requests"]
        )
        slot_use = occupied / (max_batch * steps) if steps else 0.0
        return steps, slot_use

    static_steps, static_slot_use = summarize(static)
    continuous_steps, continuous_slot_use = summarize(continuous)
    return {
        "static_steps": static_steps,
        "continuous_steps": continuous_steps,
        "ratio": static_steps / continuous_steps,
        "static_slot_use": static_slot_use,
        "continuous_slot_use": continuous_slot_use,
    }


def _spearman_rank_correlation(xs, ys):
    if len(xs) != len(ys) or not xs:
        raise ValueError("Spearman 순위 상관에는 같은 길이의 비어 있지 않은 표본이 필요하다")

    def ranks(values):
        order = sorted(range(len(values)), key=lambda index: values[index])
        result = [0.0] * len(values)
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and values[order[end]] == values[order[start]]:
                end += 1
            average_rank = (start + 1 + end) / 2.0
            for index in order[start:end]:
                result[index] = average_rank
            start = end
        return result

    x_ranks = ranks(xs)
    y_ranks = ranks(ys)
    x_mean = statistics.fmean(x_ranks)
    y_mean = statistics.fmean(y_ranks)
    x_deviations = [value - x_mean for value in x_ranks]
    y_deviations = [value - y_mean for value in y_ranks]
    denominator = math.sqrt(
        sum(value * value for value in x_deviations)
        * sum(value * value for value in y_deviations)
    )
    if denominator == 0:
        return None
    return sum(
        x_value * y_value
        for x_value, y_value in zip(x_deviations, y_deviations)
    ) / denominator


def _nearest_rank(values, percentile: int) -> float:
    ordered = sorted(values)
    rank = max(1, -(-percentile * len(ordered) // 100))
    return ordered[rank - 1]


def _fixed_mean_steps_table(args) -> dict:
    if getattr(args, "arrival", "burst") != "burst":
        raise ValueError("fixed-mean-steps-model에는 --arrival burst가 필요하다")
    seeds = _parse_seeds(args)
    columns = _table_columns([
        ("len_dist", None),
        ("seeds", "count"),
        ("variance_mean", "token^2"),
        ("static_steps_median", "step"),
        ("continuous_steps_median", "step"),
        ("ratio_median", "ratio"),
        ("ratio_p5", "ratio"),
        ("ratio_p95", "ratio"),
        ("static_slot_use_mean", "ratio"),
        ("continuous_slot_use_mean", "ratio"),
    ])
    samples = []
    for seed in seeds:
        for length_dist in LENGTH_DISTS:
            workload = generate_fixed_mean_workload(
                seed, args.rate, length_dist, n=args.n,
                prompt_len=args.prompt_len, mean_output_len=args.mean_output_len,
            )
            workload = _apply_arrival(args, workload)
            lengths = [int(row["output_len"]) for row in workload]
            sample = {
                "seed": seed,
                "len_dist": length_dist,
                "variance": statistics.pvariance(lengths),
                **_steps_model(workload, args.max_batch),
            }
            samples.append(sample)

    rows = []
    correlations = {}
    for length_dist in LENGTH_DISTS:
        group = [sample for sample in samples if sample["len_dist"] == length_dist]
        ratios = [sample["ratio"] for sample in group]
        rows.append([
            length_dist,
            len(seeds),
            statistics.fmean(sample["variance"] for sample in group),
            statistics.median(sample["static_steps"] for sample in group),
            statistics.median(sample["continuous_steps"] for sample in group),
            statistics.median(ratios),
            _nearest_rank(ratios, 5),
            _nearest_rank(ratios, 95),
            statistics.fmean(sample["static_slot_use"] for sample in group),
            statistics.fmean(sample["continuous_slot_use"] for sample in group),
        ])
        correlations[length_dist] = {
            "n": len(group),
            "rho": _spearman_rank_correlation(
                [sample["variance"] for sample in group], ratios
            ),
        }
    meta = {
        "inputs": {
            "seeds": seeds,
            "n": args.n,
            "max_batch": args.max_batch,
            "mean_output_len": args.mean_output_len,
            "rate": args.rate,
            "arrival": "burst",
            "step_cost": 1.0,
            "prefill": "not_counted",
        },
        "samples": samples,
        "variance_ratio_spearman": correlations,
    }
    return {"columns": columns, "rows": rows, "meta": meta}


def _request_rows(result: dict, scheduler_name: str) -> list[dict]:
    rows = []
    for row in result["requests"]:
        item = dict(row)
        item.setdefault("scheduler", scheduler_name)
        rows.append(item)
    return rows


def _little_law_table(results: dict, args) -> dict:
    from bench.ch08_metrics import little_law_check

    columns = _table_columns([
        ("scheduler", None),
        ("observation_start_s", "s"),
        ("observation_end_s", "s"),
        ("completed_requests", "count"),
        ("throughput_req_s", "req/s"),
        ("mean_e2e_s", "s"),
        ("time_average_concurrency", "request"),
        ("lambda_w", "request"),
        ("law_residual", "request"),
        ("law_holds", None),
        ("trailing_request_ids", None),
        ("note", None),
    ])
    rows = []
    for scheduler_name in ("static", "continuous"):
        if scheduler_name not in results:
            continue
        request_rows = _request_rows(results[scheduler_name], scheduler_name)
        arrivals = [float(row["arrival"]) for row in request_rows]
        finishes = [
            float(row["finish"]) for row in request_rows if row.get("finish") is not None
        ]
        start = args.observation_start
        end = args.observation_end
        if start is None and arrivals:
            start = min(arrivals)
        if end is None and finishes:
            end = max(finishes)
        if start is None or end is None:
            raise ValueError("Little law에는 관측 시작·끝 또는 요청 기록이 필요하다")
        check = little_law_check(request_rows, start, end)
        rows.append([
            scheduler_name, check["observation_start"], check["observation_end"],
            check["completed_requests"], check["throughput_req_s"], check["mean_e2e_s"],
            check["time_average_concurrency"], check["lambda_w"], check["law_residual"],
            int(check["law_holds"]),
            json.dumps(check["trailing_request_ids"], ensure_ascii=False),
            check["note"],
        ])
    return {"columns": columns, "rows": rows}


def _queue_table(results: dict) -> dict:
    from bench.ch08_metrics import queue_breakdown

    grouped = {
        scheduler_name: _request_rows(result, scheduler_name)
        for scheduler_name, result in results.items()
    }
    breakdown = queue_breakdown(grouped)
    columns = _table_columns([
        ("scheduler", None),
        ("wait_n", "count"), ("wait_p50_s", "s"),
        ("wait_p95_s", "s"), ("wait_max_s", "s"),
        ("first_execution_n", "count"), ("first_execution_p50_s", "s"),
        ("first_execution_p95_s", "s"), ("first_execution_max_s", "s"),
        ("tpot_n", "count"), ("tpot_p50_s", "s"),
        ("tpot_p95_s", "s"), ("tpot_max_s", "s"),
    ])
    rows = []
    for scheduler_name in ("static", "continuous"):
        if scheduler_name not in breakdown:
            continue
        stats = breakdown[scheduler_name]
        rows.append([
            scheduler_name,
            stats["wait"]["n"], stats["wait"]["p50"],
            stats["wait"]["p95"], stats["wait"]["max"],
            stats["first_execution"]["n"], stats["first_execution"]["p50"],
            stats["first_execution"]["p95"], stats["first_execution"]["max"],
            stats["tpot"]["n"], stats["tpot"]["p50"],
            stats["tpot"]["p95"], stats["tpot"]["max"],
        ])
    return {"columns": columns, "rows": rows}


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
    warmup = getattr(args, "warmup", 0)
    if warmup < 0:
        raise ValueError(f"--warmup은 0 이상이어야 하다(받은 것: {warmup})")
    trial_index = getattr(args, "trial_index", 0)

    if args.mode == "fixed-mean-steps-model":
        return _fixed_mean_steps_table(args)

    if args.mode == "fixed-mean-variance":
        model = _load_model(args)
        if model is None:
            return None
        columns = _table_columns([
            ("seed", "count"),
            ("len_dist", None),
            ("scheduler", None),
            ("sample_mean_output_len", "token"),
            ("population_variance_output_len", "token^2"),
            ("throughput_req_s", "req/s"),
            ("p95_e2e_s", "s"),
        ])
        rows = []
        for seed in _parse_seeds(args):
            for length_dist in LENGTH_DISTS:
                workload = generate_fixed_mean_workload(
                    seed, args.rate, length_dist, n=args.n,
                    prompt_len=args.prompt_len, mean_output_len=args.mean_output_len,
                )
                workload = _apply_arrival(args, workload)
                lengths = [row["output_len"] for row in workload]
                results = _run_pair(
                    model, workload, args.max_batch, warmup=warmup,
                    trial_index=trial_index,
                )
                for scheduler_name in ("static", "continuous"):
                    summary = results[scheduler_name]["summary"]
                    rows.append([
                        seed, length_dist, scheduler_name,
                        statistics.fmean(lengths), statistics.pvariance(lengths),
                        summary["throughput_req_s"], summary["p95_e2e_s"],
                    ])
        return {"columns": columns, "rows": rows}

    if args.mode == "variance-sweep":
        workloads = {
            length_dist: _apply_arrival(
                args,
                generate_workload(
                    args.seed, args.rate, length_dist, n=args.n, prompt_len=args.prompt_len
                ),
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
            results = _run_pair(
                model, workload, args.max_batch, warmup=warmup,
                trial_index=trial_index,
            )
            for scheduler_name in ("static", "continuous"):
                summary = results[scheduler_name]["summary"]
                rows.append([
                    length_dist, scheduler_name,
                    summary["throughput_req_s"], summary["p95_e2e_s"],
                ])
        return {"columns": columns, "rows": rows}

    if args.trace is None:
        raise ValueError(f"--mode {args.mode}에는 --trace가 필요하다")
    workload = _apply_arrival(args, _load_requests(args.trace))
    model = _load_model(args)
    if model is None:
        return None

    if args.mode in ("little-law", "queue-breakdown"):
        scheduler_names = (
            (args.scheduler,) if getattr(args, "scheduler", None) is not None
            else None
        )
        results = _run_pair(
            model, workload, args.max_batch, warmup=warmup,
            trial_index=trial_index, scheduler_names=scheduler_names,
        )
        if args.mode == "little-law":
            return _little_law_table(results, args)
        return _queue_table(results)

    results = _run_pair(
        model, workload, args.max_batch, warmup=warmup, trial_index=trial_index,
    )
    if args.mode == "throughput":
        columns = _table_columns([
            ("scheduler", None),
            ("time_s", "s"),
            ("throughput_req_s", "req/s"),
            ("utilization", "ratio"),
        ])
        rows = []
        for scheduler_name in ("static", "continuous"):
            summary = results[scheduler_name]["summary"]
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
            summary = results[scheduler_name]["summary"]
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
            summary = results[scheduler_name]["summary"]
            rows.append([
                scheduler_name, summary["throughput_req_s"],
                summary["p50_e2e_s"], summary["p95_e2e_s"],
                summary["p95_ttft_s"], summary["utilization"],
            ])
        return {"columns": columns, "rows": rows}
    raise ValueError(f"알 수 없는 mode다: {args.mode}")


def _run_parsed(args, parser) -> int:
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
    if args.warmup < 0:
        print(f"오류: --warmup은 0 이상이어야 하다(받은 것: {args.warmup})", file=sys.stderr)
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
                if args.mode == "fixed-mean-steps-model":
                    meta = table["meta"]
                else:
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


def main(argv=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.trials >= 2 and (
        args.observation_start is not None or args.observation_end is not None
    ):
        parser.error(
            "--observation-start 또는 --observation-end를 지정한 채 "
            "--trials 2 이상을 사용할 수 없습니다"
        )
    if args.trials != 1:
        trial_indices = iter(range(args.trials))

        def once(once_argv):
            once_args = parser.parse_args(once_argv)
            once_args.trial_index = next(trial_indices)
            return _run_parsed(once_args, parser)

        return trials.run_command(once, argv, args, parser)
    return _run_parsed(args, parser)


if __name__ == "__main__":
    sys.exit(main())
