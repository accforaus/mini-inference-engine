"""ch12 flag ablation measurements and contribution records.

The cumulative experiment adds steps in the order ``nocache, kv, continuous,
paged, prefix, chunked``.  The removal experiment starts at the final
combination and removes steps in reverse order.  ``nocache`` is the baseline,
so its two contribution values are zero.  Contributions are improvements:
throughput is higher-is-better and TTFT/TPOT are lower-is-better.

The measurement adapter uses the existing offline implementations.  Prefix and
chunked prefill use ``paged_serve``; the other cached combinations use the
scheduler replay path.  No low-level ``Engine.step`` implementation is changed.
"""

import argparse
import json
import math
from numbers import Real
import sys
import time
from pathlib import Path
from statistics import median

from bench import trials
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata


STEP_NAMES = ("nocache", "kv", "continuous", "paged", "prefix", "chunked")
METRICS = (
    "throughput_req_s",
    "ttft_p50_s",
    "ttft_p95_s",
    "tpot_p50_s",
    "tpot_p95_s",
)
LOWER_IS_BETTER = {"ttft_p50_s", "ttft_p95_s", "tpot_p50_s", "tpot_p95_s"}
UNITS = {
    "throughput_req_s": "req/s",
    "ttft_p50_s": "s",
    "ttft_p95_s": "s",
    "tpot_p50_s": "s",
    "tpot_p95_s": "s",
}


def _validate_steps(steps) -> tuple[str, ...]:
    steps = tuple(steps)
    if not steps or steps[0] != "nocache":
        raise ValueError("--steps는 nocache로 시작해야 한다")
    if len(set(steps)) != len(steps):
        raise ValueError("--steps에 같은 단계가 반복되면 안 된다")
    unknown = [step for step in steps if step not in STEP_NAMES]
    if unknown:
        raise ValueError(f"--steps에 지원하지 않는 단계가 있다: {unknown!r}")
    return steps


def parse_steps(text: str) -> tuple[str, ...]:
    """Parse the fixed design axis while rejecting ambiguous custom orders."""
    parts = tuple(part.strip() for part in text.split(","))
    steps = _validate_steps(parts)
    if len(steps) < 2:
        raise ValueError("--steps에는 nocache와 하나 이상의 최적화 단계가 필요하다")
    if steps != STEP_NAMES[:len(steps)]:
        raise ValueError(
            "--steps는 nocache,kv,continuous,paged,prefix,chunked의 앞에서부터만 고를 수 있다"
        )
    return steps


def _flags_for_prefix(steps: tuple[str, ...], index: int) -> dict[str, bool]:
    enabled = set(steps[1:index + 1])
    return {
        "kv_cache": "kv" in enabled,
        "continuous": "continuous" in enabled,
        "paged": "paged" in enabled,
        "prefix_cache": "prefix" in enabled,
        "chunked_prefill": "chunked" in enabled,
    }


def cumulative_configs(steps=STEP_NAMES):
    """Return ``(step, flags, combo)`` for each cumulative configuration."""
    steps = _validate_steps(steps)
    return [
        (step, _flags_for_prefix(steps, index), "+".join(steps[:index + 1]))
        for index, step in enumerate(steps)
    ]


def removal_pairs(steps=STEP_NAMES):
    """Return ``(removed_step, before_config, after_config)`` in reverse order."""
    steps = _validate_steps(steps)
    configs = cumulative_configs(steps)
    return [
        (steps[index], configs[index], configs[index - 1])
        for index in range(len(configs) - 1, 0, -1)
    ]


def _median_measurements(samples) -> dict:
    """Median each raw metric before deriving any contribution column."""
    if not samples:
        raise ValueError("원 지표 표본이 비어 있다")
    return {
        metric: median([sample[metric] for sample in samples])
        for metric in METRICS
    }


def _trial_statistics(tables) -> dict:
    """Record trial ranges without taking a second median of derived cells."""
    names = [column["name"] for column in tables[0]["columns"]]
    cells = []
    all_numeric = []
    for row_index, _first_row in enumerate(tables[0]["rows"]):
        for column_index, name in enumerate(names):
            values = [
                table["rows"][row_index][column_index] for table in tables
            ]
            numeric = [
                isinstance(value, Real) and not isinstance(value, bool)
                for value in values
            ]
            if not any(numeric):
                continue
            if not all(numeric):
                raise ValueError(f"trial {name!r} 칸의 타입이 섞여 있다")
            numbers = [float(value) for value in values]
            cells.append({
                "row": row_index,
                "column": name,
                "n": len(numbers),
                "min": min(numbers),
                "max": max(numbers),
            })
            all_numeric.extend(numbers)
    return {
        "n": len(tables),
        "min": min(all_numeric) if all_numeric else None,
        "max": max(all_numeric) if all_numeric else None,
        "cells": cells,
    }


def _removal_measurements(cumulative, removal_cache, steps):
    """Assemble before/after maps from separately measured removal configurations."""
    before = {steps[0]: cumulative[steps[0]]}
    after = {steps[0]: cumulative[steps[0]]}
    for step, before_config, after_config in removal_pairs(steps):
        before[step] = removal_cache[before_config[2]]
        after[step] = removal_cache[after_config[2]]
    return before, after


def _value(measurement, metric: str):
    value = measurement[metric] if isinstance(measurement, dict) else measurement
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{metric}는 유한한 숫자여야 한다: {value!r}")
    return float(value)


def cumulative_contributions(
    measurements,
    steps=STEP_NAMES,
    metric: str = "throughput_req_s",
    *,
    higher_is_better: bool = True,
) -> dict[str, float]:
    """Compare each step with the immediately preceding cumulative step."""
    steps = _validate_steps(steps)
    result = {steps[0]: 0.0}
    for previous, current in zip(steps, steps[1:]):
        before = _value(measurements[previous], metric)
        after = _value(measurements[current], metric)
        result[current] = after - before if higher_is_better else before - after
    return result


def removal_contributions(
    before,
    after,
    steps=STEP_NAMES,
    metric: str = "throughput_req_s",
    *,
    higher_is_better: bool = True,
) -> dict[str, float]:
    """Compare each reverse-removal pair and return values in design order."""
    steps = _validate_steps(steps)
    values = {steps[0]: 0.0}
    for step in reversed(steps[1:]):
        with_flag = _value(before[step], metric)
        without_flag = _value(after[step], metric)
        values[step] = (
            with_flag - without_flag if higher_is_better
            else without_flag - with_flag
        )
    return {step: values[step] for step in steps}


def _columns():
    columns = [{"name": "step"}, {"name": "combo"}]
    columns.extend(
        {"name": metric, **({"unit": UNITS[metric]} if UNITS[metric] else {})}
        for metric in METRICS
    )
    for metric in METRICS:
        columns.extend([
            {"name": f"cumulative_{metric}_contribution", "unit": UNITS[metric]},
            {"name": f"removal_{metric}_contribution", "unit": UNITS[metric]},
        ])
    return columns


def build_ablation_table(cumulative, before, after, steps=STEP_NAMES) -> dict:
    """Build raw metrics plus cumulative and reverse-removal contributions."""
    steps = _validate_steps(steps)
    cumulative_values = {
        metric: cumulative_contributions(
            cumulative, steps, metric, higher_is_better=metric not in LOWER_IS_BETTER
        )
        for metric in METRICS
    }
    removal_values = {
        metric: removal_contributions(
            before, after, steps, metric, higher_is_better=metric not in LOWER_IS_BETTER
        )
        for metric in METRICS
    }
    rows = []
    for index, step in enumerate(steps):
        row = [step, "+".join(steps[:index + 1])]
        row.extend(cumulative[step][metric] for metric in METRICS)
        for metric in METRICS:
            row.extend([
                cumulative_values[metric][step],
                removal_values[metric].get(step, 0.0),
            ])
        rows.append(row)
    return {"columns": _columns(), "rows": rows}


def _percentile(values, q: int) -> float:
    if not values:
        raise ValueError("분위수를 계산할 표본이 비어 있다")
    ordered = sorted(values)
    rank = max(1, -(-q * len(ordered) // 100))
    return float(ordered[rank - 1])


def _summary(n: int, elapsed: float, ttfts, tpot_values, max_concurrency: int = 1) -> dict:
    if n < 1 or elapsed <= 0:
        raise ValueError("측정 요청 수와 elapsed는 양수여야 한다")
    ttfts = list(ttfts)
    tpot_values = list(tpot_values)
    if len(ttfts) != n or len(tpot_values) != n:
        raise ValueError("요청별 지연 표본과 요청 수가 다르다")
    return {
        "throughput_req_s": n / elapsed,
        "ttft_p50_s": _percentile(ttfts, 50),
        "ttft_p95_s": _percentile(ttfts, 95),
        "tpot_p50_s": _percentile(tpot_values, 50),
        "tpot_p95_s": _percentile(tpot_values, 95),
        "max_concurrency": max_concurrency,
    }


def _trace_rows(trace, limit: int | None = None):
    rows = trace.get("rows", trace.get("requests"))
    if not rows:
        raise ValueError("트레이스에 요청이 없다")
    rows = list(rows)
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("트레이스에 요청이 없다")
    return rows


def _required_num_blocks(rows, block_size: int) -> int:
    total = 0
    for row in rows:
        length = len(row["prompt_ids"]) + int(row["output_len"])
        total += (length + block_size - 1) // block_size
    return max(1, total)


def _request_tpot(row) -> float:
    tokens = int(row["tokens"])
    if tokens <= 1:
        return 0.0
    return (row["finish"] - row["first_token"]) / (tokens - 1)


def _measure_replay(model, cfg, rows, flags, *, max_batch, block_size, num_blocks):
    from mie.engine.offline import replay_offline
    from mie.engine.request import Request
    from mie.engine.scheduler import ContinuousScheduler, StaticScheduler

    requests = [
        Request(
            int(row["id"]), float(row["arrival"]), list(row["prompt_ids"]),
            int(row["output_len"]),
        )
        for row in rows
    ]
    scheduler_cls = ContinuousScheduler if flags["continuous"] else StaticScheduler
    kv = "paged" if flags["paged"] else "contiguous"
    scheduler = scheduler_cls(max_batch, kv=kv, block_size=block_size)
    result = replay_offline(
        model,
        requests,
        scheduler,
        kv=kv,
        block_size=block_size,
        num_blocks=num_blocks,
    )
    summary = result["summary"]
    request_rows = result["requests"]
    return _summary(
        int(summary["n"]),
        float(summary["time_s"]),
        [row["ttft"] for row in request_rows],
        [_request_tpot(row) for row in request_rows],
        int(summary.get("max_concurrency", 1)),
    )


def _measure_special(model, cfg, rows, flags, *, token_budget, block_size, num_blocks, device):
    from mie.engine.paged_serve import serve_offline

    started = time.perf_counter()
    results = serve_offline(
        model,
        cfg,
        {"rows": rows},
        prefix_cache=flags["prefix_cache"],
        chunked_prefill=flags["chunked_prefill"],
        token_budget=token_budget if flags["chunked_prefill"] else None,
        block_size=block_size,
        num_blocks=num_blocks,
        device=device,
    )
    elapsed = max(time.perf_counter() - started, 1e-9)
    ttfts = [result.ttft_s for result in results]
    tpot_values = [
        sum(result.itl_s) / len(result.itl_s) if result.itl_s else 0.0
        for result in results
    ]
    return _summary(len(results), elapsed, ttfts, tpot_values)


def _measure_nocache(model, rows, *, block_size, num_blocks):
    from mie.engine.engine import Engine, EngineConfig

    config = EngineConfig(
        kv_cache=False,
        continuous=False,
        paged=False,
        prefix_cache=False,
        chunked_prefill=False,
        block_size=block_size,
        num_blocks=num_blocks,
    )
    engine = Engine(model, config)
    started = time.perf_counter()
    ttfts = []
    tpot_values = []
    for row in rows:
        request_started = time.perf_counter()
        timestamps = []

        def on_token(_token, timestamps=timestamps):
            timestamps.append(time.perf_counter())

        output = engine.generate(
            list(row["prompt_ids"]), int(row["output_len"]), on_token=on_token
        )
        if not timestamps or len(output) != len(timestamps):
            raise ValueError("캐시 없는 생성에서 토큰 시각을 읽을 수 없다")
        ttfts.append(timestamps[0] - request_started)
        tpot_values.append(
            (timestamps[-1] - timestamps[0]) / (len(timestamps) - 1)
            if len(timestamps) > 1 else 0.0
        )
    elapsed = max(time.perf_counter() - started, 1e-9)
    return _summary(len(rows), elapsed, ttfts, tpot_values)


def measure_configuration(
    model,
    cfg,
    rows,
    flags,
    *,
    max_batch: int = 8,
    token_budget: int = 256,
    block_size: int = 16,
    num_blocks: int | None = None,
    device: str = "cpu",
) -> dict:
    """Measure one valid cumulative/removal configuration."""
    if not flags["kv_cache"]:
        if any(flags[name] for name in ("continuous", "paged", "prefix_cache", "chunked_prefill")):
            raise ValueError("nocache 조합에는 다른 최적화 플래그를 켤 수 없다")
        return _measure_nocache(model, rows, block_size=block_size, num_blocks=num_blocks)
    if flags["prefix_cache"] or flags["chunked_prefill"]:
        if not flags["paged"]:
            raise ValueError("prefix·chunked prefill에는 paged KV가 필요하다")
        return _measure_special(
            model, cfg, rows, flags, token_budget=token_budget,
            block_size=block_size, num_blocks=num_blocks, device=device,
        )
    return _measure_replay(
        model, cfg, rows, flags, max_batch=max_batch,
        block_size=block_size, num_blocks=num_blocks,
    )


def run_ablation(
    model,
    cfg,
    trace,
    steps=STEP_NAMES,
    *,
    limit: int | None = None,
    max_batch: int = 8,
    token_budget: int = 256,
    block_size: int = 16,
    num_blocks: int | None = None,
    device: str = "cpu",
    trials: int = 1,
) -> dict:
    """Run both experiment directions and return the record table.

    Each configuration is sampled ``trials`` times.  Raw metrics are medianed
    first, and only then are cumulative and removal contributions calculated.
    """
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
        raise ValueError(f"trials는 1 이상의 정수여야 한다(받은 것: {trials!r})")
    steps = _validate_steps(steps)
    rows = _trace_rows(trace, limit)
    if num_blocks is None:
        num_blocks = _required_num_blocks(rows, block_size)
    configs = cumulative_configs(steps)
    cumulative_samples = {}
    for step, flags, _combo in configs:
        cumulative_samples[step] = [
            measure_configuration(
                model, cfg, rows, flags, max_batch=max_batch,
                token_budget=token_budget, block_size=block_size,
                num_blocks=num_blocks, device=device,
            )
            for _ in range(trials)
        ]

    # Re-measure the reverse sequence separately.  The cache is local to this
    # direction, so a removal pair never silently reuses a cumulative timing.
    removal_samples = {}

    def measure_removal(config):
        _step, flags, combo = config
        if combo not in removal_samples:
            removal_samples[combo] = [
                measure_configuration(
                    model, cfg, rows, flags, max_batch=max_batch,
                    token_budget=token_budget, block_size=block_size,
                    num_blocks=num_blocks, device=device,
                )
                for _ in range(trials)
            ]
        return removal_samples[combo]

    for _step, before_config, after_config in removal_pairs(steps):
        measure_removal(before_config)
        measure_removal(after_config)

    cumulative = {
        step: _median_measurements(samples)
        for step, samples in cumulative_samples.items()
    }
    removal_cache = {
        combo: _median_measurements(samples)
        for combo, samples in removal_samples.items()
    }
    before, after = _removal_measurements(cumulative, removal_cache, steps)
    table = build_ablation_table(cumulative, before, after, steps)
    table["meta"] = {
        "steps": list(steps),
        "removal_order": list(reversed(steps[1:])),
        "num_blocks": num_blocks,
        "token_budget": token_budget,
        "block_size": block_size,
        "max_batch": max_batch,
    }
    if trials > 1:
        trial_tables = []
        for trial_index in range(trials):
            cumulative_trial = {
                step: samples[trial_index]
                for step, samples in cumulative_samples.items()
            }
            removal_trial = {
                combo: samples[trial_index]
                for combo, samples in removal_samples.items()
            }
            before_trial, after_trial = _removal_measurements(
                cumulative_trial, removal_trial, steps,
            )
            trial_tables.append(build_ablation_table(
                cumulative_trial, before_trial, after_trial, steps,
            ))
        table["meta"]["trials"] = _trial_statistics(trial_tables)
    return table


def _gpu_metadata() -> dict:
    """Read the GPU kind and driver from the device used by this process."""
    import subprocess

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("GPU 메타를 읽을 수 있는 장치가 없다")
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError("nvidia-smi로 GPU 드라이버를 읽을 수 없다")
    rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not rows:
        raise RuntimeError("nvidia-smi에 GPU 드라이버가 없다")
    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "driver_version": rows[0],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_ch12_ablation.py", allow_abbrev=False)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--steps", default=",".join(STEP_NAMES))
    parser.add_argument("--model", default="smollm2-135m")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-batch", type=int, default=8)
    parser.add_argument("--token-budget", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=None)
    parser.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    trials.add_argument(parser)
    return parser


def run_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Run one parsed ablation invocation for both CLI entry points."""
    try:
        steps = parse_steps(args.steps)
    except ValueError as exc:
        parser.error(str(exc))
    for option, value in (
        ("--max-batch", args.max_batch),
        ("--token-budget", args.token_budget),
        ("--block-size", args.block_size),
    ):
        if value < 1:
            parser.error(f"{option}는 1 이상이어야 하다: {value}")
    if args.limit is not None and args.limit < 1:
        parser.error(f"--limit는 1 이상이어야 하다: {args.limit}")
    if args.num_blocks is not None and args.num_blocks < 1:
        parser.error(f"--num-blocks는 1 이상이어야 하다: {args.num_blocks}")
    if args.trials < 1:
        parser.error(f"--trials는 1 이상이어야 한다(받은 것: {args.trials})")
    trace_path = Path(args.trace)
    if not trace_path.is_file():
        parser.error(f"--trace 파일을 찾을 수 없다: {trace_path}")
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)",
                  file=sys.stderr)
            return 1

    try:
        from bench.workload import load_trace
        from mie.cli import _load_engine_and_tokenizer

        trace = load_trace(trace_path)
        with pinned_threads(args.threads):
            model, cfg, _tokenizer = _load_engine_and_tokenizer(
                args.model, args.dtype, args.device
            )
            table = run_ablation(
                model, cfg, trace, steps,
                limit=args.limit, max_batch=args.max_batch,
                token_budget=args.token_budget, block_size=args.block_size,
                num_blocks=args.num_blocks, device=args.device, trials=args.trials,
            )
            if args.device == "cuda":
                table["meta"]["gpu"] = _gpu_metadata()
            table["meta"]["threads"] = thread_metadata(args.threads)
    except (OSError, TypeError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))

    if args.table_out is not None:
        from mie import report

        try:
            report.write_table(
                args.table_out, table["columns"], table["rows"], table.get("meta")
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    print(json.dumps(table, ensure_ascii=False, allow_nan=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    return run_args(args, parser)


if __name__ == "__main__":
    sys.exit(main())
