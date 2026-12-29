"""ch12 flag ablation measurements and contribution records.

The cumulative experiment adds steps in the order ``nocache, kv, static,
continuous, paged, prefix, chunked``.  ``nocache`` and ``kv`` use batch 1;
``static`` uses batch 8 static batching and ``continuous`` switches the same
max_batch to continuous batching.  The removal experiment turns off a single
switch from the completed configuration for ``continuous``, ``prefix`` and
``chunked``; the others cannot be removed alone.  ``nocache`` is the baseline,
so its two contribution values are zero.  Contributions are improvements:
throughput is higher-is-better and TTFT/TPOT are lower-is-better.

All seven cumulative steps use ``replay_offline`` and its elapsed clock.  The
adapter only selects the cache flags and batch size; it does not switch to the
separate ``serve_offline`` or single-request generation paths.
"""

import argparse
import hashlib
import json
import math
from numbers import Real
import shlex
import sys
import time
from pathlib import Path
from statistics import median

from bench import trials
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from mie.stats import MEDIAN_MIN_N, P95_MIN_N


STEP_NAMES = (
    "nocache", "kv", "static", "continuous", "paged", "prefix", "chunked",
)
RECORD_IDS = {
    ("ch12-chat.jsonl", "smollm2-135m", "cpu"):
        "ch12-ablation-smollm2-135m-chat-cpu",
    ("ch12-sharedprefix.jsonl", "smollm2-135m", "cpu"):
        "ch12-ablation-smollm2-135m-sharedprefix-cpu",
    ("ch12-longdoc.jsonl", "smollm2-135m", "cpu"):
        "ch12-ablation-smollm2-135m-longdoc-cpu",
    ("ch12-chat.jsonl", "Qwen/Qwen3-8B", "cuda"):
        "ch12-ablation-qwen3-8b-chat-gpu",
    ("ch12-sharedprefix.jsonl", "Qwen/Qwen3-8B", "cuda"):
        "ch12-ablation-qwen3-8b-sharedprefix-gpu",
    ("ch12-longdoc.jsonl", "Qwen/Qwen3-8B", "cuda"):
        "ch12-ablation-qwen3-8b-longdoc-gpu",
}
REMOVAL_FLAG_NAMES = {
    "continuous": "continuous",
    "prefix": "prefix_cache",
    "chunked": "chunked_prefill",
}
METRICS = (
    "throughput_req_s",
    "ttft_p50_s",
    "ttft_p95_s",
    "tpot_p50_s",
    "tpot_p95_s",
)
RAW_METRICS = ("max_concurrency", "kv", "prefix_hit_rate", "prefill_chunks")
RAW_UNITS = {
    "max_concurrency": "request",
    "kv": "cache",
    "prefix_hit_rate": "ratio",
    "prefill_chunks": "chunk",
}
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
            "--steps는 "
            + ",".join(STEP_NAMES)
            + "의 앞에서부터만 고를 수 있다"
        )
    return steps


def _flags_for_prefix(steps: tuple[str, ...], index: int) -> dict[str, bool]:
    enabled = set(steps[1:index + 1])
    return {
        "kv_cache": "kv" in enabled,
        "static": "static" in enabled,
        "continuous": "continuous" in enabled,
        "paged": "paged" in enabled,
        "prefix_cache": "prefix" in enabled,
        "chunked_prefill": "chunked" in enabled,
    }


def _config_without(step: str, config) -> tuple:
    _step, flags, combo = config
    if step not in REMOVAL_FLAG_NAMES:
        raise ValueError(f"혼자 끌 수 없는 단계다: {step}")
    without_flags = dict(flags)
    without_flags[REMOVAL_FLAG_NAMES[step]] = False
    parts = [part for part in combo.split("+") if part != step]
    return f"without_{step}", without_flags, "+".join(parts)


def _extra_rows(steps: tuple[str, ...]):
    """Return the without_* configurations shown as extra raw-metric rows."""
    steps = _validate_steps(steps)
    configs = cumulative_configs(steps)
    cumulative_combos = {combo for _step, _flags, combo in configs}
    extras = []
    for removed in ("continuous", "prefix"):
        if removed not in steps:
            continue
        config = _config_without(removed, configs[-1])
        if config[2] in cumulative_combos:
            continue
        extras.append((f"without_{removed}", config))
    return extras


def cumulative_configs(steps=STEP_NAMES):
    """Return ``(step, flags, combo)`` for each cumulative configuration."""
    steps = _validate_steps(steps)
    return [
        (step, _flags_for_prefix(steps, index), "+".join(steps[:index + 1]))
        for index, step in enumerate(steps)
    ]


def removal_pairs(steps=STEP_NAMES):
    """Return one-switch-off ``(removed_step, before, after)`` pairs."""
    steps = _validate_steps(steps)
    configs = cumulative_configs(steps)
    final_config = configs[-1]
    return [
        (step, final_config, _config_without(step, final_config))
        for step in reversed(steps[1:])
        if step in REMOVAL_FLAG_NAMES
    ]


def _median_or_none(values):
    if any(value is None for value in values):
        return None
    return median(values)


def _median_measurements(samples) -> dict:
    """Median each raw metric without turning unsupported values into zero."""
    if not samples:
        raise ValueError("원 지표 표본이 비어 있다")
    result = {
        metric: _median_or_none([sample.get(metric) for sample in samples])
        for metric in METRICS
    }
    for metric in RAW_METRICS:
        values = [sample.get(metric) for sample in samples]
        if metric == "kv":
            # cache 종류는 숫자 중앙값이 아니라 단계 안에서 일정해야 한다.
            present = [value for value in values if value is not None]
            if present and any(value != present[0] for value in present):
                raise ValueError("kv가 같은 단계의 회차마다 달라졌다")
            result[metric] = present[0] if present else None
        else:
            result[metric] = _median_or_none(values)
    return result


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


def _removal_measurements(cumulative, combo_cache, steps):
    """Assemble before/after maps from measured configuration combinations."""
    before = {steps[0]: cumulative[steps[0]]}
    after = {steps[0]: cumulative[steps[0]]}
    for step, before_config, after_config in removal_pairs(steps):
        before[step] = combo_cache.get(before_config[2])
        after[step] = combo_cache.get(after_config[2])
    return before, after


def _value(measurement, metric: str):
    value = measurement[metric] if isinstance(measurement, dict) else measurement
    if value is None:
        return None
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
    baseline = _value(measurements[steps[0]], metric)
    result = {steps[0]: 0.0 if baseline is not None else None}
    for previous, current in zip(steps, steps[1:]):
        before = _value(measurements[previous], metric)
        after = _value(measurements[current], metric)
        result[current] = (
            None if before is None or after is None
            else after - before if higher_is_better else before - after
        )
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
    baseline_measurement = before.get(steps[0], after.get(steps[0]))
    baseline = (
        _value(baseline_measurement, metric)
        if baseline_measurement is not None else 0.0
    )
    values = {steps[0]: 0.0 if baseline is not None else None}
    for step in reversed(steps[1:]):
        if step not in REMOVAL_FLAG_NAMES:
            values[step] = None
            continue
        with_flag = _value(before.get(step), metric)
        without_flag = _value(after.get(step), metric)
        values[step] = (
            None if with_flag is None or without_flag is None
            else with_flag - without_flag if higher_is_better
            else without_flag - with_flag
        )
    return {step: values[step] for step in steps}


def _columns():
    columns = [{"name": "step"}, {"name": "combo"}]
    columns.extend(
        {"name": metric, **({"unit": UNITS[metric]} if UNITS[metric] else {})}
        for metric in METRICS
    )
    columns.extend(
        {"name": metric, "unit": RAW_UNITS[metric]} for metric in RAW_METRICS
    )
    for metric in METRICS:
        columns.extend([
            {"name": f"cumulative_{metric}_contribution", "unit": UNITS[metric]},
            {"name": f"removal_{metric}_contribution", "unit": UNITS[metric]},
        ])
    for metric in METRICS:
        for family in ("cumulative", "removal"):
            base = f"{family}_{metric}_contribution"
            columns.extend([
                {"name": base + "_min", "unit": UNITS[metric]},
                {"name": base + "_max", "unit": UNITS[metric]},
                {"name": base + "_sign_changed"},
            ])
    return columns


def _contribution_summary(values):
    if not values or any(value is None for value in values):
        return None, None, None, None
    numbers = [float(value) for value in values]
    return (
        median(numbers), min(numbers), max(numbers),
        int(any(value < 0 for value in numbers) and any(value > 0 for value in numbers)),
    )


def _round_contributions(cumulative, before, after, steps):
    return {
        "cumulative": {
            metric: cumulative_contributions(
                cumulative, steps, metric,
                higher_is_better=metric not in LOWER_IS_BETTER,
            )
            for metric in METRICS
        },
        "removal": {
            metric: removal_contributions(
                before, after, steps, metric,
                higher_is_better=metric not in LOWER_IS_BETTER,
            )
            for metric in METRICS
        },
    }


def build_ablation_table(
    cumulative, before, after, steps=STEP_NAMES, rounds=None, extras=None,
) -> dict:
    """Build raw metrics and per-round cumulative/removal contribution statistics."""
    steps = _validate_steps(steps)
    rounds = [(cumulative, before, after)] if rounds is None else list(rounds)
    if not rounds:
        raise ValueError("기여도를 계산할 회차가 비어 있다")
    round_values = [
        _round_contributions(cumulative_round, before_round, after_round, steps)
        for cumulative_round, before_round, after_round in rounds
    ]
    rows = []
    for index, step in enumerate(steps):
        row = [step, "+".join(steps[:index + 1])]
        row.extend(cumulative[step][metric] for metric in METRICS)
        row.extend(cumulative[step].get(metric) for metric in RAW_METRICS)
        statistics = {}
        for family in ("cumulative", "removal"):
            for metric in METRICS:
                statistics[family, metric] = _contribution_summary([
                    values[family][metric][step] for values in round_values
                ])
        for metric in METRICS:
            row.extend([
                statistics["cumulative", metric][0],
                statistics["removal", metric][0],
            ])
        for metric in METRICS:
            for family in ("cumulative", "removal"):
                _median, minimum, maximum, sign_changed = statistics[family, metric]
                row.extend([minimum, maximum, sign_changed])
        rows.append(row)
    contribution_columns = len(_columns()) - 2 - len(METRICS) - len(RAW_METRICS)
    for label, combo, measurement in (extras or []):
        row = [label, combo]
        row.extend(measurement.get(metric) for metric in METRICS)
        row.extend(measurement.get(metric) for metric in RAW_METRICS)
        row.extend([None] * contribution_columns)
        rows.append(row)
    return {"columns": _columns(), "rows": rows}


def _percentile(values, q: int) -> float:
    if not values:
        raise ValueError("분위수를 계산할 표본이 비어 있다")
    ordered = sorted(values)
    rank = max(1, -(-q * len(ordered) // 100))
    return float(ordered[rank - 1])


def _summary(
    n: int,
    elapsed: float,
    ttfts,
    tpot_values,
    max_concurrency: int = 1,
    *,
    kv=None,
    prefix_hit_rate=None,
    prefill_chunks=None,
) -> dict:
    if n < 1 or elapsed <= 0:
        raise ValueError("측정 요청 수와 elapsed는 양수여야 한다")
    ttfts = list(ttfts)
    tpot_values = list(tpot_values)
    if len(ttfts) != n or len(tpot_values) != n:
        raise ValueError("요청별 지연 표본과 요청 수가 다르다")
    if any(value is None for value in ttfts):
        raise ValueError("TTFT 표본에 null이 있다")
    valid_tpot = [value for value in tpot_values if value is not None]

    def quantile(values, q: int, minimum: int):
        if len(values) < minimum:
            return None
        return _percentile(values, q)

    return {
        "throughput_req_s": n / elapsed,
        "ttft_p50_s": quantile(ttfts, 50, MEDIAN_MIN_N),
        "ttft_p95_s": quantile(ttfts, 95, P95_MIN_N),
        "tpot_p50_s": quantile(valid_tpot, 50, MEDIAN_MIN_N),
        "tpot_p95_s": quantile(valid_tpot, 95, P95_MIN_N),
        "max_concurrency": max_concurrency,
        "kv": kv,
        "prefix_hit_rate": prefix_hit_rate,
        "prefill_chunks": prefill_chunks,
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


def _request_tpot(row):
    tokens = int(row["tokens"])
    if tokens <= 1:
        return None
    return (row["finish"] - row["first_token"]) / (tokens - 1)


def _measure_replay(
    model, cfg, rows, flags, *, max_batch, token_budget, block_size, num_blocks,
):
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
    if not flags["kv_cache"]:
        kv = "none"
    else:
        kv = "paged" if flags["paged"] else "contiguous"
    # Scheduler는 기존 두 캐시 모드만 받으므로 nocache도 contiguous 설정을 쓴다.
    # replay_offline이 explicit kv=none으로 엔진만 캐시 없이 실행한다.
    scheduler_kv = "paged" if kv == "paged" else "contiguous"
    scheduler = scheduler_cls(max_batch, kv=scheduler_kv, block_size=block_size)
    result = replay_offline(
        model,
        requests,
        scheduler,
        kv=kv,
        block_size=block_size,
        num_blocks=num_blocks,
        prefix_cache=flags["prefix_cache"],
        token_budget=token_budget if flags["chunked_prefill"] else None,
    )
    summary = result["summary"]
    request_rows = result["requests"]
    return _summary(
        int(summary["n"]),
        float(summary["time_s"]),
        [row["ttft"] for row in request_rows],
        [_request_tpot(row) for row in request_rows],
        int(summary.get("max_concurrency", 1)),
        kv=summary.get("kv", kv),
        prefix_hit_rate=summary.get("prefix_hit_rate"),
        prefill_chunks=summary.get("prefill_chunks"),
    )


def measure_configuration(
    model,
    cfg,
    rows,
    flags,
    *,
    max_batch: int = 8,
    token_budget: int = 128,
    block_size: int = 16,
    num_blocks: int | None = None,
    device: str = "cpu",
) -> dict:
    """Measure one configuration through the same replay engine and clock."""
    if not flags["kv_cache"]:
        if any(flags.get(name) for name in (
            "static", "continuous", "paged", "prefix_cache", "chunked_prefill",
        )):
            raise ValueError("nocache 조합에는 다른 최적화 플래그를 켤 수 없다")
    if (flags["prefix_cache"] or flags["chunked_prefill"]) and not flags["paged"]:
        raise ValueError("prefix·chunked prefill에는 paged KV가 필요하다")
    # nocache와 kv 단계는 배치 1이다. static과 continuous는 전달받은 max_batch를 쓴다.
    batch = max_batch if (flags.get("static") or flags.get("continuous")) else 1
    return _measure_replay(
        model, cfg, rows, flags, max_batch=batch, token_budget=token_budget,
        block_size=block_size, num_blocks=num_blocks,
    )


def _rotate(items, index: int) -> list:
    items = list(items)
    if not items:
        return []
    index %= len(items)
    return items[index:] + items[:index]


def run_ablation(
    model,
    cfg,
    trace,
    steps=STEP_NAMES,
    *,
    limit: int | None = None,
    max_batch: int = 8,
    token_budget: int = 128,
    block_size: int = 16,
    num_blocks: int | None = None,
    device: str = "cpu",
    trials: int = 1,
) -> dict:
    """Measure every unique configuration once per rotated round.

    One discarded warmup is run for every unique configuration before measuring.
    Each round measures every unique combination once, rotating the starting
    combination, and contributions are calculated inside that round before
    summarizing.
    """
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
        raise ValueError(f"trials는 1 이상의 정수여야 한다(받은 것: {trials!r})")
    steps = _validate_steps(steps)
    rows = _trace_rows(trace, limit)
    if num_blocks is None:
        num_blocks = _required_num_blocks(rows, block_size)
    configs = cumulative_configs(steps)
    extra_configs = _extra_rows(steps)

    def measure(config):
        _step, flags, _combo = config
        return measure_configuration(
            model, cfg, rows, flags, max_batch=max_batch,
            token_budget=token_budget, block_size=block_size,
            num_blocks=num_blocks, device=device,
        )

    # Every extra configuration must succeed before a table is built.
    warmup_order = []
    for config in configs:
        measure(config)
        warmup_order.append(config[2])
    for _label, config in extra_configs:
        measure(config)
        warmup_order.append(config[2])

    unique_configs = list(configs) + [config for _label, config in extra_configs]
    combo_samples = {combo: [] for _step, _flags, combo in unique_configs}
    round_order = []
    round_tables = []
    for round_index in range(trials):
        order = _rotate(unique_configs, round_index)
        round_by_combo = {}
        for config in order:
            sample = measure(config)
            combo_samples[config[2]].append(sample)
            round_by_combo[config[2]] = sample
        cumulative_round = {
            step: round_by_combo[combo] for step, _flags, combo in configs
        }
        before_round, after_round = _removal_measurements(
            cumulative_round, round_by_combo, steps,
        )
        round_tables.append((cumulative_round, before_round, after_round))
        round_order.append([combo for _step, _flags, combo in order])

    combo_medians = {
        combo: _median_measurements(samples)
        for combo, samples in combo_samples.items()
    }
    cumulative = {
        step: combo_medians[combo] for step, _flags, combo in configs
    }
    before, after = _removal_measurements(cumulative, combo_medians, steps)
    extras = [
        (label, config[2], combo_medians[config[2]])
        for label, config in extra_configs
    ]
    table = build_ablation_table(
        cumulative, before, after, steps, rounds=round_tables, extras=extras,
    )
    cumulative_samples = {
        step: combo_samples[combo] for step, _flags, combo in configs
    }
    removal_samples = {
        combo: combo_samples[combo] for _step, _flags, combo in unique_configs
    }
    table["meta"] = {
        "steps": list(steps),
        "removal_order": [
            removed for removed, _before, _after in removal_pairs(steps)
        ],
        "num_blocks": num_blocks,
        "token_budget": token_budget,
        "block_size": block_size,
        "max_batch": max_batch,
        "rounds": trials,
        "warmup": warmup_order,
        "round_order": round_order,
        "measurements": {
            "cumulative": cumulative_samples,
            "removal": removal_samples,
        },
    }
    if trials > 1:
        trial_tables = [
            build_ablation_table(
                cumulative_round, before_round, after_round, steps,
            )
            for cumulative_round, before_round, after_round in round_tables
        ]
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


def _table_sha256(table: dict) -> str:
    payload = {"columns": table["columns"], "rows": table["rows"]}
    text = json.dumps(payload, ensure_ascii=False) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record_id(args: argparse.Namespace) -> str | None:
    key = (Path(args.trace).name, args.model, args.device)
    return RECORD_IDS.get(key)


def _args_command(args: argparse.Namespace) -> list[str]:
    """Reconstruct the script command when the namespace came from mie.cli."""
    arguments = ["--trace", str(args.trace), "--steps", args.steps]
    if args.model != "smollm2-135m":
        arguments.extend(["--model", args.model])
    if args.device != "cpu":
        arguments.extend(["--device", args.device])
    if args.dtype != "fp32":
        arguments.extend(["--dtype", args.dtype])
    for option, value, default in (
        ("--limit", args.limit, None),
        ("--max-batch", args.max_batch, 8),
        ("--token-budget", args.token_budget, 128),
        ("--block-size", args.block_size, 16),
        ("--num-blocks", args.num_blocks, None),
    ):
        if value != default:
            arguments.extend([option, str(value)])
    arguments.extend(["--threads", str(args.threads), "--trials", str(args.trials)])
    if args.table_out is not None:
        arguments.extend(["--table-out", args.table_out])
    return arguments


def _stamp_table(table: dict, argv: list[str], record_id: str | None) -> None:
    if record_id is None:
        return
    meta = dict(table.get("meta") or {})
    meta["inputs"] = record_id
    meta["command"] = shlex.join(["python", "bench/run_ch12_ablation.py", *argv])
    meta["sha256"] = _table_sha256(table)
    table["meta"] = meta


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
    parser.add_argument("--token-budget", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=None)
    parser.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    trials.add_argument(parser)
    return parser


def run_args(
    args: argparse.Namespace, parser: argparse.ArgumentParser, argv: list[str] | None = None,
) -> int:
    """Run one parsed ablation invocation for both CLI entry points."""
    if argv is None:
        argv = _args_command(args)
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
            _stamp_table(table, argv, _record_id(args))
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
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(arguments)
    return run_args(args, parser, argv=arguments)


if __name__ == "__main__":
    sys.exit(main())
