"""mie 명령. 하위 명령은 챕터마다 늘어난다."""

import argparse
import json
import math
import re
import statistics
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

from bench import sysinfo, trials
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from bench.run_ch12_ablation import STEP_NAMES
from bench.run_ch03_bandwidth import (
    COPY_BYTES_DEFAULT,
    COPY_BYTES_QUICK,
    bandwidth_table,
    warmup_table,
)
from bench.run_ch03_gemm import (
    gemm_m_sweep_table,
    gemm_sweep_table,
    gemv_compare_table,
    sweep_sides,
    warmup_time_table,
)
from mie import report
from mie.config import ModelConfig
from mie.cost.memory import (
    DTYPE_BYTES,
    PLAN_AVG_SEQS,
    kv_bytes,
    max_concurrent_requests_int8,
    max_context_for_budget,
    memory_plan,
)
from mie.prompts import FIXED_PROMPT
from mie.stats import MEDIAN_MIN_N
from sim.kv_cache import kv_bytes_per_token, kv_breakdown

QUICK_REPEAT = 10   # --quick의 반복 수. mie.stats.MEDIAN_MIN_N(중앙값 최소 표본 수)와 같다
STEP_LATENCY_MIN_N = 30

PLAN_COLUMNS = [
    "budget",
    "usable",
    "weights",
    "activation_assumed",
    "overhead_assumed",
    "kv_cache",
    "max_tokens",
    "requests_128",
    "requests_512",
    "requests_1024",
    "requests_2048",
]
PLAN_COLUMNS_CH13 = [
    "kv_dtype",
    "weights_dtype",
    "budget_gib",
    "util",
    "weight_bytes",
    "activation_assumed",
    "overhead_assumed",
    "available_bytes",
    "per_token_bytes",
    "max_context",
    "kv_bytes_at_max_context",
    "bf16_bytes_at_max_context",
    "per_element_bytes_at_max_context",
    "max_concurrent_requests",
]
DEFAULT_PLAN_BUDGET_BYTES = 24 * 2**30
DEFAULT_PLAN_MODEL = "qwen3-8b"
_POLICIES = ("full", "window", "sink-window")
_ROPE_SCALINGS = ("none", "linear", "yarn")
_PASSKEY_MAX_NEW_TOKENS = 100
_PASSKEY_INTRO = (
    "There is an important info hidden inside a lot of irrelevant text. "
    "Find it and memorize them. I will quiz you about the important information there. "
)
_PASSKEY_ENDING = "What is the pass key? The pass key is"
_PASSKEY_FILLER = "x "


def _parse_lengths(text: str) -> list[int]:
    if not text or not text.strip():
        raise argparse.ArgumentTypeError("lengths는 쉼표로 끊은 양의 정수 목록이어야 한다")
    try:
        values = [int(part) for part in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"lengths는 정수 목록이어야 한다: {text!r}") from exc
    if any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("lengths의 값은 1 이상이어야 한다")
    return values


def _parse_policies(text: str) -> list[str]:
    values = [part.strip() for part in text.split(",")] if text else []
    if not values or any(value not in _POLICIES for value in values):
        raise argparse.ArgumentTypeError(f"kv-policy는 {', '.join(_POLICIES)}의 쉼표 목록이어야 한다")
    return values


def _parse_scalings(text: str) -> list[str]:
    values = [part.strip() for part in text.split(",")] if text else []
    if not values or any(value not in _ROPE_SCALINGS for value in values):
        raise argparse.ArgumentTypeError(f"rope-scaling은 {', '.join(_ROPE_SCALINGS)}의 쉼표 목록이어야 한다")
    return values


def _cmd_env(args: argparse.Namespace) -> int:
    document = sysinfo.collect()
    if document["cpu"]["model"] is not None:
        document["cpu"]["model"] = "x86_64 server CPU"
    print(json.dumps(document, ensure_ascii=False, indent=2))
    return 0


def _cmd_llc_size(args: argparse.Namespace) -> int:
    if args.table_out is not None:
        llcs, reason = sysinfo.read_llcs(Path("/sys"))
        if not llcs:
            args.parser.error(f"LLC를 읽지 못했다: {reason}")
        columns = [
            {"name": "level", "unit": "단계"},
            {"name": "type", "unit": "문자열"},
            {"name": "id", "unit": "개"},
            {"name": "size", "unit": "B"},
            {"name": "shared_cpu_list", "unit": "문자열"},
        ]
        rows = [
            [entry["level"], entry["type"], entry["id"], entry["size"],
             entry["shared_cpu_list"]]
            for entry in llcs
        ]
        table = {
            "columns": columns,
            "rows": rows,
            "meta": {
                "llcs": len(llcs),
                "affinity": sysinfo.affinity_cpus(),
                "threads": sysinfo.thread_settings(),
            },
        }
        _emit_table(args.parser, table, args.table_out)
        return 0
    llc, reason = sysinfo.read_llc(Path("/sys"))
    if llc is None:
        args.parser.error(f"LLC를 읽지 못했다: {reason}")
    print(json.dumps({"value": llc["size_bytes"]}))
    return 0


def _parse_budget_bytes(text: str) -> int:
    suffix = ""
    for candidate in ("GiB", "MiB", "B"):
        if text.endswith(candidate):
            suffix = candidate
            num = text[: -len(candidate)]
            break
    else:
        num = text
    if not num or not num.isdigit():
        raise ValueError(f"--budget 형식이 잘못됐다: {text!r}")
    mult = {"GiB": 2**30, "MiB": 2**20, "B": 1}.get(suffix, 1)
    return int(num) * mult


def _parse_budget_list(text: str) -> list[int]:
    parts = [part.strip() for part in text.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError(f"--budget 목록이 비어 있다: {text!r}")
    return [_parse_budget_bytes(part) for part in parts]


def _cmd_plan(args: argparse.Namespace) -> int:
    """예산별 메모리 계획 표.

    --kv-dtype이 없으면 ch07 표(항목별 바이트, 최대 상주 토큰, 평균 길이별 요청 수),
    있으면 ch13 표(KV dtype별 가중치·남은 바이트·문맥·동시 요청 수)를 낸다.
    """
    if args.config is not None and args.model is not None:
        args.parser.error("--config와 --model은 함께 쓸 수 없다")
    if args.model is not None and args.budget is None:
        args.parser.error("--budget이 필요하다")
    if args.budget is None:
        budgets = [DEFAULT_PLAN_BUDGET_BYTES]
    else:
        try:
            budgets = _parse_budget_list(args.budget)
        except ValueError as e:
            args.parser.error(str(e))
        if any(budget <= 0 for budget in budgets):
            args.parser.error(f"--budget은 0보다 커야 한다(받은 것: {args.budget!r})")
    if not (0 < args.util <= 1):
        args.parser.error(f"--util은 0보다 크고 1 이하여야 한다(받은 것: {args.util})")
    if args.config is not None:
        try:
            cfg = ModelConfig.from_hf(args.config)
        except (OSError, ValueError) as e:
            args.parser.error(f"config를 읽을 수 없다: {e}")
    else:
        from mie.models import snapshot

        name = args.model if args.model is not None else DEFAULT_PLAN_MODEL
        try:
            # --config-only면 models.toml 고정 revision의 config.json만 받는다(가중치는 받지 않는다).
            path = snapshot(name, config_only=True) if args.config_only else snapshot(name)
        except Exception as e:
            args.parser.error(f"모델을 받을 수 없다: {e}")
        try:
            cfg = ModelConfig.from_hf(path)
        except (OSError, ValueError) as e:
            args.parser.error(f"config를 읽을 수 없다: {e}")
    rows = []
    compute_dtype = args.compute_dtype or args.dtype
    try:
        if args.kv_dtype is None:
            for budget in budgets:
                plan = memory_plan(cfg, budget, args.util, dtype=args.dtype)
                rows.append(
                    [
                        budget,
                        plan["usable_bytes"],
                        plan["weights_bytes"],
                        plan["activation_bytes"],
                        plan["runtime_overhead_bytes"],
                        plan["kv_bytes"],
                        plan["max_tokens"],
                        *[plan["requests_by_avg_seq"][seq] for seq in PLAN_AVG_SEQS],
                    ]
                )
            column_names = PLAN_COLUMNS
        else:
            kv_dtypes = [args.dtype]
            if args.kv_dtype != args.dtype:
                kv_dtypes.append(args.kv_dtype)
            for kv_dtype in kv_dtypes:
                for budget in budgets:
                    plan = memory_plan(
                        cfg, budget, args.util, dtype=args.dtype, kv_dtype=kv_dtype,
                        group_size=args.kv_group_size, compute_dtype=compute_dtype,
                    )
                    available = max(
                        0,
                        plan["usable_bytes"] - plan["weights_bytes"]
                        - plan["activation_bytes"] - plan["runtime_overhead_bytes"],
                    )
                    max_context = min(cfg.max_position_embeddings, plan["max_tokens"])
                    context_args = dict(
                        layers=cfg.num_hidden_layers,
                        kv_heads=cfg.num_key_value_heads,
                        head_dim=cfg.head_dim,
                        seq=max_context,
                        batch=1,
                        group_size=args.kv_group_size,
                        compute_dtype=compute_dtype,
                    )
                    context_breakdown = kv_breakdown(dtype=kv_dtype, **context_args)
                    context_bytes = context_breakdown["bytes"]
                    bf16_context_bytes = kv_bytes(
                        dtype="bf16", **context_args,
                    )
                    per_element_context_bytes = context_breakdown.get(
                        "per_element_bytes", context_breakdown["bytes"],
                    )
                    max_concurrent = 0
                    if (cfg.max_position_embeddings > 0
                            and plan["max_tokens"] >= cfg.max_position_embeddings):
                        # 각 요청이 max_position_embeddings 길이의 별도 캐시를 쓴다.
                        if kv_dtype == "int8":
                            # 요청 하나가 max_position_embeddings까지 갈 때의 최대 캐시를 쓴다.
                            max_concurrent = max_concurrent_requests_int8(
                                cfg, available_bytes=available, avg_seq=max_context,
                                group_size=args.kv_group_size, compute_dtype=compute_dtype,
                            )
                        elif context_bytes > 0:
                            max_concurrent = available // context_bytes
                    quotient, remainder = divmod(budget, 2**30)
                    budget_gib = quotient if remainder == 0 else budget / 2**30
                    rows.append(
                        [
                            kv_dtype,
                            args.dtype,
                            budget_gib,
                            args.util,
                            plan["weights_bytes"],
                            plan["activation_bytes"],
                            plan["runtime_overhead_bytes"],
                            available,
                            plan["kv_bytes_per_token"],
                            max_context,
                            context_bytes,
                            bf16_context_bytes,
                            per_element_context_bytes,
                            max_concurrent,
                        ]
                    )
            column_names = PLAN_COLUMNS_CH13
    except (TypeError, ValueError) as e:
        args.parser.error(str(e))
    byte_names = {
        "budget", "usable", "weights", "activation_assumed", "overhead_assumed", "kv_cache",
        "weight_bytes", "available_bytes", "per_token_bytes",
        "kv_bytes_at_max_context", "bf16_bytes_at_max_context",
        "per_element_bytes_at_max_context",
    }
    columns = []
    for name in column_names:
        column = {"name": name}
        if name in byte_names:
            column["unit"] = "B"
        elif name in ("max_tokens", "max_context"):
            column["unit"] = "token"
        elif name == "budget_gib":
            column["unit"] = "GiB"
        elif name == "max_concurrent_requests":
            column["unit"] = "count"
        columns.append(column)
    _emit_table(args.parser, {"columns": columns, "rows": rows}, args.table_out)
    return 0


def _cmd_bench_memory(args: argparse.Namespace) -> int:
    """적재·prefill·decode 단계별 메모리 실측과 계획값 비교 표."""
    if args.seq < 1:
        args.parser.error(f"--seq는 1 이상이어야 한다(받은 것: {args.seq})")
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)",
                  file=sys.stderr)
            return 1
    from bench.run_ch07_memory import memory_table

    table = memory_table(args.model, seq=args.seq, dtype=args.dtype, device=args.device,
                         threads=args.threads)
    _emit_table(args.parser, table, args.table_out)
    return 0


def _resolve_config_mode(args: argparse.Namespace):
    """--config 또는 --model 방식이면 (cfg, layers, kv_heads, head_dim, batch)를 돌려준다.

    둘 다 없으면 정수 인자 방식이고 cfg는 None이다.
    """
    if args.config is not None and args.model is not None:
        args.parser.error("--config와 --model은 함께 쓸 수 없다")
    for flag, name in (("layers", "--layers"), ("kv_heads", "--kv-heads"), ("head_dim", "--head-dim")):
        if getattr(args, flag) is not None and args.config is not None:
            args.parser.error(f"--config는 {name}와 함께 쓸 수 없다")
        if getattr(args, flag) is not None and args.model is not None:
            args.parser.error(f"--model은 {name}와 함께 쓸 수 없다")
    if args.config is not None:
        try:
            cfg = ModelConfig.from_hf(args.config)
        except (OSError, ValueError) as e:
            args.parser.error(f"config를 읽을 수 없다: {e}")
        batch = 1 if args.batch is None else args.batch
        return cfg, cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, batch
    if args.model is not None:
        # models.toml의 고정 revision에서 config와 index만 받는다(가중치는 받지 않는다, 토큰 없이).
        from mie.models import snapshot
        try:
            path = snapshot(args.model, config_only=True, with_index=True)
        except Exception as e:
            args.parser.error(f"모델을 받을 수 없다: {e}")
        try:
            cfg = ModelConfig.from_hf(path)
        except (OSError, ValueError) as e:
            args.parser.error(f"config를 읽을 수 없다: {e}")
        batch = 1 if args.batch is None else args.batch
        return cfg, cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, batch
    missing = [name for name in ("--layers", "--kv-heads", "--head-dim", "--batch")
               if getattr(args, name.lstrip("-").replace("-", "_")) is None]
    if missing:
        args.parser.error("정수 인자 방식에는 " + ", ".join(missing) + " 이(가) 필요하다")
    return None, args.layers, args.kv_heads, args.head_dim, args.batch


def _require_dtype(args: argparse.Namespace) -> str:
    """dtype에 의존하는 모드만 받는다(--mha-ratio은 dtype을 쓰지 않는다)."""
    if args.dtype is None:
        args.parser.error("--dtype이 필요하다")
    return args.dtype


def _cmd_kv_bytes(args: argparse.Namespace) -> int:
    cfg, layers, kv_heads, head_dim, batch = _resolve_config_mode(args)

    modes = [
        bool(args.mha_ratio),
        args.budget_gib is not None,
        bool(args.head_dim_check),
        args.seq_list is not None,
    ]
    if sum(modes) > 1:
        args.parser.error("출력 모드 플래그(--mha-ratio, --budget-gib, --head-dim-check, --seq-list)는 하나만 쓴다")
    if args.seq is not None and args.seq_list is not None:
        args.parser.error("--seq와 --seq-list는 함께 쓸 수 없다")
    if (args.mha_ratio or args.budget_gib is not None or args.head_dim_check) and cfg is None:
        args.parser.error("--mha-ratio, --budget-gib, --head-dim-check는 --config 또는 --model이 필요하다")
    if args.json and (args.seq_list is not None or args.head_dim_check):
        args.parser.error("--json은 표 출력(--seq-list, --head-dim-check)과 함께 쓸 수 없다")
    if args.table_out is not None and not (args.seq_list is not None or args.head_dim_check):
        args.parser.error("--table-out은 --seq-list 또는 --head-dim-check 표에만 쓸 수 있다")
    if not (args.mha_ratio or args.budget_gib is not None or args.head_dim_check or args.seq_list is not None):
        if args.seq is None:
            args.parser.error("--seq가 필요하다")

    try:
        if args.mha_ratio:
            ratio = cfg.num_attention_heads / cfg.num_key_value_heads
            if isinstance(ratio, float) and ratio.is_integer():
                ratio = int(ratio)
            if args.json:
                print(json.dumps({"value": ratio, "unit": "배"}, ensure_ascii=False))
            else:
                print(ratio)
            return 0
        if args.budget_gib is not None:
            dtype = _require_dtype(args)
            budget_bytes = int(args.budget_gib * 2**30)
            n = max_context_for_budget(
                cfg, budget_bytes=budget_bytes, batch=batch, dtype=dtype,
                group_size=args.kv_group_size, compute_dtype=args.compute_dtype,
            )
            if args.json:
                print(json.dumps({"value": n, "unit": "token"}, ensure_ascii=False))
            else:
                print(n)
            return 0
        if args.head_dim_check:
            dtype = _require_dtype(args)
            derived = cfg.hidden_size // cfg.num_attention_heads
            rows = []
            for source, dim in (("explicit", cfg.head_dim), ("derived", derived)):
                per_token = kv_bytes_per_token(layers=layers, kv_heads=kv_heads,
                                               head_dim=dim, dtype=dtype)
                rows.append([source, dim, per_token])
            if args.table_out:
                columns = [{"name": "head_dim_source"}, {"name": "head_dim"},
                           {"name": "bytes_per_token", "unit": "B"}]
                report.write_table(args.table_out, columns, rows)
            print("head_dim_source\thead_dim\tbytes_per_token")
            for source, dim, per_token in rows:
                print(f"{source}\t{dim}\t{per_token}")
            return 0
        seqs = [args.seq] if args.seq is not None else _parse_seq_list(args.seq_list)
        if args.seq_list is not None:
            dtype = _require_dtype(args)
            breakdowns = [
                kv_breakdown(
                    layers=layers, kv_heads=kv_heads, head_dim=head_dim, seq=seq,
                    batch=batch, dtype=dtype, group_size=args.kv_group_size,
                    compute_dtype=args.compute_dtype,
                )
                for seq in seqs
            ]
            if dtype == "int8":
                names = [
                    "k_code_bytes", "k_scale_bytes", "k_residual_bytes",
                    "v_code_bytes", "v_scale_bytes", "bytes", "bf16_bytes", "per_element_bytes",
                ]
                rows = [[seq, *[breakdown[name] for name in names]]
                        for seq, breakdown in zip(seqs, breakdowns)]
            else:
                names = ["bytes"]
                rows = [[seq, breakdown["bytes"]]
                        for seq, breakdown in zip(seqs, breakdowns)]
            if args.table_out:
                # 표(증거 레코드)의 행 순서는 seq 오름차순이다. stdout은 입력 순서를 유지한다.
                columns = [{"name": "seq", "unit": "token"}]
                columns.extend({"name": name, "unit": "B"} for name in names)
                report.write_table(args.table_out, columns, sorted(rows, key=lambda row: row[0]))
            print("\t".join(["seq", *names]))
            for row in rows:
                print("\t".join(str(value) for value in row))
            return 0
        dtype = _require_dtype(args)
        n = _kv(layers, kv_heads, head_dim, args.seq, batch, dtype,
                args.kv_group_size, args.compute_dtype)
    except (TypeError, ValueError) as e:
        args.parser.error(str(e))
    if args.json:
        # 출력의 마지막 줄 JSON을 읽는 증거 수집 도구가 value를 가져간다. 그래서 한 줄로 낸다.
        params = {"layers": layers, "kv_heads": kv_heads, "head_dim": head_dim,
                  "seq": args.seq, "batch": batch, "dtype": args.dtype}
        print(json.dumps({"value": n, "unit": "B", "params": params}))
    else:
        print(n)
    return 0


def _kv(layers, kv_heads, head_dim, seq, batch, dtype, group_size=32, compute_dtype="fp32") -> int:
    return kv_bytes(
        layers=layers, kv_heads=kv_heads, head_dim=head_dim, seq=seq,
        batch=batch, dtype=dtype, group_size=group_size, compute_dtype=compute_dtype,
    )


def _parse_seq_list(text: str) -> list[int]:
    try:
        seqs = [int(part) for part in text.split(",")]
    except ValueError:
        raise ValueError(f"--seq-list는 쉼표로 끊은 정수 목록이어야 한다: {text!r}")
    if not seqs:
        raise ValueError("--seq-list가 비어 있다")
    return seqs


def _emit_table(parser: argparse.ArgumentParser, table: dict, table_out: str | None) -> None:
    """표는 stdout에 낸다. --table-out이 있으면 $EVIDENCE_TABLE_DIR/<이름>에도 쓴다."""
    if table_out:
        try:
            report.write_table(table_out, table["columns"], table["rows"], table.get("meta"))
        except ValueError as e:
            parser.error(str(e))
    names = [column["name"] for column in table["columns"]]
    print("  ".join(names))
    for row in table["rows"]:
        print("  ".join(str(value) for value in row))


def _write_ch15_table(parser, table_out, names, rows, meta=None) -> None:
    """ch15 딕셔너리 행을 기존 stdout과 같은 값으로 표 파일에 남긴다."""
    if table_out is None:
        return
    try:
        report.write_table(
            table_out,
            [{"name": name} for name in names],
            [[row[name] for name in names] for row in rows],
            meta,
        )
    except ValueError as e:
        parser.error(str(e))


def _repeat_or_error(parser: argparse.ArgumentParser, repeat: int, quick: bool) -> int:
    repeat = QUICK_REPEAT if quick else repeat
    if repeat < MEDIAN_MIN_N:
        parser.error(f"repeat은 {MEDIAN_MIN_N} 이상이어야 한다(받은 것: {repeat})")
    return repeat


def _min_warmup_seconds(parser: argparse.ArgumentParser, value: float, quick: bool) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        parser.error(f"--min-warmup-seconds는 유한한 음이 아닌 숫자여야 한다(받은 것: {value!r})")
    if not math.isfinite(value) or value < 0:
        parser.error(f"--min-warmup-seconds는 유한한 음이 아닌 숫자여야 한다(받은 것: {value!r})")
    return 0.05 if quick else value


def _run_ch03_trials(parser, trial_count: int, measure):
    """공통 trial 집계가 워밍업 meta도 병합한다."""
    return trials.run_trials(parser, trial_count, measure)


def _cmd_bench_bandwidth(args: argparse.Namespace) -> int:
    nbytes = COPY_BYTES_QUICK if args.quick else args.size
    if nbytes < 1:
        args.parser.error(f"size는 1 바이트 이상이어야 한다(받은 것: {nbytes})")
    repeat = _repeat_or_error(args.parser, args.repeat, args.quick)
    min_warmup_s = _min_warmup_seconds(args.parser, args.min_warmup_seconds, args.quick)
    table = _run_ch03_trials(
        args.parser, args.trials,
        lambda: bandwidth_table(
            nbytes, warmup=args.warmup, repeat=repeat, threads=args.threads,
            min_warmup_s=min_warmup_s,
        ),
    )
    _emit_table(args.parser, table, args.table_out)
    return 0


def _cmd_bench_gemm(args: argparse.Namespace) -> int:
    if args.m_sweep and args.gemv_compare:
        args.parser.error("--m-sweep과 --gemv-compare는 함께 쓸 수 없다")
    if args.m_sweep and args.sweep:
        args.parser.error("--m-sweep과 --sweep은 함께 쓸 수 없다")
    llc, reason = sysinfo.read_llc(Path("/sys"))
    if llc is None:
        args.parser.error(f"LLC를 읽지 못했다: {reason}")
    repeat = _repeat_or_error(args.parser, args.repeat, args.quick)
    min_warmup_s = _min_warmup_seconds(args.parser, args.min_warmup_seconds, args.quick)
    if args.m is not None and args.m < 1:
        args.parser.error(f"--m은 1 이상이어야 하다(받은 것: {args.m})")
    if args.m_sweep or args.gemv_compare:
        llcs, _ = sysinfo.read_llcs(Path("/sys"))
        reachable = sysinfo.llcs_for_affinity(llcs, sysinfo.affinity_cpus())
        if reachable:
            llc_total_bytes = sum(entry["size"] for entry in reachable)
            llc_count = len(reachable)
        else:
            llc_total_bytes = llc["size_bytes"]
            llc_count = 1
    if args.m_sweep:
        if args.size_mode not in ("resident", "llc"):
            args.parser.error("--m-sweep의 --size-mode는 resident 또는 llc여야 한다")
        table = _run_ch03_trials(
            args.parser, args.trials,
            lambda: gemm_m_sweep_table(
                llc["size_bytes"], mode=args.size_mode, quick=args.quick,
                warmup=args.warmup, repeat=repeat,
                llc_total_bytes=llc_total_bytes, llc_count=llc_count,
                threads=args.threads, min_warmup_s=min_warmup_s,
            ),
        )
        _emit_table(args.parser, table, args.table_out)
        return 0
    if args.gemv_compare:
        table = _run_ch03_trials(
            args.parser, args.trials,
            lambda: gemv_compare_table(
                llc["size_bytes"], warmup=args.warmup, repeat=repeat,
                llc_total_bytes=llc_total_bytes, llc_count=llc_count,
                threads=args.threads, min_warmup_s=min_warmup_s,
            ),
        )
        _emit_table(args.parser, table, args.table_out)
        return 0
    sides = None
    if not args.sweep:
        # 스윕이 아니면 그 모드의 가장 큰 변 한 개만 돌린다.
        sides = [sweep_sides(llc["size_bytes"], mode=args.size_mode)[-1]]
    table = _run_ch03_trials(
        args.parser, args.trials,
        lambda: gemm_sweep_table(
            llc["size_bytes"], mode=args.size_mode, quick=args.quick,
            warmup=args.warmup, repeat=repeat, sides=sides, m=args.m, threads=args.threads,
            min_warmup_s=min_warmup_s,
        ),
    )
    _emit_table(args.parser, table, args.table_out)
    return 0


def _cmd_bench_structured(args: argparse.Namespace) -> int:
    """mie bench structured: 제약 유무별 TPOT 표(ch14-tpot-overhead-… 레코드)."""
    from bench.run_ch14_structured import tpot_table

    if args.rounds < 1:
        args.parser.error(f"--rounds는 1 이상이어야 하다(받은 것: {args.rounds})")
    table = trials.run_trials(
        args.parser, args.trials,
        lambda: tpot_table(
            trace_path=args.trace, limit=args.limit,
            max_new_tokens=args.max_new_tokens, regex=args.regex,
            rounds=args.rounds, threads=args.threads,
        ),
    )
    _emit_table(args.parser, table, args.table_out)
    return 0


def _cmd_bench_ablation(args: argparse.Namespace) -> int:
    """Run the ch12 cumulative and reverse-removal ablation table."""
    from bench import run_ch12_ablation

    return run_ch12_ablation.run_args(args, args.parser)


def _cmd_bench_warmup(args: argparse.Namespace) -> int:
    if args.by_time:
        llc, reason = sysinfo.read_llc(Path("/sys"))
        if llc is None:
            args.parser.error(f"LLC를 읽지 못했다: {reason}")
        table = trials.run_trials(
            args.parser, args.trials,
            lambda: warmup_time_table(
                llc["size_bytes"], repeat=30, threads=args.threads,
            ),
        )
        _emit_table(args.parser, table, args.table_out)
        return 0
    repeat = _repeat_or_error(args.parser, args.repeat, args.quick)
    # 워밍업 효과를 보려고 워밍업 호출은 표본에 섞지 않는다(warmup=0).
    table = trials.run_trials(
        args.parser, args.trials,
        lambda: warmup_table(warmup=0, repeat=repeat, threads=args.threads),
    )
    _emit_table(args.parser, table, args.table_out)
    return 0


def _cmd_bench_roofline(args: argparse.Namespace) -> int:
    """Roofline 모델: 능선점(π/β) 스칼라와 dtype별 M=1 연산 강도 표."""
    from mie.cost.roofline import operational_intensity, ridge_point
    from sim.kv_cache import DTYPE_BYTES

    if args.intensity and (args.peak_gflops is not None or args.bandwidth_gbps is not None):
        args.parser.error("--intensity 표와 --peak-gflops/--bandwidth-gbps는 함께 쓸 수 없다")
    if args.intensity:
        rows = []
        for dtype in ("fp32", "bf16"):
            # M=1 GEMV: flops = 2KN, bytes = (MK + KN + MN)·b.
            # K, N이 커질 때 연산 강도가 수렴하는 값 2/b(메모 5.3절 test_gemv_intensity_is_about_2_over_b).
            rows.append([dtype, operational_intensity(2, int(DTYPE_BYTES[dtype]))])
        table = {
            "columns": [{"name": "dtype"}, {"name": "intensity", "unit": "FLOP/byte"}],
            "rows": rows,
        }
        _emit_table(args.parser, table, args.table_out)
        return 0
    if args.peak_gflops is None or args.bandwidth_gbps is None:
        args.parser.error("능선점에는 --peak-gflops와 --bandwidth-gbps가 둘 다 필요하다(또는 --intensity)")
    if args.table_out is not None:
        args.parser.error("--table-out은 --intensity 표에만 쓸 수 있다")
    # π(GFLOP/s)와 β(GB/s)를 FLOP/s와 byte/s로 바꿔 같은 단위로 나눈다. 1e9이 서로 약분된다.
    value = ridge_point(args.peak_gflops * 1e9, args.bandwidth_gbps * 1e9)
    print(json.dumps({"value": value, "unit": "FLOP/byte"}, ensure_ascii=False))
    return 0


def _cmd_bench_phases(args: argparse.Namespace) -> int:
    """프롬프트 길이와 배치를 스윕해 단계 지표 표를 낸다."""
    from bench.run_ch05_phases import parse_positive_int_list, run_phases

    try:
        prompt_lens = parse_positive_int_list(args.prompt_lens, option="--prompt-lens")
        batches = parse_positive_int_list(args.batch, option="--batch")
        table = trials.run_trials(
            args.parser, args.trials,
            lambda: run_phases(
                args.model,
                prompt_lens=prompt_lens,
                batches=batches,
                max_new_tokens=args.max_new_tokens,
                repeat=args.repeat,
                warmup=args.warmup,
                dtype=args.dtype,
                device=args.device,
                threads=args.threads,
            ),
        )
    except (OSError, ValueError, KeyError) as exc:
        args.parser.error(str(exc))
    _emit_table(args.parser, table, args.table_out)
    return 0


def _cmd_cost_phases(args: argparse.Namespace) -> int:
    """prefill과 decode 한 단계의 FLOPs·바이트·연산 강도를 낸다."""
    from mie.cost.phases import decode_step_cost, prefill_cost

    if args.config is not None and args.model is not None:
        args.parser.error("--config와 --model은 함께 쓸 수 없다")
    if args.config is None and args.model is None:
        args.parser.error("--config 또는 --model이 필요하다")
    if args.prompt_len < 1:
        args.parser.error(f"--prompt-len은 1 이상이어야 한다(받은 것: {args.prompt_len})")
    if args.batch < 1:
        args.parser.error(f"--batch는 1 이상이어야 한다(받은 것: {args.batch})")
    try:
        if args.config is not None:
            path = args.config
        else:
            from mie.models import snapshot

            path = snapshot(args.model, config_only=True)
        cfg = ModelConfig.from_hf(path)
        prefill = prefill_cost(
            cfg, prompt_len=args.prompt_len, batch=args.batch,
            dtype=args.dtype, lm_head=args.lm_head,
        )
        decode = decode_step_cost(
            cfg, n_ctx=args.prompt_len, batch=args.batch, dtype=args.dtype,
        )
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        args.parser.error(str(exc))

    columns = [
        {"name": "phase"},
        {"name": "prompt_len", "unit": "token"},
        {"name": "batch"},
        {"name": "2N", "unit": "FLOPs"},
        {"name": "lm_head", "unit": "FLOPs"},
        {"name": "attention", "unit": "FLOPs"},
        {"name": "flops", "unit": "FLOPs"},
        {"name": "weight_bytes", "unit": "B"},
        {"name": "kv_bytes", "unit": "B"},
        {"name": "bytes", "unit": "B"},
        {"name": "intensity", "unit": "FLOP/byte"},
    ]
    rows = []
    for phase, result in (("prefill", prefill), ("decode", decode)):
        rows.append([
            phase, args.prompt_len, args.batch, result["2N"], result["lm_head"],
            result["attention"], result["flops"], result["weight_bytes"],
            result["kv_bytes"], result["bytes"], result["intensity"],
        ])
    _emit_table(args.parser, {"columns": columns, "rows": rows}, args.table_out)
    return 0


def _cmd_sampling_example(args: argparse.Namespace) -> int:
    """설명용 로짓 5개의 온도별 확률 표(ch01-sampling-example-illustrative)."""
    import torch

    from mie.sampling import (
        SAMPLING_EXAMPLE_LOGITS,
        SAMPLING_EXAMPLE_TEMPERATURES,
        apply_temperature,
    )

    if args.temperature_list is not None:
        try:
            temperatures = [float(part) for part in args.temperature_list.split(",")]
        except ValueError:
            args.parser.error(
                f"--temperature-list는 쉼표로 끊은 실수 목록이어야 하다: {args.temperature_list!r}")
        for temperature in temperatures:
            if not temperature > 0:
                args.parser.error(f"온도는 0보다 커야 하다(받은 것: {temperature})")
    else:
        temperatures = list(SAMPLING_EXAMPLE_TEMPERATURES)
    logits = torch.tensor(SAMPLING_EXAMPLE_LOGITS, dtype=torch.float64)
    rows = []
    for temperature in temperatures:
        probs = apply_temperature(logits, temperature).softmax(dim=-1)
        for logit, prob in zip(SAMPLING_EXAMPLE_LOGITS, probs):
            rows.append([temperature, logit, round(float(prob), 6)])
    table = {
        "columns": [{"name": "temperature"}, {"name": "logit"}, {"name": "probability"}],
        "rows": rows,
    }
    _emit_table(args.parser, table, args.table_out)
    return 0


def _load_model_and_tokenizer(name: str, dtype_name: str, device: str = "cpu"):
    """models.toml의 고정 revision으로 모델을 내려받고 (모델, 토크나이저)를 돌려준다.

    dtype은 fp32·bf16 중 하나다. attn_implementation은 "eager"로 고정한다(ch02와 같은 조건).
    device를 주면 모델을 그 장치에 올린다(메모 6.2 「장치 선택」).
    """
    import torch
    from transformers import AutoModelForCausalLM

    from mie.models import snapshot
    from mie.tokenizer import Tokenizer

    path = snapshot(name)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="eager")
    model.to(device)
    model.eval()
    return model, Tokenizer.from_pretrained(path)


def _cmd_tokenize(args: argparse.Namespace) -> int:
    from mie.models import snapshot
    from mie.tokenizer import Tokenizer

    tokenizer = Tokenizer.from_pretrained(snapshot(args.model))
    ids = tokenizer.encode(args.text)
    print(f"n_tokens: {len(ids)}")
    print("ids: " + json.dumps(ids))
    if args.show_ids:
        for i, (token_id, text) in enumerate(zip(ids, tokenizer.token_strings(ids))):
            print(f"{i}\t{token_id}\t{text!r}")
    return 0


def _parse_gamma_list(text: str, parser: argparse.ArgumentParser) -> list[int]:
    """--gamma의 쉼표 목록을 정수로 정리한다. 1 미만의 값이나 깨진 목록은 오류다."""
    try:
        gammas = [int(part.strip()) for part in text.split(",")]
    except ValueError:
        parser.error(f"--gamma는 쉼표로 끊은 정수 목록이어야 하다: {text!r}")
    if any(gamma < 1 for gamma in gammas):
        parser.error(f"--gamma는 1 이상의 정수만 받다: {text!r}")
    return gammas


def _resolve_generate_modes(args: argparse.Namespace) -> list[str]:
    """--cache/--no-cache/--cache-impl을 판 목록으로 정리한다. 잘못된 조합은 오류다."""
    if args.cache and args.no_cache:
        args.parser.error("--cache와 --no-cache는 함께 쓸 수 없다")
    if (args.cache or args.no_cache) and args.cache_impl is not None:
        args.parser.error("--cache/--no-cache와 --cache-impl은 함께 쓸 수 없다")
    if args.cache_impl is not None:
        modes = [part.strip() for part in args.cache_impl.split(",")]
        if not modes or any(part not in ("none", "cat", "prealloc") for part in modes):
            args.parser.error(
                f"--cache-impl은 none, cat, prealloc의 쉼표 목록이어야 한다: {args.cache_impl!r}")
        if len(set(modes)) != len(modes):
            args.parser.error(f"--cache-impl에 같은 판이 둘 이상 있다: {args.cache_impl!r}")
    elif args.cache:
        modes = ["prealloc"]
    else:
        modes = ["none"]
    if len(modes) > 1 and not args.interleave:
        args.parser.error("--cache-impl에 둘 이상의 값을 주면 --interleave가 필요하다")
    if args.interleave and not args.timing:
        args.parser.error("--interleave는 --timing과 함께 써야 하다")
    if args.seq_list is not None and not args.report_kv:
        args.parser.error("--seq-list는 --report-kv와 함께 써야 하다")
    if args.report_kv:
        if len(modes) != 1:
            args.parser.error("--report-kv는 판 하나에서만 쓸 수 있다")
        if modes[0] == "none":
            args.parser.error("--report-kv에는 캐시 판이 필요하다(--cache 또는 --cache-impl cat/prealloc)")
    return modes


def _load_engine_and_tokenizer(name: str, dtype_name: str, device: str = "cpu"):
    """우리 엔진(Transformer)과 토크나이저를 한 번 읽는다. (모델, config, 토크나이저).

    캐시 판과 --timing은 모든 판이 이 한 객체의 가중치를 쓴다(판마다 다시 읽지 않는다).
    device를 주면 가중치를 그 장치에 올린다(메모 6.2 「장치 선택」).
    """
    import torch

    from mie.config import ModelConfig
    from mie.model.transformer import Transformer
    from mie.models import snapshot
    from mie.tokenizer import Tokenizer
    from mie.weights import load_weights

    path = snapshot(name)
    cfg = ModelConfig.from_hf(path)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    model = Transformer(cfg, load_weights(path, cfg, dtype=dtype, device=device)).eval()
    return model, cfg, Tokenizer.from_pretrained(path)


def _run_spec_generate(args: argparse.Namespace, prompt: str, gammas: list[int]) -> int:
    """투기적 디코딩 생성(ch11). γ마다 한 번 돌리고 통지를 낸 뒤 끝에 통계를 출력한다.

    초안·대상 쌍은 우리 엔진(KV 캐시)으로 읽고 토크나이저가 같은지 확인한다.
    캐시는 spec_generate가 내부에서 관리하므로 여기서는 prealloc 판을 새로 만들어 넘긴다.
    """
    import torch

    from mie.kv.contiguous import ContiguousKVCache
    from mie.spec.spec_engine import spec_generate

    torch_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    model, cfg, tokenizer = _load_engine_and_tokenizer(args.model, args.dtype, args.device)
    draft_model, draft_cfg, draft_tokenizer = _load_engine_and_tokenizer(
        args.draft_model, args.dtype, args.device)
    # 흔한 함정(실무 트랙 체크리스트): 토크나이저가 다른 쌍, vocab_size가 다른 쌍.
    if draft_cfg.vocab_size != cfg.vocab_size:
        print(f"토크나이저가 다르다: 대상 vocab {cfg.vocab_size}, "
              f"초안 vocab {draft_cfg.vocab_size}", file=sys.stderr)
        return 1
    prompt_ids = tokenizer.encode(prompt)
    if draft_tokenizer.encode(prompt) != prompt_ids:
        print("프롬프트의 토큰 인코딩이 대상·초안 사이에서 다르다", file=sys.stderr)
        return 1

    results = []
    for gamma in gammas:
        max_seq = len(prompt_ids) + args.max_new_tokens + gamma + 2
        target_cache = ContiguousKVCache(cfg, batch=1, dtype=torch_dtype, impl="prealloc",
                                         max_seq=max_seq, device=args.device)
        draft_cache = ContiguousKVCache(draft_cfg, batch=1, dtype=torch_dtype, impl="prealloc",
                                        max_seq=max_seq, device=args.device)
        result = spec_generate(
            model, target_cache, draft_model, draft_cache, prompt_ids,
            gamma=gamma, temperature=args.temperature, seed=args.seed,
            max_new_tokens=args.max_new_tokens, eos_id=tokenizer.eos_id,
            device=args.device,
        )
        results.append((gamma, result))
        if args.show_ids:
            for token_id, text in zip(result.new_ids, tokenizer.token_strings(result.new_ids)):
                print(f"{token_id}\t{text!r}")
            print(f"new_tokens: {len(result.new_ids)}")
        else:
            print(tokenizer.decode(result.new_ids))
    if args.stats:
        print("gamma  acceptance  tokens_per_verify  tokens_per_s")
        for gamma, result in results:
            print(f"{gamma:<6} {result.acceptance:<12.4f} "
                  f"{result.tokens_per_verify:<18.4f} {result.tokens_per_s:.4f}")
    return 0


WEIGHT_NAMES = ("fp32", "bf16", "int8")


def _parse_weights_list(text: str) -> list[str]:
    """쉼표로 끊은 가중치 이름 목록을 검사해 돌려준다."""
    if not isinstance(text, str) or text == "":
        raise ValueError("--weights가 비어 있다")
    parts = [part for part in text.split(",")]
    for part in parts:
        if part not in WEIGHT_NAMES:
            raise ValueError(
                f"--weights 값은 fp32, bf16, int8 중 하나여야 한다: {part!r}")
    if len(set(parts)) != len(parts):
        raise ValueError(f"--weights에 같은 값이 둘 이상 있다: {text!r}")
    return parts


def _load_weight_engine_and_tokenizer(name: str, weight_name: str, device: str = "cpu",
                                       *, scheme: str = "symmetric", group_size: int = 128):
    """가중치 방식(fp32·bf16·int8)에 맞는 엔진과 토크나이저를 읽는다."""
    import torch

    from mie.config import ModelConfig
    from mie.models import snapshot
    from mie.tokenizer import Tokenizer
    from mie.weights import load_weights

    if weight_name not in WEIGHT_NAMES:
        raise ValueError(f"알 수 없는 가중치 방식이다: {weight_name!r}")
    path = snapshot(name)
    cfg = ModelConfig.from_hf(path)
    tokenizer = Tokenizer.from_pretrained(path)
    if weight_name == "int8":
        from mie.model.quantized import QuantizedTransformer

        weights = load_weights(path, cfg, dtype=torch.float32, device=device)
        model = QuantizedTransformer(
            cfg, weights, scheme=scheme, group_size=group_size).eval()
    else:
        from mie.model.transformer import Transformer

        dtype = torch.float32 if weight_name == "fp32" else torch.bfloat16
        model = Transformer(cfg, load_weights(path, cfg, dtype=dtype, device=device)).eval()
    return model, cfg, tokenizer


def _load_weights_for_quantize(name: str):
    """양자화 표에 쓸 fp32 가중치와 config를 읽는다."""
    import torch

    from mie.config import ModelConfig
    from mie.models import snapshot
    from mie.weights import load_weights

    path = snapshot(name)
    cfg = ModelConfig.from_hf(path)
    return cfg, load_weights(path, cfg, dtype=torch.float32)


def _cmd_quantize(args: argparse.Namespace) -> int:
    from mie.cost.memory import weight_bytes
    from mie.quantization import dequantize, quantize_rtn, quantized_weight_bytes

    if args.group_size < 1:
        args.parser.error(f"--group-size는 1 이상이어야 한다: {args.group_size}")
    if args.config is not None and args.model is not None:
        args.parser.error("--config와 --model은 함께 쓸 수 없다")
    if args.config is not None and not args.weight_bytes:
        args.parser.error("--config는 --weight-bytes와 함께 쓴다")
    scheme = "symmetric" if args.scheme == "int8-rtn" else "asymmetric"

    if args.weight_bytes:
        if args.config is not None:
            try:
                cfg = ModelConfig.from_hf(args.config)
            except (OSError, ValueError) as e:
                args.parser.error(f"config를 읽을 수 없다: {e}")
        else:
            name = args.model if args.model is not None else "smollm2-135m"
            from mie.models import snapshot
            try:
                cfg = ModelConfig.from_hf(snapshot(name, config_only=True))
            except Exception as e:
                args.parser.error(f"config를 읽을 수 없다: {e}")
        rows = [
            ["fp32", weight_bytes(cfg, dtype="fp32")],
            ["bf16", weight_bytes(cfg, dtype="bf16")],
            [args.scheme, quantized_weight_bytes(
                cfg, scheme=scheme, group_size=args.group_size)],
        ]
        table = {
            "columns": [{"name": "dtype"}, {"name": "bytes", "unit": "B"}],
            "rows": rows,
        }
        _emit_table(args.parser, table, args.table_out)
        return 0

    name = args.model if args.model is not None else "smollm2-135m"
    try:
        _cfg, weights = _load_weights_for_quantize(name)
    except Exception as e:
        args.parser.error(f"가중치를 읽을 수 없다: {e}")
    rows = []
    for tensor_name in sorted(weights):
        tensor = weights[tensor_name]
        qt = quantize_rtn(tensor, group_size=args.group_size, scheme=scheme)
        restored = dequantize(qt)
        max_abs_error = float((restored.float() - tensor.float()).abs().max().item())
        rows.append([
            tensor_name,
            "x".join(str(dim) for dim in tensor.shape),
            int(qt.scale.numel()),
            float(qt.scale.min().item()),
            float(qt.scale.max().item()),
            int(qt.q.min().item()),
            int(qt.q.max().item()),
            max_abs_error,
        ])
    names = ["tensor", "shape", "groups", "scale_min", "scale_max",
             "q_min", "q_max", "max_abs_error"]
    table = {"columns": [{"name": n} for n in names], "rows": rows}
    _emit_table(args.parser, table, args.table_out)
    return 0


def _cmd_eval_ppl(args: argparse.Namespace) -> int:
    with pinned_threads(args.threads):
        return _cmd_eval_ppl_impl(args)


def _cmd_eval_ppl_impl(args: argparse.Namespace) -> int:
    if getattr(args, "lengths", None) is not None:
        return _cmd_eval_ppl_policy(args)

    import torch

    from mie.eval import perplexity_details

    try:
        weights = _parse_weights_list(args.weights)
    except ValueError as e:
        args.parser.error(str(e))
    rows = []
    for weight_name in weights:
        model, _cfg, tokenizer = _load_weight_engine_and_tokenizer(
            args.model, weight_name, "cpu")
        details = perplexity_details(model, tokenizer)
        full_row = [weight_name, "full", details["ppl"], details["n_tokens"]]
        if args.kv_dtype is not None:
            full_row.append(0)
        rows.append(full_row)
        if args.kv_dtype is not None:
            details = perplexity_details(
                model, tokenizer, kv_dtype=args.kv_dtype,
                group_size=args.kv_group_size,
            )
            rows.append([
                weight_name, args.kv_dtype, details["ppl"], details["n_tokens"],
                details["k_quantized_tokens"],
            ])
    columns = [
        {"name": "weights"},
        {"name": "kv_dtype"},
        {"name": "ppl", "unit": "ppl"},
        {"name": "n_tokens", "unit": "token"},
    ]
    if args.kv_dtype is not None:
        columns.append({"name": "k_quantized_tokens", "unit": "token"})
    table = {
        "columns": columns,
        "rows": rows,
    }
    table["meta"] = thread_metadata(args.threads)
    _emit_table(args.parser, table, args.table_out)
    return 0


def _content_ids(new_ids, eos_id):
    """EOS 앞의 토큰만 남겨 텍스트와 형식 판정에 사용한다."""
    content = []
    for token_id in new_ids:
        if eos_id is not None and token_id == eos_id:
            break
        content.append(token_id)
    return content


def _generate_sample(model, prompt_ids, max_new_tokens, sampling, rng,
                     fsm=None, index=None, tok_str=None, device="cpu",
                     tokenizer=None, eos_id=None):
    """색인 조회만으로 제약 생성하고 EOS에서 중단한다."""
    import torch

    from mie.sampling import sample

    if fsm is not None and index is None:
        raise ValueError("제약 생성에는 구축된 어휘 색인이 필요하다")
    if eos_id is None and tokenizer is not None:
        eos_id = getattr(tokenizer, "eos_id", None)
    ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    new_ids: list[int] = []
    states = fsm.start if fsm is not None else None
    with torch.no_grad():
        logits = model(input_ids=ids).logits
        while len(new_ids) < max_new_tokens:
            last = logits[0, -1]
            if fsm is not None:
                mask = index.mask(
                    states, device=last.device, include_eos=eos_id is not None)
                if mask.shape != last.shape:
                    raise ValueError("색인 어휘 크기와 모델 로짓 크기가 다르다")
                last = last.masked_fill(~mask, float("-inf"))
            if not torch.isfinite(last).any():
                raise ValueError("현재 상태에서 허용할 토큰이 없다")
            token = int(sample(last, sampling, rng))
            new_ids.append(token)
            if eos_id is not None and token == eos_id:
                break
            if fsm is not None:
                states = index.next_state(states, token)
                if states is None:
                    raise ValueError("허용되지 않은 토큰으로 FSM이 전이됐다")
            if len(new_ids) == max_new_tokens:
                break
            ids = torch.tensor([list(prompt_ids) + new_ids], dtype=torch.long, device=device)
            logits = model(input_ids=ids).logits
    return new_ids


def _cmd_generate_regex(args: argparse.Namespace) -> int:
    """--regex: 제약 생성. 제약 유무별 형식 일치율 표와 시작 상태의 허용 토큰 표를 출력한다."""
    import torch

    from mie.constrained_decoding import (
        build_vocab_index,
        compile_fsm,
        is_accept,
        step_fsm,
    )
    from mie.generate import CPU_THREADS
    from mie.prompts import FIXED_PROMPT
    from mie.sampling import SamplingConfig
    from sim.prng import Mulberry32

    torch.set_num_threads(CPU_THREADS)
    model, tokenizer = _load_model_and_tokenizer(args.model, args.dtype, args.device)
    device = next(model.parameters()).device

    # FSM 입력은 토큰이 실제로 디코드되는 글자다(raw 어휘 문자열 아님).
    decoded = tokenizer.decoded_token_texts()
    vocab_ids = sorted(decoded)
    vocab = [decoded[i] for i in vocab_ids]
    tok_str = dict(zip(vocab_ids, vocab))
    fsm = compile_fsm(args.regex)
    # 어휘 색인은 생성 전에 한 번 구축한다(런타임은 상태별 조회만).
    model_config = getattr(model, "config", None) or getattr(model, "cfg", None)
    vocab_size = getattr(model_config, "vocab_size", None)
    if vocab_size is None:
        vocab_size = max(vocab_ids + ([tokenizer.eos_id] if tokenizer.eos_id is not None else [])) + 1
    index = build_vocab_index(
        fsm, vocab, token_ids=vocab_ids, eos_id=tokenizer.eos_id,
        vocab_size=vocab_size, device=device,
    )

    prompt = args.prompt if args.prompt is not None else FIXED_PROMPT
    prompt_ids = tokenizer.encode(prompt)
    sampling = SamplingConfig(
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, seed=args.seed
    )

    def valid(text: str) -> bool:
        states = fsm.start
        for ch in text:
            states = step_fsm(fsm, states, ch)
            if states is None:
                return False
        return is_accept(fsm, states)

    outputs: dict[str, list[str]] = {}
    rows = []
    for constraint in ("unconstrained", "constrained"):
        rng = Mulberry32(args.seed)
        texts = []
        for _ in range(args.samples):
            new_ids = _generate_sample(
                model, prompt_ids, args.max_new_tokens, sampling, rng,
                fsm=fsm if constraint == "constrained" else None,
                index=index if constraint == "constrained" else None,
                tok_str=tok_str, device=device, tokenizer=tokenizer,
            )
            texts.append(tokenizer.decode(_content_ids(new_ids, tokenizer.eos_id)))
        outputs[constraint] = texts
        ok = sum(valid(text) for text in texts)
        rows.append([constraint, round(ok / args.samples, 4), args.samples])

    print(f"regex: {args.regex}")
    print(f"samples: {args.samples}  max_new_tokens: {args.max_new_tokens}"
          f"  temperature: {args.temperature}  seed: {args.seed}")
    print("constraint  valid_rate  n_samples")
    for constraint, rate, n in rows:
        print(f"{constraint}  {rate}  {n}")
    for i in range(args.samples):
        for constraint in ("unconstrained", "constrained"):
            print(f"sample {i} {constraint}: {outputs[constraint][i]!r}")
    # 생성과 결과 출력 모두 구축한 색인의 실제 token ID를 조회한다.
    allowed = index.allowed_for(fsm.start)
    print(f"allowed_tokens(start): {len(allowed)}")
    print("id  token")
    for token_id in allowed[:20]:
        print(f"{token_id}  {decoded[token_id]!r}")
    if len(allowed) > 20:
        print(f"... (나머지 {len(allowed) - 20}개)")
    return 0


def _make_policy_cache(cfg, model, args, policy: str, *, device: str,
                       rope_scaling: str = "none", original_context: int | None = None,
                       current_length: int | None = None):
    from mie.kv.eviction import PolicyKVCache

    return PolicyKVCache(
        cfg,
        policy=policy,
        window=args.window,
        sinks=args.sinks,
        dtype=model.dtype,
        device=device,
        rope_scaling=rope_scaling,
        original_context=original_context,
        current_length=current_length,
    )


def _passkey_ids(tokenizer, length: int, case: int) -> list[int]:
    key = 7351 + case
    key_text = f"The pass key is {key}. Remember it. {key} is the pass key."

    def make_ids(prefix_repeats: int, suffix_repeats: int) -> list[int]:
        text = (
            _PASSKEY_INTRO + _PASSKEY_FILLER * prefix_repeats + key_text
            + " x" * suffix_repeats + " " + _PASSKEY_ENDING
        )
        return tokenizer.encode(text)

    ids = make_ids(0, 0)
    if not ids:
        raise ValueError("passkey 프롬프트를 토큰화한 결과가 비어 있다")
    if len(ids) > length:
        raise ValueError(f"passkey 길이 {length}은 프롬프트 기본 길이 {len(ids)}보다 짧다")

    max_repeats = length - len(ids)
    prefix_repeats = suffix_repeats = 0
    for step in range(max_repeats * 2):
        if step % 2 == 0:
            candidates = (
                (prefix_repeats + 1, suffix_repeats),
                (prefix_repeats, suffix_repeats + 1),
            )
        else:
            candidates = (
                (prefix_repeats, suffix_repeats + 1),
                (prefix_repeats + 1, suffix_repeats),
            )
        for candidate_prefix, candidate_suffix in candidates:
            candidate = make_ids(candidate_prefix, candidate_suffix)
            if len(candidate) <= length:
                prefix_repeats, suffix_repeats = candidate_prefix, candidate_suffix
                ids = candidate
                break
        else:
            break

    padding = length - len(ids)
    if padding:
        suffix_ids = tokenizer.encode(" " + _PASSKEY_ENDING)
        pad_ids = tokenizer.encode(" ")
        if not suffix_ids or not pad_ids or ids[-len(suffix_ids):] != suffix_ids:
            raise ValueError("passkey 프롬프트를 지정 길이로 패딩할 수 없다")
        ids = ids[:-len(suffix_ids)] + [pad_ids[0]] * padding + suffix_ids
    if len(ids) != length:
        raise ValueError(f"passkey 프롬프트 길이가 {length}과 다르다: {len(ids)}")
    return ids


def _synthetic_ids(tokenizer, length: int, case: int = 0, kind: str = "passkey") -> tuple[list[int], int]:
    """passkey 프롬프트 또는 ppl용 합성 토큰열과 정답을 만든다."""
    if kind == "passkey":
        return _passkey_ids(tokenizer, length, case), 7351 + case
    base = tokenizer.encode(f"synthetic {kind} passkey {7351 + case}")
    if not base:
        raise ValueError("합성 입력을 토큰화한 결과가 비어 있다")
    ids = [base[(index + case) % len(base)] for index in range(length)]
    target = base[(case + 1) % len(base)]
    ids[-1] = target
    return ids, target


def _check_cuda_available(args: argparse.Namespace) -> bool:
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)", file=sys.stderr)
        return False
    return True


def _cmd_eval_passkey(args: argparse.Namespace) -> int:
    with pinned_threads(args.threads):
        return _cmd_eval_passkey_impl(args)


def _cmd_eval_passkey_impl(args: argparse.Namespace) -> int:
    import torch

    from mie.generate import generate
    from mie.sampling import SamplingConfig

    if not _check_cuda_available(args):
        return 1
    model, cfg, tokenizer = _load_engine_and_tokenizer(args.model, args.dtype, args.device)
    rows = []
    scalings = args.rope_scaling or ["none"]
    policies = args.kv_policy or ["full"]
    with torch.no_grad():
        for length in args.lengths:
            for scaling in scalings:
                for policy in policies:
                    correct = 0
                    for case in range(args.cases):
                        try:
                            ids, target = _synthetic_ids(tokenizer, length, case)
                        except ValueError as e:
                            args.parser.error(str(e))
                        cache = _make_policy_cache(
                            cfg, model, args, policy, device=args.device,
                            rope_scaling=scaling,
                            original_context=args.original_context,
                            current_length=length,
                        )
                        result = generate(
                            model.forward,
                            ids,
                            max_new_tokens=_PASSKEY_MAX_NEW_TOKENS,
                            sampling=SamplingConfig(temperature=0.0, seed=case),
                            eos_id=None,
                            mode="cat",
                            cache=cache,
                            device=args.device,
                        )
                        new_ids = result.new_ids[:_PASSKEY_MAX_NEW_TOKENS]
                        match = re.search(r"[-+]?\d+", tokenizer.decode(new_ids))
                        correct += int(match is not None and int(match.group(0)) == target)
                    rows.append({
                        "length": length,
                        "rope_scaling": scaling,
                        "policy": policy,
                        "accuracy": correct / args.cases,
                        "correct": correct,
                        "total": args.cases,
                    })
    meta = thread_metadata(args.threads)
    doc = {
        "rows": rows,
        # stdout.value 계약(evidence.py 285-299): 마지막 줄의 주값은 첫 행
        # (length → rope_scaling → policy 루프 순서의 첫 조합)의 accuracy다.
        "value": rows[0]["accuracy"],
        "synthetic": True,
        "threads": args.threads,
        "meta": meta,
        "model": args.model,
        "dtype": args.dtype,
        "device": args.device,
    }
    _write_ch15_table(
        args.parser, args.table_out,
        ("length", "rope_scaling", "policy", "accuracy", "correct", "total"),
        rows, meta,
    )
    if args.json:
        print(json.dumps(doc, ensure_ascii=False, allow_nan=False))
    else:
        print("length  rope_scaling  policy  accuracy  correct  total")
        for row in rows:
            print("  ".join(str(row[name]) for name in
                            ("length", "rope_scaling", "policy", "accuracy", "correct", "total")))
    return 0


def _cmd_eval_ppl_policy(args: argparse.Namespace) -> int:
    import math

    import torch
    import torch.nn.functional as F

    if not _check_cuda_available(args):
        return 1
    model, cfg, tokenizer = _load_engine_and_tokenizer(args.model, args.dtype, args.device)
    rows = []
    policies = args.kv_policy or ["full"]
    with torch.no_grad():
        for length in args.lengths:
            ids, _target = _synthetic_ids(tokenizer, length, kind="ppl")
            for policy in policies:
                cache = _make_policy_cache(
                    cfg, model, args, policy, device=args.device, current_length=length
                )
                input_ids = torch.tensor([ids], dtype=torch.long, device=args.device)
                logits = model(input_ids, cache=cache, start_pos=0)
                targets = torch.tensor(ids[1:], dtype=torch.long, device=args.device)
                loss = F.cross_entropy(logits[0, :-1].float(), targets)
                ppl = math.exp(float(loss))
                if not math.isfinite(ppl):
                    raise ValueError(f"perplexity가 유한하지 않다: length={length}, policy={policy}")
                rows.append({"length": length, "policy": policy, "ppl": ppl})
    meta = thread_metadata(args.threads)
    doc = {
        "rows": rows,
        # stdout.value 계약(evidence.py 285-299): 주값은 첫 행(length → policy
        # 루프 순서의 첫 조합)의 ppl이다.
        "value": rows[0]["ppl"],
        "synthetic": True,
        "threads": args.threads,
        "meta": meta,
        "model": args.model,
        "dtype": args.dtype,
        "device": args.device,
    }
    _write_ch15_table(
        args.parser, args.table_out, ("length", "policy", "ppl"), rows, meta,
    )
    if args.json:
        print(json.dumps(doc, ensure_ascii=False, allow_nan=False))
    else:
        print("length  policy  ppl")
        for row in rows:
            print(f"{row['length']}  {row['policy']}  {row['ppl']}")
    return 0


def _cmd_generate_policy(args: argparse.Namespace) -> int:
    import torch

    from mie.generate import generate
    from mie.sampling import SamplingConfig

    if not _check_cuda_available(args):
        return 1
    model, cfg, tokenizer = _load_engine_and_tokenizer(args.model, args.dtype, args.device)
    prompt = args.prompt if args.prompt is not None else "synthetic"
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        args.parser.error("프롬프트의 토큰이 비어 있다")
    rows = []
    generations = []
    with torch.no_grad():
        for policy in args.kv_policy:
            cache = _make_policy_cache(cfg, model, args, policy, device=args.device)
            result = generate(
                model.forward,
                prompt_ids,
                max_new_tokens=args.max_new_tokens,
                sampling=SamplingConfig(
                    temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, seed=args.seed
                ),
                eos_id=None,
                mode="cat",
                cache=cache,
                device=args.device,
            )
            rows.append({
                "policy": policy,
                "seq_len": cache.seq_len,
                "remaining_tokens": cache.remaining_tokens,
                "remaining_blocks": cache.remaining_blocks,
                "nbytes": cache.nbytes,
            })
            generations.append({
                "policy": policy,
                "new_ids": result.new_ids,
                "text": tokenizer.decode(result.new_ids),
            })
    meta = thread_metadata(args.threads)
    doc = {
        "rows": rows,
        # stdout.value 계약(evidence.py 285-299): 주값은 첫 행(--kv-policy
        # 인자 순서의 첫 정책)의 nbytes다.
        "value": rows[0]["nbytes"],
        "generations": generations,
        "threads": args.threads,
        "meta": meta,
        "model": args.model,
        "dtype": args.dtype,
        "device": args.device,
    }
    _write_ch15_table(
        args.parser, args.table_out,
        ("policy", "seq_len", "remaining_tokens", "remaining_blocks", "nbytes"),
        rows, meta,
    )
    if args.json:
        print(json.dumps(doc, ensure_ascii=False, allow_nan=False))
    else:
        for row, generation in zip(rows, generations):
            print("  ".join(str(row[name]) for name in
                            ("policy", "seq_len", "remaining_tokens", "remaining_blocks", "nbytes")))
            print(generation["text"])
        # 정책 생성은 증거 수집기가 --json 없이 호출해도 마지막 줄 JSON을 읽을 수 있다.
        print(json.dumps(doc, ensure_ascii=False, allow_nan=False))
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    with pinned_threads(args.threads):
        return _cmd_generate_impl(args)


def _cmd_generate_impl(args: argparse.Namespace) -> int:
    import torch

    from mie.generate import generate, run_interleaved

    if args.kv_policy is not None:
        return _cmd_generate_policy(args)
    from mie.kv.contiguous import ContiguousKVCache
    from mie.report import write_table
    from mie.sampling import SamplingConfig
    from mie.stats import position_table

    if args.device == "cuda" and not torch.cuda.is_available():
        # 조용히 CPU에서 잰 값이 GPU 레코드가 되지 않게 한다: CPU로 바꾸지 않고 끝낸다.
        print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)",
              file=sys.stderr)
        return 1
    if args.regex is not None:
        # 제약 생성(ch14)은 캐시 없는 별도 경로다. 옵션 조합 검증은 main()에서 끝냈다.
        return _cmd_generate_regex(args)
    weights = None
    if args.weights is not None:
        try:
            weights = _parse_weights_list(args.weights)
        except ValueError as e:
            args.parser.error(str(e))
        if not args.timing:
            args.parser.error("--weights는 --timing과 함께 쓴다")
        if (args.engine == "hf" or args.report_kv or args.kv_dtype is not None
                or args.cache or args.no_cache or args.cache_impl is not None
                or args.interleave):
            args.parser.error(
                "--weights는 --timing 전용이다. --engine hf·--report-kv·--kv-dtype·"
                "--cache/--no-cache/--cache-impl·--interleave와 함께 쓸 수 없다")
    if args.kv_dtype is not None:
        if args.engine == "hf" or args.no_cache or args.cache_impl is not None or args.timing:
            args.parser.error(
                "--kv-dtype은 우리 엔진의 기본 캐시 판(prealloc)에서만 쓴다. "
                "--engine hf·--no-cache·--cache-impl·--timing과 함께 쓸 수 없다")
        if not args.cache:
            args.cache = True
    modes = _resolve_generate_modes(args)
    if args.engine == "hf" and (args.timing or args.report_kv or modes != ["none"]):
        # --timing·--report-kv·캐시 판은 우리 엔진(Transformer)만 쓴다. HF 모델에는 cfg가 없다.
        args.parser.error(
            "--engine hf는 캐시 없는 생성(mode none)만 받다. "
            "--timing·--report-kv·캐시 판(cat/prealloc)은 우리 엔진(mie)으로 돈다")
    # ch11 투기적 디코딩 인자는 모델 읽기 전에 검증한다(실패 경로 시험은 모델을 받지 않는다).
    spec_gammas: list[int] = []
    if args.draft_model is not None:
        if args.engine == "hf":
            args.parser.error(
                "--draft-model은 우리 엔진(KV 캐시)의 초안·검증 루프가 필요하다. "
                "--engine hf와 함께 쓸 수 없다")
        if args.top_k is not None or args.top_p is not None:
            args.parser.error(
                "--draft-model은 --top-k·--top-p를 받지 않는다. "
                "분포 보존은 양쪽이 같은 온도의 분포를 볼 때 성립한다")
        if args.temperature < 0:
            args.parser.error(f"--draft-model에는 온도가 0 이상이어야 하다: {args.temperature}")
        if args.gamma is None:
            args.parser.error("--draft-model에는 --gamma가 필요하다")
        spec_gammas = _parse_gamma_list(args.gamma, args.parser)
        if modes != ["none"]:
            args.parser.error(
                "--draft-model은 캐시를 엔진 안에서 관리한다. "
                "--cache·--no-cache·--cache-impl과 함께 쓸 수 없다")
        if args.timing or args.report_kv or args.interleave:
            args.parser.error("--draft-model은 --timing·--report-kv·--interleave를 받지 않는다")
    else:
        if args.gamma is not None:
            args.parser.error("--gamma에는 --draft-model이 필요하다")
        if args.stats:
            args.parser.error("--stats에는 --draft-model이 필요하다")
    torch.set_num_threads(args.threads)
    prompt = args.prompt if args.prompt is not None else FIXED_PROMPT
    sampling = SamplingConfig(
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, seed=args.seed
    )
    torch_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]

    if args.timing and weights is not None:
        # --weights --timing: 가중치 방식마다 모델을 한 번 읽고, 반복마다 순서를 돌려
        # 캐시 없는 생성 단계 지연을 잰다. eos를 무시하고(eos_id=None) 항상 max_new_tokens개를 만든다.
        models = {}
        tokenizer = None
        for weight_name in weights:
            model, _cfg, tokenizer = _load_weight_engine_and_tokenizer(
                args.model, weight_name, args.device)
            models[weight_name] = model
        prompt_ids = tokenizer.encode(prompt)
        greedy = SamplingConfig(temperature=0.0)
        samples = {weight_name: [] for weight_name in weights}
        for r in range(args.warmup + args.repeat):
            offset = r % len(weights)
            order = weights[offset:] + weights[:offset]
            for weight_name in order:
                model = models[weight_name]

                def forward(ids, model=model):
                    with torch.no_grad():
                        return model(ids)

                result = generate(
                    forward, prompt_ids, max_new_tokens=args.max_new_tokens,
                    sampling=greedy, eos_id=None, mode="none", device=args.device,
                )
                if r >= args.warmup:
                    samples[weight_name].append(result.step_ns)
        table = position_table(samples, first_position=len(prompt_ids) + 1)
        units = {"position": "token", "n": "count", "median": "ms", "p95": "ms", "max": "ms"}
        columns = [
            {"name": name, **({"unit": units[name]} if name in units else {})}
            for name in table["columns"]
        ]
        if args.table_out:
            write_table(args.table_out, columns, table["rows"])
        else:
            print("  ".join(table["columns"]))
            for row in table["rows"]:
                print("  ".join(str(value) for value in row))
        return 0

    if args.timing:
        # --timing: 모든 판을 우리 엔진으로 한 프로세스에서 번갈아 돌린다.
        # eos를 무시하고(eos_id=None) 항상 max_new_tokens개를 만든다.
        model, _cfg, tokenizer = _load_engine_and_tokenizer(args.model, args.dtype, args.device)
        prompt_ids = tokenizer.encode(prompt)
        samples = run_interleaved(
            lambda: model, prompt_ids, modes=modes,
            max_new_tokens=args.max_new_tokens,
            warmup=args.warmup, repeat=args.repeat,
        )
        table = position_table(samples, first_position=len(prompt_ids) + 1)
        units = {"position": "token", "n": "count", "median": "ms", "p95": "ms", "max": "ms"}
        columns = [
            {"name": name, **({"unit": units[name]} if name in units else {})}
            for name in table["columns"]
        ]
        write_table(args.table_out, columns, table["rows"], thread_metadata(args.threads))
        return 0

    if args.report_kv:
        # --report-kv: 캐시 판 하나로 생성하며 지정한 길이에 도달할 때마다 nbytes를 남긴다.
        # 터미널 출력(실습 2단계)은 독자용이라 공식값 줄도 낸다. 표 출력에는 실측만 쓴다.
        from mie.cost.memory import KV_REPORT_SEQS, kv_bytes_for

        model, cfg, tokenizer = _load_engine_and_tokenizer(args.model, args.dtype, args.device)
        prompt_ids = tokenizer.encode(prompt)
        seqs = _parse_seq_list(args.seq_list) if args.seq_list is not None else list(KV_REPORT_SEQS)
        kv_dtype = "int8" if args.kv_dtype == "int8" else args.dtype
        if args.kv_dtype == "int8":
            from mie.kv_quant import QuantizedKVCache

            cache = QuantizedKVCache(
                cfg, batch=1, dtype=torch_dtype, impl=modes[0],
                max_seq=len(prompt_ids) + args.max_new_tokens if modes[0] == "prealloc" else None,
                device=args.device, group_size=args.kv_group_size,
            )
        else:
            cache = ContiguousKVCache(
                cfg, batch=1, dtype=torch_dtype, impl=modes[0],
                max_seq=len(prompt_ids) + args.max_new_tokens if modes[0] == "prealloc" else None,
                device=args.device,
            )
        result = generate(
            model.forward, prompt_ids, max_new_tokens=args.max_new_tokens,
            sampling=SamplingConfig(temperature=0.0), eos_id=tokenizer.eos_id,
            mode=modes[0], cache=cache, report_seqs=seqs, device=args.device,
        )
        reached = {seq for seq, _ in result.kv_report}
        missing = [seq for seq in seqs if seq not in reached]
        if missing:
            print(f"오류: seq {missing}에 도달하지 못했다(생성 중 캐시 길이가 닿지 않는다)", file=sys.stderr)
            return 1
        for seq, nbytes in result.kv_report:
            formula = kv_bytes_for(
                cfg, seq=seq, batch=1, dtype=kv_dtype,
                group_size=args.kv_group_size, compute_dtype=args.dtype,
            )
            print(f"formula seq={seq} bytes={formula}")
            print(f"nbytes seq={seq} bytes={nbytes}")
        if args.kv_dtype == "int8":
            from mie.eval import kv_logits_maxabs

            print("kv_axis k=channel v=token")
            value = kv_logits_maxabs(
                model, prompt_ids + result.new_ids, prompt_len=len(prompt_ids),
                group_size=args.kv_group_size)
            print(f"logits_maxabs value={value} unit=logit")
        if args.table_out:
            write_table(args.table_out,
                        [{"name": "seq", "unit": "token"}, {"name": "nbytes", "unit": "B"}],
                        [[seq, nbytes] for seq, nbytes in result.kv_report],
                        thread_metadata(args.threads))
        return 0

    if spec_gammas:
        # ch11: 투기적 디코딩 경로. --draft-model이 있으면 항상 여기 탄다.
        return _run_spec_generate(args, prompt, spec_gammas)

    if modes == ["none"]:
        if args.engine == "mie":
            # 우리 엔진(ch02), 캐시 없음: 매 단계 전체 문맥을 다시 순전파한다.
            model, _cfg, tokenizer = _load_engine_and_tokenizer(args.model, args.dtype, args.device)

            def forward(ids):
                with torch.no_grad():
                    return model(ids)
        else:
            # ch01 경로 그대로: 순전파는 HF 모델, eos에서 멈춘다. 기본값(--engine 미지정)도 여기 탄다.
            model, tokenizer = _load_model_and_tokenizer(args.model, args.dtype, args.device)

            def forward(ids):
                with torch.no_grad():
                    return model(input_ids=ids).logits

        prompt_ids = tokenizer.encode(prompt)
        result = generate(
            forward, prompt_ids, max_new_tokens=args.max_new_tokens,
            sampling=sampling, eos_id=tokenizer.eos_id, device=args.device,
        )
    else:
        # 캐시 판: 우리 엔진으로 생성한다.
        model, cfg, tokenizer = _load_engine_and_tokenizer(args.model, args.dtype, args.device)
        prompt_ids = tokenizer.encode(prompt)
        if args.kv_dtype == "int8":
            from mie.kv_quant import QuantizedKVCache

            cache = QuantizedKVCache(
                cfg, batch=1, dtype=torch_dtype, impl=modes[0],
                max_seq=len(prompt_ids) + args.max_new_tokens if modes[0] == "prealloc" else None,
                device=args.device, group_size=args.kv_group_size,
            )
        else:
            cache = ContiguousKVCache(
                cfg, batch=1, dtype=torch_dtype, impl=modes[0],
                max_seq=len(prompt_ids) + args.max_new_tokens if modes[0] == "prealloc" else None,
                device=args.device,
            )
        result = generate(
            model.forward, prompt_ids, max_new_tokens=args.max_new_tokens,
            sampling=sampling, eos_id=tokenizer.eos_id, mode=modes[0], cache=cache,
            device=args.device,
        )
    if args.show_ids:
        for token_id, text in zip(result.new_ids, tokenizer.token_strings(result.new_ids)):
            print(f"{token_id}\t{text!r}")
        print(f"new_tokens: {len(result.new_ids)}")
    else:
        print(tokenizer.decode(result.new_ids))
    return 0


def _parse_byte_size(value: str) -> int:
    """``1B``·``1KiB``·``256MiB`` 같은 양의 정수 바이트 값을 읽는다."""
    match = re.fullmatch(
        r"\s*(\d+(?:\.\d*)?|\.\d+)\s*([A-Za-z]*)\s*", value
    )
    if match is None:
        raise ValueError(f"바이트 크기가 아니다: {value!r}")
    units = {
        "": 1, "b": 1,
        "kb": 1000, "mb": 1000**2, "gb": 1000**3,
        "kib": 1024, "mib": 1024**2, "gib": 1024**3,
    }
    unit = match.group(2).lower()
    if unit not in units:
        raise ValueError(f"지원하지 않는 바이트 단위다: {match.group(2)!r}")
    try:
        amount = Decimal(match.group(1)) * units[unit]
    except InvalidOperation as error:
        raise ValueError(f"바이트 크기를 읽을 수 없다: {value!r}") from error
    if amount <= 0 or amount != amount.to_integral_value():
        raise ValueError(f"바이트 크기는 1 이상의 정수여야 한다: {value!r}")
    return int(amount)


_BLOCKED_CAUSE_COLUMNS = ("blocked_by_budget", "blocked_by_batch")


_CH09_BASE_KEYS = (
    "n", "time_s", "throughput_req_s", "p50_e2e_s", "p95_e2e_s",
    "p95_ttft_s", "utilization", "iterations", "max_concurrency",
    *_BLOCKED_CAUSE_COLUMNS, "preemptions", "recomputed_tokens",
)
_CH09_LEGACY_WASTE_KEYS = ("reserved", "internal", "external", "paged_internal")
_CH09_WASTE_KEYS = (
    "reserved_avg", "reserved_max", "internal_avg", "internal_max", "external",
    "paged_internal_avg", "paged_internal_max",
)


def _ch09_summary_keys(summary: dict) -> tuple[str, ...]:
    keys = list(_CH09_BASE_KEYS)
    if "reserved_avg" in summary:
        keys.extend(_CH09_WASTE_KEYS)
    else:
        keys.extend(_CH09_LEGACY_WASTE_KEYS)
    keys.append("kv")
    return tuple(keys)


_CH09_FIXED_CLOCK_COLUMNS = frozenset({
    "iterations", "max_concurrency", "blocked_by_budget", "blocked_by_batch",
    "preemptions", "recomputed_tokens", "reserved", "internal", "external",
    "paged_internal", "reserved_avg", "reserved_max", "internal_avg",
    "internal_max", "paged_internal_avg", "paged_internal_max",
})


def _ch09_option_values(value) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _cmd_serve_ch09_sweep(args: argparse.Namespace) -> int:
    """Run one ch09 summary axis with independent request and scheduler state."""
    import torch

    from bench.workload import load_trace
    from mie.engine.offline import replay_offline
    from mie.engine.request import Request
    from mie.engine.scheduler import ContinuousScheduler

    kv_values = _ch09_option_values(args.kv) or ["paged"]
    budget_values = _ch09_option_values(args.kv_budget)
    block_values = _ch09_option_values(args.block_size) or [16]
    if args.step_latency:
        args.parser.error("--step-latency는 summary sweep와 함께 쓸 수 없다")
    if getattr(args, "schedule_step_ms", None) is not None:
        args.parser.error("--schedule-step-ms는 ch09 --step-latency에서만 쓸 수 있다")
    if args.table_out is None:
        args.parser.error("반복 축은 --table-out과 함께 써야 한다")
    if sum(len(values) > 1 for values in (kv_values, budget_values, block_values)) > 1:
        args.parser.error("여러 반복 축을 함께 쓸 수 없다. Cartesian product를 만들지 않는다")
    if len(kv_values) > 1:
        axis = "kv"
        axis_values = kv_values
    elif len(block_values) > 1:
        axis = "block_size"
        axis_values = block_values
    elif len(budget_values) > 1:
        axis = "kv_budget"
        axis_values = budget_values
    else:
        args.parser.error("반복 축이 없다")
    if len(set(axis_values)) != len(axis_values):
        args.parser.error(f"--{axis.replace('_', '-')}에 같은 값이 반복되면 안 된다")

    slot_tokens = getattr(args, "slot_tokens", None)
    if slot_tokens is not None and slot_tokens < 1:
        args.parser.error(f"--slot-tokens는 1 이상이어야 한다(받은 것: {slot_tokens})")
    if axis != "kv" and slot_tokens is not None and "paged" in kv_values:
        args.parser.error("--slot-tokens는 --kv paged와 함께 쓸 수 없다")
    max_batch = 8 if args.max_batch is None else args.max_batch
    if max_batch < 1:
        args.parser.error(f"--max-batch는 1 이상이어야 한다(받은 것: {max_batch})")
    admission = getattr(args, "admission", None) or "final"
    preempt_on_pressure = bool(getattr(args, "preempt_on_pressure", False))
    if admission == "current" and any(value != "paged" for value in kv_values):
        args.parser.error("--admission current는 --kv paged와 함께 써야 한다")
    if args.dtype is None:
        args.dtype = "fp32"
    if args.device is None:
        args.device = "cpu"
    if not args.offline:
        args.parser.error("지금은 --offline만 지원한다")
    if not block_values or any(value < 1 for value in block_values):
        args.parser.error(f"--block-size는 1 이상이어야 한다(받은 것: {block_values})")
    if len(set(block_values)) != len(block_values):
        args.parser.error("--block-size에 같은 값이 반복되면 안 된다")
    if args.step_cost_ns is not None and args.step_cost_ns <= 0:
        args.parser.error("--step-cost-ns는 1 이상이어야 한다")
    try:
        report.table_path(args.table_out)
    except ValueError as error:
        print(f"오류: {error}", file=sys.stderr)
        return 1

    try:
        document = load_trace(args.trace)
        trace_rows = document.get("requests", document.get("rows"))
        if trace_rows is None:
            raise ValueError("트레이스에 requests 또는 rows가 없다")
    except (OSError, TypeError, ValueError) as error:
        args.parser.error(f"트레이스를 읽을 수 없다: {error}")

    configs = []
    for axis_value in axis_values:
        kv = axis_value if axis == "kv" else kv_values[0]
        block_size = axis_value if axis == "block_size" else block_values[0]
        raw_budget = (
            axis_value if axis == "kv_budget"
            else budget_values[0] if budget_values else None
        )
        if axis == "kv" and slot_tokens is not None:
            row_slot = slot_tokens if kv == "contiguous" else None
        else:
            row_slot = slot_tokens
        if raw_budget is None:
            budget = None
        else:
            try:
                budget = _parse_byte_size(raw_budget)
            except (TypeError, ValueError) as error:
                args.parser.error(f"KV 예산을 읽을 수 없다: {error}")
        configs.append({
            "kv": kv,
            "block_size": block_size,
            "kv_budget": budget,
            "slot_tokens": row_slot,
        })

    if args.device == "cuda" and not torch.cuda.is_available():
        print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)",
              file=sys.stderr)
        return 1
    try:
        model, cfg, _tokenizer = _load_engine_and_tokenizer(
            args.model, args.dtype, args.device
        )
    except Exception as error:
        args.parser.error(f"모델을 읽을 수 없다: {error}")
    meta = thread_metadata(args.threads)
    if args.step_cost_ns is not None:
        meta["step_cost_ns"] = args.step_cost_ns
    per_token = kv_bytes_per_token(
        layers=cfg.num_hidden_layers,
        kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dtype=args.dtype,
    )

    def fresh_requests():
        return [
            Request(
                int(row["id"]), float(row["arrival"]), list(row["prompt_ids"]),
                int(row["output_len"]),
            )
            for row in trace_rows
        ]

    def fresh_scheduler(config):
        return ContinuousScheduler(
            max_batch=max_batch, kv_budget=config["kv_budget"],
            kv_bytes_per_token=per_token if config["kv_budget"] is not None else None,
            block_size=config["block_size"], kv=config["kv"],
            slot_tokens=config["slot_tokens"], admission=admission,
            preempt_on_pressure=preempt_on_pressure,
        )

    def run_replay(config, request_objects, scheduler, step_cost_ns=None):
        slot_kwargs = (
            {} if config["slot_tokens"] is None
            else {"slot_tokens": config["slot_tokens"]}
        )
        return replay_offline(
            model, request_objects, scheduler, step_cost_ns=step_cost_ns,
            kv=config["kv"], block_size=config["block_size"],
            kv_budget=config["kv_budget"], summary_contract="ch09", **slot_kwargs,
        )

    def run_row(config):
        try:
            if args.step_cost_ns is None:
                result = run_replay(config, fresh_requests(), fresh_scheduler(config))
            else:
                fixed_result = run_replay(
                    config, fresh_requests(), fresh_scheduler(config), args.step_cost_ns,
                )
                real_result = run_replay(
                    config, fresh_requests(), fresh_scheduler(config),
                )
                summary = dict(real_result["summary"])
                for key in _CH09_FIXED_CLOCK_COLUMNS:
                    if key in summary and key in fixed_result["summary"]:
                        summary[key] = fixed_result["summary"][key]
                result = dict(real_result)
                result["summary"] = summary
        except (TypeError, ValueError, RuntimeError) as error:
            args.parser.error(str(error))
        summary = dict(result["summary"])
        for key in _BLOCKED_CAUSE_COLUMNS:
            summary.setdefault(key, 0)
        summary.setdefault("recomputed_tokens", 0)
        summary["kv"] = config["kv"]
        return result, summary

    summaries = []
    for config in configs:
        result, summary = run_row(config)
        summaries.append(summary)
        for row in result.get("requests", []):
            print(
                f"req={row['id']} arrival={row['arrival']:.6f} start={row['start']:.6f} "
                f"first_token={row['first_token']:.6f} finish={row['finish']:.6f} "
                f"e2e={row['e2e']:.6f} ttft={row['ttft']:.6f} tokens={row['tokens']}"
            )

    measurement_keys = list(_ch09_summary_keys(summaries[0]))
    if measurement_keys[-1] == "kv":
        measurement_keys.pop()
    if any(
        list(_ch09_summary_keys(summary)) != [*measurement_keys, "kv"]
        for summary in summaries[1:]
    ):
        args.parser.error("sweep 행마다 요약 열이 다르다")
    keys = [
        *measurement_keys,
        *([axis] if axis != "kv" else []),
        "kv",
    ]
    table_rows = []
    for config, summary in zip(configs, summaries):
        row = [summary[key] for key in measurement_keys]
        if axis == "kv":
            row.append(config["kv"])
        else:
            row.extend([config[axis], config["kv"]])
        table_rows.append(row)
    columns = [{"name": key} for key in keys]
    if axis == "block_size":
        columns[-2]["unit"] = "token"
    elif axis == "kv_budget":
        columns[-2]["unit"] = "B"
    meta["axis_columns"] = [axis]
    meta["slot_tokens_by_row"] = [config["slot_tokens"] for config in configs]
    if args.step_cost_ns is not None:
        meta["clock_by_column"] = {
            key: "fixed" if key in _CH09_FIXED_CLOCK_COLUMNS else "real"
            for key in keys if key not in meta["axis_columns"]
        }
    print("\t".join(keys))
    for row in table_rows:
        print("\t".join(str(value) for value in row))
    try:
        report.write_table(args.table_out, columns, table_rows, meta)
    except (OSError, ValueError) as error:
        print(f"오류: {error}", file=sys.stderr)
        return 1
    print(json.dumps({
        "columns": columns, "rows": table_rows, "meta": meta,
    }, ensure_ascii=False))
    return 0


def _cmd_serve_ch09(args: argparse.Namespace) -> int:
    with pinned_threads(args.threads):
        return _cmd_serve_ch09_impl(args)


def _cmd_serve_ch09_impl(args: argparse.Namespace) -> int:
    kv_values = _ch09_option_values(args.kv)
    budget_values = _ch09_option_values(args.kv_budget)
    block_values = _ch09_option_values(args.block_size)
    paired_step_latency = args.step_latency and len(kv_values) > 1
    if paired_step_latency:
        if len(kv_values) != 2 or set(kv_values) != {"contiguous", "paged"}:
            args.parser.error("단계 지연의 반복 --kv는 contiguous와 paged를 한 번씩 써야 한다")
        if len(budget_values) > 1:
            args.parser.error("단계 지연은 단일 --kv-budget과 함께 써야 한다")
        args.kv = "contiguous"
    elif (
        len(kv_values) > 1 or len(budget_values) > 1
        or (len(block_values) > 1 and not args.step_latency)
    ):
        return _cmd_serve_ch09_sweep(args)
    else:
        args.kv = kv_values[0] if kv_values else "paged"
    args.kv_budget = budget_values[0] if budget_values else None

    import torch

    from bench.workload import load_trace
    from mie.engine.offline import replay_offline
    from mie.engine.request import Request
    from mie.engine.scheduler import ContinuousScheduler

    slot_tokens = getattr(args, "slot_tokens", None)
    if slot_tokens is not None and slot_tokens < 1:
        args.parser.error(f"--slot-tokens는 1 이상이어야 한다(받은 것: {slot_tokens})")
    if args.kv == "paged" and slot_tokens is not None:
        args.parser.error("--slot-tokens는 --kv paged와 함께 쓸 수 없다")
    slot_kwargs = {} if slot_tokens is None else {"slot_tokens": slot_tokens}
    schedule_kwargs = {}
    if args.schedule_step_ms is not None:
        schedule_kwargs["schedule_step_ns"] = args.schedule_step_ms * 1_000_000
    max_batch = 8 if args.max_batch is None else args.max_batch
    if max_batch < 1:
        args.parser.error(f"--max-batch는 1 이상이어야 한다(받은 것: {max_batch})")
    admission = getattr(args, "admission", None) or "final"
    preempt_on_pressure = bool(getattr(args, "preempt_on_pressure", False))
    if admission == "current" and args.kv != "paged":
        args.parser.error("--admission current는 --kv paged와 함께 써야 한다")

    if args.dtype is None:
        args.dtype = "fp32"
    if args.device is None:
        args.device = "cpu"
    if not args.offline:
        args.parser.error("지금은 --offline만 지원한다")
    block_sizes = args.block_size if args.block_size is not None else [16]
    if not block_sizes or any(value < 1 for value in block_sizes):
        args.parser.error(f"--block-size는 1 이상이어야 한다(받은 것: {block_sizes})")
    if len(set(block_sizes)) != len(block_sizes):
        args.parser.error("--block-size에 같은 값이 반복되면 안 된다")
    block_size = block_sizes[0]
    step_conditions = None
    if args.step_latency:
        if paired_step_latency:
            if slot_tokens is not None:
                args.parser.error("단계 지연의 반복 --kv 조건에는 --slot-tokens를 쓸 수 없다")
            if admission != "final":
                args.parser.error("단계 지연의 반복 --kv 조건에는 --admission final을 써야 한다")
            step_conditions = [("contiguous", None, 16)] + [
                ("paged", value, value) for value in sorted(block_sizes)
            ]
        else:
            if args.kv != "paged":
                args.parser.error("--step-latency는 --kv paged와 함께 써야 한다")
            step_conditions = [
                ("paged", value, value) for value in sorted(block_sizes)
            ]
        if args.table_out is None:
            args.parser.error("--step-latency는 --table-out과 함께 써야 한다")
        if args.warmup < 0 or args.repeat < 1:
            args.parser.error("--warmup은 0 이상, --repeat는 1 이상이어야 한다")
        if args.trials < 1:
            args.parser.error(f"--trials는 1 이상이어야 한다(받은 것: {args.trials})")
        if args.step_cost_ns is not None:
            args.parser.error("--step-cost-ns는 --step-latency와 함께 쓸 수 없다")
    elif len(block_sizes) != 1:
        args.parser.error("여러 --block-size는 --step-latency와 함께만 쓸 수 있다")
    if args.table_out is not None:
        try:
            report.table_path(args.table_out)
        except ValueError as error:
            print(f"오류: {error}", file=sys.stderr)
            return 1
    try:
        document = load_trace(args.trace)
        rows = document.get("requests", document.get("rows"))
        if rows is None:
            raise ValueError("트레이스에 requests 또는 rows가 없다")
        budget = (
            None if args.kv_budget is None and slot_tokens is not None
            else _parse_byte_size(args.kv_budget)
        )
        requests = [
            Request(
                int(row["id"]), float(row["arrival"]), list(row["prompt_ids"]),
                int(row["output_len"]),
            )
            for row in rows
        ]
    except (OSError, TypeError, ValueError) as error:
        args.parser.error(f"트레이스 또는 KV 예산을 읽을 수 없다: {error}")

    if args.device == "cuda" and not torch.cuda.is_available():
        print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)",
              file=sys.stderr)
        return 1
    try:
        model, cfg, _tokenizer = _load_engine_and_tokenizer(
            args.model, args.dtype, args.device
        )
    except Exception as error:
        args.parser.error(f"모델을 읽을 수 없다: {error}")
    meta = thread_metadata(args.threads)
    if args.step_cost_ns is not None:
        meta["step_cost_ns"] = args.step_cost_ns
    if schedule_kwargs:
        meta["schedule_step_ns"] = schedule_kwargs["schedule_step_ns"]
    per_token = kv_bytes_per_token(
        layers=cfg.num_hidden_layers,
        kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dtype=args.dtype,
    )
    if args.step_latency:
        samples: dict[tuple[int, int], list[float]] = {}
        round_order = []
        indexed_conditions = list(enumerate(step_conditions))
        for trial in range(args.trials):
            offset = trial % len(indexed_conditions)
            rotated_conditions = (
                indexed_conditions[offset:] + indexed_conditions[:offset]
            )
            round_order.append([
                [condition_kv, display_block_size]
                for _index, (condition_kv, display_block_size, _block_size)
                in rotated_conditions
            ])
            for condition_index, (
                condition_kv, display_block_size, condition_block_size
            ) in rotated_conditions:
                for run in range(args.warmup + args.repeat):
                    requests = [
                        Request(
                            int(row["id"]), float(row["arrival"]), list(row["prompt_ids"]),
                            int(row["output_len"]),
                        )
                        for row in rows
                    ]
                    scheduler = ContinuousScheduler(
                        max_batch=max_batch, kv_budget=budget,
                        kv_bytes_per_token=per_token if budget is not None else None,
                        block_size=condition_block_size, kv=condition_kv, slot_tokens=slot_tokens,
                        admission=admission, preempt_on_pressure=preempt_on_pressure,
                    )
                    try:
                        result = replay_offline(
                            model, requests, scheduler, kv=condition_kv,
                            block_size=condition_block_size, kv_budget=budget,
                            summary_contract="ch09", **slot_kwargs, **schedule_kwargs,
                        )
                    except (TypeError, ValueError, RuntimeError) as error:
                        args.parser.error(str(error))
                    if run < args.warmup:
                        continue
                    for timing in result["step_timings"]:
                        if timing.get("kind") != "decode":
                            continue
                        for position in timing["positions"].values():
                            samples.setdefault((condition_index, position), []).append(
                                timing["duration_s"]
                            )
        rows = []
        for condition_index, (condition_kv, display_block_size, _condition_block_size) in enumerate(step_conditions):
            positions = sorted(
                position for index, position in samples if index == condition_index
            )
            for position in positions:
                values = samples[(condition_index, position)]
                if len(values) < STEP_LATENCY_MIN_N:
                    continue
                rows.append([
                    display_block_size, position, len(values), args.trials,
                    statistics.median(values), max(values), condition_kv,
                ])
        if not rows:
            args.parser.error("단계 지연 표본이 없다")
        meta["round_order"] = round_order
        table = {
            "columns": [
                {"name": "block_size", "unit": "token"},
                {"name": "position", "unit": "token"},
                {"name": "n", "unit": "count"},
                {"name": "trials", "unit": "count"},
                {"name": "median", "unit": "s"},
                {"name": "max", "unit": "s"},
                {"name": "kv"},
            ],
            "rows": rows,
            "meta": meta,
        }
        _emit_table(args.parser, table, args.table_out)
        return 0
    def fresh_requests():
        return [
            Request(
                int(row["id"]), float(row["arrival"]), list(row["prompt_ids"]),
                int(row["output_len"]),
            )
            for row in rows
        ]

    def fresh_scheduler():
        return ContinuousScheduler(
            max_batch=max_batch, kv_budget=budget,
            kv_bytes_per_token=per_token if budget is not None else None,
            block_size=block_size, kv=args.kv, slot_tokens=slot_tokens,
            admission=admission, preempt_on_pressure=preempt_on_pressure,
        )

    def run_summary_replay(request_objects, scheduler, step_cost_ns=None):
        return replay_offline(
            model, request_objects, scheduler, step_cost_ns=step_cost_ns, kv=args.kv,
            block_size=block_size, kv_budget=budget,
            summary_contract="ch09", **slot_kwargs,
        )

    try:
        if args.step_cost_ns is None:
            result = run_summary_replay(requests, fresh_scheduler())
        else:
            # The fixed clock determines only schedule shape.  Repeat the
            # replay with fresh mutable state so real latencies never inherit
            # the virtual clock or the fixed replay's request/scheduler state.
            fixed_result = run_summary_replay(
                fresh_requests(), fresh_scheduler(), args.step_cost_ns,
            )
            real_result = run_summary_replay(fresh_requests(), fresh_scheduler())
            summary = dict(real_result["summary"])
            for key in _CH09_FIXED_CLOCK_COLUMNS:
                if key in summary and key in fixed_result["summary"]:
                    summary[key] = fixed_result["summary"][key]
            result = dict(real_result)
            result["summary"] = summary
    except (TypeError, ValueError, RuntimeError) as error:
        args.parser.error(str(error))

    for row in result["requests"]:
        print(
            f"req={row['id']} arrival={row['arrival']:.6f} start={row['start']:.6f} "
            f"first_token={row['first_token']:.6f} finish={row['finish']:.6f} "
            f"e2e={row['e2e']:.6f} ttft={row['ttft']:.6f} tokens={row['tokens']}"
        )
    summary = dict(result["summary"])
    for key in _BLOCKED_CAUSE_COLUMNS:
        summary.setdefault(key, 0)
    summary.setdefault("recomputed_tokens", 0)
    result = dict(result)
    result["summary"] = summary
    keys = _ch09_summary_keys(summary)
    if args.step_cost_ns is not None:
        meta["clock_by_column"] = {
            key: "fixed" if key in _CH09_FIXED_CLOCK_COLUMNS else "real"
            for key in keys
        }
    print("\t".join(keys))
    print("\t".join(str(summary[key]) for key in keys))
    if args.table_out is not None:
        columns = [{"name": key} for key in keys]
        rows = [[summary[key] for key in keys]]
        try:
            report.write_table(args.table_out, columns, rows, meta)
        except (OSError, ValueError) as error:
            print(f"오류: {error}", file=sys.stderr)
            return 1
    output = {key: summary[key] for key in keys}
    output["meta"] = meta
    print(json.dumps(output, ensure_ascii=False))
    return 0


def _kv_sim_table(args: argparse.Namespace) -> dict:
    if args.samples < 1:
        raise ValueError(f"--samples는 1 이상이어야 하다(받은 것: {args.samples})")
    block_sizes = args.block_size if args.block_size is not None else [4]
    if not block_sizes or any(value < 1 for value in block_sizes):
        raise ValueError(f"--block-size는 1 이상이어야 하다(받은 것: {block_sizes})")
    if len(set(block_sizes)) != len(block_sizes):
        raise ValueError("--block-size에 같은 값이 반복되면 안 된다")
    if args.scenario != "waste" and len(block_sizes) != 1:
        raise ValueError("--block-size는 waste 시나리오에서만 반복할 수 있다")

    def block_counts(pool, tables):
        shared = sum(1 for value in pool.usage().values() if value >= 2)
        independent = sum(len(item.block_ids) for item in tables)
        return shared, independent

    if args.scenario == "cow-blocks":
        from mie.kv.block_table import BlockTable
        from sim.paged_kv import create_pool, fork_sequence

        columns = [
            {"name": "samples"}, {"name": "shared_blocks"},
            {"name": "independent_blocks"}, {"name": "used_blocks"},
        ]
        rows = []
        pool_size = args.samples + 3
        block_size = block_sizes[0]
        for sample_count in range(1, args.samples + 1):
            pool = create_pool(pool_size, block_size)
            table = BlockTable(pool, block_size)
            forks = []
            try:
                table.ensure_capacity(3)
                for _ in range(sample_count):
                    forked = fork_sequence(pool, table)
                    forks.append(forked)
                    new_bid = pool.allocate()
                    forked._replace(len(forked.block_ids) - 1, new_bid)
                shared, independent = block_counts(pool, [table, *forks])
                rows.append([
                    sample_count, shared, independent, len(pool.usage()),
                ])
            finally:
                for forked in forks:
                    forked.free()
                table.free()
        return {"columns": columns, "rows": rows}

    if args.scenario == "waste":
        from sim.paged_kv import fragmentation_stats

        if args.lengths is not None and args.length is not None:
            raise ValueError("--length와 --lengths는 함께 쓸 수 없다")
        if args.lengths is not None:
            lengths = _parse_seq_list(args.lengths)
        else:
            lengths = [8 if args.length is None else args.length]
        if any(length < 0 for length in lengths):
            raise ValueError("--length와 --lengths는 0 이상의 정수 목록이어야 한다")
        prepared = []
        for length in lengths:
            maximum = length if args.max_length is None else args.max_length
            current = length if args.current_length is None else args.current_length
            if maximum < length:
                raise ValueError("--max-length는 모든 --length보다 크거나 같다")
            if not 0 <= current <= length:
                raise ValueError("--current-length는 각 길이의 0부터 길이 사이여야 한다")
            prepared.append((length, maximum, current))
        columns = [
            {"name": "samples"}, {"name": "length", "unit": "token"},
            {"name": "max_length", "unit": "token"},
            {"name": "current_length", "unit": "token"},
            {"name": "reserved", "unit": "token"},
            {"name": "internal", "unit": "token"},
            {"name": "external", "unit": "token"},
            {"name": "paged_internal", "unit": "token"},
        ]
        multiple = len(block_sizes) > 1
        if multiple:
            columns = [
                {"name": "block_size", "unit": "token"},
                *columns,
                {"name": "n", "unit": "count"},
            ]
        rows = []
        for block_size in block_sizes:
            for length, maximum, current in prepared:
                stats = fragmentation_stats(
                    [length] * args.samples, block_size,
                    max_lengths=[maximum] * args.samples,
                    current_lengths=[current] * args.samples,
                )
                row = [
                    args.samples, length, maximum, current, stats["reserved"],
                    stats["internal"], stats["external"], stats["paged_internal"],
                ]
                if multiple:
                    row = [block_size, *row, args.samples]
                rows.append(row)
        return {"columns": columns, "rows": rows}

    from mie.kv.block_table import BlockTable
    from sim.paged_kv import create_pool, fork_sequence

    block_size = block_sizes[0]
    pool = create_pool(args.samples + 3, block_size)
    table = BlockTable(pool, block_size)
    forks = []
    rows = []
    try:
        table.ensure_capacity(3)
        block_ids = table.block_ids
        shared, independent = block_counts(pool, [table])
        rows.append([
            "before", 0, ",".join(str(value) for value in block_ids),
            pool.refcount(block_ids[0]), pool.free_count, shared, independent,
        ])
        for sample in range(1, args.samples + 1):
            forked = fork_sequence(pool, table)
            forks.append(forked)
            new_bid = pool.allocate()
            forked._replace(len(forked.block_ids) - 1, new_bid)
            forked_ids = forked.block_ids
            shared, independent = block_counts(pool, [table, *forks])
            rows.append([
                "fork", sample, ",".join(str(value) for value in forked_ids),
                pool.refcount(forked_ids[0]), pool.free_count, shared, independent,
            ])
    finally:
        for forked in forks:
            forked.free()
        table.free()
    columns = [
        {"name": "event"}, {"name": "sample"}, {"name": "block_table"},
        {"name": "refcount"}, {"name": "free_blocks"},
        {"name": "shared_blocks"}, {"name": "independent_blocks"},
    ]
    return {"columns": columns, "rows": rows}


def _cmd_kv_sim(args: argparse.Namespace) -> int:
    try:
        table = _kv_sim_table(args)
        _emit_table(args.parser, table, args.table_out)
    except (OSError, TypeError, ValueError) as error:
        args.parser.error(str(error))
    return 0


def _cmd_attn_dump(args: argparse.Namespace) -> int:
    """한 레이어·한 Q 헤드의 인과 어텐션 가중치 표(행 합 1)를 토큰×토큰으로 출력한다."""
    import torch
    import torch.nn.functional as F

    from mie.generate import CPU_THREADS
    from mie.model.layers import apply_rope, rope_cos_sin
    from sim.attention_matrix import apply_causal_mask, scaled_dot_scores, softmax_rows

    torch.set_num_threads(CPU_THREADS)
    model, cfg, tokenizer = _load_engine_and_tokenizer(args.model, "fp32")
    if not 0 <= args.layer < cfg.num_hidden_layers:
        args.parser.error(f"--layer는 0부터 {cfg.num_hidden_layers - 1}까지여야 하다: {args.layer}")
    if not 0 <= args.head < cfg.num_attention_heads:
        args.parser.error(f"--head는 0부터 {cfg.num_attention_heads - 1}까지여야 하다: {args.head}")
    prompt = args.prompt if args.prompt is not None else FIXED_PROMPT
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        args.parser.error("프롬프트의 토큰이 비어 있다")
    ids = torch.tensor([prompt_ids])
    with torch.no_grad():
        x = model.embed_weight[ids]
        positions = torch.arange(ids.shape[1])
        cos, sin = rope_cos_sin(positions, cfg.head_dim, cfg.rope_theta, dtype=x.dtype)
        probs = None
        for i, block in enumerate(model.blocks):
            if i == args.layer:
                h = block.input_norm(x)
                q = F.linear(h, block.q_weight).view(1, -1, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)
                k = F.linear(h, block.k_weight).view(1, -1, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)
                # GQA: Q 헤드 h는 KV 헤드 h // (H / H_kv)를 본다(sim/attention_matrix.group_kv_heads와 같은 대응).
                kv_head = args.head // (cfg.num_attention_heads // cfg.num_key_value_heads)
                q_np = q[0, args.head].double().cpu().numpy()[None]
                k_np = k[0, kv_head].double().cpu().numpy()[None]
                # vectors/attention_matrix.json과 같은 체인을 float64로 돌린다.
                probs = softmax_rows(apply_causal_mask(scaled_dot_scores(q_np, k_np)))[0]
                break
            x = block(x, cos, sin)
    print(f"layer\t{args.layer}\thead\t{args.head}")
    for pos, row in enumerate(probs):
        print(str(pos) + "\t" + " ".join(repr(float(value)) for value in row))
    return 0


def _cmd_flops(args: argparse.Namespace) -> int:
    from types import SimpleNamespace

    from transformers import AutoConfig

    from mie.cost.flops import model_forward_flops
    from mie.models import snapshot
    from mie.report import write_table

    config = AutoConfig.from_pretrained(snapshot(args.model, config_only=True))
    # SmolLM2 config.json에는 head_dim이 없어 hidden_size / num_attention_heads 파생값을 쓴다.
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    cfg_like = SimpleNamespace(
        n_layers=config.num_hidden_layers,
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        head_dim=head_dim,
        intermediate_size=config.intermediate_size,
        vocab_size=config.vocab_size,
    )
    try:
        n_ctx_list = [int(part) for part in args.n_ctx_list.split(",")]
    except ValueError:
        args.parser.error(f"--n-ctx-list는 쉼표로 구분한 정수 목록이어야 하다: {args.n_ctx_list!r}")
    for n_ctx in n_ctx_list:
        if n_ctx < 1:
            args.parser.error(f"n_ctx는 1 이상이어야 하다: {n_ctx}")
    if args.attn_per_layer:
        # 레이어당 어텐션 FLOPs = attention 항 / 레이어 수 = 4·n_ctx·H_q·d.
        # attention 항(4·L·n_ctx·H_q·d)은 전체 레이어 합이라 레이어 수로 나눠 떨어진다.
        # ch02-attn-flops-per-layer-smollm2-135m-model 레코드 진입점(티켓 F78).
        columns = [
            {"name": "n_ctx", "unit": "token"},
            {"name": "attention_per_layer", "unit": "FLOPs"},
        ]
        rows = []
        for n_ctx in n_ctx_list:
            attention = model_forward_flops(cfg_like, n_ctx=n_ctx)["attention"]
            quotient, remainder = divmod(attention, cfg_like.n_layers)
            if remainder:
                args.parser.error(f"attention 항이 레이어 수로 나눠 떨어지지 않는다: {attention}")
            rows.append([n_ctx, quotient])
    else:
        rows = []
        for n_ctx in n_ctx_list:
            r = model_forward_flops(cfg_like, n_ctx=n_ctx)
            rows.append([n_ctx, r["2N"], r["lm_head"], r["attention"], r["total"], r["lm_head"] / r["2N"]])
        # 단위가 섞이므로(토큰·FLOPs·무차원) 열마다 unit을 적는다. 차트는 y를 명시한다.
        columns = [
            {"name": "n_ctx", "unit": "token"},
            {"name": "2N", "unit": "FLOPs"},
            {"name": "lm_head", "unit": "FLOPs"},
            {"name": "attention", "unit": "FLOPs"},
            {"name": "total", "unit": "FLOPs"},
            {"name": "lm_head_over_2N"},
        ]
    if args.table_out:
        write_table(args.table_out, columns, rows)
    else:
        print(json.dumps({"columns": columns, "rows": rows}, ensure_ascii=False))
    return 0


def _cmd_trace_make(args: argparse.Namespace) -> int:
    from bench.workload import make_ch09_burst_trace, make_trace, write_trace

    ch08_options = (args.rate, args.len_dist, args.prompt_len)
    arrival_mean_interval = getattr(args, "arrival_mean_interval", None)
    prompt_ranges = (args.prompt_len_min, args.prompt_len_max)
    output_ranges = (args.output_len_min, args.output_len_max)
    ch09_ranges = (*prompt_ranges, *output_ranges)
    ch10_options = (
        args.prompt_tokens, args.output_len, args.shared_prefix_ratio,
        args.long_prompt_ratio, args.long_prompt_len,
        args.long_shared_prefix_tokens or None,
    )
    if args.ch09_burst:
        if any(value is not None for value in (*ch08_options, *ch10_options, arrival_mean_interval)):
            args.parser.error("--ch09-burst는 기존 trace 옵션과 함께 쓸 수 없다")
        if any(value is None for value in ch09_ranges):
            args.parser.error("ch09 길이 범위 option 네 개를 함께 지정해야 한다")
        if args.n < 1:
            args.parser.error(f"--n은 1 이상이어야 하다: {args.n}")
        if not 0 <= args.seed <= 0xFFFFFFFF:
            args.parser.error(f"--seed는 0~2^32-1이어야 하다: {args.seed}")
        try:
            trace = make_ch09_burst_trace(
                seed=args.seed, n=args.n, vocab_limit=args.vocab_limit,
                prompt_len_min=args.prompt_len_min, prompt_len_max=args.prompt_len_max,
                output_len_min=args.output_len_min, output_len_max=args.output_len_max,
            )
            write_trace(trace, args.out)
        except (OSError, TypeError, ValueError) as error:
            args.parser.error(str(error))
        lengths = [row["output_len"] for row in trace["rows"]]
        print(f"trace: {args.out}")
        print(f"requests: {len(lengths)}")
        print(f"mean_output_len: {sum(lengths) / len(lengths):.3f}")
        return 0
    if any(value is not None for value in prompt_ranges):
        args.parser.error("--prompt-len-min·--prompt-len-max는 --ch09-burst와 함께 써야 한다")
    if any(value is not None for value in output_ranges):
        if (args.output_len_min is None) != (args.output_len_max is None):
            args.parser.error("--output-len-min과 --output-len-max를 함께 지정해야 한다")
        if args.output_len_min < 1 or args.output_len_max < 1:
            args.parser.error("출력 길이 범위는 1 이상이어야 한다")
        if args.output_len_min > args.output_len_max:
            args.parser.error(
                f"--output-len-min은 --output-len-max보다 클 수 없다: "
                f"{args.output_len_min} > {args.output_len_max}"
            )
        if any(value is not None for value in ch08_options):
            args.parser.error("--output-len-min·--output-len-max는 ch10 트레이스에만 사용할 수 있다")
        if args.output_len is not None:
            args.parser.error("--output-len과 출력 길이 범위 옵션은 함께 쓸 수 없다")
    if arrival_mean_interval is not None and any(value is not None for value in ch08_options):
        args.parser.error("--arrival-mean-interval은 ch10 트레이스에만 사용할 수 있다")
    if any(value is not None for value in ch08_options):
        rate = 2.0 if args.rate is None else args.rate
        len_dist = "lognormal" if args.len_dist is None else args.len_dist
        prompt_len = 8 if args.prompt_len is None else args.prompt_len
        if rate <= 0:
            args.parser.error(f"--rate는 양수여야 하다: {rate}")
        if args.n < 1:
            args.parser.error(f"--n은 1 이상이어야 하다: {args.n}")
        if prompt_len < 1:
            args.parser.error(f"--prompt-len은 1 이상이어야 하다: {prompt_len}")
        if not 0 <= args.seed <= 0xFFFFFFFF:
            args.parser.error(f"--seed는 0~2^32-1이어야 하다: {args.seed}")
        try:
            trace = make_trace(args.seed, rate, len_dist, n=args.n, prompt_len=prompt_len)
            write_trace(args.out, trace)
        except (OSError, TypeError, ValueError) as error:
            args.parser.error(str(error))
        lengths = [row["output_len"] for row in trace["requests"]]
        print(f"trace: {args.out}")
        print(f"requests: {len(lengths)}")
        print(f"mean_output_len: {sum(lengths) / len(lengths):.3f}")
        return 0

    args.prompt_tokens = 128 if args.prompt_tokens is None else args.prompt_tokens
    args.output_len = 32 if args.output_len is None else args.output_len
    args.shared_prefix_ratio = 0.0 if args.shared_prefix_ratio is None else args.shared_prefix_ratio
    args.long_prompt_ratio = 0.0 if args.long_prompt_ratio is None else args.long_prompt_ratio
    args.long_prompt_len = 2048 if args.long_prompt_len is None else args.long_prompt_len
    args.long_shared_prefix_tokens = (
        0 if args.long_shared_prefix_tokens is None else args.long_shared_prefix_tokens
    )
    if not 0.0 <= args.shared_prefix_ratio <= 1.0:
        args.parser.error(f"--shared-prefix-ratio는 0~1 사이여야 하다: {args.shared_prefix_ratio}")
    if not 0.0 <= args.long_prompt_ratio <= 1.0:
        args.parser.error(f"--long-prompt-ratio는 0~1 사이여야 하다: {args.long_prompt_ratio}")
    if args.shared_prefix_ratio + args.long_prompt_ratio > 1.0 + 1e-12:
        args.parser.error("--shared-prefix-ratio와 --long-prompt-ratio의 합은 1을 넘을 수 없다")
    if args.n < 1:
        args.parser.error(f"--n은 1 이상이어야 하다: {args.n}")
    if args.prompt_tokens < 1:
        args.parser.error(f"--prompt-tokens는 1 이상이어야 하다: {args.prompt_tokens}")
    if args.output_len < 1:
        args.parser.error(f"--output-len은 1 이상이어야 하다: {args.output_len}")
    if args.long_prompt_len < 1:
        args.parser.error(f"--long-prompt-len은 1 이상이어야 하다: {args.long_prompt_len}")
    if args.long_shared_prefix_tokens < 0:
        args.parser.error(
            f"--long-shared-prefix-tokens는 0 이상이어야 하다: {args.long_shared_prefix_tokens}"
        )
    if args.long_shared_prefix_tokens > args.long_prompt_len:
        args.parser.error(
            "--long-shared-prefix-tokens는 --long-prompt-len을 넘을 수 없다: "
            f"{args.long_shared_prefix_tokens} > {args.long_prompt_len}"
        )
    if args.vocab_limit < 1:
        args.parser.error(f"--vocab-limit은 1 이상이어야 하다: {args.vocab_limit}")
    if not 0 <= args.seed <= 0xFFFFFFFF:
        args.parser.error(f"--seed는 0~2^32-1이어야 하다: {args.seed}")

    trace = make_trace(seed=args.seed, n=args.n, prompt_tokens=args.prompt_tokens,
                       output_len=args.output_len,
                       shared_prefix_ratio=args.shared_prefix_ratio,
                       long_prompt_ratio=args.long_prompt_ratio,
                       long_prompt_len=args.long_prompt_len,
                       long_shared_prefix_tokens=args.long_shared_prefix_tokens,
                       vocab_limit=args.vocab_limit,
                       arrival_mean_interval=arrival_mean_interval,
                       output_len_min=args.output_len_min,
                       output_len_max=args.output_len_max)
    try:
        write_trace(trace, args.out)
    except OSError as exc:
        args.parser.error(f"--out {args.out}에 쓸 수 없다: {exc}")

    header = trace["header"]
    shared_len = int(header["shared_prefix_ratio"] * header["prompt_tokens"])
    longs = [r for r in trace["rows"] if r["long"]]
    print(f"트레이스: {args.out}")
    if args.output_len_min is not None:
        print(f"요청 {len(trace['rows'])}개, 프롬프트 {header['prompt_tokens']}토큰, "
              f"출력 {args.output_len_min}~{args.output_len_max}토큰"
              f"(평균 {header['output_len']}), 시드 {header['seed']}")
    else:
        print(f"요청 {len(trace['rows'])}개, 프롬프트 {header['prompt_tokens']}토큰, "
              f"출력 {header['output_len']}토큰, 시드 {header['seed']}")
    if shared_len:
        print(f"공통 앞부분: 비율 {header['shared_prefix_ratio']}, 앞 {shared_len}토큰")
    if longs:
        print(f"긴 프롬프트: {len(longs)}개, 길이 {len(longs[0]['prompt_ids'])}토큰")
    return 0


def _cmd_trace_summarize(args: argparse.Namespace) -> int:
    from bench.ch08_metrics import trace_summary
    from bench.workload import load_trace

    try:
        document = load_trace(args.trace)
        rows = document.get("requests", document.get("rows"))
        if rows is None:
            raise ValueError("트레이스에 requests 또는 rows가 없다")
        summary = trace_summary(rows)
    except (OSError, TypeError, ValueError, KeyError) as error:
        args.parser.error(str(error))
    names = (
        "request_count", "last_arrival", "mean_arrival_interval",
        "mean_output_len", "median_output_len", "p95_output_len", "max_output_len",
        "longest_request_id", "longest_request_arrival",
        "longest_request_arrival_ordinal",
    )
    units = {
        "request_count": "count",
        "last_arrival": "s",
        "mean_arrival_interval": "s",
        "mean_output_len": "token",
        "median_output_len": "token",
        "p95_output_len": "token",
        "max_output_len": "token",
        "longest_request_arrival": "s",
        "longest_request_arrival_ordinal": "count",
    }
    table = {
        "columns": [
            {"name": name, **({"unit": units[name]} if name in units else {})}
            for name in names
        ],
        "rows": [[summary[name] for name in names]],
    }
    if args.table_out:
        try:
            report.write_table(args.table_out, table["columns"], table["rows"])
        except (OSError, ValueError) as error:
            args.parser.error(str(error))
    print(json.dumps(table, ensure_ascii=False))
    return 0


def _cmd_serve_ch08(args: argparse.Namespace) -> int:
    with pinned_threads(args.threads):
        return _cmd_serve_ch08_impl(args)


def _cmd_serve_ch08_impl(args: argparse.Namespace) -> int:
    import torch

    from bench.workload import load_trace
    from mie.engine.offline import replay_offline
    from mie.engine.request import Request
    from mie.engine.scheduler import ContinuousScheduler, StaticScheduler

    if getattr(args, "slot_tokens", None) is not None:
        args.parser.error("--slot-tokens는 ch09에서만 사용할 수 있다")

    if args.dtype is None:
        args.dtype = "fp32"
    if args.device is None:
        args.device = "cpu"
    if not args.offline:
        args.parser.error("지금은 --offline만 지원한다")
    if args.trace is None:
        args.parser.error("--offline에는 --trace가 필요하다")
    max_batch = 8 if args.max_batch is None else args.max_batch
    if max_batch < 1:
        args.parser.error(f"--max-batch는 1 이상이어야 하다(받은 것: {max_batch})")
    if args.table_out is not None:
        try:
            report.table_path(args.table_out)
        except ValueError as error:
            print(f"오류: {error}", file=sys.stderr)
            return 1
    try:
        document = load_trace(args.trace)
        rows = document.get("requests", document.get("rows"))
        if rows is None:
            raise ValueError("트레이스에 requests 또는 rows가 없다")
        requests = [
            Request(
                int(row["id"]), float(row["arrival"]), list(row["prompt_ids"]),
                int(row["output_len"]),
            )
            for row in rows
        ]
    except (OSError, TypeError, ValueError) as error:
        args.parser.error(f"트레이스를 읽을 수 없다: {error}")
    if args.device == "cuda" and not torch.cuda.is_available():
        print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)",
              file=sys.stderr)
        return 1
    try:
        model, _cfg, _tokenizer = _load_engine_and_tokenizer(
            args.model, args.dtype, args.device
        )
    except Exception as error:
        args.parser.error(f"모델을 읽을 수 없다: {error}")
    meta = thread_metadata(args.threads)
    scheduler_cls = StaticScheduler if args.scheduler == "static" else ContinuousScheduler
    scheduler = scheduler_cls(max_batch)
    try:
        result = replay_offline(model, requests, scheduler)
    except (TypeError, ValueError, RuntimeError) as error:
        args.parser.error(str(error))

    for row in result["requests"]:
        print(
            f"req={row['id']} arrival={row['arrival']:.6f} start={row['start']:.6f} "
            f"first_token={row['first_token']:.6f} finish={row['finish']:.6f} "
            f"e2e={row['e2e']:.6f} ttft={row['ttft']:.6f} tokens={row['tokens']}"
        )
    summary = result["summary"]
    keys = (
        "n", "time_s", "throughput_req_s", "p50_e2e_s", "p95_e2e_s",
        "p95_ttft_s", "utilization", "iterations",
    )
    print("\t".join(keys))
    print("\t".join(str(summary[key]) for key in keys))
    if args.table_out is not None:
        columns = [{"name": "scheduler"}] + [
            {"name": key} for key in
            ("time_s", "throughput_req_s", "p50_e2e_s", "p95_e2e_s", "p95_ttft_s", "utilization")
        ]
        rows = [[args.scheduler] + [
            summary[key] for key in
            ("time_s", "throughput_req_s", "p50_e2e_s", "p95_e2e_s", "p95_ttft_s", "utilization")
        ]]
        try:
            report.write_table(args.table_out, columns, rows, meta)
        except (OSError, ValueError) as error:
            print(f"오류: {error}", file=sys.stderr)
            return 1
    output = {
        key: value for key, value in summary.items()
        if key not in _BLOCKED_CAUSE_COLUMNS
    }
    output["meta"] = meta
    print(json.dumps(output, ensure_ascii=False))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    if args.offline == args.http:
        args.parser.error("serve는 --offline 또는 --http 중 하나만 사용해야 합니다.")
    if args.offline and not getattr(args, "max_batch_explicit", False):
        # HTTP의 기본값 1은 offline 기존 기본값(8)의 선택 분기를 바꾸지 않는다.
        args.max_batch = None
    if args.offline and getattr(args, "num_blocks", None) is not None:
        args.parser.error("--num-blocks는 HTTP 배치 서빙에서만 쓸 수 있다")
    if not args.offline and args.max_batch < 2 and (
        getattr(args, "admission", None) is not None
        or getattr(args, "preempt_on_pressure", False)
    ):
        args.parser.error("--admission과 --preempt-on-pressure는 ch09 offline에서만 쓸 수 있다")

    kv_values = _ch09_option_values(args.kv)
    budget_values = _ch09_option_values(args.kv_budget)
    block_values = _ch09_option_values(args.block_size)
    repeated_axes = []
    paired_step_latency = args.step_latency and len(kv_values) > 1
    if len(kv_values) > 1 and not paired_step_latency:
        repeated_axes.append("kv")
    if len(budget_values) > 1:
        repeated_axes.append("kv-budget")
    if len(block_values) > 1 and not args.step_latency:
        repeated_axes.append("block-size")
    if args.step_latency and len(budget_values) > 1:
        args.parser.error("--step-latency는 단일 --kv-budget과 함께 써야 한다")
    if paired_step_latency and (
        len(kv_values) != 2 or set(kv_values) != {"contiguous", "paged"}
    ):
        args.parser.error("단계 지연의 반복 --kv는 contiguous와 paged를 한 번씩 써야 한다")
    if len(repeated_axes) > 1:
        args.parser.error("여러 반복 축을 함께 쓸 수 없다. Cartesian product를 만들지 않는다")
    if not args.offline and (
        len(kv_values) > 1 or len(budget_values) > 1 or len(block_values) > 1
    ):
        args.parser.error("반복 --kv·--block-size·--kv-budget은 offline ch09에서만 쓸 수 있다")

    # 기존 ch08·ch10·HTTP 호출은 argparse의 append 목록을 단수 값으로 되돌린다.
    if len(kv_values) <= 1:
        args.kv = kv_values[0] if kv_values else None
    if len(budget_values) <= 1:
        args.kv_budget = budget_values[0] if budget_values else None

    ch09_requested = (
        bool(budget_values) or args.step_latency or bool(block_values)
        or len(kv_values) > 1
        or getattr(args, "slot_tokens", None) is not None
        or args.step_cost_ns is not None
        or args.schedule_step_ms is not None
        or getattr(args, "admission", None) is not None
        or getattr(args, "preempt_on_pressure", False)
    )
    replay_max_batch = getattr(args, "replay_max_batch", None)
    if replay_max_batch is not None:
        if not args.offline:
            args.parser.error("--replay-max-batch는 ch10 offline에서만 쓸 수 있다")
        if type(replay_max_batch) is not int or replay_max_batch < 1:
            args.parser.error(
                f"--replay-max-batch는 1 이상의 정수이어야 한다: {replay_max_batch}"
            )
        if args.scheduler is not None or args.max_batch is not None or ch09_requested:
            args.parser.error(
                "--replay-max-batch는 --scheduler·--max-batch·ch09 전용 인자와 "
                "함께 쓸 수 없다"
            )
    if args.step_cost_ns is not None:
        if not args.offline or args.scheduler is not None:
            args.parser.error("--step-cost-ns는 ch09 offline 요약 replay에서만 쓸 수 있다")
        if args.step_latency:
            args.parser.error("--step-cost-ns는 --step-latency와 함께 쓸 수 없다")
        if not budget_values and not block_values:
            args.parser.error("--step-cost-ns는 ch09 KV 예산 또는 블록 크기와 함께 써야 한다")
        if args.step_cost_ns <= 0:
            args.parser.error("--step-cost-ns는 1 이상이어야 한다")
    if args.schedule_step_ms is not None:
        if not args.offline or not args.step_latency or args.scheduler is not None:
            args.parser.error("--schedule-step-ms는 ch09 --step-latency에서만 쓸 수 있다")
        if args.step_cost_ns is not None:
            args.parser.error("--step-cost-ns와 --schedule-step-ms는 함께 쓸 수 없다")
        if args.schedule_step_ms <= 0:
            args.parser.error("--schedule-step-ms는 1 이상이어야 한다")
    if args.offline:
        # HTTP는 플래그를 명시하지 않은 기본 ch16 경로를 유지하고, offline만 기존 paged 기본값을 복원한다.
        if args.kv is None:
            args.kv = "paged"
        # ch09 전용 인자와 max-batch를 함께 쓰면 ch09로 간다. 단독 scheduler·
        # max-batch는 기존 ch08 경로를 유지하고 ch10 기본 경로도 그대로 둔다.
        if ch09_requested:
            if args.scheduler is not None:
                args.parser.error(
                    "ch09 전용 인자(--kv-budget, --block-size, --slot-tokens, "
                    "--admission, --preempt-on-pressure, --step-latency)는 "
                    "--scheduler와 함께 쓸 수 없다"
                )
            return _cmd_serve_ch09(args)
        if args.scheduler is not None or args.max_batch is not None:
            return _cmd_serve_ch08(args)
        return _cmd_serve_offline(args)
    return _cmd_serve_http(args)


def _cmd_serve_offline(args: argparse.Namespace) -> int:
    if args.trace is None:
        args.parser.error("--offline에는 --trace가 필요하다")
    if args.dtype is None:
        # HTTP와 offline이 같은 인자를 쓰므로 offline 기본값(fp32)을 복원한다.
        args.dtype = "fp32"
    if args.device is None:
        args.device = "cpu"

    import torch

    from bench.workload import load_trace
    from mie.engine.paged_serve import (DEFAULT_BLOCK_SIZE, percentile,
                                        serve_offline)
    if args.device == "cuda" and not torch.cuda.is_available():
        # 조용히 CPU에서 잰 값이 GPU 레코드가 되지 않게 한다: CPU로 바꾸지 않고 끝낸다.
        print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)",
              file=sys.stderr)
        return 1
    if not args.offline:
        args.parser.error("ch10 라벨은 오프라인 재생(--offline)만 지원한다(HTTP 서빙은 ch12)")
    if args.kv == "contiguous":
        args.parser.error("--kv contiguous는 ch09(연속 할당 서빙) 구현이 필요해서 ch10 라벨에 없다")
    if args.chunked_prefill and args.token_budget is None:
        args.parser.error("--chunked-prefill에는 --token-budget이 필요하다")
    if not args.chunked_prefill and args.token_budget is not None:
        args.parser.error("--token-budget은 --chunked-prefill과 함께만 쓴다")
    if args.token_budget is not None and args.token_budget < 1:
        args.parser.error(f"--token-budget은 1 이상이어야 하다: {args.token_budget}")

    path = Path(args.trace)
    if not path.is_file():
        args.parser.error(f"--trace 파일을 찾을 수 없다: {args.trace}")
    try:
        trace = load_trace(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        args.parser.error(f"--trace를 트레이스로 읽을 수 없다: {exc}")

    with pinned_threads(args.threads):
        torch_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
        model, cfg, _tokenizer = _load_engine_and_tokenizer(
            args.model, args.dtype, device=args.device)

        replay_max_batch = getattr(args, "replay_max_batch", None)
        serve_kwargs = dict(
            prefix_cache=args.prefix_cache,
            chunked_prefill=args.chunked_prefill,
            token_budget=args.token_budget,
            round_robin=True,
            dtype=torch_dtype, device=args.device,
        )
        if replay_max_batch is not None:
            serve_kwargs["max_batch"] = replay_max_batch
        results = serve_offline(model, cfg, trace, **serve_kwargs)
        meta = thread_metadata(args.threads)

    for r in results:
        tag = "긴 프롬프트" if r.long else "요청"
        print(f"{tag} {r.id}: 적중 블록 {r.hit_blocks}개, TTFT {r.ttft_s:.3f}s, "
              f"출력 {len(r.output_ids)}토큰")
    ttfts = [r.ttft_s for r in results]
    hit_blocks = sum(r.hit_blocks for r in results)
    prompt_tokens = sum(r.prompt_len for r in results)
    hit_rate = hit_blocks * DEFAULT_BLOCK_SIZE / prompt_tokens
    print(f"요약: 요청 {len(results)}개, 적중률 {hit_rate:.3f} "
          f"(적중 블록 {hit_blocks}개), TTFT p50 {percentile(ttfts, 50):.3f}s, "
          f"p95 {percentile(ttfts, 95):.3f}s")
    longs = [r for r in results if r.long]
    if longs:
        long_ttft = [r.ttft_s for r in longs]
        other_itl = [x for r in results if not r.long for x in r.itl_s]
        print(f"요약: 긴 프롬프트 {len(longs)}개 TTFT p50 "
              f"{percentile(long_ttft, 50):.3f}s, p95 {percentile(long_ttft, 95):.3f}s")
        if other_itl:
            print(f"요약: 다른 요청 p95 ITL {percentile(other_itl, 95):.3f}s")
    print(json.dumps({"meta": meta}, ensure_ascii=False))
    return 0


def _parse_csv(text: str, option: str) -> list[str]:
    parts = [part.strip() for part in text.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError(f"{option}는 쉼표로 끊은 비어 있지 않은 목록이어야 한다")
    return parts


def _parse_positive_seq_list(text: str) -> list[int]:
    try:
        seqs = [int(part) for part in _parse_csv(text, "--seq")]
    except ValueError as error:
        raise ValueError(f"--seq는 1 이상의 정수 목록이어야 한다: {text!r}") from error
    if any(seq < 1 for seq in seqs):
        raise ValueError(f"--seq는 1 이상의 정수 목록이어야 한다: {text!r}")
    return seqs


def _cmd_attn_check(args: argparse.Namespace) -> int:
    if args.seq < 1:
        args.parser.error(f"--seq는 1 이상이어야 하다(받은 것: {args.seq})")
    if args.block < 1:
        args.parser.error(f"--block은 1 이상이어야 하다(받은 것: {args.block})")
    import torch

    from mie.kernels.attention_tiled import online_softmax_attention
    from mie.model.attention import attention_naive

    generator = torch.Generator(device="cpu").manual_seed(20261219)
    q = torch.randn((1, 2, args.seq, 4), generator=generator)
    k = torch.randn((1, 1, args.seq, 4), generator=generator)
    v = torch.randn((1, 1, args.seq, 4), generator=generator)
    with torch.no_grad():
        expected = attention_naive(q, k, v, causal=args.causal)
        actual = online_softmax_attention(q, k, v, args.block, causal=args.causal)
        max_abs = float((expected - actual).abs().max().item())
    passed = max_abs <= 2e-5
    if args.json:
        print(json.dumps({
            "value": max_abs,
            "unit": "output",
            "passed": passed,
            "params": {"seq": args.seq, "block": args.block, "causal": args.causal},
        }, ensure_ascii=False))
    else:
        print(f"max_abs_error={max_abs:.6g} passed={str(passed).lower()}")
    return 0 if passed else 1


def _cmd_attn_trace(args: argparse.Namespace) -> int:
    if args.seq < 1:
        args.parser.error(f"--seq는 1 이상이어야 하다(받은 것: {args.seq})")
    if args.block < 1:
        args.parser.error(f"--block은 1 이상이어야 하다(받은 것: {args.block})")
    from sim.online_softmax import trace_online_softmax

    # CLI 입력이 없는 고정된 점수열을 simulator의 같은 함수로 지나가게 한다.
    scores = [float(index) for index in range(args.seq)]
    trace = trace_online_softmax(scores, args.block)
    columns = [{"name": "block"}, {"name": "m"}, {"name": "ell"}]
    rows = [[item["block"], item["m"], item["ell"]] for item in trace]
    _emit_table(args.parser, {"columns": columns, "rows": rows}, args.table_out)
    return 0


def _cmd_bench_attn_memory(args: argparse.Namespace) -> int:
    from bench.run_ch06_memory import attention_memory_table

    try:
        seqs = _parse_positive_seq_list(args.seq)
        impls = _parse_csv(args.impl, "--impl")
        if any(impl not in ("naive", "tiled") for impl in impls):
            raise ValueError(f"--impl은 naive,tiled 목록이어야 한다: {args.impl!r}")
        if args.block < 1:
            raise ValueError(f"--block은 1 이상이어야 한다: {args.block}")
        min_warmup_s = _min_warmup_seconds(args.parser, args.min_warmup_seconds, False)
        table = trials.run_trials(
            args.parser, args.trials,
            lambda: attention_memory_table(
                seqs, impls, block=args.block, threads=args.threads,
                min_warmup_s=min_warmup_s,
            ),
        )
    except (TypeError, ValueError) as error:
        args.parser.error(str(error))
    _emit_table(args.parser, table, args.table_out)
    return 0


def _cmd_cost_attn_io(args: argparse.Namespace) -> int:
    from mie.cost.attention_io import attention_io_table

    try:
        table = attention_io_table(args.seq, args.dim, args.sram)
    except (TypeError, ValueError) as error:
        args.parser.error(str(error))
    if args.table_out:
        _emit_table(args.parser, table, args.table_out)
    else:
        print(json.dumps(table, ensure_ascii=False))
    return 0


class _StoreMaxBatch(argparse.Action):
    """HTTP 기본값을 1로 두면서 offline의 명시적 option 여부를 기억한다."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.max_batch_explicit = True


def build_parser() -> argparse.ArgumentParser:
    # F81 C3: 모든 파서에서 접두 축약을 끈다. 옵션 이름이 다른 옵션의 접두가 되어도
    # 축약으로 통과하면 안 된다(README·CI·시험의 옵션 이름이 그대로 실행되게 한다).
    parser = argparse.ArgumentParser(prog="mie", allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("env", help="실험 환경 정보를 JSON으로 출력한다", allow_abbrev=False)
    p.set_defaults(func=_cmd_env, parser=p)

    p = sub.add_parser("llc-size", help="LLC 바이트 수를 JSON value로 출력한다", allow_abbrev=False)
    p.add_argument("--table-out", default=None,
                   help="LLC 인스턴스 전체 표(level, type, id, size, shared_cpu_list)를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    p.set_defaults(func=_cmd_llc_size, parser=p)

    p = sub.add_parser("kv-bytes", help="KV 캐시 바이트 수를 정수로 출력한다", allow_abbrev=False)
    p.add_argument("--config", type=Path, default=None, help="모델 config.json(또는 그 디렉터리)을 읽어 쓴다")
    p.add_argument("--model", default=None,
                   help="models.toml 키 또는 repo 이름. 고정 revision에서 config와 index만 받는다(가중치는 받지 않는다)")
    for flag in ("--layers", "--kv-heads", "--head-dim", "--seq", "--batch"):
        p.add_argument(flag, type=int, required=False)
    p.add_argument("--seq-list", default=None, help="쉼표로 끊은 seq 목록. 길이에 따라 표를 출력한다")
    p.add_argument("--mha-ratio", action="store_true",
                   help="KV 헤드를 Q 헤드 수로 바꾼 값의 비(H/H_kv)를 출력한다. --config 또는 --model이 필요하다")
    p.add_argument("--budget-gib", type=float, default=None,
                   help="가중치를 뺀 예산(GiB, 2^30바이트)으로 들어가는 최대 문맥 토큰 수. --config 또는 --model이 필요하다")
    p.add_argument("--head-dim-check", action="store_true",
                   help="명시 head_dim과 파생 head_dim의 토큰당 바이트를 두 행으로 출력한다. --config 또는 --model이 필요하다")
    p.add_argument("--dtype", default=None, choices=list(DTYPE_BYTES),
                   help="값을 세는 모드(--seq, --seq-list, --budget-gib, --head-dim-check)에서 필요하다. --mha-ratio는 dtype을 쓰지 않는다")
    p.add_argument("--kv-group-size", type=int, default=32,
                   help="KV int8 K 묶음의 토큰 수(기본값: 32)")
    p.add_argument("--compute-dtype", choices=["fp32", "bf16", "fp16"], default="fp32",
                   help="KV int8 K 잔여 버퍼의 compute dtype(기본값: fp32)")
    p.add_argument("--table-out", default=None,
                   help="--seq-list·--head-dim-check 표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    p.add_argument("--json", action="store_true", help="마지막 줄에 JSON 한 줄로 출력한다")
    p.set_defaults(func=_cmd_kv_bytes, parser=p)

    p = sub.add_parser("bench", help="ch03 측정을 돌린다(bandwidth, gemm, warmup)", allow_abbrev=False)
    bench_sub = p.add_subparsers(dest="bench_command", required=True)

    p = bench_sub.add_parser("bandwidth", help="복사 대역폭을 측정한다", allow_abbrev=False)
    p.add_argument("--size", type=int, default=COPY_BYTES_DEFAULT, help="복사 크기(바이트)")
    p.add_argument("--warmup", type=int, default=3, help="측정 전에 버리는 호출 수")
    p.add_argument("--repeat", type=int, default=30, help="측정 반복 수")
    p.add_argument("--min-warmup-seconds", type=float, default=1.0,
                   help="행마다 최소 워밍업 시간(초, 기본값: 1.0; quick에서는 0.05)")
    p.add_argument("--quick", action="store_true", help="작은 크기와 적은 반복으로 돌린다(CI용)")
    p.add_argument("--table-out", help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    p.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                   help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    trials.add_argument(p)
    p.set_defaults(func=_cmd_bench_bandwidth, parser=p)

    p = bench_sub.add_parser("gemm", help="GEMM 성능을 측정한다", allow_abbrev=False)
    p.add_argument("--sweep", action="store_true",
                   help="여러 크기로 훑는다(없으면 그 모드의 가장 큰 변 한 개)")
    p.add_argument("--size-mode", choices=["llc", "rotate", "resident"], default="llc",
                   help="크기 정하기 방식")
    p.add_argument("--m", type=int, default=None,
                   help="GEMM의 행 수 M. 기본값은 정사각(M=K=N). 1이면 GEMV"
                        "(ch03-gemv-resident-cpu는 --m 1 --size-mode resident)")
    p.add_argument("--m-sweep", action="store_true",
                   help="K·N을 고정하고 M만 바꿔 훑는다(M=1 포함). --size-mode resident는 가중치가 LLC에 들어가는 조건, llc는 들어가지 않는 조건")
    p.add_argument("--gemv-compare", action="store_true",
                   help="같은 모양의 resident·rotate GEMV 대조와 호출 부담(call-only) 행을 낸다")
    p.add_argument("--warmup", type=int, default=3, help="측정 전에 버리는 호출 수")
    p.add_argument("--repeat", type=int, default=30, help="측정 반복 수")
    p.add_argument("--min-warmup-seconds", type=float, default=1.0,
                   help="행마다 최소 워밍업 시간(초, 기본값: 1.0; quick에서는 0.05)")
    p.add_argument("--quick", action="store_true", help="작은 변과 적은 반복으로 돌린다(CI용)")
    p.add_argument("--table-out", help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    p.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                   help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    trials.add_argument(p)
    p.set_defaults(func=_cmd_bench_gemm, parser=p)

    p = bench_sub.add_parser("warmup", help="반복별 지연으로 워밍업 효과를 본다", allow_abbrev=False)
    p.add_argument("--repeat", type=int, default=30, help="측정 반복 수(행 수)")
    p.add_argument("--quick", action="store_true", help="반복을 줄인다(CI용)")
    p.add_argument("--by-time", action="store_true",
                   help="시간 조건별 워밍업을 각 행 30회 측정한다(quick·repeat 보정 적용 안 함)")
    p.add_argument("--table-out", help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    p.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                   help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    trials.add_argument(p)
    p.set_defaults(func=_cmd_bench_warmup, parser=p)

    p = bench_sub.add_parser("roofline", help="Roofline 모델: 능선점(π/β)과 M=1 연산 강도", allow_abbrev=False)
    p.add_argument("--peak-gflops", type=float, default=None,
                   help="최대 성능 π(GFLOP/s). ch03-gemm-peak-cpu 레코드 값을 쓴다")
    p.add_argument("--bandwidth-gbps", type=float, default=None,
                   help="복사 대역폭 β(GB/s). ch03-copy-bw-cpu 레코드의 traffic GB/s 열 값(STREAM copy 기준, 읽기+쓰기)을 쓴다")
    p.add_argument("--intensity", action="store_true",
                   help="dtype별 M=1 연산 강도 표(2/b)를 낸다")
    p.add_argument("--table-out", default=None,
                   help="--intensity 표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    p.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                   help="명령 일관성을 위한 스레드 수(Computed roofline은 메타를 만들지 않는다)")
    p.set_defaults(func=_cmd_bench_roofline, parser=p)

    p = bench_sub.add_parser("phases", help="prefill·decode 단계 지표를 스윕한다", allow_abbrev=False)
    p.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    p.add_argument("--prompt-lens", default="128", help="쉼표로 끊은 양의 프롬프트 길이")
    p.add_argument("--batch", default="1", help="쉼표로 끊은 양의 배치 크기")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--repeat", type=int, default=3, help="측정 반복 수(1도 허용)")
    p.add_argument("--warmup", type=int, default=3, help="측정하지 않고 부를 워밍업 수")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--table-out", default=None, help="표를 $EVIDENCE_TABLE_DIR에 쓴다")
    p.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                   help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    trials.add_argument(p)
    p.set_defaults(func=_cmd_bench_phases, parser=p)

    p = sub.add_parser("cost", help="모델 단계 비용을 계산한다", allow_abbrev=False)
    cost_sub = p.add_subparsers(dest="cost_command", required=True)
    p = cost_sub.add_parser("phases", help="prefill·decode 한 단계의 비용을 계산한다", allow_abbrev=False)
    p.add_argument("--model", default=None, help="models.toml 키 또는 repo 이름(가중치는 받지 않는다)")
    p.add_argument("--config", type=Path, default=None, help="모델 config.json 또는 그 디렉터리")
    p.add_argument("--prompt-len", type=int, default=128)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--dtype", choices=list(DTYPE_BYTES), default="bf16")
    p.add_argument("--lm-head", choices=["all", "last"], default="all",
                   help="prefill에서 모든 위치 또는 마지막 위치의 LM head를 센다")
    p.add_argument("--table-out", default=None, help="표를 $EVIDENCE_TABLE_DIR에 쓴다")
    p.set_defaults(func=_cmd_cost_phases, parser=p)

    p = bench_sub.add_parser("memory", help="적재·prefill·decode 단계별 메모리와 계획값 비교 표를 낸다", allow_abbrev=False)
    p.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    p.add_argument("--seq", type=int, default=1024, help="prefill 입력 토큰 수(1 이상)")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                   help="모델·캐시·입력 텐서의 장치. cuda인데 CUDA를 못 쓰면 모델을 읽기 전에 "
                        "이유 한 줄과 0이 아닌 종료 코드로 끝낸다(CPU로 바꾸지 않는다)")
    p.add_argument("--table-out", default=None, help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    p.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                   help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    p.set_defaults(func=_cmd_bench_memory, parser=p)

    p = bench_sub.add_parser("structured", help="제약 유무별 TPOT 표(ch14 구조화 출력)", allow_abbrev=False)
    p.add_argument("--trace", required=True, type=Path,
                   help="요청 트레이스 JSONL(ch08 형식: 첫 줄 헤더, 그 뒤 요청 행)")
    p.add_argument("--regex", default="[0-9]+",
                   help="제약 정규식(기본 [0-9]+)")
    p.add_argument("--limit", type=int, default=4,
                   help="트레이스 중 몇 개 요청을 쓸지(기본 4)")
    p.add_argument("--max-new-tokens", type=int, default=32,
                   help="요청당 생성 토큰 수(기본 32). eos로 멈추지 않는다")
    p.add_argument("--rounds", type=int, default=3,
                   help="내부 회차 수(기본 3). 회차마다 제약 유무 순서를 바꾸고 "
                        "같은 토큰열을 재생하며, 표에 회차 중앙값·최솟값·최댓값을 낸다")
    p.add_argument("--table-out", default=None,
                   help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    p.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                   help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    trials.add_argument(p)
    p.set_defaults(func=_cmd_bench_structured, parser=p)

    p = bench_sub.add_parser("ablation", help="ch12 누적·제거 기여도 실험을 돌린다", allow_abbrev=False)
    p.add_argument("--trace", required=True, type=Path,
                   help="요청 트레이스 JSONL(bench/traces/*.jsonl)")
    p.add_argument("--steps", default=",".join(STEP_NAMES),
                   help="누적 순서를 앞에서부터 고른다")
    p.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                   help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    p.add_argument("--limit", type=int, default=None,
                   help="트레이스 중 몇 개 요청을 쓸지(기본값: 전체)")
    p.add_argument("--max-batch", type=int, default=8)
    p.add_argument("--token-budget", type=int, default=128)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--num-blocks", type=int, default=None)
    p.add_argument("--table-out", default=None,
                   help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    trials.add_argument(p)
    p.set_defaults(func=_cmd_bench_ablation, parser=p)

    p = sub.add_parser("tokenize", help="텍스트의 토큰 수와 id 목록을 출력한다", allow_abbrev=False)
    p.add_argument("--text", required=True)
    p.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    p.add_argument("--show-ids", action="store_true", help="토큰마다 id와 문자열을 더 출력한다")
    p.set_defaults(func=_cmd_tokenize, parser=p)

    p = sub.add_parser("generate", help="토큰 생성. --engine으로 순전파 엔진, --cache/--cache-impl로 KV 캐시 판을 고른다", allow_abbrev=False)
    p.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    p.add_argument("--engine", choices=["mie", "hf"], default=None,
                   help="순전파 엔진. mie는 우리 엔진(ch02), hf는 HF 경로. 캐시 없는 생성에만 쓴다. "
                        "기본값은 hf(인자를 생략하면 HF 경로)")
    p.add_argument("--prompt", default=None, help=f"기본값은 FIXED_PROMPT: {FIXED_PROMPT!r}")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0, help="0이면 greedy")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                   help="모델·캐시·입력 텐서의 장치. cuda인데 CUDA를 못 쓰면 모델을 읽기 전에 "
                        "이유 한 줄과 0이 아닌 종료 코드로 끝낸다(CPU로 바꾸지 않는다)")
    p.add_argument("--cache", action="store_true", help="--cache-impl prealloc과 같다(실습 명령용)")
    p.add_argument("--no-cache", action="store_true", help="--cache-impl none과 같다(실습 명령용)")
    p.add_argument("--cache-impl", default=None,
                   help="쉼표 목록(none, cat, prealloc 중 하나 이상). 둘 이상이면 --interleave가 필요하다")
    p.add_argument("--interleave", action="store_true",
                   help="--timing에서 반복마다 판을 번갈아 돌린다")
    p.add_argument("--report-kv", action="store_true",
                   help="생성 중 지정한 seq 길이에 도달할 때마다 nbytes를 기록한다")
    p.add_argument("--seq-list", default=None,
                   help="--report-kv의 seq 목록(쉼표). 기본값은 KV_REPORT_SEQS")
    p.add_argument("--timing", action="store_true",
                   help="eos를 무시하고 반복 측정한 뒤 위치별 지연 표를 --table-out에 쓴다")
    p.add_argument("--weights", default=None,
                   help="--timing 전용. fp32,bf16,int8의 쉼표 목록마다 가중치 지연을 잰다")
    p.add_argument("--kv-dtype", choices=["int8"], default=None,
                   help="KV 캐시 양자화 dtype. int8이면 QuantizedKVCache로 생성한다")
    p.add_argument("--kv-group-size", type=int, default=32,
                   help="KV int8 K 묶음의 토큰 수(기본값: 32)")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                   help="생성·타이밍 측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    p.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    p.add_argument("--show-ids", action="store_true",
                   help="토큰마다 id와 문자열 한 줄, 끝에 생성 수 한 줄을 출력한다")
    p.add_argument("--draft-model", default=None,
                   help="투기적 디코딩(ch11)의 초안 모델. models.toml 키 또는 repo 이름. "
                        "--gamma와 함께 쓰며, 우리 엔진(KV 캐시)으로 돈다")
    p.add_argument("--gamma", default=None,
                   help="추측 길이. 1 이상의 정수 쉼표 목록(예: 2,4,8). --draft-model과 함께 쓴다")
    p.add_argument("--stats", action="store_true",
                   help="생성 문장 끝에 γ별 수용률·검증당 토큰 수·tokens/s 표를 낸다. "
                        "--draft-model과 함께 쓴다")
    p.add_argument("--regex", default=None,
                   help="제약 생성(ch14): 이 정규식과 맞는 토큰만 남긴다. "
                        "제약 유무별 형식 일치율 표와 시작 상태의 허용 토큰 표를 출력한다")
    p.add_argument("--samples", type=int, default=4,
                   help="--regex의 표본 수(기본 4)")
    p.add_argument("--kv-policy", type=_parse_policies, default=None,
                   help="full,window,sink-window의 쉼표 목록. our 엔진 정책 캐시로 생성한다")
    p.add_argument("--window", type=int, default=512, help="window·sink-window의 최근 창 토큰 수")
    p.add_argument("--sinks", type=int, default=4, help="sink-window가 남기는 처음 토큰 수")
    p.add_argument("--json", action="store_true", help="정책 생성의 마지막 줄에 JSON을 출력한다")
    p.set_defaults(func=_cmd_generate, parser=p)

    p = sub.add_parser("quantize", help="가중치 RTN 양자화 오차 표와 dtype별 바이트를 낸다", allow_abbrev=False)
    p.add_argument("--model", default=None, help="models.toml 키 또는 repo 이름. 기본값은 smollm2-135m")
    p.add_argument("--config", type=Path, default=None, help="모델 config.json(또는 그 디렉터리)")
    p.add_argument("--scheme", choices=["int8-rtn", "int8-rtn-asymmetric"], default="int8-rtn",
                   help="양자화 방식")
    p.add_argument("--group-size", type=int, default=128, help="그룹 크기(0보다 커야 한다)")
    p.add_argument("--weight-bytes", action="store_true",
                   help="가중치 텐서를 읽지 않고 dtype별 바이트 표만 낸다")
    p.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    p.set_defaults(func=_cmd_quantize, parser=p)

    p = sub.add_parser("eval", help="고정 텍스트 평가(ppl)를 낸다", allow_abbrev=False)
    eval_sub = p.add_subparsers(dest="eval_command", required=True)
    p = eval_sub.add_parser("passkey", help="길이·RoPE 스케일·KV 정책별 합성 passkey 정답률", allow_abbrev=False)
    p.add_argument("--model", default="smollm2-135m")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                   help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    p.add_argument("--lengths", type=_parse_lengths, required=True)
    p.add_argument("--rope-scaling", type=_parse_scalings, default=None)
    p.add_argument("--kv-policy", type=_parse_policies, default=None)
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--sinks", type=int, default=4)
    p.add_argument("--cases", type=int, default=1)
    p.add_argument("--original-context", type=int, default=32)
    p.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_eval_passkey, parser=p)

    p = eval_sub.add_parser("ppl", help="가중치·KV dtype별 퍼플렉서티 표를 낸다", allow_abbrev=False)
    p.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    p.add_argument("--weights", default="fp32",
                   help="fp32,bf16,int8의 쉼표 목록. 기본값은 fp32")
    p.add_argument("--kv-dtype", choices=["int8"], default=None,
                   help="KV 캐시 양자화 dtype. 주면 full 행과 함께 int8 행을 더 낸다")
    p.add_argument("--kv-group-size", type=int, default=32,
                   help="KV int8 K 묶음의 토큰 수(기본값: 32)")
    p.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                   help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    p.add_argument("--lengths", type=_parse_lengths, default=None)
    p.add_argument("--kv-policy", type=_parse_policies, default=None)
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--sinks", type=int, default=4)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_eval_ppl, parser=p)

    p = sub.add_parser("attn-dump", help="한 레이어·한 Q 헤드의 어텐션 가중치 표(행 합 1)를 토큰×토큰으로 출력한다", allow_abbrev=False)
    p.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    p.add_argument("--prompt", default=None, help=f"기본값은 FIXED_PROMPT: {FIXED_PROMPT!r}")
    p.add_argument("--layer", type=int, required=True, help="레이어 번호(0부터)")
    p.add_argument("--head", type=int, required=True, help="Q 헤드 번호(0부터). GQA이면 해당 KV 헤드를 본다")
    p.set_defaults(func=_cmd_attn_dump, parser=p)

    p = sub.add_parser("flops", help="토큰당 순전파 FLOPs 표를 낸다", allow_abbrev=False)
    p.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    p.add_argument("--n-ctx-list", required=True, help="쉼표로 구분한 정수 목록(예: 1,64)")
    p.add_argument("--attn-per-layer", action="store_true",
                   help="항별 표 대신 레이어당 어텐션 FLOPs 표(attention 항/레이어 수)를 낸다")
    p.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    p.set_defaults(func=_cmd_flops, parser=p)

    p = sub.add_parser("sampling-example",
                       help="설명용 로짓 5개의 온도별 확률 표를 낸다(ch01-sampling-example-illustrative)", allow_abbrev=False)
    p.add_argument("--temperature-list", default=None,
                   help="쉼표로 끊은 온도 목록. 기본값은 SAMPLING_EXAMPLE_TEMPERATURES(0.5,1,2)")
    p.add_argument("--table-out", default=None, help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    p.set_defaults(func=_cmd_sampling_example, parser=p)

    p = sub.add_parser("trace", help="오프라인 서빙 트레이스 도구(ch10)", allow_abbrev=False)
    trace_sub = p.add_subparsers(dest="trace_command", required=True)
    p = trace_sub.add_parser("make", help="의사 난수 트레이스 만들기(JSONL)", allow_abbrev=False)
    p.add_argument("--seed", type=int, default=0, help="의사 난수 시드")
    p.add_argument("--n", type=int, default=64, help="요청 수")
    p.add_argument("--rate", type=float, default=None, help="ch08 도착률 req/s")
    p.add_argument("--len-dist", choices=["fixed", "narrow", "lognormal", "wide"], default=None,
                   help="ch08 출력 길이 분포")
    p.add_argument("--prompt-len", type=int, default=None, help="ch08 프롬프트 토큰 수")
    p.add_argument("--ch09-burst", action="store_true", help="ch09 고정 burst 트레이스 생성")
    p.add_argument("--prompt-len-min", type=int, default=None, help="ch09 프롬프트 길이 최솟값")
    p.add_argument("--prompt-len-max", type=int, default=None, help="ch09 프롬프트 길이 최댓값")
    p.add_argument("--output-len-min", type=int, default=None, help="ch09·ch10 출력 길이 최솟값")
    p.add_argument("--output-len-max", type=int, default=None, help="ch09·ch10 출력 길이 최댓값")
    p.add_argument("--prompt-tokens", type=int, default=None, help="짧은 요청의 프롬프트 토큰 수")
    p.add_argument("--output-len", type=int, default=None, help="요청별 출력 토큰 수")
    p.add_argument("--shared-prefix-ratio", type=float, default=None,
                   help="모든 요청이 공유하는 앞부분 비율(0~1)")
    p.add_argument("--long-prompt-ratio", type=float, default=None,
                   help="긴 프롬프트 요청 비율(1/ratio 주기의 요청)")
    p.add_argument("--long-prompt-len", type=int, default=None, help="긴 프롬프트의 토큰 수")
    p.add_argument("--long-shared-prefix-tokens", type=int, default=0,
                   help="긴 프롬프트끼리 공유하는 앞부분 토큰 수(기본값: 0)")
    p.add_argument("--vocab-limit", type=int, default=4096, help="의사 토큰 id 상한(1 이상)")
    p.add_argument("--arrival-mean-interval", type=float, default=None,
                   help="ch10 포아송 도착의 평균 간격(초). 지정하면 헤더에 기록한다")
    p.add_argument("--out", required=True,
                   help="JSONL 출력 경로(상위 폴더는 만들지 않는다: 없으면 종료 코드 2)")
    p.set_defaults(func=_cmd_trace_make, parser=p)

    p = trace_sub.add_parser("summarize", help="트레이스 부하와 출력 길이를 요약한다", allow_abbrev=False)
    p.add_argument("--trace", required=True, type=Path, help="요청 트레이스 JSONL")
    p.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    p.set_defaults(func=_cmd_trace_summarize, parser=p)

    p = sub.add_parser("serve", help="트레이스 오프라인 서빙(ch10)과 생성 서버(ch16)",
                       allow_abbrev=False)
    p.add_argument("--offline", action="store_true",
                   help="오프라인 트레이스 재생(ch10). --http와 함께 쓸 수 없다")
    p.add_argument("--http", action="store_true",
                   help="HTTP 인터페이스(POST /generate, GET /metrics)를 켠다(ch16)")
    p.add_argument("--metrics", action="store_true",
                   help="GET /metrics(Prometheus 텍스트)를 켠다")
    p.add_argument("--host", default="127.0.0.1", help="바인드할 주소(기본 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="포트(기본 8000)")
    p.add_argument("--trace", default=None, help="JSONL 트레이스 경로(--offline에 필요)")
    p.add_argument("--scheduler", choices=["static", "continuous"], default=None,
                   help="ch08 정적·연속 배칭 선택")
    p.add_argument("--max-batch", type=int, default=1, action=_StoreMaxBatch,
                   help="HTTP 최대 배치 크기(기본값 1), offline은 기존 기본값 8")
    p.add_argument("--replay-max-batch", type=int, default=None,
                   help="ch10 융합 재생 최대 배치 크기(--max-batch와 별도)")
    p.add_argument("--num-blocks", type=int, default=None,
                   help="HTTP 배치 서빙의 paged KV 물리 블록 수(배치 2 이상 필수)")
    p.add_argument("--kv", choices=["paged", "contiguous"], action="append", default=None,
                   help="KV 캐시 방식. ch09 offline summary에서는 반복해 행을 만든다")
    p.add_argument("--prefix-cache", action="store_true",
                   help="공통 앞부분 블록 재사용(ch10 prefix cache)")
    p.add_argument("--chunked-prefill", action="store_true",
                   help="긴 prefill을 토큰 예산 조각으로 나누다(ch10)")
    p.add_argument("--token-budget", type=int, default=None,
                   help="단계당 토큰 예산(--chunked-prefill과 함께 써야 한다)")
    p.add_argument("--block-size", type=int, action="append", default=None,
                   help="paged 블록의 토큰 수. ch09의 --step-latency에서는 반복할 수 있다")
    p.add_argument("--kv-budget", action="append", default=None,
                   help="ch09 KV 예산(예: 1B, 1KiB, 256MiB). 반복하면 budget별 행을 만든다")
    p.add_argument("--slot-tokens", type=int, default=None,
                   help="ch09 요청마다 쓰는 고정 슬롯 토큰 수(기본값은 요청 최종 길이)")
    p.add_argument("--admission", choices=["final", "current"], default=None,
                   help="ch09 paged 입장 규칙. current는 지금 필요한 블록만 확인한다")
    p.add_argument("--preempt-on-pressure", action="store_true",
                   help="ch09에서 KV 압박 시 기존 재계산 선점 경로를 사용한다")
    p.add_argument("--step-cost-ns", type=int, default=None,
                   help="ch09 요약 replay의 고정 가상 step 비용(ns). 실제 지연 측정에는 쓰지 않는다")
    p.add_argument("--step-latency", action="store_true",
                   help="ch09 블록 크기별 생성 위치의 실측 단계 지연 표")
    p.add_argument("--schedule-step-ms", type=int, default=None,
                   help="ch09 --step-latency에서만 arrivals와 배치 계획 시계를 단계마다 고정")
    p.add_argument("--warmup", type=int, default=0,
                   help="ch09 --step-latency에서 기록하지 않고 돌릴 반복 수")
    p.add_argument("--repeat", type=int, default=1,
                   help="ch09 --step-latency에서 기록할 반복 수")
    p.add_argument("--table-out", default=None, help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    p.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default=None,
                   help="연산 dtype. offline 기본 fp32, HTTP는 --device와 함께 지정")
    p.add_argument("--device", choices=["cpu", "cuda"], default=None,
                   help="장치. offline 기본 cpu, HTTP는 --dtype와 함께 지정")
    p.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                   help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    trials.add_argument(p)
    p.set_defaults(func=_cmd_serve, parser=p, max_batch_explicit=False)

    p = sub.add_parser("plan", help="GPU 메모리 예산 계획 표를 낸다", allow_abbrev=False)
    p.add_argument("--config", type=Path, default=None, help="모델 config.json(또는 그 디렉터리)")
    p.add_argument("--model", default=None, help="models.toml 키 또는 repo 이름")
    p.add_argument("--budget", default=None,
                   help="예산. GiB·MiB·B 접미사 또는 정수 바이트. 쉼표 목록이면 예산별 행")
    p.add_argument("--util", type=float, default=0.9, help="사용 비율(0보다 크고 1 이하)")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--kv-dtype", choices=list(DTYPE_BYTES), default=None,
                   help="KV 캐시 dtype. 주면 KV dtype별 문맥·동시 요청 수 표를 낸다")
    p.add_argument("--kv-group-size", type=int, default=32,
                   help="KV int8 K 묶음의 토큰 수(기본값: 32)")
    p.add_argument("--compute-dtype", choices=["fp32", "bf16", "fp16"], default=None,
                   help="KV int8 K 잔여 버퍼의 compute dtype(기본값: --dtype와 같음)")
    p.add_argument("--config-only", action="store_true",
                   help="models.toml 고정 revision의 config.json만 받는다(가중치는 받지 않는다)")
    p.add_argument("--table-out", default=None, help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    p.set_defaults(func=_cmd_plan, parser=p)

    p = sub.add_parser("attn-check", help="ch06 타일 어텐션과 순진한 구현을 대조한다", allow_abbrev=False)
    p.add_argument("--seq", type=int, required=True)
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--causal", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_attn_check, parser=p)

    p = sub.add_parser("attn-trace", help="ch06 online softmax 블록 갱신 표를 낸다", allow_abbrev=False)
    p.add_argument("--seq", type=int, required=True)
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    p.set_defaults(func=_cmd_attn_trace, parser=p)

    p = bench_sub.add_parser("attn-memory", help="ch06 순진·타일 어텐션의 메모리와 시간을 측정한다", allow_abbrev=False)
    p.add_argument("--seq", required=True, help="쉼표로 끊은 시퀀스 길이")
    p.add_argument("--impl", default="naive,tiled", help="naive,tiled 중 하나 이상")
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    p.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                   help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    p.add_argument("--min-warmup-seconds", type=float, default=1.0,
                   help="조합마다 시간 측정 전에 적용할 최소 워밍업 시간(초, 기본값: 1.0)")
    trials.add_argument(p)
    p.set_defaults(func=_cmd_bench_attn_memory, parser=p)

    p = cost_sub.add_parser("attn-io", help="ch06 HBM 접근량 모델을 계산한다", allow_abbrev=False)
    p.add_argument("--seq", type=int, required=True)
    p.add_argument("--dim", type=int, default=4, help="헤드 차원(d), 기본값 4")
    p.add_argument("--sram", type=int, default=16, help="SRAM 크기(M), 기본값 16")
    p.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    p.set_defaults(func=_cmd_cost_attn_io, parser=p)
    p = sub.add_parser("loadgen", help="트레이스를 개방 루프로 재생한다(ch16)",
                       allow_abbrev=False)
    p.add_argument("--trace", required=True, help="트레이스 파일(bench/traces/*.jsonl)")
    p.add_argument("--url", required=True, help="서버 주소(http://host:port)")
    p.add_argument("--table-out", default=None, help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    p.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                   help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    p.set_defaults(func=_cmd_loadgen, parser=p)
    p = sub.add_parser("kv-sim", help="paged KV fork·단편화 시나리오를 표로 낸다", allow_abbrev=False)
    p.add_argument("--scenario", choices=["fork", "waste", "cow-blocks"], required=True)
    p.add_argument("--samples", type=int, required=True, help="시나리오 표본 수")
    p.add_argument("--length", type=int, default=None, help="waste 시나리오의 최종 길이(기본값 8)")
    p.add_argument("--lengths", default=None,
                   help="waste 시나리오의 길이 분포(쉼표로 끊은 정수 목록). --length와 함께 쓰지 않는다")
    p.add_argument("--max-length", type=int, default=None,
                   help="waste 시나리오의 최대 예약 길이(기본값은 각 length)")
    p.add_argument("--current-length", type=int, default=None,
                   help="waste 시나리오의 현재 길이(기본값은 length)")
    p.add_argument("--block-size", type=int, action="append", default=None,
                   help="시뮬레이터 블록 크기. waste에서는 반복할 수 있다")
    p.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    p.set_defaults(func=_cmd_kv_sim, parser=p)
    return parser


def _cmd_serve_http(args: argparse.Namespace) -> int:
    """생성 서버. 모델은 읽기 전에 인자를 먼저 검사한다(실패 경로 시험이 모델 로딩을 기다리지 않게)."""
    if not args.http:
        args.parser.error("serve는 --http 없이는 켤 수 없다(HTTP 인터페이스가 ch16의 측정 경로다)")
    if (args.dtype is None) != (args.device is None):
        flag = "--dtype" if args.dtype is not None else "--device"
        args.parser.error(f"--http는 {flag}을 받지 않는다: --dtype과 --device를 함께 지정해야 한다")
    if not 1 <= args.port <= 65535:
        args.parser.error(f"포트는 1~65535 이어야 한다: {args.port}")
    max_batch = args.max_batch
    if max_batch < 1:
        args.parser.error(f"--max-batch는 1 이상이어야 한다(받은 것: {max_batch})")
    num_blocks = getattr(args, "num_blocks", None)
    if max_batch == 1 and num_blocks is not None and args.kv is None:
        args.kv = "paged"
    implicit_paged = args.kv is None and (args.prefix_cache or args.chunked_prefill)
    if max_batch >= 2:
        if args.kv != "paged":
            args.parser.error("--max-batch 2 이상에는 --kv paged가 필요하다")
        if num_blocks is None:
            args.parser.error("--max-batch 2 이상에는 --num-blocks가 필수다")
    if num_blocks is not None and num_blocks < 1:
        args.parser.error(f"--num-blocks는 1 이상이어야 한다: {num_blocks}")
    if num_blocks is not None and args.kv != "paged" and not implicit_paged:
        args.parser.error(
            "--num-blocks는 --kv paged를 명시하거나 prefix_cache/chunked_prefill로 "
            "paged 경로를 선택해야 한다"
        )
    if args.token_budget is not None:
        if args.token_budget < 1:
            args.parser.error(f"--token-budget은 1 이상이어야 하다: {args.token_budget}")
        if not args.chunked_prefill:
            args.parser.error("--token-budget은 --chunked-prefill과 함께만 쓴다")
    if args.block_size is not None:
        if len(args.block_size) != 1:
            args.parser.error("--http는 --block-size를 하나만 받는다")
        if args.block_size[0] < 1:
            args.parser.error(f"--block-size는 1 이상이어야 하다: {args.block_size[0]}")
    if args.kv == "contiguous" and (args.prefix_cache or args.chunked_prefill):
        args.parser.error("--kv contiguous는 --prefix-cache나 --chunked-prefill과 함께 쓸 수 없다")
    if args.block_size is not None and args.kv != "paged":
        args.parser.error("--block-size는 --kv paged와 함께만 쓸 수 있다")

    from mie.engine.api import GenerationEngine, ServingEngine, make_server
    from mie.engine.engine import (
        DEFAULT_BLOCK_SIZE, DEFAULT_NUM_BLOCKS, DEFAULT_TOKEN_BUDGET, EngineConfig,
    )

    resolved_num_blocks = (
        num_blocks if num_blocks is not None else DEFAULT_NUM_BLOCKS
    )
    resolved_block_size = (
        args.block_size[0] if args.block_size is not None else DEFAULT_BLOCK_SIZE
    )
    resolved_token_budget = (
        args.token_budget if args.token_budget is not None else DEFAULT_TOKEN_BUDGET
    )
    if max_batch >= 2 and not args.chunked_prefill:
        resolved_token_budget = None

    with pinned_threads(args.threads):
        engine_flags = (
            args.kv is not None or args.prefix_cache or args.chunked_prefill
            or args.token_budget is not None or args.block_size is not None
            or num_blocks is not None
        )
        engine_kwargs = {}
        if engine_flags:
            config_kwargs = {
                "paged": args.kv == "paged" or implicit_paged,
                "prefix_cache": args.prefix_cache,
                "chunked_prefill": args.chunked_prefill,
                "token_budget": resolved_token_budget,
            }
            config_kwargs["block_size"] = resolved_block_size
            config_kwargs["num_blocks"] = resolved_num_blocks
            engine_kwargs["config"] = EngineConfig(**config_kwargs)
        if args.dtype is not None:
            engine_kwargs["dtype"] = args.dtype
            engine_kwargs["device"] = args.device
        if engine_kwargs:
            engine = GenerationEngine(args.model, **engine_kwargs)
        else:
            # ch16 시험과 호출자가 GenerationEngine(model)만 제공하는 호환성을 유지한다.
            engine = GenerationEngine(args.model)
        if max_batch >= 2:
            from mie.engine.batch_serving import BatchServingEngine

            serving = BatchServingEngine(
                engine,
                max_batch=max_batch,
                kv=args.kv,
                block_size=(
                    args.block_size[0] if args.block_size is not None else DEFAULT_BLOCK_SIZE
                ),
                num_blocks=num_blocks,
                prefix_cache=args.prefix_cache,
                chunked_prefill=args.chunked_prefill,
                token_budget=resolved_token_budget,
                preempt_on_pressure=bool(getattr(args, "preempt_on_pressure", False)),
                admission=getattr(args, "admission", None) or "final",
                metrics_enabled=args.metrics,
            )
        else:
            # 기본 HTTP 경로와 기존 호출자의 GenerationEngine 인자를 그대로 유지한다.
            serving = ServingEngine(engine, metrics_enabled=args.metrics)
        httpd = make_server(serving, args.host, args.port)
        host, port = httpd.server_address
        print(f"serve: http://{host}:{port} (model={args.model}, metrics={args.metrics})",
              flush=True)
        print(
            f"settings: max_batch={max_batch}, num_blocks={resolved_num_blocks}, "
            f"block_size={resolved_block_size}, prefix_cache={args.prefix_cache}, "
            f"token_budget={resolved_token_budget}",
            flush=True,
        )
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.shutdown()
            try:
                serving.shutdown()
            finally:
                httpd.server_close()
        meta = thread_metadata(args.threads)
    print(json.dumps({"meta": meta}, ensure_ascii=False))
    return 0


def _cmd_loadgen(args: argparse.Namespace) -> int:
    """트레이스 재생. 트레이스·연결 실패는 rc 1."""
    from bench import loadgen

    return loadgen.main(args.trace, args.url, table_out=args.table_out, threads=args.threads)
def _validate_ch15_args(args: argparse.Namespace) -> None:
    if args.command == "generate" and args.kv_policy is not None:
        if args.engine == "hf":
            args.parser.error("--engine hf는 --kv-policy와 함께 쓸 수 없다")
        incompatible = (
            args.cache or args.no_cache or args.cache_impl is not None or args.timing
            or args.report_kv or args.interleave or args.seq_list is not None
        )
        if incompatible:
            args.parser.error("--kv-policy는 기존 cache·timing·report-kv 옵션과 함께 쓸 수 없다")
    if args.command == "generate" and args.kv_policy is None:
        if args.json:
            args.parser.error("--json은 --kv-policy와 함께 쓴다")
        return
    if args.command not in ("generate", "eval"):
        return
    if args.window < 1:
        args.parser.error("--window는 1 이상이어야 하다")
    if args.sinks < 1:
        args.parser.error("--sinks는 1 이상이어야 하다")
    if args.command == "eval":
        if hasattr(args, "cases") and args.cases < 1:
            args.parser.error("--cases는 1 이상이어야 하다")
        if hasattr(args, "original_context") and args.original_context < 1:
            args.parser.error("--original-context는 1 이상이어야 하다")
        if args.lengths is not None and any(length < 2 for length in args.lengths):
            args.parser.error("lengths의 값은 passkey·perplexity 측정에 2 이상이어야 한다")


def main(argv: list[str] | None = None) -> int:
    original_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(original_argv)
    if args.command in ("eval", "generate"):
        _validate_ch15_args(args)
    if args.command == "generate":
        if args.warmup < 0 or args.repeat < 1:
            args.parser.error("--warmup은 0 이상, --repeat는 1 이상이어야 하다")
        if args.timing and not args.table_out and args.weights is None:
            args.parser.error("--timing은 --table-out과 함께 써야 하다")
        if args.regex is not None:
            # 제약 생성 검증은 모델을 읽기 전에 끝낸다(실패 경로 시험이 기대하는 위치).
            from mie.constrained_decoding import FSMError, compile_fsm

            try:
                compile_fsm(args.regex)
            except FSMError as e:
                args.parser.error(f"--regex를 FSM으로 만들 수 없다: {e}")
            if args.samples < 1:
                args.parser.error(f"--samples는 1 이상이어야 하다(받은 것: {args.samples})")
            combo = [name for name, given in (
                ("--timing", args.timing), ("--report-kv", args.report_kv),
                ("--table-out", args.table_out is not None), ("--cache", args.cache),
                ("--no-cache", args.no_cache), ("--cache-impl", args.cache_impl is not None),
                ("--seq-list", args.seq_list is not None),
            ) if given]
            if combo:
                args.parser.error(
                    "--regex는 캐시·timing 경로와 함께 쓰지 않는다(제약 생성은 별도 경로): "
                    + ", ".join(combo))
    if args.command == "bench" and args.bench_command == "structured":
        from mie.constrained_decoding import FSMError, compile_fsm

        if not args.trace.is_file():
            args.parser.error(f"트레이스 파일이 없다: {args.trace}")
        if args.limit < 1:
            args.parser.error(f"--limit은 1 이상이어야 하다(받은 것: {args.limit})")
        if args.max_new_tokens < 1:
            args.parser.error(f"--max-new-tokens는 1 이상이어야 하다(받은 것: {args.max_new_tokens})")
        if args.rounds < 1:
            args.parser.error(f"--rounds는 1 이상이어야 하다(받은 것: {args.rounds})")
        try:
            compile_fsm(args.regex)
        except FSMError as e:
            args.parser.error(f"--regex를 FSM으로 만들 수 없다: {e}")
    if args.command == "serve" and args.trials != 1 and not args.step_latency:
        return trials.run_command(main, original_argv, args, args.parser)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())