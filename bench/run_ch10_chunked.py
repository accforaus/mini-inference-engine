"""ch10 chunked prefill 실험 진입점.

레코드 ch10-itl-p95-chunked-smollm2-135m-cpu, ch10-ttft-long-chunked-smollm2-135m-cpu,
ch10-serving-qwen3-8b-gpu와 ch10-prefix-chunked-combined-smollm2-135m-cpu의 진입점이다.
기본 비교 입력은 기존 ch10-long.jsonl이다. 새 레코드는 공통 앞부분과 긴 프롬프트가
섞인 ch10-long-mixed.jsonl을 --trace로 명시한다.

모드:
    itl-budget-sweep   같은 round-robin 스케줄러의 유한 예산별로 다른 요청(긴
                       프롬프트 아님)의 p95 ITL과 ITL 사이 prefill 토큰 지표를 낸다.
    ttft-long-compare  같은 트레이스로 무제한 기준과 유한 예산을 비교한다.
    compare            --model·--dtype·--device로 고른 장치에서 비교한다.
    budget-combined    각 예산의 한 재생 결과로 ITL 표와 긴 요청 TTFT 표를 모두 만든다.
                       --table-kind itl 또는 ttft로 한 표를 출력한다.
    prefix-chunked     끔 / prefix cache만 / chunked만 / 둘 다 네 조건을 비교한다.

사용:
    uv run python bench/run_ch10_chunked.py --mode itl-budget-sweep --budgets 128,256,512 --table-out t.json
    uv run python bench/run_ch10_chunked.py --mode budget-combined --table-kind itl --budgets 512,256,64 --trace bench/traces/ch10-long-mixed.jsonl --utilization 0.6 --table-out t.json
    uv run python bench/run_ch10_chunked.py --mode prefix-chunked --trace bench/traces/ch10-long-shared.jsonl --utilization 0.6 --table-out t.json
"""

import argparse
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from bench import trials
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata

ROOT = Path(__file__).resolve().parents[1]
LONG_TRACE = ROOT / "bench" / "traces" / "ch10-long.jsonl"
F193_LONG_TRACE = ROOT / "bench" / "traces" / "ch10-long-mixed.jsonl"
MIXED_LONG_TRACE = F193_LONG_TRACE


def _load_model(args):
    import torch

    from mie.config import ModelConfig
    from mie.model.transformer import Transformer
    from mie.models import snapshot
    from mie.weights import load_weights

    if args.device == "cuda" and not torch.cuda.is_available():
        print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)",
              file=sys.stderr)
        sys.exit(1)
    path = snapshot(args.model)
    cfg = ModelConfig.from_hf(path)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    model = Transformer(cfg, load_weights(path, cfg, dtype=dtype, device=args.device)).eval()
    return model, cfg, dtype


def _long_trace(path=None):
    """선택한 트레이스를 읽고, 기본 경로만 기존 대체 생성 규칙을 둔다."""
    from bench.workload import load_trace, make_trace

    target = LONG_TRACE if path is None else Path(path)
    if target.is_file():
        return load_trace(target)
    if target == LONG_TRACE:
        return make_trace(seed=0, n=64, long_prompt_ratio=0.1, long_prompt_len=2048)
    raise FileNotFoundError(f"트레이스 파일이 없다: {target}")


def _selected_trace(args):
    if getattr(args, "_ch10_prepared", False):
        return args._ch10_trace
    path = getattr(args, "trace", None)
    trace = _long_trace() if path is None else _long_trace(path)
    if path is not None and Path(path).resolve() == F193_LONG_TRACE.resolve():
        rows = trace.get("rows", [])
        n_long = sum(bool(row.get("long")) for row in rows)
        if n_long < 30:
            raise ValueError(
                f"F193 고정 입력은 원본 긴 프롬프트가 30개 이상이어야 한다(받은 것: {n_long})"
            )
    return trace


def _metrics(results):
    """시간 지표와 다른 요청의 ITL 사이 prefill 토큰 수를 요약한다."""
    from mie.engine.paged_serve import percentile

    long_results = [r for r in results if r.long]
    long_ttft = [r.ttft_s for r in long_results]
    paired_samples = []
    for result in results:
        between_for_result = getattr(result, "prefill_tokens_between", [])
        if len(result.itl_s) != len(between_for_result):
            raise ValueError(
                f"요청 {getattr(result, 'id', '?')}의 ITL 표본 수와 "
                "prefill_tokens_between 표본 수가 다르다"
            )
        if not result.long:
            paired_samples.extend(zip(result.itl_s, between_for_result))
    other_itl = [itl for itl, _ in paired_samples]
    if not long_ttft:
        raise ValueError("트레이스에 긴 프롬프트 요청이 없다")
    if not other_itl:
        raise ValueError("트레이스에 다른(짧은) 요청이 없다")
    between = [prefill for _, prefill in paired_samples]
    long_wait = [
        value for result in long_results
        if (value := getattr(result, "wait_s", None)) is not None
    ]
    long_prefill = [
        value for result in long_results
        if (value := getattr(result, "prefill_s", None)) is not None
    ]
    return {
        "ttft_long_p50_s": percentile(long_ttft, 50),
        "ttft_long_p95_s": percentile(long_ttft, 95),
        "wait_long_p50_s": percentile(long_wait, 50) if long_wait else None,
        "wait_long_p95_s": percentile(long_wait, 95) if long_wait else None,
        "prefill_long_p50_s": percentile(long_prefill, 50) if long_prefill else None,
        "prefill_long_p95_s": percentile(long_prefill, 95) if long_prefill else None,
        "itl_p50_s": percentile(other_itl, 50),
        "itl_p95_s": percentile(other_itl, 95),
        "itl_p99_s": percentile(other_itl, 99),
        "itl_max_s": max(other_itl),
        "prefill_tokens_between_p50": percentile(between, 50) if between else None,
        "prefill_tokens_between_p95": percentile(between, 95) if between else None,
        "prefill_tokens_between_max": max(between) if between else None,
        "n_long": len(long_ttft),
        "n_itl": len(other_itl),
    }


_PREFILL_COLUMN_NAMES = (
    "prefill_tokens_between_p50",
    "prefill_tokens_between_p95",
    "prefill_tokens_between_max",
)


def _prefill_columns():
    return [{"name": name} for name in _PREFILL_COLUMN_NAMES]


def _prefill_values(metrics):
    return [metrics[name] for name in _PREFILL_COLUMN_NAMES]


_TTFT_BREAKDOWN_COLUMN_NAMES = (
    "wait_long_p50_s",
    "wait_long_p95_s",
    "prefill_long_p50_s",
    "prefill_long_p95_s",
)


def _ttft_breakdown_columns():
    return [{"name": name, "unit": "s"} for name in _TTFT_BREAKDOWN_COLUMN_NAMES]


def _ttft_breakdown_values(metrics):
    return [metrics[name] for name in _TTFT_BREAKDOWN_COLUMN_NAMES]


def _sample_columns():
    return [{"name": "n_long"}, {"name": "n_itl"}]


def _sample_values(metrics):
    return [metrics["n_long"], metrics["n_itl"]]


def _emit(table: dict, table_out: str | None) -> None:
    if table_out:
        from mie.report import write_table

        write_table(table_out, table["columns"], table["rows"], table.get("meta"))
    else:
        print(json.dumps(table, ensure_ascii=False, indent=2))


def _budgets(text: str) -> list[int]:
    try:
        values = [int(part) for part in text.split(",")]
    except ValueError:
        raise ValueError(f"--budgets는 쉼표로 끊은 정수 목록이어야 한다: {text!r}")
    if not values or any(v < 1 for v in values):
        raise ValueError(f"--budgets는 1 이상의 정수만 받는다: {text!r}")
    return values


def _round_robin_pool_kwargs(trace):
    from mie.engine.paged_serve import DEFAULT_BLOCK_SIZE, DEFAULT_NUM_BLOCKS

    if isinstance(trace, dict):
        rows = trace.get("rows", [])
    elif isinstance(trace, (list, tuple)):
        rows = trace
    else:
        return {}
    required = sum(
        (len(row["prompt_ids"]) + int(row["output_len"]) + DEFAULT_BLOCK_SIZE - 1)
        // DEFAULT_BLOCK_SIZE
        for row in rows
    )
    if required > DEFAULT_NUM_BLOCKS:
        return {"num_blocks": required}
    return {}


def _trace_rows(trace) -> list[dict]:
    if isinstance(trace, dict):
        rows = trace.get("rows", trace.get("requests", []))
    elif isinstance(trace, (list, tuple)):
        rows = trace
    else:
        rows = []
    return list(rows)


def _copy_trace_with_arrivals(trace, rows: list[dict], arrivals: list[float]) -> dict:
    """요청 내용과 header를 유지한 채 도착만 바꾼 트레이스 사본을 만든다."""
    header = dict(trace.get("header", {})) if isinstance(trace, dict) else {}
    if header:
        header["n"] = len(rows)
    document = {"header": header}
    copied = [dict(row) for row in rows]
    for row, arrival in zip(copied, arrivals):
        row["arrival"] = float(arrival)
    if isinstance(trace, dict) and "requests" in trace and "rows" not in trace:
        document["requests"] = copied
    else:
        document["rows"] = copied
    return document


def _ensure_poisson_trace(trace) -> dict:
    """이용률 보정에 필요한 기본 포아송 도착을 갖추어 돌려준다."""
    header = trace.get("header", {}) if isinstance(trace, dict) else {}
    if header.get("arrival_mean_interval") is not None:
        return trace
    rows = _trace_rows(trace)
    if not rows:
        raise ValueError("이용률 보정에는 요청이 든 트레이스가 필요하다")
    if any(float(row.get("arrival", 0.0)) != 0.0 for row in rows):
        return trace
    from bench.workload import poisson_arrivals

    arrivals = poisson_arrivals(int(header.get("seed", 0)), len(rows), 1.0)
    calibrated = _copy_trace_with_arrivals(trace, rows, arrivals)
    calibrated["header"]["arrival_mean_interval"] = 1.0
    return calibrated


def _calibrate_arrival(args, model, cfg, dtype, trace):
    """도착 배율을 계산한다. 결합 모드는 무제한 재생 한 번만 사용한다."""
    import math

    from mie.engine.paged_serve import serve_offline

    utilization = getattr(args, "utilization", None)
    if utilization is None:
        return trace, None
    if not math.isfinite(utilization) or not 0.0 < utilization <= 1.0:
        raise ValueError(f"--utilization은 0보다 크고 1 이하여야 하다: {utilization!r}")
    trace = _ensure_poisson_trace(trace)
    rows = _trace_rows(trace)
    if not rows:
        raise ValueError("이용률 보정에는 요청이 든 트레이스가 필요하다")
    clock = getattr(args, "clock", None)
    if clock is None:
        clock = time.perf_counter
    pool_kwargs = _round_robin_pool_kwargs(trace)

    def run_at_zero(pass_rows: list[dict]) -> float:
        pass_trace = _copy_trace_with_arrivals(
            trace, pass_rows, [0.0] * len(pass_rows),
        )
        start = float(clock())
        serve_offline(
            model, cfg, pass_trace, prefix_cache=False, round_robin=True,
            token_budget=None, dtype=dtype, device=args.device, clock=clock,
            **pool_kwargs,
        )
        return float(clock()) - start

    if getattr(args, "mode", None) not in {"budget-combined", "prefix-chunked"}:
        warmup_rows = sorted(rows, key=lambda row: len(row["prompt_ids"]))[:min(3, len(rows))]
        warmup_elapsed = run_at_zero(warmup_rows)
        _write_diagnostic({
            "event": "f193_arrival_warmup", "n": len(warmup_rows),
            "elapsed_s": warmup_elapsed,
        })
    elapsed = run_at_zero(rows)
    per_request_s = elapsed / len(rows)
    if not math.isfinite(per_request_s) or per_request_s <= 0.0:
        raise ValueError("무제한 보정 실행의 요청당 처리 시간이 양수가 아니다")
    base_mean = float(trace.get("header", {}).get("arrival_mean_interval", 1.0))
    arrival_mean_s = per_request_s / utilization
    multiplier = arrival_mean_s / base_mean
    arrivals = [
        float(row.get("arrival", 0.0)) * multiplier
        for row in rows
    ]
    calibrated = _copy_trace_with_arrivals(trace, rows, arrivals)
    metadata = {
        "utilization": utilization,
        "per_request_s": per_request_s,
        "arrival_multiplier": multiplier,
        "arrival_mean_interval_s": arrival_mean_s,
        "base_arrival_mean_interval_s": base_mean,
    }
    _write_diagnostic({"event": "f193_arrival_calibration", **metadata})
    return calibrated, metadata


def _prepare_command(args) -> None:
    """이용률 명령의 모델과 도착을 모든 회차가 공유하도록 한 번 준비한다."""
    if getattr(args, "_ch10_prepared", False):
        return
    if getattr(args, "utilization", None) is None:
        return
    with pinned_threads(args.threads):
        model, cfg, dtype = _load_model(args)
        trace = _selected_trace(args)
        trace, arrival = _calibrate_arrival(args, model, cfg, dtype, trace)
    args._ch10_model = model
    args._ch10_cfg = cfg
    args._ch10_dtype = dtype
    args._ch10_trace = trace
    args._ch10_arrival = arrival
    if args.mode in {"budget-combined", "prefix-chunked"} and arrival is not None:
        # 무제한 보정 실행이 같은 모델과 요청을 끝까지 돌리므로 준비 실행으로 사용한다.
        args._ch10_warmup_done = True
    args._ch10_prepared = True


def _measurement_model(args):
    if getattr(args, "_ch10_prepared", False):
        return args._ch10_model, args._ch10_cfg, args._ch10_dtype
    return _load_model(args)


def _table_meta(args) -> dict:
    meta = thread_metadata(args.threads) or {}
    arrival = getattr(args, "_ch10_arrival", None)
    if arrival is not None:
        meta = {**meta, "arrival": arrival}
    return meta


def _prepare_rotated_measurement(args) -> None:
    """회전 비교에 하나의 모델과 트레이스를 준비한다."""
    if getattr(args, "_ch10_prepared", False):
        return
    with pinned_threads(args.threads):
        model, cfg, dtype = _load_model(args)
        trace = _selected_trace(args)
    args._ch10_model = model
    args._ch10_cfg = cfg
    args._ch10_dtype = dtype
    args._ch10_trace = trace
    args._ch10_prepared = True


def _ensure_unlimited_warmup(args) -> None:
    """무제한 조건 한 번을 버리는 준비 실행으로 돌린다."""
    if getattr(args, "_ch10_warmup_done", False):
        return
    from mie.engine.paged_serve import serve_offline

    with pinned_threads(args.threads):
        model, cfg, dtype = _measurement_model(args)
        trace = _selected_trace(args)
        serve_offline(
            model, cfg, trace, prefix_cache=False, chunked_prefill=False,
            round_robin=True, token_budget=None, dtype=dtype, device=args.device,
            **_round_robin_pool_kwargs(trace),
        )
    args._ch10_warmup_done = True


def _write_diagnostic(document: dict) -> None:
    print(
        json.dumps(document, ensure_ascii=False, allow_nan=False),
        file=sys.stderr, flush=True,
    )


def _diagnostics_enabled(args) -> bool:
    trace_path = getattr(args, "trace", None)
    if trace_path is None or getattr(args, "device", "cpu") != "cpu":
        return False
    return Path(trace_path).resolve() == F193_LONG_TRACE.resolve()


@contextmanager
def _condition_diagnostics(args, trace, *, mode: str, config: str,
                           token_budget: int | None):
    if not _diagnostics_enabled(args):
        yield None, None
        return

    clock = getattr(args, "clock", None)
    if clock is None:
        clock = time.perf_counter
    base = {"mode": mode, "config": config, "token_budget": token_budget}
    if isinstance(trace, dict):
        trace_rows = trace.get("rows", [])
    elif isinstance(trace, (list, tuple)):
        trace_rows = trace
    else:
        trace_rows = []
    condition = {
        **base,
        "trace": F193_LONG_TRACE.relative_to(ROOT).as_posix(),
        "arrival_offsets": [row.get("arrival", 0.0) for row in trace_rows],
    }
    start_s = float(clock())
    _write_diagnostic({
        "event": "f193_condition_start", **condition, "start_s": start_s,
    })

    def diagnostic(event):
        payload = {**event, **base}
        payload.setdefault("event", "request")
        _write_diagnostic(payload)

    status = "complete"
    try:
        yield diagnostic, clock
    except BaseException:
        status = "error"
        raise
    finally:
        end_s = float(clock())
        _write_diagnostic({
            "event": "f193_condition_end", **condition,
            "end_s": end_s, "elapsed_s": end_s - start_s, "status": status,
        })


def queue_at(events, t: float, *, condition_end: float | None = None):
    """Return the prefill waiting count, or None when its interval is unknown."""
    waiting = 0
    for event in events:
        if "arrival" not in event or "start" not in event or "status" not in event:
            return None
        arrival = event["arrival"]
        start = event["start"]
        status = event["status"]
        if arrival is None or status is None:
            return None
        if arrival > t:
            continue
        if start is not None:
            if t < start:
                waiting += 1
            continue
        if status != "incomplete":
            return None
        if condition_end is None:
            return None
        if t < condition_end:
            waiting += 1
    return waiting


def _itl_budget_sweep(args) -> dict:
    with pinned_threads(args.threads):
        from mie.engine.paged_serve import serve_offline

        model, cfg, dtype = _measurement_model(args)
        trace = _selected_trace(args)
        pool_kwargs = _round_robin_pool_kwargs(trace)
        columns = [
            {"name": "token_budget"},
            {"name": "itl_p95_s", "unit": "s"},
            *_prefill_columns(),
            *_sample_columns(),
        ]
        rows = []
        for budget in _budgets(args.budgets):
            with _condition_diagnostics(
                    args, trace, mode="itl-budget-sweep", config=str(budget),
                    token_budget=budget) as (diagnostic, clock):
                serve_kwargs = {**pool_kwargs, "diagnostic": diagnostic}
                if clock is not None:
                    serve_kwargs["clock"] = clock
                results = serve_offline(
                    model, cfg, trace, prefix_cache=False, round_robin=True,
                    token_budget=budget, dtype=dtype, device=args.device,
                    **serve_kwargs,
                )
            metrics = _metrics(results)
            rows.append([
                budget, metrics["itl_p95_s"], *_prefill_values(metrics),
                *_sample_values(metrics),
            ])
        meta = _table_meta(args)
    return {"columns": columns, "rows": rows, "meta": meta}


_DEFAULT_COMPARISON_BUDGETS = (512, 256, 64)


def _comparison_budgets(args) -> list[int]:
    # 예전 직접 호출자는 budgets 속성이 없으므로 하나의 token_budget을 유지한다.
    if not hasattr(args, "budgets"):
        token_budget = getattr(args, "token_budget", None)
        return [token_budget] if token_budget is not None else list(_DEFAULT_COMPARISON_BUDGETS)
    if args.budgets:
        return _budgets(args.budgets)
    if getattr(args, "token_budget", None) is not None:
        return [args.token_budget]
    return list(_DEFAULT_COMPARISON_BUDGETS)


def _compare_rows(model, cfg, dtype, trace, args, *, config_column: str,
                  flag_column: str | None,
                  include_prefill_metrics: bool = True,
                  include_sample_counts: bool = False,
                  include_ttft_breakdown: bool = False) -> list[list]:
    from mie.engine.paged_serve import serve_offline

    rows = []
    budgets = _comparison_budgets(args)
    pool_kwargs = _round_robin_pool_kwargs(trace)
    legacy_labels = not hasattr(args, "budgets") and flag_column == "chunked_prefill"
    for index, budget in enumerate([None, *budgets]):
        if budget is None:
            label = "off" if legacy_labels else "unlimited"
        elif legacy_labels and index == 1:
            label = "on"
        else:
            label = str(budget)
        mode = getattr(args, "mode", None) or (
            "compare" if flag_column is None else "ttft-long-compare"
        )
        with _condition_diagnostics(
                args, trace, mode=mode, config=label,
                token_budget=budget) as (diagnostic, clock):
            serve_kwargs = {**pool_kwargs, "diagnostic": diagnostic}
            if clock is not None:
                serve_kwargs["clock"] = clock
            results = serve_offline(
                model, cfg, trace, prefix_cache=False, round_robin=True,
                token_budget=budget, dtype=dtype, device=args.device,
                **serve_kwargs,
            )
        m = _metrics(results)
        if flag_column:
            row = [label, m["ttft_long_p50_s"], m["ttft_long_p95_s"]]
            if include_ttft_breakdown:
                row.extend(_ttft_breakdown_values(m))
            row.append(m["itl_p95_s"])
        else:
            row = [label, m["itl_p95_s"],
                   m["ttft_long_p50_s"], m["ttft_long_p95_s"]]
            if include_ttft_breakdown:
                row.extend(_ttft_breakdown_values(m))
        if include_prefill_metrics:
            row.extend(_prefill_values(m))
        if include_sample_counts:
            row.extend(_sample_values(m))
        rows.append(row)
    return rows


def _ttft_long_compare(args) -> dict:
    with pinned_threads(args.threads):
        model, cfg, dtype = _measurement_model(args)
        trace = _selected_trace(args)
        columns = [
            {"name": "token_budget"},
            {"name": "ttft_long_p50_s", "unit": "s"},
            {"name": "ttft_long_p95_s", "unit": "s"},
            *_ttft_breakdown_columns(),
            {"name": "itl_p95_other_s", "unit": "s"},
            *_prefill_columns(),
            *_sample_columns(),
        ]
        rows = _compare_rows(
            model, cfg, dtype, trace, args,
            config_column="token_budget", flag_column="token_budget",
            include_sample_counts=True, include_ttft_breakdown=True,
        )
        meta = _table_meta(args)
    return {"columns": columns, "rows": rows, "meta": meta}


def _compare(args) -> dict:
    with pinned_threads(args.threads):
        model, cfg, dtype = _measurement_model(args)
        trace = _selected_trace(args)
        columns = [
            {"name": "config"},
            {"name": "itl_p95_s", "unit": "s"},
            {"name": "ttft_long_p50_s", "unit": "s"},
            {"name": "ttft_long_p95_s", "unit": "s"},
        ]
        rows = _compare_rows(model, cfg, dtype, trace, args,
                             config_column="config", flag_column=None,
                             include_prefill_metrics=False)
        meta = _table_meta(args)
    return {"columns": columns, "rows": rows, "meta": meta}


def _combined_budget(args) -> tuple[dict, dict]:
    """하나의 예산 재생 결과로 ITL 표와 긴 요청 TTFT 표를 만든다."""
    with pinned_threads(args.threads):
        from mie.engine.paged_serve import serve_offline

        model, cfg, dtype = _measurement_model(args)
        trace = _selected_trace(args)
        pool_kwargs = _round_robin_pool_kwargs(trace)
        itl_columns = [
            {"name": "token_budget"},
            {"name": "itl_p50_s", "unit": "s"},
            {"name": "itl_p95_s", "unit": "s"},
            {"name": "itl_p99_s", "unit": "s"},
            {"name": "itl_max_s", "unit": "s"},
            *_prefill_columns(),
            *_sample_columns(),
        ]
        ttft_columns = [
            {"name": "token_budget"},
            {"name": "ttft_long_p50_s", "unit": "s"},
            {"name": "ttft_long_p95_s", "unit": "s"},
            *_ttft_breakdown_columns(),
            {"name": "itl_p95_other_s", "unit": "s"},
            *_prefill_columns(),
            *_sample_columns(),
        ]
        conditions = [None, *_comparison_budgets(args)]
        labels = ["unlimited" if budget is None else str(budget) for budget in conditions]
        indexed_conditions = list(enumerate(zip(labels, conditions)))
        offset = getattr(args, "_ch10_round_index", 0) % len(indexed_conditions)
        rotated_conditions = indexed_conditions[offset:] + indexed_conditions[:offset]
        rows_by_condition = {}
        for condition_index, (label, budget) in rotated_conditions:
            with _condition_diagnostics(
                    args, trace, mode="budget-combined", config=label,
                    token_budget=budget) as (diagnostic, clock):
                serve_kwargs = {**pool_kwargs, "diagnostic": diagnostic}
                if clock is not None:
                    serve_kwargs["clock"] = clock
                results = serve_offline(
                    model, cfg, trace, prefix_cache=False, round_robin=True,
                    chunked_prefill=budget is not None, token_budget=budget,
                    dtype=dtype, device=args.device, **serve_kwargs,
                )
            metrics = _metrics(results)
            between_max = metrics["prefill_tokens_between_max"]
            if budget is not None and between_max is not None \
                    and between_max > budget - 1:
                raise ValueError(
                    f"예산 {budget}의 간격 사이 prefill 최댓값이 예산−1을 넘는다: "
                    f"{between_max}"
                )
            itl_row = [
                label, metrics["itl_p50_s"], metrics["itl_p95_s"],
                metrics["itl_p99_s"], metrics["itl_max_s"],
                *_prefill_values(metrics), *_sample_values(metrics),
            ]
            ttft_row = [
                label, metrics["ttft_long_p50_s"], metrics["ttft_long_p95_s"],
                *_ttft_breakdown_values(metrics), metrics["itl_p95_s"],
                *_prefill_values(metrics), *_sample_values(metrics),
            ]
            rows_by_condition[condition_index] = (itl_row, ttft_row)
        itl_rows = [rows_by_condition[index][0] for index in range(len(conditions))]
        ttft_rows = [rows_by_condition[index][1] for index in range(len(conditions))]
        meta = _table_meta(args)
        meta["round_order"] = [[
            label for _index, (label, _budget) in rotated_conditions
        ]]
    return (
        {"columns": itl_columns, "rows": itl_rows, "meta": meta},
        {"columns": ttft_columns, "rows": ttft_rows, "meta": meta},
    )


def _run_budget_combined(args, parser) -> dict:
    """두 표를 각각 회차별로 중앙값 집계한 뒤 요청한 표를 반환한다."""
    if args.trials < 1:
        parser.error(f"--trials는 1 이상이어야 한다(받은 것: {args.trials})")
    pairs = []
    round_orders = []
    for trial in range(args.trials):
        args._ch10_round_index = trial
        pair = _combined_budget(args)
        pairs.append(pair)
        round_orders.append(pair[0]["meta"]["round_order"][0])
    if args.trials == 1:
        itl_table, ttft_table = pairs[0]
    else:
        from mie.report import median_trial_tables
        try:
            itl_table = median_trial_tables([pair[0] for pair in pairs])
            ttft_table = median_trial_tables([pair[1] for pair in pairs])
        except (KeyError, TypeError, ValueError) as error:
            parser.error(str(error))
    for table in (itl_table, ttft_table):
        table["meta"]["round_order"] = round_orders
    return itl_table if args.table_kind == "itl" else ttft_table


def _result_hit_rate(results) -> float:
    from mie.engine.paged_serve import DEFAULT_BLOCK_SIZE

    prompt_tokens = sum(result.prompt_len for result in results)
    if prompt_tokens <= 0:
        raise ValueError("적중률 계산에는 프롬프트 토큰이 필요하다")
    hit_tokens = sum(result.hit_blocks for result in results) * DEFAULT_BLOCK_SIZE
    return hit_tokens / prompt_tokens


def _prefix_chunked(args) -> dict:
    """prefix cache와 chunked prefill을 네 조건으로 비교한다."""
    with pinned_threads(args.threads):
        from mie.engine.paged_serve import serve_offline

        model, cfg, dtype = _measurement_model(args)
        trace = _selected_trace(args)
        pool_kwargs = _round_robin_pool_kwargs(trace)
        columns = [
            {"name": "config"},
            {"name": "itl_p50_s", "unit": "s"},
            {"name": "itl_p95_s", "unit": "s"},
            {"name": "itl_p99_s", "unit": "s"},
            {"name": "itl_max_s", "unit": "s"},
            {"name": "ttft_long_p50_s", "unit": "s"},
            {"name": "ttft_long_p95_s", "unit": "s"},
            {"name": "hit_rate", "unit": "ratio"},
        ]
        conditions = [
            ("off", False, None),
            ("prefix", True, None),
            ("chunked", False, 256),
            ("both", True, 256),
        ]
        indexed_conditions = list(enumerate(conditions))
        offset = getattr(args, "_ch10_round_index", 0) % len(indexed_conditions)
        rotated_conditions = indexed_conditions[offset:] + indexed_conditions[:offset]
        rows_by_condition = {}
        for condition_index, (label, prefix_cache, token_budget) in rotated_conditions:
            with _condition_diagnostics(
                    args, trace, mode="prefix-chunked", config=label,
                    token_budget=token_budget) as (diagnostic, clock):
                serve_kwargs = {**pool_kwargs, "diagnostic": diagnostic}
                if clock is not None:
                    serve_kwargs["clock"] = clock
                results = serve_offline(
                    model, cfg, trace, prefix_cache=prefix_cache,
                    chunked_prefill=token_budget is not None,
                    round_robin=True, token_budget=token_budget,
                    dtype=dtype, device=args.device, **serve_kwargs,
                )
            metrics = _metrics(results)
            rows_by_condition[condition_index] = [
                label, metrics["itl_p50_s"], metrics["itl_p95_s"],
                metrics["itl_p99_s"], metrics["itl_max_s"],
                metrics["ttft_long_p50_s"], metrics["ttft_long_p95_s"],
                _result_hit_rate(results),
            ]
        rows = [rows_by_condition[index] for index in range(len(conditions))]
        meta = _table_meta(args)
        meta["round_order"] = [[
            label for _index, (label, _prefix_cache, _token_budget) in rotated_conditions
        ]]
    return {"columns": columns, "rows": rows, "meta": meta}


def _run_prefix_chunked(args, parser) -> dict:
    """네 조건의 회차별 실행 순서를 회전하고 표 행 순서는 유지한다."""
    if args.trials < 1:
        parser.error(f"--trials는 1 이상이어야 한다(받은 것: {args.trials})")
    tables = []
    round_orders = []
    for trial in range(args.trials):
        args._ch10_round_index = trial
        table = _prefix_chunked(args)
        tables.append(table)
        round_orders.append(table["meta"]["round_order"][0])
    if args.trials == 1:
        table = tables[0]
    else:
        from mie.report import median_trial_tables
        try:
            table = median_trial_tables(tables)
        except (KeyError, TypeError, ValueError) as error:
            parser.error(str(error))
    table["meta"]["round_order"] = round_orders
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_ch10_chunked.py")
    parser.add_argument(
        "--mode", required=True,
        choices=[
            "itl-budget-sweep", "ttft-long-compare", "compare",
            "budget-combined", "prefix-chunked",
        ],
    )
    parser.add_argument("--budgets", default=None,
                        help="비교와 예산 sweep의 쉼표 목록(예: 512,256,64)")
    parser.add_argument("--token-budget", type=int, default=None,
                        help="하나의 비교 예산을 지정하는 레거시 인자")
    parser.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                        help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    parser.add_argument("--trace", default=None, help="측정에 사용할 JSONL 트레이스")
    parser.add_argument("--utilization", type=float, default=None,
                        help="도착 간격을 보정할 목표 이용률(0보다 크고 1 이하)")
    parser.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    parser.add_argument("--table-kind", choices=["itl", "ttft"], default=None,
                        help="budget-combined에서 출력할 표")
    trials.add_argument(parser)
    args = parser.parse_args(argv)

    if args.mode == "budget-combined":
        if not args.table_out:
            parser.error("--budget-combined에는 --table-out이 필요하다")
        if args.table_kind is None:
            parser.error("--budget-combined에는 --table-kind itl 또는 ttft가 필요하다")
        measure = None
    elif args.mode == "prefix-chunked":
        if not args.table_out:
            parser.error("--prefix-chunked에는 --table-out이 필요하다")
        measure = None
    elif args.mode == "itl-budget-sweep":
        if not args.budgets:
            parser.error("--itl-budget-sweep에는 --budgets가 필요하다")
        if not args.table_out:
            parser.error("--itl-budget-sweep에는 --table-out이 필요하다")
        measure = lambda: _itl_budget_sweep(args)
    else:
        if not args.table_out:
            parser.error(f"--{args.mode}에는 --table-out이 필요하다")
        if args.token_budget is not None and args.token_budget < 1:
            parser.error(f"--token-budget은 1 이상이어야 하다: {args.token_budget}")
        if args.mode == "ttft-long-compare":
            measure = lambda: _ttft_long_compare(args)
        else:
            measure = lambda: _compare(args)

    try:
        _prepare_command(args)
        if args.mode in {"budget-combined", "prefix-chunked"}:
            _prepare_rotated_measurement(args)
            _ensure_unlimited_warmup(args)
        if args.mode == "budget-combined":
            table = _run_budget_combined(args, parser)
        elif args.mode == "prefix-chunked":
            table = _run_prefix_chunked(args, parser)
        else:
            table = trials.run_trials(parser, args.trials, measure)
    except ValueError as exc:
        parser.error(str(exc))
    _emit(table, args.table_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())