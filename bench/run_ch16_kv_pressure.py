"""ch16 KV 압력: 같은 바이트 예산으로 도착률별 replay 관찰.

관찰자는 엔진의 allocator와 scheduler의 대기열만 읽고, replay의 할당·선점
결정은 기존 구현에 맡긴다. 공식 명령은 회차 중앙값을 낸다.
"""

from __future__ import annotations

import argparse
import math
import sys

from bench import loadgen, sysinfo, trials
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count
from mie.cli import _load_engine_and_tokenizer, _parse_byte_size
from mie.engine import offline
from mie.engine.request import Request
from mie.engine.scheduler import ContinuousScheduler
from mie.report import write_table

KV_PRESSURE_COLUMNS = [
    "rate", "kv_budget", "n", "completed", "errors", "block_usage_max",
    "queue_length_max", "preemptions", "recomputed_tokens", "p95_ttft_ms",
    "threads",
]
DEFAULT_MODEL = "smollm2-135m"
MAX_BATCH = 8
BLOCK_SIZE = 16


class ObservedScheduler(ContinuousScheduler):
    """대기열 길이만 관찰하는 ContinuousScheduler 서브클래스."""

    def __init__(self, *args, **kwargs):
        self.queue_length_max = 0
        super().__init__(*args, **kwargs)
        self._observe_queue()

    def _observe_queue(self) -> None:
        self.queue_length_max = max(self.queue_length_max, len(self.waiting))

    def submit(self, request: Request) -> None:
        self._observe_queue()
        try:
            return super().submit(request)
        finally:
            self._observe_queue()

    def schedule(self, *, skip: frozenset[int] = frozenset()) -> list[Request]:
        self._observe_queue()
        try:
            return super().schedule(skip=skip)
        finally:
            self._observe_queue()

    def preempt_latest(self) -> Request | None:
        self._observe_queue()
        try:
            return super().preempt_latest()
        finally:
            self._observe_queue()


class ObservedOfflineEngine(offline._OfflineEngine):
    """실제 allocator 사용 블록 수만 관찰하는 오프라인 엔진 서브클래스."""

    last_instance = None

    def __init__(self, *args, **kwargs):
        self.block_usage_max = 0.0
        super().__init__(*args, **kwargs)
        type(self).last_instance = self

    def _observe_blocks(self) -> None:
        if self._allocator is None or self.num_blocks is None:
            return
        usage = self._allocator.usage()
        self.block_usage_max = max(
            self.block_usage_max, len(usage) / self.num_blocks,
        )

    def prepare(self, request: Request) -> None:
        try:
            return super().prepare(request)
        finally:
            self._observe_blocks()

    def release(self, request_id: int) -> None:
        self._observe_blocks()
        return super().release(request_id)

    def step(self, requests: list[Request]) -> dict[int, int]:
        try:
            return super().step(requests)
        finally:
            self._observe_blocks()


def replay_observed(model, requests, scheduler, **kwargs) -> dict:
    """엔진 클래스만 임시로 교체하고 예외 후에도 반드시 원본을 복원한다."""
    original = offline._OfflineEngine
    ObservedOfflineEngine.last_instance = None
    offline._OfflineEngine = ObservedOfflineEngine
    try:
        return offline.replay_offline(model, requests, scheduler, **kwargs)
    finally:
        offline._OfflineEngine = original


def parse_rates(text: str) -> list[float]:
    """공식 record에 필요한 세 단계 이상의 도착률을 읽는다."""
    rates = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            raise ValueError(f"빈 도착률 항목: {text!r}")
        try:
            rate = float(token)
        except ValueError as exc:
            raise ValueError(f"도착률이 수가 아니다: {token!r}") from exc
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"도착률은 0보다 큰 유한수여야 한다: {rate}")
        rates.append(rate)
    if len(rates) < 3:
        raise ValueError("KV 압력 record는 3단계 이상의 도착률이 필요하다")
    return rates


def parse_budget(text: str) -> int:
    return _parse_byte_size(text)


def _pool_num_blocks(model, requests, budget: int) -> int:
    return offline._pool_size(
        requests, kv="paged", block_size=BLOCK_SIZE, budget=budget,
        budget_kind="bytes", per_token=offline._per_token(model), num_blocks=None,
    )


def _request(row: dict) -> Request:
    return Request(
        int(row["id"]), float(row["arrival"]), list(row["prompt_ids"]),
        int(row["output_len"]),
    )


def _is_pressure_error(error: ValueError) -> bool:
    message = str(error)
    return (
        "KV 예산이 부족해 요청을 끝낼 수 없다" in message
        or "가 필요로 하는 블록 수를 풀이 담을 수 없다" in message
    )


def _engine_observation() -> tuple[float, int | None]:
    engine = ObservedOfflineEngine.last_instance
    if engine is None:
        return 0.0, None
    return engine.block_usage_max, engine.num_blocks


def _row_from_result(rate, budget, requests, scheduler, result, threads, thread_env):
    summary = result["summary"]
    block_usage, _num_blocks = _engine_observation()
    p95_s = summary.get("p95_ttft_s")
    p95_null_reasons = []
    if p95_s is None:
        p95_null_reasons.append({
            "column": "p95_ttft_ms",
            "reason": "offline p95 is null",
        })
    return {
        "rate": rate,
        "kv_budget": budget,
        "n": summary["n"],
        "completed": summary["n"],
        "errors": 0,
        "block_usage_max": block_usage,
        "queue_length_max": scheduler.queue_length_max,
        "preemptions": summary.get("preemptions", scheduler.preemptions),
        "recomputed_tokens": summary.get(
            "recomputed_tokens", getattr(scheduler, "recomputed_tokens", 0),
        ),
        "p95_ttft_ms": None if p95_s is None else p95_s * 1000.0,
        "threads": threads,
        "thread_env": thread_env,
        "p95_null_reasons": p95_null_reasons,
    }


def _row_from_pressure_error(rate, budget, requests, scheduler, threads, thread_env):
    completed = sum(
        len(request.generated) >= request.output_len for request in requests
    )
    block_usage, _num_blocks = _engine_observation()
    return {
        "rate": rate,
        "kv_budget": budget,
        "n": len(requests),
        "completed": completed,
        "errors": len(requests) - completed,
        "block_usage_max": block_usage,
        "queue_length_max": scheduler.queue_length_max,
        "preemptions": scheduler.preemptions,
        "recomputed_tokens": getattr(scheduler, "recomputed_tokens", 0),
        "p95_ttft_ms": None,
        "threads": threads,
        "thread_env": thread_env,
        "p95_null_reasons": [{
            "column": "p95_ttft_ms",
            "reason": "KV pressure error",
        }],
    }


def run_sweep(
    trace_path, rates, kv_budget: int, *, model=None,
    model_name: str = DEFAULT_MODEL, threads: int = DEFAULT_THREADS,
):
    """도착률별 행과 공통 sidecar meta를 반환한다."""
    if len(rates) < 3:
        raise ValueError("KV 압력 record는 3단계 이상의 도착률이 필요하다")
    header, raw_requests = loadgen.load_trace(trace_path)
    base_rate = header.get("rate")
    with pinned_threads(threads):
        if model is None:
            model, _cfg, _tokenizer = _load_engine_and_tokenizer(
                model_name, "fp32", "cpu",
            )
        thread_meta = loadgen.thread_metadata(threads)
        scaled_requests = [
            [
                _request(row)
                for row in loadgen.scale_arrivals(
                    raw_requests, base_rate=base_rate, target_rate=rate,
                )
            ]
            for rate in rates
        ]
        num_blocks = _pool_num_blocks(model, scaled_requests[0], kv_budget)
        rows = []
        for rate, requests in zip(rates, scaled_requests):
            scheduler = ObservedScheduler(
                max_batch=MAX_BATCH, kv="paged", block_size=BLOCK_SIZE,
                kv_budget=kv_budget, admission="current",
                preempt_on_pressure=True,
            )
            try:
                result = replay_observed(
                    model, requests, scheduler, step_cost_ns=None,
                    kv="paged", block_size=BLOCK_SIZE, kv_budget=kv_budget,
                    num_blocks=num_blocks, summary_contract="ch09",
                )
            except ValueError as error:
                if not _is_pressure_error(error):
                    raise
                rows.append(_row_from_pressure_error(
                    rate, kv_budget, requests, scheduler,
                    thread_meta["threads"], thread_meta["thread_env"],
                ))
            else:
                rows.append(_row_from_result(
                    rate, kv_budget, requests, scheduler, result,
                    thread_meta["threads"], thread_meta["thread_env"],
                ))
    meta = {
        "kv_budget": kv_budget,
        "axis_columns": ["rate", "kv_budget", "n"],
        "block_size": BLOCK_SIZE,
        "num_blocks": num_blocks,
        "budget_kind": "bytes",
        "observers": {
            "scheduler": "ObservedScheduler",
            "engine": "ObservedOfflineEngine",
        },
        "scheduler": {
            "class": "ObservedScheduler",
            "base_class": "ContinuousScheduler",
            "max_batch": MAX_BATCH,
            "kv": "paged",
            "admission": "current",
            "preempt_on_pressure": True,
        },
        "thread_env": thread_meta["thread_env"],
    }
    return rows, meta


def main(
    trace, rates_text, budget_text, table_out=None,
    threads=DEFAULT_THREADS, model_name=DEFAULT_MODEL,
) -> int:
    try:
        rates = parse_rates(rates_text)
        budget = parse_budget(budget_text)
    except ValueError as error:
        print(f"KV 압력 입력을 읽을 수 없다: {error}", file=sys.stderr)
        return 1
    server_load = {}
    try:
        server_load["start"] = sysinfo.server_load_snapshot()
        rows, meta = run_sweep(
            trace, rates, budget, threads=threads, model_name=model_name,
        )
        server_load["end"] = sysinfo.server_load_snapshot()
    except (loadgen.LoadgenError, OSError, RuntimeError, ValueError) as error:
        print(f"ch16 KV 압력 실행에 실패했다: {error}", file=sys.stderr)
        return 1
    for row in rows:
        print(row)
    if table_out is not None:
        try:
            raw_rows = [
                {name: row[name] for name in KV_PRESSURE_COLUMNS}
                for row in rows
            ]
            p95_null_reasons = [
                {"rate": row["rate"], **reason}
                for row in rows
                for reason in row.get("p95_null_reasons", [])
            ]
            path = write_table(
                table_out, [{"name": name} for name in KV_PRESSURE_COLUMNS],
                [[row[name] for name in KV_PRESSURE_COLUMNS] for row in rows],
                {
                    **meta,
                    "kv_pressure_trials": [raw_rows],
                    "p95_null_reasons": p95_null_reasons,
                    "server_load": server_load,
                },
            )
        except (ValueError, OSError) as error:
            print(f"표를 쓸 수 없다: {error}", file=sys.stderr)
            return 1
        print(f"표: {path}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ch16 같은 KV 예산의 도착률 스윕")
    parser.add_argument("--trace", default="bench/traces/ch08.jsonl")
    parser.add_argument("--rates", default="1,2,4", help="3단계 이상의 도착률 목록")
    parser.add_argument("--kv-budget", required=True, help="바이트 예산(예: 1MiB, 4MiB)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--table-out", default=None)
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS)
    trials.add_argument(parser)
    return parser


def _cli(argv=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.trials != 1:
        return trials.run_command(
            _cli, argv, args, parser, merge_ch16_meta=True,
        )
    try:
        parse_rates(args.rates)
        parse_budget(args.kv_budget)
    except ValueError as error:
        parser.error(str(error))
    return main(
        args.trace, args.rates, args.kv_budget, table_out=args.table_out,
        threads=args.threads, model_name=args.model,
    )


if __name__ == "__main__":
    sys.exit(_cli())
