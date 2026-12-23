"""ch08 트레이스와 오프라인 재생 기록에서 계산하는 순수 지표."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from numbers import Real

from mie.stats import MEDIAN_MIN_N, P95_MIN_N

__all__ = [
    "trace_summary",
    "little_law_check",
    "queue_breakdown",
]


def _number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{name}는 유한한 숫자가 아니다: {value!r}")
    return float(value)


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)
    return ordered[rank - 1]


def trace_summary(rows: Iterable[dict]) -> dict:
    """도착 시각과 출력 길이를 실제 표본으로 요약한다."""
    rows = list(rows)
    if not rows:
        raise ValueError("트레이스에 요청이 없다")
    arrivals = [_number(row["arrival"], "arrival") for row in rows]
    lengths = [row["output_len"] for row in rows]
    if any(type(length) is not int or length < 1 for length in lengths):
        raise ValueError("output_len은 1 이상의 정수여야 한다")
    ordered = sorted(enumerate(rows), key=lambda item: (arrivals[item[0]], item[0]))
    ordered_arrivals = [arrivals[index] for index, _row in ordered]
    longest_index, longest = max(
        ordered, key=lambda item: (item[1]["output_len"], -item[0])
    )
    longest_arrival_ordinal = next(
        ordinal for ordinal, (index, _row) in enumerate(ordered, 1)
        if index == longest_index
    )
    mean_interval = None
    if len(ordered_arrivals) > 1:
        mean_interval = (
            ordered_arrivals[-1] - ordered_arrivals[0]
        ) / (len(ordered_arrivals) - 1)
    return {
        "request_count": len(rows),
        "last_arrival": max(arrivals),
        "mean_arrival_interval": mean_interval,
        "mean_output_len": statistics.fmean(lengths),
        "median_output_len": float(statistics.median(lengths)),
        "p95_output_len": _p95([float(length) for length in lengths]),
        "max_output_len": max(lengths),
        "longest_request_id": longest["id"],
        "longest_request_arrival": arrivals[longest_index],
        "longest_request_arrival_ordinal": longest_arrival_ordinal,
        "longest_request_arrival_index": longest_arrival_ordinal - 1,
    }


def little_law_check(
    rows: Iterable[dict], observation_start: Real, observation_end: Real,
) -> dict:
    """관측 구간의 도착·완료 사건을 적분해 Little law를 검산한다."""
    rows = list(rows)
    start = _number(observation_start, "observation_start")
    end = _number(observation_end, "observation_end")
    if end <= start:
        raise ValueError("observation_end는 observation_start보다 커야 한다")

    events: list[tuple[float, int]] = []
    active_at_start = 0
    completed = []
    trailing = []
    for row in rows:
        request_id = row["id"]
        arrival = _number(row["arrival"], "arrival")
        finish_value = row.get("finish")
        finish = None if finish_value is None else _number(finish_value, "finish")
        if finish is not None and finish < arrival:
            raise ValueError(f"요청 {request_id}의 finish가 arrival보다 빠르다")
        if arrival <= end and (finish is None or finish > end):
            trailing.append(request_id)
        if finish is not None and start < finish <= end:
            completed.append(row)

        if arrival < start and (finish is None or finish > start):
            active_at_start += 1
        if start <= arrival < end:
            events.append((arrival, 1))
        if finish is not None and (
            start < finish <= end or (arrival == finish == start)
        ):
            events.append((finish, -1))

    events.sort(key=lambda event: event[0])
    integrated_request_time = 0.0
    current_time = start
    concurrency = active_at_start
    index = 0
    while index < len(events):
        event_time = events[index][0]
        integrated_request_time += concurrency * (event_time - current_time)
        while index < len(events) and events[index][0] == event_time:
            concurrency += events[index][1]
            index += 1
        current_time = event_time
    integrated_request_time += concurrency * (end - current_time)

    duration = end - start
    time_average_concurrency = integrated_request_time / duration
    throughput = len(completed) / duration
    if completed:
        mean_e2e = statistics.fmean(
            _number(row["finish"], "finish") - _number(row["arrival"], "arrival")
            for row in completed
        )
    else:
        mean_e2e = None
    lambda_w = throughput * mean_e2e if mean_e2e is not None else 0.0
    residual = time_average_concurrency - lambda_w
    trailing = sorted(trailing)
    clipped = bool(trailing) or any(
        _number(row["arrival"], "arrival") < start
        or (row.get("finish") is not None and _number(row["finish"], "finish") > end)
        for row in rows
    )
    note = (
        "관측 구간의 시작·끝을 사용해 도착·완료 사건을 적분한다. "
        f"clipped_observation={str(clipped).lower()}. "
        f"끝 잔여 요청 ID: trailing_request_ids={trailing if trailing else '없음'}"
    )
    return {
        "observation_start": start,
        "observation_end": end,
        "completed_requests": len(completed),
        "throughput_req_s": throughput,
        "mean_e2e_s": mean_e2e,
        "time_average_concurrency": time_average_concurrency,
        "lambda_w": lambda_w,
        "law_residual": residual,
        "law_holds": math.isclose(
            time_average_concurrency, lambda_w, rel_tol=1e-9, abs_tol=1e-9,
        ),
        "trailing_request_ids": trailing,
        "note": note,
        "integrated_request_time": integrated_request_time,
        "clipped_observation": clipped,
    }


def _distribution(samples: list[float]) -> dict:
    ordered = sorted(samples)
    n = len(ordered)
    return {
        "samples": samples,
        "n": n,
        "p50": float(statistics.median(ordered)) if n >= MEDIAN_MIN_N else None,
        "p95": _p95(ordered) if n >= P95_MIN_N else None,
        "max": ordered[-1] if ordered else None,
    }


def queue_breakdown(rows) -> dict:
    """스케줄러별로 대기·첫 실행·TPOT 표본을 분리한다."""
    if isinstance(rows, Mapping):
        grouped = {name: list(items) for name, items in rows.items()}
    else:
        grouped = {}
        for row in rows:
            grouped.setdefault(row.get("scheduler", "continuous"), []).append(row)

    result = {}
    for scheduler, items in grouped.items():
        waits = []
        first_executions = []
        tpot_values = []
        for row in items:
            arrival = _number(row["arrival"], "arrival")
            start = _number(row["start"], "start")
            first_token_value = row.get("first_token")
            finish_value = row.get("finish")
            waits.append(start - arrival)
            if first_token_value is not None:
                first_token = _number(first_token_value, "first_token")
                first_executions.append(first_token - start)
                tokens = row.get("tokens")
                if tokens is not None and finish_value is not None and tokens > 1:
                    finish = _number(finish_value, "finish")
                    tpot_values.append((finish - first_token) / (tokens - 1))
        result[scheduler] = {
            "wait": _distribution(waits),
            "first_execution": _distribution(first_executions),
            "tpot": _distribution(tpot_values),
        }
    return result
