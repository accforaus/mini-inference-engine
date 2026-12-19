"""오프라인 트레이스 재생 서빙(가상 시계)."""

import statistics
import time

from mie.engine.engine import Engine
from mie.engine.request import FINISHED

__all__ = ["replay_offline"]


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    rank = -(-95 * len(ordered) // 100)
    return float(ordered[rank - 1])


def replay_offline(model, requests, scheduler, *, step_cost_ns: int | None = None) -> dict:
    """가상 시계로 요청을 도착 순서대로 넣고 iteration마다 한 단계를 실행한다.

    step_cost_ns를 주면 iteration 비용을 그 값(ns)으로 고정한다(시험용).
    주지 않으면 실제 엔진 단계 시간을 재서 가상 시계를 그만큼 진행한다.
    """
    if not requests:
        raise ValueError("재생할 요청이 비어 있다")
    if step_cost_ns is not None and step_cost_ns <= 0:
        raise ValueError(f"step_cost_ns는 양수여야 하다: {step_cost_ns}")

    engine = Engine(model)
    pending = sorted(requests, key=lambda r: (r.arrival, r.id))
    origin = float(pending[0].arrival)
    clock = origin
    idx = 0
    logs: dict[int, dict] = {}
    iterations = 0
    batch_sizes: list[int] = []

    while idx < len(pending) or scheduler.waiting or scheduler.running:
        if not scheduler.waiting and not scheduler.running and idx < len(pending):
            clock = max(clock, float(pending[idx].arrival))
        while idx < len(pending) and float(pending[idx].arrival) <= clock + 1e-12:
            scheduler.submit(pending[idx])
            idx += 1
        batch = scheduler.schedule()
        if not batch:
            if idx < len(pending):
                clock = max(clock, float(pending[idx].arrival))
                continue
            break

        iterations += 1
        batch_sizes.append(len(batch))
        start = clock
        for r in batch:
            if r.id not in logs:
                logs[r.id] = {
                    "id": r.id, "arrival": float(r.arrival), "start": start,
                    "first_token": None, "finish": None, "tokens": None,
                }
        if step_cost_ns is None:
            t0 = time.perf_counter_ns()
            engine.step(batch)
            duration_s = (time.perf_counter_ns() - t0) / 1e9
        else:
            engine.step(batch)
            duration_s = step_cost_ns / 1e9
        clock = start + duration_s
        for r in batch:
            entry = logs[r.id]
            if entry["first_token"] is None and r.generated:
                entry["first_token"] = clock
            if r.status == FINISHED:
                entry["finish"] = clock

    rows = []
    for rid in sorted(logs):
        entry = logs[rid]
        finish = entry["finish"]
        first_token = entry["first_token"]
        if finish is None or first_token is None:
            raise ValueError(f"요청 {rid}가 끝나지 않았다")
        tokens = entry.get("tokens")
        entry["tokens"] = tokens if tokens is not None else len(
            next((r.generated for r in requests if r.id == rid), [])
        )
        row = {
            "id": rid,
            "arrival": entry["arrival"],
            "start": entry["start"],
            "first_token": first_token,
            "finish": finish,
            "e2e": finish - entry["arrival"],
            "ttft": first_token - entry["arrival"],
            "tokens": entry["tokens"],
        }
        rows.append(row)

    e2e = [row["e2e"] for row in rows]
    ttft = [row["ttft"] for row in rows]
    n = len(rows)
    last_finish = max(row["finish"] for row in rows)
    time_s = last_finish - origin
    if time_s <= 0:
        raise ValueError(f"측정 시간이 0 이하다: {time_s}")
    summary = {
        "n": n,
        "time_s": time_s,
        "throughput_req_s": n / time_s,
        "p50_e2e_s": float(statistics.median(e2e)),
        "p95_e2e_s": _p95(e2e),
        "p95_ttft_s": _p95(ttft),
        "utilization": sum(batch_sizes) / (iterations * scheduler.max_batch),
        "iterations": iterations,
    }
    return {"requests": rows, "summary": summary}
