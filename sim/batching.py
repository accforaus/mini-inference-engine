"""연속 배칭 시뮬레이터와 벡터용 기준 구현.

단계 비용은 사용자가 주는 가정값이다. 요청은 dict(id, arrival, output_len[, prompt_ids])다.
"""

import argparse
import json
import math
import statistics
import sys

from sim.prng import Mulberry32

__all__ = [
    "generate_workload",
    "generate_fixed_mean_workload",
    "simulate_static",
    "simulate_continuous",
    "summarize_latency",
    "static_waste_rate",
]

LENGTH_DISTS = ("fixed", "narrow", "lognormal", "wide")


def _draw_length(rng: Mulberry32, length_dist: str) -> int:
    if length_dist == "fixed":
        return 32
    if length_dist == "narrow":
        return 28 + (rng.next_u32() % 8)
    if length_dist == "wide":
        return 1 + (rng.next_u32() % 256)
    if length_dist == "lognormal":
        u1 = max(rng.next_float(), 1e-12)
        u2 = rng.next_float()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        value = int(round(math.exp(math.log(32.0) + 0.8 * z)))
        return max(1, min(512, value))
    raise ValueError(f"길이 분포는 {', '.join(LENGTH_DISTS)} 중 하나여야 하다: {length_dist!r}")


def generate_workload(seed: int, rate: float, length_dist: str, *, n: int = 64,
                      prompt_len: int = 8) -> list[dict]:
    if not isinstance(rate, (int, float)) or isinstance(rate, bool) or not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"rate는 양수여야 하다: {rate!r}")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError(f"n은 1 이상의 정수여야 하다: {n!r}")
    if not isinstance(prompt_len, int) or isinstance(prompt_len, bool) or prompt_len < 1:
        raise ValueError(f"prompt_len은 1 이상의 정수여야 하다: {prompt_len!r}")
    if length_dist not in LENGTH_DISTS:
        raise ValueError(f"길이 분포는 {', '.join(LENGTH_DISTS)} 중 하나여야 하다: {length_dist!r}")

    arrivals = Mulberry32(seed)
    lengths = Mulberry32((seed ^ 0x9E3779B9) & 0xFFFFFFFF)
    prompts = Mulberry32((seed ^ 0x85EBCA6B) & 0xFFFFFFFF)

    rows = []
    t = 0.0
    for i in range(n):
        if i > 0:
            u = arrivals.next_float()
            t += -math.log(1.0 - u) / rate
        output_len = _draw_length(lengths, length_dist)
        prompt_ids = [1 + (prompts.next_u32() % 1000) for _ in range(prompt_len)]
        rows.append({
            "id": i,
            "arrival": round(t, 6),
            "output_len": output_len,
            "prompt_ids": prompt_ids,
        })
    return rows


def _integerize_fixed_mean(values: list[float], target_total: int) -> list[int]:
    result = [max(1, math.floor(value)) for value in values]
    difference = target_total - sum(result)
    order = sorted(
        range(len(values)),
        key=lambda index: (values[index] - math.floor(values[index]), values[index]),
        reverse=True,
    )
    while difference > 0:
        for index in order:
            if difference == 0:
                break
            result[index] += 1
            difference -= 1
    while difference < 0:
        candidates = [index for index in order if result[index] > 1]
        if not candidates:
            raise ValueError("고정 평균을 양의 정수 길이로 표현할 수 없다")
        for index in candidates:
            if difference == 0:
                break
            result[index] -= 1
            difference += 1
    return result


def generate_fixed_mean_workload(
    seed: int, rate: float, length_dist: str, *, n: int = 64,
    prompt_len: int = 8, mean_output_len: int = 32,
) -> list[dict]:
    """원래 길이를 목표 평균에 맞춰 스케일하고 정수화한 뒤 합을 맞춰 평균을 고정한다.

    스케일·정수화·합 보정으로 분포의 모양과 분산이 원래와 달라진다.
    """
    if type(mean_output_len) is not int or mean_output_len < 1:
        raise ValueError(f"mean_output_len은 1 이상의 정수여야 하다: {mean_output_len!r}")
    rows = generate_workload(seed, rate, length_dist, n=n, prompt_len=prompt_len)
    if length_dist == "fixed":
        lengths = [mean_output_len] * n
    else:
        raw_lengths = [row["output_len"] for row in rows]
        scale = mean_output_len / statistics.fmean(raw_lengths)
        lengths = _integerize_fixed_mean(
            [length * scale for length in raw_lengths], n * mean_output_len,
        )
    for row, output_len in zip(rows, lengths):
        row["output_len"] = output_len
    return rows


def _validate_requests(reqs, max_batch, step_cost):
    if not isinstance(max_batch, int) or isinstance(max_batch, bool) or max_batch < 1:
        raise ValueError(f"max_batch는 1 이상이어야 하다: {max_batch!r}")
    if not isinstance(step_cost, (int, float)) or isinstance(step_cost, bool) \
            or not math.isfinite(step_cost) or step_cost <= 0:
        raise ValueError(f"step_cost는 양수여야 하다: {step_cost!r}")
    if not reqs:
        raise ValueError("요청 목록이 비어 있다")
    for r in reqs:
        if r["output_len"] < 1:
            raise ValueError(f"output_len은 1 이상이어야 하다: {r!r}")


def simulate_static(reqs: list[dict], *, max_batch: int, step_cost: float = 1.0) -> dict:
    """StaticScheduler와 같은 입장 규칙을 사건 기반으로 계산한다.

    배치가 빈 시점에 그때까지 도착한 대기 요청만 도착 순서로 최대 max_batch개 넣는다.
    다음 요청의 도착을 기다려 배치를 채우지 않는다.
    """
    _validate_requests(reqs, max_batch, step_cost)
    ordered = sorted(reqs, key=lambda r: (r["arrival"], r["id"]))
    results = {}
    idx = 0
    waiting: list[dict] = []
    t = float(ordered[0]["arrival"])
    makespan = 0.0
    while idx < len(ordered) or waiting:
        while idx < len(ordered) and float(ordered[idx]["arrival"]) <= t + 1e-12:
            waiting.append(ordered[idx])
            idx += 1
        if not waiting:
            t = max(t, float(ordered[idx]["arrival"]))
            continue
        chunk = waiting[:max_batch]
        waiting = waiting[max_batch:]
        start = t
        end = start + max(r["output_len"] for r in chunk) * step_cost
        for r in chunk:
            results[r["id"]] = {
                "id": r["id"],
                "arrival": float(r["arrival"]),
                "start": start,
                "finish": start + r["output_len"] * step_cost,
            }
        t = end
        makespan = max(makespan, end)
    return {"makespan": makespan, "requests": [results[r["id"]] for r in reqs]}


def simulate_continuous(reqs: list[dict], *, max_batch: int, step_cost: float = 1.0) -> dict:
    _validate_requests(reqs, max_batch, step_cost)
    ordered = sorted(reqs, key=lambda r: (r["arrival"], r["id"]))
    idx = 0
    waiting: list[dict] = []
    active: list[dict] = []
    results: dict[int, dict] = {}
    t = float(ordered[0]["arrival"])
    while idx < len(ordered) or waiting or active:
        while idx < len(ordered) and float(ordered[idx]["arrival"]) <= t + 1e-12:
            waiting.append(ordered[idx])
            idx += 1
        while len(active) < max_batch and waiting:
            r = waiting.pop(0)
            active.append({"req": r, "remaining": int(r["output_len"]), "start": t})
            results[r["id"]] = {
                "id": r["id"],
                "arrival": float(r["arrival"]),
                "start": t,
                "finish": None,
            }
        if not active:
            if idx >= len(ordered):
                break
            t = max(t, float(ordered[idx]["arrival"]))
            continue
        next_t = t + step_cost
        still = []
        for a in active:
            a["remaining"] -= 1
            if a["remaining"] <= 0:
                results[a["req"]["id"]]["finish"] = next_t
            else:
                still.append(a)
        active = still
        t = next_t
    return {
        "makespan": max((row["finish"] for row in results.values()), default=0.0),
        "requests": [results[r["id"]] for r in reqs],
    }


def summarize_latency(samples: list[float]) -> dict:
    if not samples:
        raise ValueError("지연 표본이 비어 있다")
    ordered = sorted(float(v) for v in samples)
    rank = -(-95 * len(ordered) // 100)
    return {
        "n": len(ordered),
        "p50": float(statistics.median(ordered)),
        "p95": float(ordered[rank - 1]),
    }


def static_waste_rate(lengths: list[int]) -> float:
    """정적 배칭 낭비율 = 1 - sum_i(n_i) / (B * max_i(n_i))."""
    if not lengths:
        raise ValueError("길이 목록이 비어 있다")
    max_len = max(lengths)
    if any(v <= 0 for v in lengths) or max_len <= 0:
        raise ValueError(f"길이는 양수여야 하다: {lengths!r}")
    return 1.0 - sum(lengths) / (len(lengths) * max_len)


def _example_table(seed: int, rate: float, length_dist: str, n: int, max_batch: int,
                   step_cost: float, prompt_len: int = 8) -> dict:
    workload = generate_workload(seed, rate, length_dist, n=n, prompt_len=prompt_len)
    columns = [
        {"name": "scheduler"},
        {"name": "requests", "unit": "count"},
        {"name": "makespan", "unit": "s"},
        {"name": "p50_e2e", "unit": "s"},
        {"name": "p95_e2e", "unit": "s"},
    ]
    rows = []
    for name, sim in (
        ("static", simulate_static(workload, max_batch=max_batch, step_cost=step_cost)),
        ("continuous", simulate_continuous(workload, max_batch=max_batch, step_cost=step_cost)),
    ):
        e2e = [r["finish"] - r["arrival"] for r in sim["requests"]]
        summary = summarize_latency(e2e)
        rows.append([name, len(workload), sim["makespan"], summary["p50"], summary["p95"]])
    return {"columns": columns, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sim.batching", description="연속 배칭 시뮬레이터")
    parser.add_argument("--example", action="store_true", help="기본 예시 부하 표를 낸다")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rate", type=float, default=2.0)
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--len-dist", default="lognormal", choices=list(LENGTH_DISTS))
    parser.add_argument("--prompt-len", type=int, default=8)
    parser.add_argument("--max-batch", type=int, default=4)
    parser.add_argument("--step-cost", type=float, default=1.0,
                        help="단계 비용(가정값, 초)")
    parser.add_argument("--table-out", default=None,
                        help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    args = parser.parse_args(argv)
    try:
        table = _example_table(args.seed, args.rate, args.len_dist, args.n,
                               args.max_batch, args.step_cost, args.prompt_len)
    except (TypeError, ValueError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 2
    if args.table_out:
        from mie import report

        try:
            report.write_table(args.table_out, table["columns"], table["rows"])
        except ValueError as e:
            print(f"오류: {e}", file=sys.stderr)
            return 1
    print(json.dumps(table, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
