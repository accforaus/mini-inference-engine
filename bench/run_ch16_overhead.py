"""Measure ch16 serving overhead with two self-owned local servers."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from statistics import median

from bench import loadgen, sysinfo, trials
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count
from mie.report import write_table

ROOT = Path(__file__).resolve().parents[1]

OVERHEAD_COLUMNS = [
    "metrics", "round", "n", "completed", "errors", "throughput_req_s",
    "p50_ttft_ms", "p95_ttft_ms", "threads", "delta_metric",
    "delta_pct_median", "delta_pct_min", "delta_pct_max", "sign_flipped",
]
DELTA_METRICS = ("throughput_req_s", "p50_ttft_ms", "p95_ttft_ms")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _stop_mie(process) -> None:
    """Stop only the subprocess returned by ``_start_server``."""
    if process is None:
        return
    if process.poll() is None:
        os.kill(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.kill(process.pid, signal.SIGKILL)
        process.wait(timeout=10)
    if process.stdout is not None:
        process.stdout.close()


def _start_server(metrics: bool, model: str, threads: int):
    """Start a loopback mie server and return its process and local URL."""
    port = _free_port()
    command = [
        sys.executable, "-m", "mie.cli", "serve", "--http",
        "--host", "127.0.0.1", "--port", str(port),
        "--model", model, "--threads", str(threads),
    ]
    if metrics:
        command.append("--metrics")
    process = subprocess.Popen(
        command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True,
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 300
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                output = process.stdout.read() if process.stdout is not None else ""
                raise RuntimeError(f"mie server exited before readiness: {output.strip()}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    return process, url
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("mie server did not become ready")
    except Exception:
        _stop_mie(process)
        raise


def _execute(metrics: bool, round_number: int, warmup: bool, args, requests):
    """하나의 서버 실행을 수행하고 원 summary와 결과를 기록한다."""
    process, url = _start_server(metrics, args.model, args.threads)
    try:
        results, elapsed = loadgen.replay(requests, url)
    finally:
        _stop_mie(process)
    summary = loadgen.summarize_results(results, elapsed)
    record = {
        "round": round_number,
        "metrics": metrics,
        "warmup": warmup,
        "summary": summary,
        "results": results,
        "threads": loadgen.thread_metadata(args.threads)["threads"],
    }
    print(json.dumps({
        "round": round_number,
        "metrics": metrics,
        "warmup": warmup,
        **summary,
    }, ensure_ascii=False))
    return record


def _calculate_pair_deltas(runs: list[dict]):
    """각 쌍의 on−off 차이와 지표별 null 사유를 계산한다."""
    by_round: dict[int, dict[bool, dict]] = {}
    for run in runs:
        by_round.setdefault(run["round"], {})[run["metrics"]] = run

    pair_deltas = []
    null_reasons = {name: [] for name in DELTA_METRICS}
    for round_number in sorted(by_round):
        pair = by_round[round_number]
        off = pair[False]["summary"]
        on = pair[True]["summary"]
        deltas = {}
        pair_reasons = {}
        for name in DELTA_METRICS:
            off_value = off.get(name)
            on_value = on.get(name)
            reasons = []
            if off_value is None:
                reasons.append("off measurement is null")
            if on_value is None:
                reasons.append("on measurement is null")
            if off_value is not None and off_value == 0:
                reasons.append("off denominator is zero")
            pair_reasons[name] = reasons
            if reasons:
                deltas[name] = None
                null_reasons[name].extend(
                    f"round {round_number}: {reason}" for reason in reasons
                )
            else:
                deltas[name] = 100 * (on_value - off_value) / off_value
        pair_deltas.append({
            "round": round_number,
            "deltas": deltas,
            "null_reasons": pair_reasons,
        })
    return pair_deltas, null_reasons


def _raw_row(run: dict) -> list:
    summary = run["summary"]
    return [
        "on" if run["metrics"] else "off",
        run["round"],
        summary["n"],
        summary["completed"],
        summary["errors"],
        summary["throughput_req_s"],
        summary["p50_ttft_ms"],
        summary["p95_ttft_ms"],
        run["threads"],
        None, None, None, None, None,
    ]


def _delta_rows(pair_deltas: list[dict], null_reasons: dict) -> list[list]:
    rows = []
    for name in DELTA_METRICS:
        values = [pair["deltas"][name] for pair in pair_deltas]
        if null_reasons[name]:
            summary = [None, None, None, None]
        else:
            summary = [
                median(values),
                min(values),
                max(values),
                int(
                    any(value > 0 for value in values)
                    and any(value < 0 for value in values)
                ),
            ]
        rows.append(["delta_pct", 0] + [None] * 7 + [name] + summary)
    return rows


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_ch16_overhead.py", allow_abbrev=False)
    parser.add_argument("--trace", required=True, help="JSONL trace to replay")
    parser.add_argument("--table-out", default=None, help="table name under EVIDENCE_TABLE_DIR")
    parser.add_argument("--model", default="smollm2-135m")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS)
    trials.add_argument(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.trials < 1:
        parser.error(f"--trials는 1 이상이어야 한다(받은 것: {args.trials})")
    try:
        _header, requests = loadgen.load_trace(args.trace)
    except loadgen.LoadgenError as exc:
        print(f"트레이스를 읽을 수 없다: {exc}", file=sys.stderr)
        return 1

    runs = []
    warmups = []
    round_order = []
    server_load = {}
    try:
        server_load["start"] = sysinfo.server_load_snapshot()
        with pinned_threads(args.threads):
            for metrics in (False, True):
                warmups.append(_execute(metrics, 0, True, args, requests))
            for round_number in range(1, args.trials + 1):
                order = (False, True) if round_number % 2 else (True, False)
                round_order.append(["on" if metrics else "off" for metrics in order])
                for metrics in order:
                    runs.append(_execute(metrics, round_number, False, args, requests))
        server_load["end"] = sysinfo.server_load_snapshot()
    except (OSError, RuntimeError, loadgen.LoadgenError) as exc:
        print(f"ch16 overhead failed: {exc}", file=sys.stderr)
        return 1

    pair_deltas, pair_delta_null_reasons = _calculate_pair_deltas(runs)
    rows = [_raw_row(run) for run in runs]
    rows.extend(_delta_rows(pair_deltas, pair_delta_null_reasons))

    if args.table_out is not None:
        meta = {
            "runs": runs,
            "warmups": warmups,
            "pair_deltas": pair_deltas,
            "pair_delta_null_reasons": pair_delta_null_reasons,
            "round_order": round_order,
            "server_load": server_load,
            "thread_env": loadgen.thread_metadata(args.threads)["thread_env"],
        }
        try:
            path = write_table(
                args.table_out,
                [{"name": name} for name in OVERHEAD_COLUMNS],
                rows,
                meta,
            )
        except (OSError, ValueError) as exc:
            print(f"표를 쓸 수 없다: {exc}", file=sys.stderr)
            return 1
        print(f"표: {path}")

    if any(run["summary"]["completed"] == 0 and run["summary"]["errors"] > 0 for run in runs):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
