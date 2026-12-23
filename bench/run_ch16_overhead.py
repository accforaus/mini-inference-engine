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

from bench import loadgen, trials
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count
from mie.report import write_table

ROOT = Path(__file__).resolve().parents[1]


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
    if args.trials != 1:
        return trials.run_command(main, argv, args, parser)
    try:
        _header, requests = loadgen.load_trace(args.trace)
    except loadgen.LoadgenError as exc:
        print(f"트레이스를 읽을 수 없다: {exc}", file=sys.stderr)
        return 1

    rows = []
    runs = []
    try:
        with pinned_threads(args.threads):
            for metrics in (False, True):
                process, url = _start_server(metrics, args.model, args.threads)
                try:
                    results, elapsed = loadgen.replay(requests, url)
                finally:
                    _stop_mie(process)
                summary = loadgen.summarize_results(results, elapsed)
                row = {**summary, "threads": loadgen.thread_metadata(args.threads)["threads"]}
                rows.append([row[name] for name in loadgen.LOADGEN_COLUMNS])
                runs.append({"metrics": metrics, "summary": summary})
                print(json.dumps({"metrics": metrics, **summary}, ensure_ascii=False))
    except (OSError, RuntimeError, loadgen.LoadgenError) as exc:
        print(f"ch16 overhead failed: {exc}", file=sys.stderr)
        return 1

    if args.table_out is not None:
        meta = {
            "runs": runs,
            "thread_env": loadgen.thread_metadata(args.threads)["thread_env"],
        }
        try:
            path = write_table(
                args.table_out,
                [{"name": name} for name in loadgen.LOADGEN_COLUMNS],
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
