"""Compare the ch12 mie HTTP server with a pinned external engine.

The trace replay and response client are imported from the existing vLLM
comparison so both commands measure the same requests.  Only containers and
subprocesses started by this command are stopped.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from bench.run_ch11_engine_batch import (
    _assert_gpu_empty,
    _docker_gpu_args,
    _free_port,
    _gpu_metadata,
    _image_metadata,
    _model_revision,
    _stop_container,
    _wait_for_port as _wait_for_container_port,
)
from bench.run_ch12_vs_vllm import (
    COMPARISON_COLUMNS,
    _UNITS,
    _record_mie_pid,
    _stop_mie,
    _wait_for_port,
    replay,
    summarize_results,
)
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from mie import report


ROOT = Path(__file__).resolve().parents[1]
VLLM_VERSION = "0.34.0"
VLLM_IMAGE = (
    "vllm/vllm-openai:v0.34.0@sha256:"
    "20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"
)
SGLANG_VERSION = "0.5.21"
SGLANG_IMAGE = (
    "lmsysorg/sglang:v0.5.21@sha256:"
    "b1259f3ea3275f66237c498ea388919729018bc9f01c3d638391e06e2cf3f469"
)
_META_SIDECAR_TABLE_OUTS = frozenset({"ch12_vs_sglang.json"})


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_ch12_vs_engine.py", allow_abbrev=False,
        description="Run the ch12 trace through mie HTTP and a pinned external engine.",
    )
    parser.add_argument("--engine", choices=["vllm", "sglang"], required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--trace", default="bench/traces/ch12-chat.jsonl", type=Path)
    parser.add_argument("--table-out", default=None)
    parser.add_argument("--engine-image", default=None)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--container-prefix", default="kb-f170")
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS)
    parser.add_argument("--token-budget", type=_positive, default=256)
    parser.add_argument("--block-size", type=_positive, default=16)
    parser.add_argument("--max-num-batched-tokens", type=_positive, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _default_image(engine: str) -> str:
    return VLLM_IMAGE if engine == "vllm" else SGLANG_IMAGE


def _trace_name(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return path.name


def _server_commands(args: argparse.Namespace, revision: str, mie_port: int, engine_port: int):
    mie = [
        "-m", "mie.cli", "serve", "--http", "--host", "127.0.0.1",
        "--port", str(mie_port), "--model", args.model, "--device", args.device,
        "--dtype", args.dtype, "--kv", "paged", "--prefix-cache",
        "--chunked-prefill", "--token-budget", str(args.token_budget),
        "--block-size", str(args.block_size),
    ]
    if args.engine == "vllm":
        external = [
            args.model, "--host", "127.0.0.1", "--port", str(engine_port),
            "--dtype", "bfloat16" if args.dtype == "bf16" else "float32",
            "--revision", revision, "--enable-prefix-caching", "--enable-chunked-prefill",
            "--max-num-batched-tokens", str(args.max_num_batched_tokens),
            "--block-size", str(args.block_size),
            "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        ]
    else:
        external = [
            "/opt/sglang/bin/sglang", "serve", "--model-path", args.model,
            "--host", "127.0.0.1", "--port", str(engine_port),
            "--dtype", "bfloat16" if args.dtype == "bf16" else "float32",
            "--revision", revision,
            "--chunked-prefill-size", str(args.max_num_batched_tokens),
            "--mem-fraction-static", str(args.gpu_memory_utilization),
        ]
    return mie, external


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict:
    if args.gpu < 0:
        parser.error("--gpu must be a non-negative host GPU index")
    for option, value in (
        ("--token-budget", args.token_budget),
        ("--block-size", args.block_size),
        ("--max-num-batched-tokens", args.max_num_batched_tokens),
    ):
        if value < 1:
            parser.error(f"{option} must be at least 1: {value}")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be greater than 0 and at most 1")
    if not args.trace.is_file():
        parser.error(f"trace file not found: {args.trace}")
    image = args.engine_image or _default_image(args.engine)
    try:
        version, digest = _image_metadata(image)
        revision = _model_revision(args.model)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    mie, external = _server_commands(args, revision, 8000, 8001)
    return {
        "engine": args.engine,
        "gpu_index": args.gpu,
        "model": args.model,
        "trace": _trace_name(args.trace),
        "device": args.device,
        "dtype": args.dtype,
        "model_revision": revision,
        "engine_version": version,
        "engine_image": image,
        "engine_image_digest": digest,
        "mie_command": ["python", *mie],
        "external_command": external,
        "docker_gpu_args": _docker_gpu_args(args.gpu),
        "token_budget": args.token_budget,
        "block_size": args.block_size,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
    }


def build_comparison_table(summaries: dict, engine: str, meta: dict) -> dict:
    columns = [
        {"name": name, **({"unit": _UNITS[name]} if name in _UNITS else {})}
        for name in COMPARISON_COLUMNS
    ]
    rows = [
        [name] + [summaries[name].get(column) for column in COMPARISON_COLUMNS[1:]]
        for name in ("mie", engine) if name in summaries
    ]
    table = {"columns": columns, "rows": rows, "meta": meta}
    json.dumps(table, ensure_ascii=False, allow_nan=False)
    return table


def _container_name(args: argparse.Namespace) -> str:
    prefix = getattr(args, "container_prefix", "kb-f170")
    return f"{prefix}-ch12-{args.engine}-{os.getpid()}"


def _start_external(
    args: argparse.Namespace, plan: dict, external_args: list[str], port: int,
    run_dir: Path, active: list[str], meta: dict,
) -> str:
    _assert_gpu_empty(args.gpu)
    name = _container_name(args)
    hf_cache = os.environ["F170_HF_CACHE_HOST"]
    command = [
        "docker", "run", "-d", "--rm", "--pull=never", "--name", name,
        "--network", "host", *_docker_gpu_args(args.gpu),
        "-e", "HF_HOME=/hf", "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1",
        "-v", f"{hf_cache}:/hf:ro",
        plan["engine_image"], *external_args,
    ]
    started = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if started.returncode != 0:
        raise RuntimeError(f"external engine container start failed: {started.stderr.strip()}")
    active.append(name)
    inspected = subprocess.run(
        ["docker", "inspect", "--format", "{{.State.Pid}}", name],
        capture_output=True, text=True, timeout=30,
    )
    if inspected.returncode != 0:
        raise RuntimeError(f"cannot read external container PID: {inspected.stderr.strip()}")
    pid = int(inspected.stdout.strip())
    (run_dir / f"{name}.pid").write_text(f"{pid}\n", encoding="utf-8")
    (run_dir / f"{name}.container").write_text(name + "\n", encoding="utf-8")
    meta.setdefault("containers", []).append({
        "name": name, "pid": pid, "engine": args.engine, "image": plan["engine_image"],
    })
    meta["external_docker_command"] = command
    _wait_for_container_port(port, name)
    return name


def _execute(args: argparse.Namespace, parser: argparse.ArgumentParser, plan: dict) -> int:
    if "EVIDENCE_TABLE_DIR" not in os.environ:
        parser.error("execution requires EVIDENCE_TABLE_DIR")
    if "F170_HF_CACHE_HOST" not in os.environ:
        parser.error("execution requires F170_HF_CACHE_HOST")
    run_dir = Path(os.environ["EVIDENCE_TABLE_DIR"])
    run_dir.mkdir(parents=True, exist_ok=True)
    mie_port = _free_port()
    engine_port = _free_port()
    revision = plan["model_revision"]
    mie_args, external_args = _server_commands(args, revision, mie_port, engine_port)
    meta = dict(plan)
    meta["mie_command"] = ["python", *mie_args]
    meta["external_command"] = external_args
    mie_process = None
    mie_log = None
    active: list[str] = []
    try:
        _assert_gpu_empty(args.gpu)
        meta.update(_gpu_metadata(args.gpu))
        from bench.loadgen import load_trace

        _header, requests = load_trace(args.trace)
        with pinned_threads(args.threads):
            mie_log = (run_dir / "mie.log").open("w", encoding="utf-8")
            mie_process = subprocess.Popen(
                [sys.executable, *mie_args], cwd=ROOT,
                stdout=mie_log, stderr=subprocess.STDOUT,
            )
            meta.update(_record_mie_pid(run_dir, mie_process.pid))
            _wait_for_port(mie_port, mie_process)
            mie_results, mie_elapsed = replay(
                requests, f"http://127.0.0.1:{mie_port}", args.model,
            )
            _stop_mie(mie_process)
            mie_process = None

            name = _start_external(
                args, plan, external_args, engine_port, run_dir, active, meta,
            )
            try:
                engine_results, engine_elapsed = replay(
                    requests, f"http://127.0.0.1:{engine_port}", args.model,
                )
            finally:
                _stop_container(name)
                active.remove(name)
            meta["threads"] = thread_metadata(args.threads)
        summaries = {
            "mie": summarize_results(mie_results, mie_elapsed),
            args.engine: summarize_results(engine_results, engine_elapsed),
        }
        table = build_comparison_table(summaries, args.engine, meta)
        if args.table_out is not None:
            writer = (
                report.write_table_with_meta_sidecar
                if args.table_out in _META_SIDECAR_TABLE_OUTS
                else report.write_table
            )
            writer(args.table_out, table["columns"], table["rows"], table["meta"])
        print(json.dumps(table, ensure_ascii=False, allow_nan=False))
        return 0 if all(row["errors"] == 0 for row in summaries.values()) else 1
    finally:
        if mie_process is not None:
            _stop_mie(mie_process)
        for name in reversed(active):
            _stop_container(name)
        if mie_log is not None:
            mie_log.close()


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        plan = _validate_args(args, parser)
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, allow_nan=False))
            return 0
        return _execute(args, parser, plan)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"engine comparison failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
