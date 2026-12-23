"""Compare the ch12 mie HTTP server with a pinned vLLM server.

The command is intended to run inside the GPU image with the Docker socket and
host network attached.  It starts only its own mie subprocess and vLLM container,
uses the same completions-stream client for both servers, and removes those
resources in ``finally`` blocks.  ``--dry-run`` validates the commands without
loading a model, pulling an image, or using a GPU.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from bench import trials
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from mie import report

ROOT = Path(__file__).resolve().parents[1]
VLLM_VERSION = "0.34.0"
VLLM_IMAGE = (
    "vllm/vllm-openai:v0.34.0@sha256:"
    "20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"
)
COMPARISON_COLUMNS = [
    "engine", "n", "completed", "errors", "throughput_req_s",
    "ttft_p50_s", "ttft_p95_s", "tpot_p50_s", "tpot_p95_s", "max_concurrency",
]
_UNITS = {
    "throughput_req_s": "req/s",
    "ttft_p50_s": "s",
    "ttft_p95_s": "s",
    "tpot_p50_s": "s",
    "tpot_p95_s": "s",
    "max_concurrency": "count",
}
_DONE = "[" + "DONE]"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_ch12_vs_vllm.py", allow_abbrev=False,
        description="Run the same trace through mie HTTP and a pinned vLLM server.",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="model key or repository name")
    parser.add_argument("--trace", default="bench/traces/ch12-chat.jsonl", type=Path)
    parser.add_argument("--table-out", default=None, help="table name under EVIDENCE_TABLE_DIR")
    parser.add_argument("--vllm-image", default=VLLM_IMAGE, help="stable vLLM tag and digest")
    parser.add_argument("--gpu", type=int, required=True, help="host GPU index to use exclusively")
    parser.add_argument("--container-prefix", default="kb-f164")
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS)
    parser.add_argument("--token-budget", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-num-batched-tokens", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--dry-run", action="store_true", help="validate and print commands without a GPU")
    trials.add_argument(parser)
    return parser


def _image_metadata(image: str) -> tuple[str, str, str]:
    match = re.fullmatch(
        r"(.+):v(\d+\.\d+\.\d+)@sha256:([0-9a-f]{64})", image
    )
    if match is None:
        raise ValueError("vLLM 이미지는 stable 버전 태그와 64 HEX digest로 고정해야 한다")
    repository_tag, version, digest = match.groups()
    return version, repository_tag, f"sha256:{digest}"


def _model_revision(model: str) -> str:
    import tomllib

    with (ROOT / "models.toml").open("rb") as stream:
        models = tomllib.load(stream)["models"]
    for key, row in models.items():
        if model == key or model == row["repo"]:
            return row["revision"]
    raise ValueError(f"models.toml에 모델 revision이 없다: {model}")


def _trace_name(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return path.name


def _server_commands(args: argparse.Namespace, revision: str, mie_port: int, vllm_port: int):
    mie = [
        "-m", "mie.cli", "serve", "--http", "--host", "127.0.0.1",
        "--port", str(mie_port), "--model", args.model, "--device", args.device,
        "--dtype", args.dtype, "--kv", "paged", "--prefix-cache",
        "--chunked-prefill", "--token-budget", str(args.token_budget),
        "--block-size", str(args.block_size),
    ]
    # The official image entrypoint already runs `vllm serve`; only engine
    # arguments follow the image reference on the docker command line.
    vllm = [
        args.model, "--host", "127.0.0.1", "--port", str(vllm_port),
        "--dtype", "bfloat16" if args.dtype == "bf16" else "float32",
        "--revision", revision, "--enable-prefix-caching", "--enable-chunked-prefill",
        "--max-num-batched-tokens", str(args.max_num_batched_tokens),
        "--block-size", str(args.block_size),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
    ]
    return mie, vllm


def _docker_gpu_args(gpu_index: int) -> list[str]:
    return ["--gpus", f"device={gpu_index}"]


def _comparison_metadata(args, version, digest, revision, mie, vllm) -> dict:
    return {
        "gpu_index": args.gpu, "model": args.model, "trace": _trace_name(args.trace),
        "device": args.device, "dtype": args.dtype, "model_revision": revision,
        "vllm_version": version, "vllm_image": args.vllm_image,
        "vllm_image_digest": digest, "vllm_command": vllm,
        "mie_command": ["python", *mie],
        "docker_gpu_args": _docker_gpu_args(args.gpu),
        "token_budget": args.token_budget, "block_size": args.block_size,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
    }


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser):
    if args.gpu < 0:
        parser.error("--gpu는 0 이상의 호스트 GPU 번호여야 한다")
    for option, value in (
        ("--token-budget", args.token_budget),
        ("--block-size", args.block_size),
        ("--max-num-batched-tokens", args.max_num_batched_tokens),
    ):
        if value < 1:
            parser.error(f"{option}는 1 이상이어야 한다: {value}")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization은 0보다 크고 1 이하여야 한다")
    if not args.trace.is_file():
        parser.error(f"--trace 파일을 찾을 수 없다: {args.trace}")
    try:
        version, repository_tag, digest = _image_metadata(args.vllm_image)
        revision = _model_revision(args.model)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    mie, vllm = _server_commands(args, revision, 8000, 8001)
    return version, repository_tag, digest, revision, mie, vllm


def _percentile(values, q: int):
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-q * len(ordered) // 100))
    return float(ordered[rank - 1])


def _request_completion(url: str, req: dict, model: str, arrival: float) -> dict:
    body = json.dumps({
        "model": model,
        "prompt": list(req["prompt_ids"]),
        "max_tokens": int(req["output_len"]),
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/completions", data=body,
        headers={"Content-Type": "application/json"},
    )
    first_token = None
    token_times = []
    usage = None
    with urllib.request.urlopen(request, timeout=180) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == _DONE:
                break
            payload = json.loads(data)
            if payload.get("error"):
                raise ValueError(str(payload["error"]))
            if payload.get("usage") is not None:
                usage = payload["usage"]
            choices = payload.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            text = choice.get("text") or ""
            finish_reason = choice.get("finish_reason")
            if first_token is None and (text or finish_reason is None):
                first_token = time.monotonic()
            if finish_reason is None or text:
                token_times.append(time.monotonic())
    ended = time.monotonic()
    tokens = int(usage.get("completion_tokens", len(token_times))) if usage else len(token_times)
    if tokens < 1 or first_token is None:
        raise ValueError("completion 스트림에 생성 토큰이 없다")
    ttft = max(0.0, first_token - arrival)
    if len(token_times) > 1:
        tpot = max(0.0, (token_times[-1] - token_times[0]) / (len(token_times) - 1))
    else:
        tpot = 0.0
    return {
        "ok": True, "ttft_s": ttft, "tpot_s": tpot,
        "e2e_s": max(0.0, ended - arrival), "tokens": tokens,
        "error": None,
    }


def replay(requests, url: str, model: str):
    """Replay one trace with the same open-loop completions client for either server."""
    results: dict[int, dict] = {}
    lock = threading.Lock()
    t0 = time.monotonic()
    active = 0
    max_active = 0

    def fire(req):
        nonlocal active, max_active
        delay = req["arrival"] - (time.monotonic() - t0)
        if delay > 0:
            time.sleep(delay)
        with lock:
            active += 1
            max_active = max(max_active, active)
        arrival = t0 + float(req["arrival"])
        entry = {
            "id": req["id"], "ok": False, "ttft_s": None, "tpot_s": None,
            "e2e_s": None, "tokens": 0, "error": None,
        }
        try:
            entry = _request_completion(url, req, model, arrival)
            entry["id"] = req["id"]
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            entry["error"] = str(exc)
        finally:
            with lock:
                active -= 1
                results[req["id"]] = entry

    threads = [threading.Thread(target=fire, args=(req,), daemon=True) for req in requests]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.monotonic() - t0
    ordered = [results[req["id"]] for req in requests]
    for entry in ordered:
        entry["max_concurrency"] = max_active
    return ordered, elapsed


def summarize_results(results, elapsed_s: float) -> dict:
    completed = [row for row in results if row["ok"]]
    ttfts = [row["ttft_s"] for row in completed if row["ttft_s"] is not None]
    tpot_values = [row["tpot_s"] for row in completed if row["tpot_s"] is not None]
    return {
        "n": len(results),
        "completed": len(completed),
        "errors": len(results) - len(completed),
        "throughput_req_s": len(completed) / elapsed_s if elapsed_s > 0 else 0.0,
        "ttft_p50_s": _percentile(ttfts, 50),
        "ttft_p95_s": _percentile(ttfts, 95),
        "tpot_p50_s": _percentile(tpot_values, 50),
        "tpot_p95_s": _percentile(tpot_values, 95),
        "max_concurrency": max((row.get("max_concurrency", 1) for row in results), default=1),
    }


def build_comparison_table(summaries: dict, meta: dict) -> dict:
    columns = [
        {"name": name, **({"unit": _UNITS[name]} if name in _UNITS else {})}
        for name in COMPARISON_COLUMNS
    ]
    rows = [
        [engine] + [summaries[engine].get(name) for name in COMPARISON_COLUMNS[1:]]
        for engine in ("mie", "vllm") if engine in summaries
    ]
    table = {"columns": columns, "rows": rows, "meta": meta}
    json.dumps(table, ensure_ascii=False, allow_nan=False)
    return table


def _gpu_metadata(gpu_index: int) -> dict:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError("nvidia-smi로 GPU 메타를 읽을 수 없다")
    rows = [line.split(",") for line in result.stdout.splitlines() if line.strip()]
    if not rows:
        raise RuntimeError("nvidia-smi에 사용 가능한 GPU가 없다")
    selected = next(
        (row for row in rows if len(row) >= 3 and int(row[0]) == gpu_index),
        None,
    )
    if selected is None and len(rows) == 1 and rows[0][0].strip() == "0":
        selected = rows[0]
    if selected is None:
        raise RuntimeError(f"nvidia-smi에 GPU {gpu_index}가 없다")
    return {
        "gpu_index": gpu_index,
        "gpu_name": selected[1].strip(),
        "driver_version": selected[2].strip(),
    }


def _wait_for_port(port: int, process=None, timeout: float = 180) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"mie 서버가 일찍 종료됐다: rc={process.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"서버 포트 {port}가 준비되지 않았다")


def _record_mie_pid(run_dir: Path, pid: int) -> dict[str, int]:
    # mie_process.pid is in this container's PID namespace, not the host namespace.
    (run_dir / "mie.container_pid").write_text(f"{pid}\n", encoding="utf-8")
    return {"mie_container_pid": pid}


def _stop_mie(process) -> None:
    if process is None:
        return
    if process.poll() is None:
        os.kill(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.kill(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def _stop_vllm(name: str | None) -> None:
    if name is None:
        return
    result = subprocess.run(
        ["docker", "stop", name], capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0 and "No such container" not in result.stderr:
        raise RuntimeError(f"vLLM 컨테이너 종료 실패: {result.stderr.strip()}")


def _container_name(args: argparse.Namespace) -> str:
    prefix = getattr(args, "container_prefix", "kb-f164")
    return f"{prefix}-vllm-{os.getpid()}"


def _execute(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    version, _repository_tag, digest, revision, _mie, vllm = _validate_args(args, parser)
    if "EVIDENCE_TABLE_DIR" not in os.environ:
        parser.error("실행에는 EVIDENCE_TABLE_DIR 임시 디렉터리가 필요하다")
    hf_cache = os.environ.get("F164_HF_CACHE_HOST")
    if not hf_cache:
        parser.error("vLLM 컨테이너에 마운트할 F164_HF_CACHE_HOST가 필요하다")
    run_dir = Path(os.environ["EVIDENCE_TABLE_DIR"])
    run_dir.mkdir(parents=True, exist_ok=True)
    mie_port = _free_port()
    vllm_port = _free_port()
    mie, vllm = _server_commands(args, revision, mie_port, vllm_port)
    container_name = _container_name(args)
    mie_process = None
    mie_log = None
    vllm_cleanup = False
    try:
        meta = _comparison_metadata(args, version, digest, revision, mie, vllm)
        meta["vllm_container"] = container_name
        meta.update(_gpu_metadata(args.gpu))
        from bench.loadgen import load_trace

        _header, requests = load_trace(args.trace)
        with pinned_threads(args.threads):
            mie_log = (run_dir / "mie.log").open("w", encoding="utf-8")
            mie_process = subprocess.Popen(
                [sys.executable, *mie], cwd=ROOT,
                stdout=mie_log, stderr=subprocess.STDOUT,
            )
            meta.update(_record_mie_pid(run_dir, mie_process.pid))
            _wait_for_port(mie_port, mie_process)
            mie_results, mie_elapsed = replay(
                requests, f"http://127.0.0.1:{mie_port}", args.model,
            )
            _stop_mie(mie_process)
            mie_process = None

            docker_command = [
                "docker", "run", "-d", "--rm", "--name", container_name,
                "--network", "host", *_docker_gpu_args(args.gpu),
                "-e", "HF_HOME=/hf", "-v", f"{hf_cache}:/hf",
                args.vllm_image, *vllm,
            ]
            meta["vllm_docker_command"] = docker_command
            vllm_cleanup = True
            started = subprocess.run(
                docker_command, capture_output=True, text=True, timeout=120,
            )
            if started.returncode != 0:
                raise RuntimeError(f"vLLM 컨테이너 시작 실패: {started.stderr.strip()}")
            inspected = subprocess.run(
                ["docker", "inspect", "--format", "{{.State.Pid}}", container_name],
                capture_output=True, text=True, timeout=30,
            )
            if inspected.returncode != 0:
                raise RuntimeError(f"vLLM 컨테이너 PID를 읽을 수 없다: {inspected.stderr.strip()}")
            # docker inspect reports a host PID, unlike mie.container_pid.
            vllm_pid = int(inspected.stdout.strip())
            (run_dir / "vllm.pid").write_text(f"{vllm_pid}\n", encoding="utf-8")
            (run_dir / "vllm.container").write_text(container_name + "\n", encoding="utf-8")
            meta["vllm_pid"] = vllm_pid
            _wait_for_port(vllm_port, timeout=300)
            vllm_results, vllm_elapsed = replay(
                requests, f"http://127.0.0.1:{vllm_port}", args.model,
            )
            _stop_vllm(container_name)
            vllm_cleanup = False
            meta["threads"] = thread_metadata(args.threads)
        summaries = {
            "mie": summarize_results(mie_results, mie_elapsed),
            "vllm": summarize_results(vllm_results, vllm_elapsed),
        }
        table = build_comparison_table(summaries, meta)
        if args.table_out is not None:
            report.write_table(args.table_out, table["columns"], table["rows"], table["meta"])
        print(json.dumps(table, ensure_ascii=False, allow_nan=False))
        return 0 if all(row["errors"] == 0 for row in summaries.values()) else 1
    finally:
        if mie_process is not None:
            _stop_mie(mie_process)
        if vllm_cleanup:
            _stop_vllm(container_name)
        if mie_log is not None:
            mie_log.close()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.trials != 1:
        return trials.run_command(main, argv, args, parser)
    try:
        version, repository_tag, digest, revision, mie, vllm = _validate_args(args, parser)
        if args.dry_run:
            plan = _comparison_metadata(args, version, digest, revision, mie, vllm)
            print(json.dumps(plan, ensure_ascii=False, allow_nan=False))
            return 0
        return _execute(args, parser)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"comparison failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
