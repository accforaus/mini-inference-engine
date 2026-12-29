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
    "engine", "batch_limit", "token_budget", "budget_scope", "n", "completed", "errors",
    "throughput_req_s", "ttft_p50_s", "ttft_p95_s", "tpot_p50_s", "tpot_p95_s",
    "generated_tokens", "client_max_inflight",
]
_UNITS = {
    "throughput_req_s": "req/s",
    "ttft_p50_s": "s",
    "ttft_p95_s": "s",
    "tpot_p50_s": "s",
    "tpot_p95_s": "s",
    "generated_tokens": "token",
    "client_max_inflight": "count",
}
DEFAULT_TOKEN_BUDGET = 128
DEFAULT_NUM_BLOCKS = 2048
DEFAULT_TRIALS = 5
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
    parser.add_argument("--token-budget", type=int, default=DEFAULT_TOKEN_BUDGET)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=DEFAULT_NUM_BLOCKS)
    parser.add_argument("--max-num-batched-tokens", type=int, default=DEFAULT_TOKEN_BUDGET)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--dry-run", action="store_true", help="validate and print commands without a GPU")
    trials.add_argument(parser)
    parser.set_defaults(trials=DEFAULT_TRIALS)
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


def _server_commands(
    args: argparse.Namespace, revision: str, mie_port: int, vllm_port: int,
    batch: int | None = 8, token_budget: int | None = DEFAULT_TOKEN_BUDGET,
):
    lab_budget = getattr(args, "token_budget", DEFAULT_TOKEN_BUDGET)
    if lab_budget is None:
        lab_budget = DEFAULT_TOKEN_BUDGET
    mie = [
        "-m", "mie.cli", "serve", "--http", "--host", "127.0.0.1",
        "--port", str(mie_port), "--model", args.model, "--device", args.device,
        "--dtype", args.dtype, "--kv", "paged", "--prefix-cache",
        "--chunked-prefill", "--max-batch", "8",
        "--num-blocks", str(getattr(args, "num_blocks", DEFAULT_NUM_BLOCKS)),
        "--token-budget", str(lab_budget), "--block-size", str(args.block_size),
    ]
    # The official image entrypoint already runs `vllm serve`; only engine
    # arguments follow the image reference on the docker command line.
    vllm = [
        args.model, "--host", "127.0.0.1", "--port", str(vllm_port),
        "--dtype", "bfloat16" if args.dtype == "bf16" else "float32",
        "--revision", revision, "--enable-prefix-caching", "--enable-chunked-prefill",
        "--block-size", str(args.block_size),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
    ]
    if batch is not None:
        external_budget = DEFAULT_TOKEN_BUDGET if token_budget is None else token_budget
        vllm.extend([
            "--max-num-seqs", str(batch),
            "--max-num-batched-tokens", str(external_budget),
        ])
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
        "num_blocks": getattr(args, "num_blocks", DEFAULT_NUM_BLOCKS),
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
    }


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser):
    if args.gpu < 0:
        parser.error("--gpu는 0 이상의 호스트 GPU 번호여야 한다")
    for option, value in (
        ("--token-budget", args.token_budget),
        ("--block-size", args.block_size),
        ("--num-blocks", getattr(args, "num_blocks", DEFAULT_NUM_BLOCKS)),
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
    mie, vllm = _server_commands(
        args, revision, 8000, 8001, batch=8,
        token_budget=args.max_num_batched_tokens,
    )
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
        "ignore_eos": True,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/completions", data=body,
        headers={"Content-Type": "application/json"},
    )
    first_text = None
    last_choice = None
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
            now = time.monotonic()
            last_choice = now
            choice = choices[0]
            text = choice.get("text") or ""
            if text and first_text is None:
                first_text = now
    ended = time.monotonic()
    if usage is None or usage.get("completion_tokens") is None:
        raise ValueError("completion 스트림에 usage.completion_tokens가 없다")
    tokens = int(usage["completion_tokens"])
    requested = int(req["output_len"])
    if tokens != requested:
        raise ValueError(
            f"생성 토큰 수 불일치: requested={requested} actual={tokens}"
        )
    if tokens < 1 or first_text is None:
        raise ValueError("completion 스트림에 생성 토큰이 없다")
    ttft = max(0.0, first_text - arrival)
    if tokens > 1 and last_choice != first_text:
        tpot = max(0.0, (last_choice - first_text) / (tokens - 1))
    else:
        tpot = None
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
            "client_max_inflight": 0,
        }
        try:
            entry = _request_completion(url, req, model, arrival)
            entry["id"] = req["id"]
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            entry["ok"] = False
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
        entry["client_max_inflight"] = max_active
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
        "generated_tokens": sum(int(row.get("tokens") or 0) for row in results),
        "client_max_inflight": max(
            (row.get("client_max_inflight", row.get("max_concurrency", 1)) for row in results),
            default=1,
        ),
    }


class WarmupError(RuntimeError):
    """Distinguish preparation failures from ordinary measurement failures."""


def warmup(requests, url: str, model: str) -> None:
    """Send one synthetic request before measurement and discard its result."""
    if not requests:
        return
    request = dict(requests[0])
    prompt_ids = list(request["prompt_ids"])
    if not prompt_ids:
        raise ValueError("warmup prompt must not be empty")
    first_tokens = {
        item["prompt_ids"][0] for item in requests if item["prompt_ids"]
    }
    synthetic_token = 0
    while synthetic_token in first_tokens:
        synthetic_token += 1
    prompt_ids[0] = synthetic_token
    request["prompt_ids"] = prompt_ids
    request["arrival"] = 0.0
    try:
        results, _elapsed = replay([request], url, model)
    except WarmupError:
        raise
    except Exception as exc:
        raise WarmupError(f"warmup failed: {exc}") from exc
    if not results or not results[0].get("ok", False):
        error = results[0].get("error") if results else "no result"
        raise WarmupError(f"warmup failed: {error}")


def comparison_rows(
    engine: str,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    max_num_batched_tokens: int = DEFAULT_TOKEN_BUDGET,
) -> list[dict]:
    """Return the four measurement configurations in their table order."""
    external_scope = "prefill+decode" if engine == "vllm" else "prefill"
    return [
        {
            "key": "lab", "label": "lab(배치 8)", "engine": "mie",
            "batch_limit": 8, "token_budget": token_budget,
            "budget_scope": "prefill+decode",
            "server_batch": 8, "server_token_budget": token_budget,
        },
        {
            "key": f"{engine}_batch_1", "label": "서빙 엔진(배치 1)", "engine": engine,
            "batch_limit": 1, "token_budget": max_num_batched_tokens,
            "budget_scope": external_scope,
            "server_batch": 1, "server_token_budget": max_num_batched_tokens,
        },
        {
            "key": f"{engine}_batch_8", "label": "서빙 엔진(배치 8)", "engine": engine,
            "batch_limit": 8, "token_budget": max_num_batched_tokens,
            "budget_scope": external_scope,
            "server_batch": 8, "server_token_budget": max_num_batched_tokens,
        },
        {
            "key": f"{engine}_default", "label": "서빙 엔진(기본값)", "engine": engine,
            "batch_limit": "기본값", "token_budget": "기본값",
            "budget_scope": external_scope,
            "server_batch": None, "server_token_budget": None,
        },
    ]


def run_rotated_rounds(rows, rounds: int, measure, build_table):
    """Measure rotated row order and aggregate the per-round tables."""
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    if not rows:
        raise ValueError("rows must not be empty")
    round_order = []
    samples = []
    failures = []
    tables = []
    for round_index in range(rounds):
        offset = round_index % len(rows)
        ordered = list(rows[offset:]) + list(rows[:offset])
        round_order.append([row["key"] for row in ordered])
        current = {}
        for row in ordered:
            try:
                result = measure(row)
                if isinstance(result, tuple) and len(result) == 2:
                    summary = summarize_results(*result)
                else:
                    summary = result
                current[row["key"]] = summary
                samples.append({
                    "round": round_index + 1, "key": row["key"], "summary": summary,
                })
            except WarmupError:
                raise
            except Exception as exc:
                failures.append({
                    "round": round_index + 1, "key": row["key"], "error": str(exc),
                })
                current[row["key"]] = {
                    "n": 1, "completed": 0, "errors": 1,
                    "throughput_req_s": 0.0, "generated_tokens": 0,
                    "client_max_inflight": 0,
                }
        tables.append(build_table(current))
    table = tables[0] if len(tables) == 1 else report.median_trial_tables(tables)
    return table, round_order, samples, failures


def build_comparison_table(summaries: dict, meta: dict, rows=None) -> dict:
    columns = [
        {"name": name, **({"unit": _UNITS[name]} if name in _UNITS else {})}
        for name in COMPARISON_COLUMNS
    ]
    if rows is None:
        rows = comparison_rows("vllm")
    table_rows = []
    for row in rows:
        summary = summaries.get(row["key"], {})
        values = []
        for name in COMPARISON_COLUMNS[1:]:
            if name in ("batch_limit", "token_budget", "budget_scope"):
                values.append(row.get(name))
            else:
                values.append(summary.get(name))
        table_rows.append([row["label"], *values])
    table = {"columns": columns, "rows": table_rows, "meta": meta}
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
    version, _repository_tag, digest, revision, mie, vllm = _validate_args(args, parser)
    if "EVIDENCE_TABLE_DIR" not in os.environ:
        parser.error("실행에는 EVIDENCE_TABLE_DIR 임시 디렉터리가 필요하다")
    hf_cache = os.environ.get("F164_HF_CACHE_HOST")
    if not hf_cache:
        parser.error("vLLM 컨테이너에 마운트할 F164_HF_CACHE_HOST가 필요하다")
    run_dir = Path(os.environ["EVIDENCE_TABLE_DIR"])
    run_dir.mkdir(parents=True, exist_ok=True)
    container_name = _container_name(args)
    meta = _comparison_metadata(args, version, digest, revision, mie, vllm)
    meta["vllm_container"] = container_name
    meta.update(_gpu_metadata(args.gpu))
    from bench.loadgen import load_trace

    _header, requests = load_trace(args.trace)
    rows = comparison_rows(
        "vllm",
        token_budget=args.token_budget,
        max_num_batched_tokens=args.max_num_batched_tokens,
    )

    def measure(row):
        if row["key"] == "lab":
            port = _free_port()
            mie_args, _ = _server_commands(
                args, revision, port, _free_port(), batch=8,
                token_budget=DEFAULT_TOKEN_BUDGET,
            )
            meta.setdefault("row_commands", []).append({
                "key": row["key"], "command": mie_args,
            })
            with (run_dir / "mie.log").open("w", encoding="utf-8") as mie_log:
                process = subprocess.Popen(
                    [sys.executable, *mie_args], cwd=ROOT,
                    stdout=mie_log, stderr=subprocess.STDOUT,
                )
                try:
                    meta.update(_record_mie_pid(run_dir, process.pid))
                    _wait_for_port(port, process)
                    url = f"http://127.0.0.1:{port}"
                    warmup(requests, url, args.model)
                    return replay(requests, url, args.model)
                finally:
                    _stop_mie(process)

        port = _free_port()
        _, external_args = _server_commands(
            args, revision, _free_port(), port,
            batch=row["server_batch"], token_budget=row["server_token_budget"],
        )
        meta.setdefault("row_commands", []).append({
            "key": row["key"], "command": external_args,
        })
        docker_command = [
            "docker", "run", "-d", "--rm", "--name", container_name,
            "--network", "host", *_docker_gpu_args(args.gpu),
            "-e", "HF_HOME=/hf", "-v", f"{hf_cache}:/hf",
            args.vllm_image, *external_args,
        ]
        meta["vllm_docker_command"] = docker_command
        started = subprocess.run(
            docker_command, capture_output=True, text=True, timeout=120,
        )
        if started.returncode != 0:
            raise RuntimeError(f"vLLM 컨테이너 시작 실패: {started.stderr.strip()}")
        try:
            inspected = subprocess.run(
                ["docker", "inspect", "--format", "{{.State.Pid}}", container_name],
                capture_output=True, text=True, timeout=30,
            )
            if inspected.returncode != 0:
                raise RuntimeError(
                    f"vLLM 컨테이너 PID를 읽을 수 없다: {inspected.stderr.strip()}"
                )
            # docker inspect reports a host PID, unlike mie.container_pid.
            vllm_pid = int(inspected.stdout.strip())
            (run_dir / "vllm.pid").write_text(f"{vllm_pid}\n", encoding="utf-8")
            (run_dir / "vllm.container").write_text(container_name + "\n", encoding="utf-8")
            meta["vllm_pid"] = vllm_pid
            _wait_for_port(port, timeout=300)
            url = f"http://127.0.0.1:{port}"
            warmup(requests, url, args.model)
            return replay(requests, url, args.model)
        finally:
            _stop_vllm(container_name)

    def build_table(current):
        return build_comparison_table(current, meta, rows=rows)

    with pinned_threads(args.threads):
        table, round_order, samples, failures = run_rotated_rounds(
            rows, args.trials, measure, build_table,
        )
        meta["threads"] = thread_metadata(args.threads)
    table_meta = dict(table.get("meta") or {})
    table_meta.update(meta)
    table_meta.update({
        "round_order": round_order, "samples": samples, "failures": failures,
    })
    table["meta"] = table_meta
    if args.table_out is not None:
        report.write_table(args.table_out, table["columns"], table["rows"], table["meta"])
    print(json.dumps(table, ensure_ascii=False, allow_nan=False))
    error_index = [column["name"] for column in table["columns"]].index("errors")
    failed = bool(failures) or any(row[error_index] for row in table["rows"])
    return 1 if failed else 0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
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
