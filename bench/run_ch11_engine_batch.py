"""Measure ch11 batch throughput with pinned external inference engines.

The command starts only its own containers.  It uses the same fixed prompts and
output length for every batch and for the speculative and baseline servers.
``--dry-run`` prints the pinned plan without contacting a GPU or a container.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from mie import report


ROOT = Path(__file__).resolve().parents[1]
BATCHES = (1, 2, 4, 8, 16)
LEGACY_COLUMNS = ["engine", "batch", "gamma", "tps_spec", "tps_base", "speedup", "acceptance"]
COLUMNS = [
    *LEGACY_COLUMNS,
    "tps_spec_min", "tps_spec_max", "spec_rounds",
    "tps_base_min", "tps_base_max", "base_rounds", "length_match",
]
_META_SIDECAR_TABLE_OUTS = frozenset({
    "ch11_speedup_vs_batch_vllm.json",
    "ch11_speedup_vs_batch_sglang.json",
})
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
PROMPTS = (
    "Explain speculative decoding in one sentence.",
    "Write a short greeting for a research team.",
    "Summarize the purpose of a KV cache.",
    "Give three reasons to measure throughput.",
    "Describe a simple batching scheduler.",
    "Write a haiku about inference.",
    "Explain temperature zero sampling.",
    "List two benefits of prefix caching.",
    "Describe a draft and target model pair.",
    "Write a concise note about GPU memory.",
    "Explain why acceptance rate matters.",
    "Give a one-line definition of prefill.",
    "Write a short note about deterministic output.",
    "Describe a completion stream.",
    "Give two ways to compare engines.",
    "Explain a token throughput measurement.",
)
_DONE = "[" + "DONE]"


def _prompts_for_batch(batch: int, seed: int = 0) -> tuple[str, ...]:
    """Return a deterministic prompt set with at least four requests per slot."""
    count = max(16, 4 * batch)
    if seed == 0:
        prompts = list(PROMPTS)
    else:
        prompts = [f"{prompt} [seed {seed}]" for prompt in PROMPTS]
    index = len(prompts)
    while len(prompts) < count:
        prompts.append(
            f"Deterministic benchmark prompt {index} for batch {batch} with seed {seed}."
        )
        index += 1
    return tuple(prompts[:count])


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_ch11_engine_batch.py", allow_abbrev=False,
        description="Compare speculative and baseline external-engine batch throughput.",
    )
    parser.add_argument("--engine", choices=["vllm", "sglang"], required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--draft-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--gamma", type=_positive, default=4)
    parser.add_argument("--output-len", type=_positive, default=128)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--container-prefix", default="kb-f170")
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--engine-image", default=None)
    parser.add_argument("--table-out", default=None)
    parser.add_argument("--max-num-batched-tokens", type=_positive, default=8192)
    parser.add_argument("--block-size", type=_positive, default=16)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--request-timeout", type=_positive, default=300)
    parser.add_argument("--rounds", type=_positive, default=3)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _image_metadata(image: str) -> tuple[str, str]:
    match = re.fullmatch(r"(.+):v(\d+\.\d+\.\d+)@sha256:([0-9a-f]{64})", image)
    if match is None:
        raise ValueError("engine image must have a stable version tag and a 64 HEX digest")
    _repository_tag, version, digest = match.groups()
    return version, f"sha256:{digest}"


def _model_revision(model: str) -> str:
    import tomllib

    with (ROOT / "models.toml").open("rb") as stream:
        models = tomllib.load(stream)["models"]
    for key, row in models.items():
        if model == key or model == row["repo"]:
            return row["revision"]
    raise ValueError(f"models.toml has no revision for model: {model}")


def _hf_snapshot_path(model: str, revision: str) -> str:
    return f"/hf/hub/models--{model.replace('/', '--')}/snapshots/{revision}"


def _default_image(engine: str) -> str:
    return VLLM_IMAGE if engine == "vllm" else SGLANG_IMAGE


def _docker_gpu_args(gpu_index: int) -> list[str]:
    return ["--gpus", f"device={gpu_index}"]


def _engine_args(
    args: argparse.Namespace, revision: str, draft_revision: str,
    port: int, speculative: bool,
) -> list[str]:
    dtype = "bfloat16" if args.dtype == "bf16" else "float32"
    if args.engine == "vllm":
        command = [
            args.model, "--host", "127.0.0.1", "--port", str(port),
            "--dtype", dtype, "--revision", revision,
            "--disable-prefix-caching", "--enable-chunked-prefill",
            "--max-num-batched-tokens", str(args.max_num_batched_tokens),
            "--block-size", str(args.block_size),
            "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        ]
        if speculative:
            config = {
                "method": "draft_model",
                "model": args.draft_model,
                "num_speculative_tokens": args.gamma,
                "revision": draft_revision,
            }
            command.extend([
                "--speculative-config", json.dumps(config, separators=(",", ":")),
                "--per-request-spec-decode-metrics", "summary",
            ])
        return command

    command = [
        "/opt/sglang/bin/sglang", "serve", "--model-path", args.model,
        "--host", "127.0.0.1", "--port", str(port),
        "--dtype", dtype, "--revision", revision,
        "--disable-radix-cache",
        "--chunked-prefill-size", str(args.max_num_batched_tokens),
        "--mem-fraction-static", str(args.gpu_memory_utilization),
    ]
    if speculative:
        command.extend([
            "--speculative-algorithm", "STANDALONE",
            "--speculative-draft-model-path", _hf_snapshot_path(args.draft_model, draft_revision),
            "--speculative-draft-model-revision", draft_revision,
            "--speculative-num-steps", str(args.gamma),
            "--speculative-eagle-topk", "1",
            "--speculative-num-draft-tokens", str(args.gamma + 1),
        ])
    return command


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict:
    if args.gpu < 0:
        parser.error("--gpu must be a non-negative host GPU index")
    if args.rounds < 3:
        parser.error("--rounds must be at least 3")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be greater than 0 and at most 1")
    image = args.engine_image or _default_image(args.engine)
    try:
        version, digest = _image_metadata(image)
        revision = _model_revision(args.model)
        draft_revision = _model_revision(args.draft_model)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    spec = _engine_args(args, revision, draft_revision, 8000, True)
    base = _engine_args(args, revision, draft_revision, 8000, False)
    return {
        "engine": args.engine,
        "gpu_index": args.gpu,
        "model": args.model,
        "draft_model": args.draft_model,
        "model_revision": revision,
        "draft_model_revision": draft_revision,
        "gamma": args.gamma,
        "batches": list(BATCHES),
        "prompts": {
            str(batch): list(_prompts_for_batch(batch)) for batch in BATCHES
        },
        "request_counts": {str(batch): max(16, 4 * batch) for batch in BATCHES},
        "output_len": args.output_len,
        "temperature": 0,
        "engine_version": version,
        "engine_image": image,
        "engine_image_digest": digest,
        "engine_commands": {"spec": spec, "base": base},
        "prefix_cache_sources": {
            "vllm": "https://docs.vllm.ai/en/v0.34.0/features/automatic_prefix_caching/",
            "sglang": "https://docs.sglang.io/docs/advanced_features/server_arguments",
        },
        "prompt_seed": 0,
        "docker_gpu_args": _docker_gpu_args(args.gpu),
    }


def _assert_gpu_empty(gpu_index: int) -> None:
    memory = subprocess.run(
        [
            "nvidia-smi", "-i", str(gpu_index),
            "--query-gpu=memory.used", "--format=csv,noheader",
        ],
        capture_output=True, text=True, timeout=30,
    )
    if memory.returncode != 0:
        raise RuntimeError(f"cannot read GPU {gpu_index} memory: {memory.stderr.strip()}")
    for line in memory.stdout.splitlines():
        match = re.search(r"(\d+(?:\.\d+)?)", line)
        if match and float(match.group(1)) > 64:
            raise RuntimeError(f"GPU {gpu_index} memory is above 64 MiB: {line.strip()}")
    processes = subprocess.run(
        [
            "nvidia-smi", "-i", str(gpu_index),
            "--query-compute-apps=pid,used_memory", "--format=csv,noheader",
        ],
        capture_output=True, text=True, timeout=30,
    )
    if processes.returncode != 0:
        raise RuntimeError(f"cannot read GPU {gpu_index} processes: {processes.stderr.strip()}")
    rows = [line.strip() for line in processes.stdout.splitlines() if line.strip()]
    if rows:
        raise RuntimeError(f"GPU {gpu_index} has compute processes: {rows}")


def _gpu_metadata(gpu_index: int) -> dict:
    result = subprocess.run(
        [
            "nvidia-smi", "-i", str(gpu_index),
            "--query-gpu=index,name,driver_version", "--format=csv,noheader",
        ],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(f"cannot read GPU {gpu_index} metadata: {result.stderr.strip()}")
    rows = [line.split(",") for line in result.stdout.splitlines() if line.strip()]
    if not rows:
        raise RuntimeError(f"GPU {gpu_index} is not visible to nvidia-smi")
    selected = next(
        (row for row in rows if len(row) >= 3 and int(row[0].strip()) == gpu_index),
        None,
    )
    if selected is None and len(rows) == 1:
        selected = rows[0]
    if selected is None or len(selected) < 3:
        raise RuntimeError(f"GPU {gpu_index} metadata is incomplete")
    return {
        "gpu_index": gpu_index,
        "gpu_name": selected[1].strip(),
        "driver_version": selected[2].strip(),
    }


def _acceptance_from_payload(payload):
    if isinstance(payload, dict):
        for key in ("draft_acceptance_rate", "spec_accept_rate"):
            value = payload.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
        correct = payload.get("spec_num_correct_drafts")
        proposed = payload.get("spec_num_proposed_drafts")
        if (
            isinstance(correct, (int, float)) and isinstance(proposed, (int, float))
            and proposed > 0
        ):
            return float(correct) / float(proposed)
        for value in payload.values():
            found = _acceptance_from_payload(value)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = _acceptance_from_payload(value)
            if found is not None:
                return found
    return None


def _request_completion(
    url: str, prompt: str, model: str, engine: str, output_len: int,
    speculative: bool, timeout: int,
) -> dict:
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": output_len,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if engine == "sglang" and speculative:
        body["return_spec_tokens_details"] = True
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/completions", data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    tokens = None
    rates = []
    with urllib.request.urlopen(request, timeout=timeout) as response:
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
            usage = payload.get("usage")
            if usage is not None and usage.get("completion_tokens") is not None:
                tokens = int(usage["completion_tokens"])
            rate = _acceptance_from_payload(payload)
            if rate is not None:
                rates.append(rate)
    if tokens is None or tokens < 1:
        raise ValueError("completion stream has no generated token count")
    return {
        "tokens": tokens,
        "acceptance": sum(rates) / len(rates) if rates else None,
    }


def _run_batch(
    url: str, model: str, engine: str, batch: int, output_len: int,
    speculative: bool, timeout: int, *, prompts=None,
) -> dict:
    prompt_list = _prompts_for_batch(batch) if prompts is None else tuple(prompts)
    semaphore = threading.Semaphore(batch)
    results: list[dict | None] = [None] * len(prompt_list)

    def fire(index: int) -> None:
        with semaphore:
            try:
                results[index] = _request_completion(
                    url, prompt_list[index], model, engine, output_len, speculative, timeout,
                )
            except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
                results[index] = {"error": str(exc)}

    started = time.monotonic()
    threads = [
        threading.Thread(target=fire, args=(index,), daemon=True)
        for index in range(len(prompt_list))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.monotonic() - started
    errors = [row["error"] for row in results if row is not None and row.get("error")]
    if errors or any(row is None for row in results):
        raise RuntimeError(f"batch {batch} request failed: {errors}")
    completed = [row for row in results if row is not None]
    generated_lengths = [row["tokens"] for row in completed]
    if any(length != output_len for length in generated_lengths):
        raise ValueError(
            f"batch {batch} generated length mismatch: expected {output_len}, "
            f"got {generated_lengths}"
        )
    tokens = sum(row["tokens"] for row in completed)
    rates = [row["acceptance"] for row in completed if row["acceptance"] is not None]
    return {
        "tps": tokens / elapsed if elapsed > 0 else 0.0,
        "acceptance": sum(rates) / len(rates) if rates else None,
        "tokens": tokens,
        "elapsed_s": elapsed,
        "generated_lengths": generated_lengths,
        "expected_tokens": output_len,
        "length_match": True,
    }


def _legacy_build_table(engine: str, gamma: int, samples: dict, meta: dict) -> dict:
    rows = []
    reasons = []
    for batch in BATCHES:
        sample = samples[batch]
        spec_tps = sample["spec_tps"]
        base_tps = sample["base_tps"]
        speedup = spec_tps / base_tps if base_tps > 0 else None
        acceptance = sample.get("acceptance")
        if acceptance is None:
            reasons.append({
                "engine": engine,
                "batch": batch,
                "gamma": gamma,
                "reason": "speculative acceptance metrics were not present in the engine response",
            })
        rows.append([engine, batch, gamma, spec_tps, base_tps, speedup, acceptance])
    table_meta = dict(meta)
    table_meta["acceptance_reasons"] = reasons
    table = {
        "columns": [{"name": name} for name in LEGACY_COLUMNS],
        "rows": rows,
        "meta": table_meta,
    }
    json.dumps(table, ensure_ascii=False, allow_nan=False)
    return table


def _round_stats(rounds: list[dict]) -> tuple[float, float, float, int]:
    if not rounds:
        raise ValueError("each batch needs at least one measured round")
    values = [row["tps"] for row in rounds]
    return statistics.median(values), min(values), max(values), len(values)


def _round_acceptance(rounds: list[dict]):
    rates = [row.get("acceptance") for row in rounds if row.get("acceptance") is not None]
    return statistics.median(rates) if rates else None


def _round_length_match(round_groups: list[list[dict]]):
    values = [row.get("length_match") for rounds in round_groups for row in rounds]
    if not values or any(value is None for value in values):
        return None
    return all(values)


def build_table(engine: str, gamma: int, samples: dict, meta: dict) -> dict:
    legacy = all(
        "spec_tps" in samples[batch] and "base_tps" in samples[batch]
        for batch in BATCHES
    )
    if legacy:
        return _legacy_build_table(engine, gamma, samples, meta)
    if any(
        "spec_tps" in samples[batch] or "base_tps" in samples[batch]
        for batch in BATCHES
    ):
        raise ValueError("cannot mix legacy and round-based batch samples")

    rows = []
    reasons = []
    for batch in BATCHES:
        sample = samples[batch]
        spec_rounds = sample["spec"]
        base_rounds = sample["base"]
        spec_median, spec_min, spec_max, spec_n = _round_stats(spec_rounds)
        base_median, base_min, base_max, base_n = _round_stats(base_rounds)
        speedup = spec_median / base_median if base_median > 0 else None
        acceptance = _round_acceptance(spec_rounds)
        length_match = _round_length_match([spec_rounds, base_rounds])
        if acceptance is None:
            reasons.append({
                "engine": engine,
                "batch": batch,
                "gamma": gamma,
                "reason": "speculative acceptance metrics were not present in the engine response",
            })
        rows.append([
            engine, batch, gamma, spec_median, base_median, speedup, acceptance,
            spec_min, spec_max, spec_n, base_min, base_max, base_n,
            int(length_match) if length_match is not None else None,
        ])
    table_meta = dict(meta)
    table_meta["acceptance_reasons"] = reasons
    table = {
        "columns": [{"name": name} for name in COLUMNS],
        "rows": rows,
        "meta": table_meta,
    }
    json.dumps(table, ensure_ascii=False, allow_nan=False)
    return table


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_port(port: int, container_name: str, timeout: float = 300) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        inspected = subprocess.run(
            ["docker", "inspect", "--format", "{{.State.Running}}", container_name],
            capture_output=True, text=True, timeout=30,
        )
        if inspected.returncode != 0 or inspected.stdout.strip() != "true":
            raise RuntimeError(f"engine container {container_name} stopped before readiness")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"engine port {port} did not become ready")


def _stop_container(name: str) -> None:
    result = subprocess.run(
        ["docker", "stop", name], capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0 and "No such container" not in result.stderr:
        raise RuntimeError(f"cannot stop engine container {name}: {result.stderr.strip()}")


def _container_name(args: argparse.Namespace, mode: str) -> str:
    prefix = getattr(args, "container_prefix", "kb-f170")
    return f"{prefix}-ch11-{args.engine}-{mode}-{os.getpid()}"


def _start_container(
    args: argparse.Namespace, plan: dict, speculative: bool, port: int,
    run_dir: Path, active: list[str], meta: dict,
) -> str:
    _assert_gpu_empty(args.gpu)
    mode = "spec" if speculative else "base"
    name = _container_name(args, mode)
    engine_args = _engine_args(
        args, plan["model_revision"], plan["draft_model_revision"], port, speculative,
    )
    hf_cache = os.environ["F170_HF_CACHE_HOST"]
    command = [
        "docker", "run", "-d", "--rm", "--pull=never", "--name", name,
        "--network", "host", *_docker_gpu_args(args.gpu),
        "-e", "HF_HOME=/hf", "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1",
        "-v", f"{hf_cache}:/hf:ro",
        plan["engine_image"], *engine_args,
    ]
    started = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if started.returncode != 0:
        raise RuntimeError(f"engine container start failed: {started.stderr.strip()}")
    active.append(name)
    inspected = subprocess.run(
        ["docker", "inspect", "--format", "{{.State.Pid}}", name],
        capture_output=True, text=True, timeout=30,
    )
    if inspected.returncode != 0:
        raise RuntimeError(f"cannot read engine container PID: {inspected.stderr.strip()}")
    pid = int(inspected.stdout.strip())
    (run_dir / f"{name}.pid").write_text(f"{pid}\n", encoding="utf-8")
    (run_dir / f"{name}.container").write_text(name + "\n", encoding="utf-8")
    meta.setdefault("containers", []).append({
        "name": name, "pid": pid, "mode": mode, "image": plan["engine_image"],
    })
    meta[f"{mode}_docker_command"] = command
    _wait_for_port(port, name)
    return name


def _measure_mode(
    args: argparse.Namespace, plan: dict, speculative: bool,
    run_dir: Path, active: list[str], meta: dict, *, batches=None,
) -> dict:
    port = _free_port()
    name = _start_container(args, plan, speculative, port, run_dir, active, meta)
    try:
        url = f"http://127.0.0.1:{port}"
        selected = BATCHES if batches is None else tuple(batches)
        samples = {}
        for batch in selected:
            # Discard one warmup batch at the same concurrency as the measurement.
            _run_batch(
                url, args.model, args.engine, batch, args.output_len,
                speculative, args.request_timeout,
            )
            samples[batch] = _run_batch(
                url, args.model, args.engine, batch, args.output_len,
                speculative, args.request_timeout,
            )
        return samples
    finally:
        _stop_container(name)
        if name in active:
            active.remove(name)


def _execute(args: argparse.Namespace, parser: argparse.ArgumentParser, plan: dict) -> int:
    if "EVIDENCE_TABLE_DIR" not in os.environ:
        parser.error("execution requires EVIDENCE_TABLE_DIR")
    if "F170_HF_CACHE_HOST" not in os.environ:
        parser.error("execution requires F170_HF_CACHE_HOST")
    run_dir = Path(os.environ["EVIDENCE_TABLE_DIR"])
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(plan)
    meta.pop("engine_commands", None)
    active: list[str] = []
    try:
        _assert_gpu_empty(args.gpu)
        meta.update(_gpu_metadata(args.gpu))
        round_count = getattr(args, "rounds", 3)
        if round_count < 3:
            parser.error("--rounds must be at least 3")
        round_samples = {
            batch: {"spec": [], "base": []}
            for batch in BATCHES
        }
        round_order = []
        batch_order = []
        meta["rounds"] = round_count
        for round_index in range(round_count):
            modes = (
                (("spec", True), ("base", False))
                if round_index % 2 == 0
                else (("base", False), ("spec", True))
            )
            offset = round_index % len(BATCHES)
            selected_batches = BATCHES[offset:] + BATCHES[:offset]
            round_order.append([mode for mode, _spec in modes])
            batch_order.append(list(selected_batches))
            for mode, speculative in modes:
                measured = _measure_mode(
                    args, plan, speculative, run_dir, active, meta,
                    batches=selected_batches,
                )
                for batch in selected_batches:
                    round_samples[batch][mode].append(measured[batch])
        meta["round_order"] = round_order
        meta["batch_order"] = batch_order
        table = build_table(args.engine, args.gamma, round_samples, meta)
        if args.table_out is not None:
            writer = (
                report.write_table_with_meta_sidecar
                if args.table_out in _META_SIDECAR_TABLE_OUTS
                else report.write_table
            )
            writer(args.table_out, table["columns"], table["rows"], table["meta"])
        print(json.dumps(table, ensure_ascii=False, allow_nan=False))
        return 0
    finally:
        for name in reversed(active):
            _stop_container(name)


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
        print(f"ch11 benchmark failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
