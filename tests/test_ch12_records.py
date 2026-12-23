"""Static contracts for ch12 record entries and the GPU command skeleton."""

import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CPU_IDS = (
    "ch12-ablation-smollm2-135m-chat-cpu",
    "ch12-ablation-smollm2-135m-sharedprefix-cpu",
    "ch12-ablation-smollm2-135m-longdoc-cpu",
    "ch12-flags-equivalence-smollm2-135m-cpu",
    "ch12-stage-time-smollm2-135m-cpu",
    "ch12-amdahl-smollm2-135m-cpu",
)
GPU_IDS = (
    "ch12-ablation-qwen3-8b-chat-gpu",
    "ch12-ablation-qwen3-8b-sharedprefix-gpu",
    "ch12-ablation-qwen3-8b-longdoc-gpu",
    "ch12-vs-vllm-qwen3-8b-gpu",
    "ch12-vs-sglang-qwen3-8b-gpu",
)
ABLATION_IDS = (
    "ch12-ablation-smollm2-135m-chat-cpu",
    "ch12-ablation-smollm2-135m-sharedprefix-cpu",
    "ch12-ablation-smollm2-135m-longdoc-cpu",
)
GPU_ABLATION_IDS = (
    "ch12-ablation-qwen3-8b-chat-gpu",
    "ch12-ablation-qwen3-8b-sharedprefix-gpu",
    "ch12-ablation-qwen3-8b-longdoc-gpu",
)
ABLATION_COLUMNS = [
    "step",
    "combo",
    "throughput_req_s",
    "ttft_p50_s",
    "ttft_p95_s",
    "tpot_p50_s",
    "tpot_p95_s",
    "cumulative_throughput_req_s_contribution",
    "removal_throughput_req_s_contribution",
    "cumulative_ttft_p50_s_contribution",
    "removal_ttft_p50_s_contribution",
    "cumulative_ttft_p95_s_contribution",
    "removal_ttft_p95_s_contribution",
    "cumulative_tpot_p50_s_contribution",
    "removal_tpot_p50_s_contribution",
    "cumulative_tpot_p95_s_contribution",
    "removal_tpot_p95_s_contribution",
]
EXPECTED_COMMANDS = {
    "ch12-ablation-smollm2-135m-chat-cpu":
        "python bench/run_ch12_ablation.py --trace bench/traces/ch12-chat.jsonl "
        "--steps nocache,kv,continuous,paged,prefix,chunked --threads 4 --trials 5 "
        "--table-out ch12_ablation_chat.json",
    "ch12-ablation-smollm2-135m-sharedprefix-cpu":
        "python bench/run_ch12_ablation.py --trace bench/traces/ch12-sharedprefix.jsonl "
        "--steps nocache,kv,continuous,paged,prefix,chunked --threads 4 --trials 5 "
        "--table-out ch12_ablation_sharedprefix.json",
    "ch12-ablation-smollm2-135m-longdoc-cpu":
        "python bench/run_ch12_ablation.py --trace bench/traces/ch12-longdoc.jsonl "
        "--steps nocache,kv,continuous,paged,prefix,chunked --threads 4 --trials 5 "
        "--table-out ch12_ablation_longdoc.json",
    "ch12-flags-equivalence-smollm2-135m-cpu":
        "python bench/run_ch12_flags.py --threads 4 --max-new-tokens 8 "
        "--table-out ch12_flags_equivalence.json",
    "ch12-stage-time-smollm2-135m-cpu":
        "python bench/run_ch12_stage_time.py --threads 4 --trials 5 "
        "--table-out ch12_stage_time.json",
    # The derived record reads the measured stage-time JSON and writes a table and sidecar.
    "ch12-amdahl-smollm2-135m-cpu":
        "python bench/run_ch12_amdahl.py --inputs ch12_stage_time.json "
        "--input-id ch12-stage-time-smollm2-135m-cpu --threads 4 --table-out ch12_amdahl.json",
}

EXPECTED_GPU_COMMANDS = {
    "ch12-ablation-qwen3-8b-chat-gpu":
        "python bench/run_ch12_ablation.py --trace bench/traces/ch12-chat.jsonl "
        "--steps nocache,kv,continuous,paged,prefix,chunked --model Qwen/Qwen3-8B "
        "--device cuda --dtype bf16 --threads 4 --trials 5 --table-out ch12_ablation_chat_gpu.json",
    "ch12-ablation-qwen3-8b-sharedprefix-gpu":
        "python bench/run_ch12_ablation.py --trace bench/traces/ch12-sharedprefix.jsonl "
        "--steps nocache,kv,continuous,paged,prefix,chunked --model Qwen/Qwen3-8B "
        "--device cuda --dtype bf16 --threads 4 --trials 5 --table-out ch12_ablation_sharedprefix_gpu.json",
    "ch12-ablation-qwen3-8b-longdoc-gpu":
        "python bench/run_ch12_ablation.py --trace bench/traces/ch12-longdoc.jsonl "
        "--steps nocache,kv,continuous,paged,prefix,chunked --model Qwen/Qwen3-8B "
        "--device cuda --dtype bf16 --threads 4 --trials 5 --table-out ch12_ablation_longdoc_gpu.json",
    "ch12-vs-vllm-qwen3-8b-gpu":
        "python bench/run_ch12_vs_vllm.py --model Qwen/Qwen3-8B "
        "--trace bench/traces/ch12-chat.jsonl --device cuda --dtype bf16 --gpu 2 "
        "--trials 5 --table-out ch12_vs_vllm.json",
    "ch12-vs-sglang-qwen3-8b-gpu":
        "python bench/run_ch12_vs_engine.py --engine sglang --model Qwen/Qwen3-8B "
        "--trace bench/traces/ch12-chat.jsonl --device cuda --dtype bf16 --gpu 2 "
        "--table-out ch12_vs_sglang.json",
}
COMPARISON_COLUMNS = [
    "engine", "n", "completed", "errors", "throughput_req_s",
    "ttft_p50_s", "ttft_p95_s", "tpot_p50_s", "tpot_p95_s", "max_concurrency",
]


def _records():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        return {row["id"]: row for row in tomllib.load(stream)["record"]}


def test_cpu_record_ids_commands_and_columns():
    records = _records()
    assert set(CPU_IDS) <= set(records)
    for rid in CPU_IDS:
        record = records[rid]
        assert record["command"] == EXPECTED_COMMANDS[rid]
        argv = shlex.split(record["command"])
        assert argv[0] == "python"
        assert argv[1].startswith("bench/")
        assert not argv[1].startswith("/")
        assert argv[argv.index("--threads") + 1] == "4"
    for rid in ABLATION_IDS:
        assert records[rid]["kind"] == "measured"
        assert records[rid]["columns"] == ABLATION_COLUMNS
    assert records["ch12-flags-equivalence-smollm2-135m-cpu"]["columns"] == [
        "combo", "match", "tokens",
    ]
    assert records["ch12-stage-time-smollm2-135m-cpu"]["columns"] == [
        "combo", "prefill", "decode", "sched", "other", "total",
    ]
    assert records["ch12-amdahl-smollm2-135m-cpu"]["columns"] == [
        "combo", "predicted_speedup", "measured_latency_ratio", "limit_speedup",
    ]


def test_amdahl_input_is_the_stage_time_json_record():
    records = _records()
    amdahl = records["ch12-amdahl-smollm2-135m-cpu"]
    stage = records["ch12-stage-time-smollm2-135m-cpu"]
    amdahl_argv = shlex.split(amdahl["command"])
    stage_argv = shlex.split(stage["command"])
    input_name = amdahl_argv[amdahl_argv.index("--inputs") + 1]
    output_name = stage_argv[stage_argv.index("--table-out") + 1]
    assert input_name == output_name
    assert input_name.endswith(".json")
    assert amdahl["inputs"] == "ch12-stage-time-smollm2-135m-cpu"
    assert amdahl["kind"] == "computed"


def test_gpu_records_have_commands_and_columns():
    records = _records()
    assert set(GPU_IDS) <= set(records)
    for rid in GPU_IDS:
        assert records[rid]["command"] == EXPECTED_GPU_COMMANDS[rid]
        assert "GPU 후속 티켓" not in records[rid]["note"]
    for rid in GPU_ABLATION_IDS:
        assert records[rid]["columns"] == ABLATION_COLUMNS
    assert records["ch12-vs-vllm-qwen3-8b-gpu"]["columns"] == COMPARISON_COLUMNS


def test_gpu_command_supports_help_without_running_a_comparison():
    result = subprocess.run(
        [sys.executable, "bench/run_ch12_vs_vllm.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
    assert "--model" in result.stdout
    assert "--trace" in result.stdout
    assert "--table-out" in result.stdout
    assert "--gpu" in result.stdout
    assert "--dry-run" in result.stdout


def test_gpu_command_requires_gpu_selection_without_running_a_comparison():
    result = subprocess.run(
        [sys.executable, "bench/run_ch12_vs_vllm.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 2, result.stderr
    assert "--gpu" in result.stderr
