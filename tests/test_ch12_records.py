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
    "ch12-interaction-smollm2-135m-sharedprefix-cpu",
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
    "max_concurrency",
    "kv",
    "prefix_hit_rate",
    "prefill_chunks",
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
for _metric in (
    "throughput_req_s", "ttft_p50_s", "ttft_p95_s", "tpot_p50_s", "tpot_p95_s",
):
    for _family in ("cumulative", "removal"):
        _base = f"{_family}_{_metric}_contribution"
        ABLATION_COLUMNS.extend([
            _base + "_min", _base + "_max", _base + "_sign_changed",
        ])
EXPECTED_COMMANDS = {
    "ch12-ablation-smollm2-135m-chat-cpu":
        "python bench/run_ch12_ablation.py --trace bench/traces/ch12-chat.jsonl "
        "--steps nocache,kv,static,continuous,paged,prefix,chunked --threads 4 --trials 5 "
        "--table-out ch12_ablation_chat.json",
    "ch12-ablation-smollm2-135m-sharedprefix-cpu":
        "python bench/run_ch12_ablation.py --trace bench/traces/ch12-sharedprefix.jsonl "
        "--steps nocache,kv,static,continuous,paged,prefix,chunked --threads 4 --trials 5 "
        "--table-out ch12_ablation_sharedprefix.json",
    "ch12-ablation-smollm2-135m-longdoc-cpu":
        "python bench/run_ch12_ablation.py --trace bench/traces/ch12-longdoc.jsonl "
        "--steps nocache,kv,static,continuous,paged,prefix,chunked --threads 4 --trials 5 "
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
    "ch12-interaction-smollm2-135m-sharedprefix-cpu":
        "python bench/run_ch12_interaction.py --inputs ch12_ablation_sharedprefix.json "
        "--input-id ch12-ablation-smollm2-135m-sharedprefix-cpu --threads 4 "
        "--table-out ch12_interaction_sharedprefix.json",
}

EXPECTED_GPU_COMMANDS = {
    "ch12-ablation-qwen3-8b-chat-gpu":
        "python bench/run_ch12_ablation.py --trace bench/traces/ch12-chat.jsonl "
        "--steps nocache,kv,static,continuous,paged,prefix,chunked --model Qwen/Qwen3-8B "
        "--device cuda --dtype bf16 --threads 4 --trials 5 --table-out ch12_ablation_chat_gpu.json",
    "ch12-ablation-qwen3-8b-sharedprefix-gpu":
        "python bench/run_ch12_ablation.py --trace bench/traces/ch12-sharedprefix.jsonl "
        "--steps nocache,kv,static,continuous,paged,prefix,chunked --model Qwen/Qwen3-8B "
        "--device cuda --dtype bf16 --threads 4 --trials 5 --table-out ch12_ablation_sharedprefix_gpu.json",
    "ch12-ablation-qwen3-8b-longdoc-gpu":
        "python bench/run_ch12_ablation.py --trace bench/traces/ch12-longdoc.jsonl "
        "--steps nocache,kv,static,continuous,paged,prefix,chunked --model Qwen/Qwen3-8B "
        "--device cuda --dtype bf16 --threads 4 --trials 5 --table-out ch12_ablation_longdoc_gpu.json",
    "ch12-vs-vllm-qwen3-8b-gpu":
        "python bench/run_ch12_vs_vllm.py --model Qwen/Qwen3-8B "
        "--trace bench/traces/ch12-chat.jsonl --device cuda --dtype bf16 --gpu 2 "
        "--token-budget 128 --num-blocks 2048 --trials 5 --table-out ch12_vs_vllm.json",
    "ch12-vs-sglang-qwen3-8b-gpu":
        "python bench/run_ch12_vs_engine.py --engine sglang --model Qwen/Qwen3-8B "
        "--trace bench/traces/ch12-chat.jsonl --device cuda --dtype bf16 --gpu 2 "
        "--token-budget 128 --num-blocks 2048 --trials 5 --table-out ch12_vs_sglang.json",
}
COMPARISON_COLUMNS = [
    "engine", "batch_limit", "token_budget", "budget_scope", "n", "completed", "errors",
    "throughput_req_s", "ttft_p50_s", "ttft_p95_s", "tpot_p50_s", "tpot_p95_s",
    "generated_tokens", "client_max_inflight",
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
        "combo", "match", "tokens", "prefix_hit_tokens", "prefill_chunks", "effective",
    ]
    assert records["ch12-stage-time-smollm2-135m-cpu"]["columns"] == [
        "combo", "prefill", "decode", "sched", "other", "total",
    ]
    assert records["ch12-amdahl-smollm2-135m-cpu"]["columns"] == [
        "combo", "predicted_speedup", "measured_latency_ratio", "limit_speedup",
    ]
    interaction = records["ch12-interaction-smollm2-135m-sharedprefix-cpu"]
    assert interaction["kind"] == "computed"
    assert interaction["columns"] == ["metric", "median", "min", "max", "sign_changed"]
    assert interaction["inputs"] == "ch12-ablation-smollm2-135m-sharedprefix-cpu"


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


def test_ch12_stage_time_and_amdahl_notes_describe_input_and_null_rules():
    records = _records()
    stage_note = records["ch12-stage-time-smollm2-135m-cpu"]["note"]
    amdahl_note = records["ch12-amdahl-smollm2-135m-cpu"]["note"]
    assert "회차" in stage_note
    assert "준비 실행" in stage_note
    assert "other" in stage_note
    assert "토큰" in stage_note
    assert "sha256" in amdahl_note
    assert "null" in amdahl_note
    assert "잡음" in amdahl_note


def test_ch12_stage_time_note_excludes_tokenization_and_classifies_block_preparation():
    records = _records()
    stage_note = records["ch12-stage-time-smollm2-135m-cpu"]["note"]
    assert "토큰화는 측정 시작 전에 끝나므로 측정 시간과 네 단계에 포함하지 않습니다." in stage_note
    assert "블록 저장소를 만들고 블록을 할당하는 시간은 모든 조합에서 sched에 귀속합니다." in stage_note
    assert "other에는 토큰화" not in stage_note


def test_gpu_records_have_commands_and_columns():
    records = _records()
    assert set(GPU_IDS) <= set(records)
    for rid in GPU_IDS:
        assert records[rid]["command"] == EXPECTED_GPU_COMMANDS[rid]
        assert "GPU 후속 티켓" not in records[rid]["note"]
    for rid in GPU_ABLATION_IDS:
        assert records[rid]["columns"] == ABLATION_COLUMNS
    assert records["ch12-vs-vllm-qwen3-8b-gpu"]["columns"] == COMPARISON_COLUMNS
    assert records["ch12-vs-sglang-qwen3-8b-gpu"]["columns"] == COMPARISON_COLUMNS


def test_sglang_record_note_describes_all_budget_options_and_source_lines():
    note = _records()["ch12-vs-sglang-qwen3-8b-gpu"]["note"]

    assert "--max-running-requests" in note
    assert "--max-prefill-tokens" in note
    assert "--chunked-prefill-size" in note
    assert "기본값 행은 세 옵션" in note
    assert "청크당 최대 토큰" in note
    assert "schedule.py#L52-L55" in note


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
