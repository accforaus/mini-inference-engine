"""F170 additive record and command-table contracts."""

import shlex
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BATCH_COLUMNS = [
    "engine", "batch", "gamma", "tps_spec", "tps_base", "speedup", "acceptance",
]
COMPARISON_COLUMNS = [
    "engine", "n", "completed", "errors", "throughput_req_s",
    "ttft_p50_s", "ttft_p95_s", "tpot_p50_s", "tpot_p95_s", "max_concurrency",
]


def _load(name):
    with (ROOT / "bench" / name).open("rb") as stream:
        return tomllib.load(stream)


def test_f170_records_have_exact_columns_and_executable_commands():
    records = {row["id"]: row for row in _load("records.toml")["record"]}
    expected = {
        "ch11-speedup-vs-batch-vllm-qwen3-8b-gpu": (
            "python bench/run_ch11_engine_batch.py --engine vllm",
            BATCH_COLUMNS,
        ),
        "ch11-speedup-vs-batch-sglang-qwen3-8b-gpu": (
            "python bench/run_ch11_engine_batch.py --engine sglang",
            BATCH_COLUMNS,
        ),
        "ch12-vs-sglang-qwen3-8b-gpu": (
            "python bench/run_ch12_vs_engine.py --engine sglang",
            COMPARISON_COLUMNS,
        ),
    }
    for rid, (command_prefix, columns) in expected.items():
        record = records[rid]
        assert record["kind"] == "measured"
        assert record["columns"] == columns
        argv = shlex.split(record["command"])
        prefix = command_prefix.split()
        assert argv[:len(prefix)] == prefix
        assert "--gpu" in argv
        assert argv[argv.index("--gpu") + 1] == "2"
        assert "--table-out" in argv


def test_ch12_command_and_record_tables_keep_matching_strings():
    records = _load("records.toml")
    commands = _load("ch12-record-commands.toml")["command"]
    records_by_id = {row["id"]: row for row in records["record"]}
    commands_by_id = {row["id"]: row for row in commands}
    assert "ch12-vs-sglang-qwen3-8b-gpu" in commands_by_id
    for rid, command in commands_by_id.items():
        if rid in records_by_id:
            assert records_by_id[rid]["command"] == command["command"], rid
