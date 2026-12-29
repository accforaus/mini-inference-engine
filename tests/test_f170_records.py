"""F170 additive record and command-table contracts.

The table contract is used by kb evidence `run` --table-from:
`evidence.py:627-658` reads the table file and assigns it to `record["table"]`.
`schemas/evidence.schema.json:98-105` requires `columns` and `rows` with
`additionalProperties: false`. The tests below
use fixture data through the real writer; they do not rerun or reuse GPU JSON.
"""

import json
import shlex
import tomllib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
BATCH_COLUMNS = [
    "engine", "batch", "gamma", "tps_spec", "tps_base", "speedup", "acceptance",
    "tps_spec_min", "tps_spec_max", "spec_rounds",
    "tps_base_min", "tps_base_max", "base_rounds", "length_match",
]
COMPARISON_COLUMNS = [
    "engine", "batch_limit", "token_budget", "budget_scope", "n", "completed", "errors",
    "throughput_req_s", "ttft_p50_s", "ttft_p95_s", "tpot_p50_s", "tpot_p95_s",
    "generated_tokens", "client_max_inflight",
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
        if rid.startswith("ch11-speedup-vs-batch-"):
            assert "--rounds" in argv
            assert int(argv[argv.index("--rounds") + 1]) >= 3


def test_ch12_command_and_record_tables_keep_matching_strings():
    records = _load("records.toml")
    commands = _load("ch12-record-commands.toml")["command"]
    records_by_id = {row["id"]: row for row in records["record"]}
    commands_by_id = {row["id"]: row for row in commands}
    assert "ch12-vs-sglang-qwen3-8b-gpu" in commands_by_id
    for rid, command in commands_by_id.items():
        if rid in records_by_id:
            assert records_by_id[rid]["command"] == command["command"], rid


def _assert_table_and_meta_sidecar(tmp_path, table_out, capsys):
    table = json.loads((tmp_path / table_out).read_text(encoding="utf-8"))
    assert set(table) == {"columns", "rows"}
    meta_path = tmp_path / f"{table_out}.meta.json"
    assert meta_path.is_file(), f"missing sibling meta file: {meta_path.name}"
    stdout_table = json.loads(capsys.readouterr().out)
    assert json.loads(meta_path.read_text(encoding="utf-8")) == stdout_table["meta"]


@pytest.mark.parametrize(
    "rid",
    [
        "ch11-speedup-vs-batch-vllm-qwen3-8b-gpu",
        "ch11-speedup-vs-batch-sglang-qwen3-8b-gpu",
    ],
)
def test_f170_ch11_table_and_meta_sidecar_contract(rid, monkeypatch, tmp_path, capsys):
    """The record command reaches the real ch11 writer without a GPU."""
    from bench import run_ch11_engine_batch as module

    monkeypatch.chdir(ROOT)
    records = {row["id"]: row for row in _load("records.toml")["record"]}
    argv = shlex.split(records[rid]["command"])
    parser = module._parser()
    args = parser.parse_args(argv[2:])
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setenv("F170_HF_CACHE_HOST", str(tmp_path))
    plan = module._validate_args(args, parser)
    monkeypatch.setattr(module, "_assert_gpu_empty", lambda _gpu: None)
    monkeypatch.setattr(module, "_gpu_metadata", lambda gpu: {"gpu_index": gpu})

    def measure(_args, _plan, speculative, *_rest, batches=None):
        selected = module.BATCHES if batches is None else batches
        if speculative:
            return {
                batch: {"tps": 8.0, "acceptance": 0.5, "length_match": True}
                for batch in selected
            }
        return {
            batch: {"tps": 4.0, "length_match": True}
            for batch in selected
        }

    monkeypatch.setattr(module, "_measure_mode", measure)
    assert module._execute(args, parser, plan) == 0
    _assert_table_and_meta_sidecar(tmp_path, args.table_out, capsys)


def test_f170_ch12_table_and_meta_sidecar_contract(monkeypatch, tmp_path, capsys):
    """The record command reaches the real ch12 writer without a GPU."""
    from bench import run_ch12_vs_engine as module
    import bench.loadgen

    monkeypatch.chdir(ROOT)
    records = {row["id"]: row for row in _load("records.toml")["record"]}
    argv = shlex.split(records["ch12-vs-sglang-qwen3-8b-gpu"]["command"])
    parser = module._parser()
    args = parser.parse_args(argv[2:])
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setenv("F170_HF_CACHE_HOST", str(tmp_path))
    plan = module._validate_args(args, parser)
    monkeypatch.setattr(module, "_assert_gpu_empty", lambda _gpu: None)
    monkeypatch.setattr(module, "_gpu_metadata", lambda gpu: {"gpu_index": gpu})
    monkeypatch.setattr(module, "_free_port", lambda: 8000)
    monkeypatch.setattr(bench.loadgen, "load_trace", lambda _path: ({}, []))
    monkeypatch.setattr(module, "pinned_threads", lambda _threads: nullcontext())
    monkeypatch.setattr(
        module.subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(pid=12345),
    )
    monkeypatch.setattr(module, "_wait_for_port", lambda *args: None)
    monkeypatch.setattr(module, "_stop_mie", lambda _process: None)
    monkeypatch.setattr(module, "replay", lambda *args: ([], 1.0))
    summary = {
        "n": 1,
        "completed": 1,
        "errors": 0,
        "throughput_req_s": 2.0,
        "ttft_p50_s": 0.1,
        "ttft_p95_s": 0.1,
        "tpot_p50_s": 0.01,
        "tpot_p95_s": 0.01,
        "generated_tokens": 2,
        "client_max_inflight": 1,
    }
    monkeypatch.setattr(module, "summarize_results", lambda *_args: dict(summary))

    def start_external(_args, _plan, _external_args, _port, _run_dir, active, _meta):
        active.append("external")
        return "external"

    monkeypatch.setattr(module, "_start_external", start_external)
    monkeypatch.setattr(module, "_stop_container", lambda _name: None)
    monkeypatch.setattr(module, "thread_metadata", lambda _threads: {"threads": 1})
    assert module._execute(args, parser, plan) == 0
    _assert_table_and_meta_sidecar(tmp_path, args.table_out, capsys)
