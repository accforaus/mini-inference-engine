"""F213 additional RED contracts for budgets, table scopes, and evidence cells."""

import copy
import tomllib
from contextlib import nullcontext
from pathlib import Path

import pytest

from table_cell_schema import schema_errors, valid_cell


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_COLUMNS = [
    "engine", "batch_limit", "token_budget", "budget_scope", "n", "completed", "errors",
    "throughput_req_s", "ttft_p50_s", "ttft_p95_s", "tpot_p50_s", "tpot_p95_s",
    "generated_tokens", "client_max_inflight",
]
RECORD_IDS = (
    "ch12-vs-vllm-qwen3-8b-gpu",
    "ch12-vs-sglang-qwen3-8b-gpu",
)


def _summary():
    return {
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


def _capture_vllm_rows(monkeypatch, tmp_path):
    from bench import run_ch12_vs_vllm as module
    import bench.loadgen

    parser = module._parser()
    args = parser.parse_args([
        "--gpu", "2", "--model", "Qwen/Qwen3-8B",
        "--trace", "bench/traces/ch12-chat.jsonl",
        "--token-budget", "64", "--max-num-batched-tokens", "96",
    ])
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setenv("F164_HF_CACHE_HOST", str(tmp_path))
    monkeypatch.setattr(module, "_gpu_metadata", lambda gpu: {"gpu_index": gpu})
    monkeypatch.setattr(module, "pinned_threads", lambda _threads: nullcontext())
    monkeypatch.setattr(module, "thread_metadata", lambda _threads: {})
    monkeypatch.setattr(bench.loadgen, "load_trace", lambda _path: ({}, []))
    captured = {}

    def fake_rounds(rows, _rounds, _measure, build_table):
        captured["rows"] = copy.deepcopy(rows)
        table = build_table({})
        captured["meta"] = copy.deepcopy(table.get("meta", {}))
        return table, [], [], []

    monkeypatch.setattr(module, "run_rotated_rounds", fake_rounds)
    assert module._execute(args, parser) == 0
    assert captured.get("rows") is not None
    return args, captured["rows"], captured["meta"]


def _capture_sglang_rows(monkeypatch, tmp_path):
    from bench import run_ch12_vs_engine as module
    import bench.loadgen

    parser = module._parser()
    args = parser.parse_args([
        "--engine", "sglang", "--gpu", "2", "--model", "Qwen/Qwen3-8B",
        "--trace", "bench/traces/ch12-chat.jsonl",
        "--token-budget", "64", "--max-num-batched-tokens", "96",
    ])
    plan = module._validate_args(args, parser)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setenv("F170_HF_CACHE_HOST", str(tmp_path))
    monkeypatch.setattr(module, "_assert_gpu_empty", lambda _gpu: None)
    monkeypatch.setattr(module, "_gpu_metadata", lambda gpu: {"gpu_index": gpu})
    monkeypatch.setattr(module, "pinned_threads", lambda _threads: nullcontext())
    monkeypatch.setattr(module, "thread_metadata", lambda _threads: {})
    monkeypatch.setattr(bench.loadgen, "load_trace", lambda _path: ({}, []))
    captured = {}

    def fake_rounds(rows, _rounds, _measure, build_table):
        captured["rows"] = copy.deepcopy(rows)
        table = build_table({})
        captured["meta"] = copy.deepcopy(table.get("meta", {}))
        return table, [], [], []

    monkeypatch.setattr(module, "run_rotated_rounds", fake_rounds)
    assert module._execute(args, parser, plan) == 0
    assert captured.get("rows") is not None
    return args, captured["rows"], captured["meta"]


def _option_value(command, option):
    return command[command.index(option) + 1]


def _assert_received_row_budgets(args, rows, meta):
    assert rows[0]["token_budget"] == args.token_budget
    assert rows[0]["server_token_budget"] == args.token_budget
    for row in rows[1:3]:
        assert row["token_budget"] == args.max_num_batched_tokens
        assert row["server_token_budget"] == args.max_num_batched_tokens
    assert rows[-1]["token_budget"] == "기본값"
    assert rows[-1]["server_token_budget"] is None

    assert meta["token_budget"] == args.token_budget
    assert meta["max_num_batched_tokens"] == args.max_num_batched_tokens
    assert _option_value(meta["mie_command"], "--token-budget") == str(args.token_budget)
    if getattr(args, "engine", "vllm") == "sglang":
        assert _option_value(
            meta["external_command"], "--max-prefill-tokens",
        ) == str(args.max_num_batched_tokens)
        assert _option_value(
            meta["external_command"], "--chunked-prefill-size",
        ) == str(args.max_num_batched_tokens)
    else:
        assert _option_value(
            meta["vllm_command"], "--max-num-batched-tokens",
        ) == str(args.max_num_batched_tokens)


def test_vllm_execution_rows_use_received_budget_values(monkeypatch, tmp_path):
    args, rows, meta = _capture_vllm_rows(monkeypatch, tmp_path)
    _assert_received_row_budgets(args, rows, meta)


def test_sglang_execution_rows_use_received_budget_values(monkeypatch, tmp_path):
    args, rows, meta = _capture_sglang_rows(monkeypatch, tmp_path)
    _assert_received_row_budgets(args, rows, meta)


def test_sglang_plan_uses_max_batched_tokens_for_chunked_prefill():
    from bench import run_ch12_vs_engine as module

    parser = module._parser()
    args = parser.parse_args([
        "--engine", "sglang", "--gpu", "2", "--model", "Qwen/Qwen3-8B",
        "--trace", "bench/traces/ch12-chat.jsonl",
        "--token-budget", "64", "--max-num-batched-tokens", "96",
    ])
    plan = module._validate_args(args, parser)
    mie = plan["mie_command"]
    external = plan["external_command"]

    assert mie[mie.index("--token-budget") + 1] == "64"
    assert external[external.index("--max-prefill-tokens") + 1] == "96"
    assert "--chunked-prefill-size" in external
    assert external[external.index("--chunked-prefill-size") + 1] == "96"
    assert plan["token_budget"] == 64
    assert plan["max_num_batched_tokens"] == 96


@pytest.mark.parametrize(
    "engine,expected_scope",
    [("vllm", "prefill+decode"), ("sglang", "prefill")],
)
def test_comparison_table_records_budget_scope(engine, expected_scope):
    if engine == "vllm":
        from bench import run_ch12_vs_vllm as module
        rows = module.comparison_rows(engine)
        table = module.build_comparison_table(
            {row["key"]: _summary() for row in rows}, {}, rows=rows,
        )
    else:
        from bench import run_ch12_vs_engine as module
        rows = module.comparison_rows(engine)
        table = module.build_comparison_table(
            {row["key"]: _summary() for row in rows}, engine, {}, rows=rows,
        )

    names = [column["name"] for column in table["columns"]]
    assert "budget_scope" in names
    expected_scopes = (
        [expected_scope] * len(rows)
        if engine == "vllm"
        else ["prefill+decode"] + ["prefill"] * (len(rows) - 1)
    )
    assert [row[names.index("budget_scope")] for row in table["rows"]] == expected_scopes
    assert [row[names.index("token_budget")] for row in table["rows"]] == [
        128, 128, 128, "기본값"
    ]


def _record_spec(record_id):
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = tomllib.load(stream)["record"]
    return next(record for record in records if record["id"] == record_id)


def _record_document(record_id, table):
    spec = _record_spec(record_id)
    record = {
        "id": spec["id"],
        "kind": spec["kind"],
        "status": "ok",
        "value": None,
        "unit": spec["unit"],
        "command": spec["command"],
        "lab": {
            "repo": "https://example.invalid/lab.git",
            "commit": "0" * 40,
        },
        "env": {"os": "Linux", "python": "3.12"},
        "created_at": "2026-12-29T00:00:00Z",
        "table": {"columns": table["columns"], "rows": table["rows"]},
    }
    if "note" in spec:
        record["note"] = spec["note"]
    return {"records": [record]}


@pytest.mark.parametrize(
    "engine,record_id",
    [("vllm", RECORD_IDS[0]), ("sglang", RECORD_IDS[1])],
)
def test_comparison_record_schema_and_budget_scope_contract(engine, record_id):
    if engine == "vllm":
        from bench import run_ch12_vs_vllm as module
        rows = module.comparison_rows(engine)
        table = module.build_comparison_table(
            {row["key"]: _summary() for row in rows}, {}, rows=rows,
        )
    else:
        from bench import run_ch12_vs_engine as module
        rows = module.comparison_rows(engine)
        table = module.build_comparison_table(
            {row["key"]: _summary() for row in rows}, engine, {}, rows=rows,
        )

    assert schema_errors(_record_document(record_id, table)) == []
    for row in table["rows"]:
        for cell in row:
            assert valid_cell(cell)

    names = [column["name"] for column in table["columns"]]
    for invalid in (True, {"invalid": "object"}, ["invalid", "array"]):
        invalid_table = copy.deepcopy(table)
        invalid_table["rows"][0][names.index("n")] = invalid
        errors = schema_errors(_record_document(record_id, invalid_table))
        assert errors

    assert "budget_scope" in names
    assert names == EXPECTED_COLUMNS
    for record_id in RECORD_IDS:
        assert _record_spec(record_id)["columns"] == EXPECTED_COLUMNS
