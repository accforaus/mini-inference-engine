"""F174 record output contracts, using CPU-only fixtures."""

import hashlib
import importlib
import json
import shlex
import tomllib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _records():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        return {row["id"]: row for row in tomllib.load(stream)["record"]}


def _table_doc(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_table_and_sidecar(directory, name, meta_key=None):
    doc = _table_doc(directory / name)
    assert set(doc) == {"columns", "rows"}
    sidecar = directory / (name + ".meta.json")
    assert sidecar.is_file()
    meta = _table_doc(sidecar)
    assert isinstance(meta, dict) and meta
    if meta_key is not None:
        assert meta_key in meta
    return doc, meta


def test_f174_q1_ch05_table_keeps_meta_in_sidecar(monkeypatch, tmp_path):
    from mie import cli
    import bench.run_ch05_phases as phases

    monkeypatch.setattr(
        phases, "run_phases",
        lambda *args, **kwargs: {
            "columns": [{"name": "prompt_len"}], "rows": [[32]],
            "meta": {"threads": 4},
        },
    )
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert cli.main([
        "bench", "phases", "--model", "unused", "--prompt-lens", "32",
        "--batch", "1", "--max-new-tokens", "1", "--repeat", "1",
        "--table-out", "ch05.json",
    ]) == 0
    _assert_table_and_sidecar(tmp_path, "ch05.json", "threads")


def test_f174_q1_ch08_table_keeps_meta_in_sidecar(monkeypatch, tmp_path):
    from bench import run_ch08_serving as runner

    monkeypatch.setattr(
        runner, "_serving_table",
        lambda args: {"columns": [{"name": "scheduler"}], "rows": [["static"]]},
    )
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {"threads": threads})
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert runner.main([
        "--mode", "throughput", "--trace", "unused.jsonl",
        "--table-out", "ch08.json",
    ]) == 0
    _assert_table_and_sidecar(tmp_path, "ch08.json", "threads")


def test_f174_q2_ch07_json_main_is_numeric(monkeypatch, tmp_path, capsys):
    from bench import run_ch07_computed as runner

    record = _records()["ch07-plan-vs-actual-qwen3-8b-gpu"]
    argv = shlex.split(record["command"])
    assert argv[:2] == ["python", "bench/run_ch07_computed.py"]
    assert "--main diff_bytes" in record["command"]
    memory_columns = ["stage", "rss_bytes", "allocated_bytes", "reserved_bytes", "plan_bytes", "diff_bytes"]
    plan_columns = [
        "budget", "usable", "weights", "activation_assumed", "overhead_assumed", "kv_cache",
        "max_tokens", "requests_128", "requests_512", "requests_1024", "requests_2048",
    ]
    inputs = {
        "ch07-alloc-breakdown-qwen3-8b-gpu.json": {
            "columns": [{"name": name} for name in memory_columns],
            "rows": [
                ["loaded", 690692096, 16383586304, 16536043520, 16918341632, -534755328],
                ["prefill", 1193406464, 16534736896, 17811111936, 17119668224, -584931328],
                ["decode", 1244934144, 16534737408, 17811111936, 17119864832, -585127424],
            ],
        },
        "ch07-plan-qwen3-8b-24gib-model.json": {
            "columns": [{"name": name} for name in plan_columns],
            "rows": [[
                25769803776, 23192823398, 16381470720, 2013265920, 536870912,
                4261183488, 28898, 225, 56, 28, 14,
            ]],
        },
    }
    source_records = _records()
    for name, table in inputs.items():
        record_id = name[:-5]
        record = {
            "id": record_id,
            "status": "ok",
            "lab": {"commit": "a" * 40},
            "command": source_records[record_id]["command"],
            "table": table,
        }
        (tmp_path / name).write_text(json.dumps({"records": [record]}), encoding="utf-8")
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert runner.main(argv[2:]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["value"] == -534755328


def test_f212_q2_ch11_record_command_emits_speedup_value(monkeypatch, capsys, tmp_path):
    import bench.run_ch11_spec as runner
    import mie.kv.contiguous as contiguous
    import mie.spec.spec_engine as spec_engine

    class Tokenizer:
        eos_id = 0

        def encode(self, text):
            return [1]

    tokenizer = Tokenizer()
    model = SimpleNamespace(cfg=SimpleNamespace(vocab_size=1))
    monkeypatch.setattr(
        runner, "_load_pair",
        lambda *args: (model, model.cfg, tokenizer, model, tokenizer),
    )
    monkeypatch.setattr(runner, "_baseline_run", lambda *args, **kwargs: (8, 1_000_000_000))
    monkeypatch.setattr(
        spec_engine, "spec_generate",
        lambda *args, **kwargs: SimpleNamespace(
            tokens_per_s=16.0, acceptance=0.5, tokens_per_verify=4,
        ),
    )
    monkeypatch.setattr(contiguous, "ContiguousKVCache", lambda *args, **kwargs: object())
    argv = shlex.split(_records()["ch11-speedup-smollm2-360m-135m-cpu"]["command"])
    assert argv[:2] == ["python", "bench/run_ch11_spec.py"]
    argv[argv.index("--trials") + 1] = "1"
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert runner.main(argv[2:]) == 0
    assert (tmp_path / argv[argv.index("--table-out") + 1]).is_file()
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    output = json.loads(lines[-1])
    assert isinstance(output.get("value"), (int, float))
    assert not isinstance(output["value"], bool)
    assert output["value"] == 2.0


def test_f174_q2_ch14_index_json_main_is_numeric(monkeypatch, capsys):
    import bench.run_ch14_structured as runner

    assert "--main build_ms" in _records()["ch14-index-build-time-smollm2-135m-cpu"]["command"]
    monkeypatch.setattr(
        runner, "index_build_table",
        lambda *args, **kwargs: {
            "columns": runner.INDEX_BUILD_COLUMNS,
            "rows": [["[0-9]+", 2, 3, 3.5, 1.0, 3.5]], "meta": {},
        },
    )
    assert runner.main(["--index-build", "--json", "--main", "build_ms"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["value"] == 3.5


def test_f199_ch14_record_columns_match_code_columns():
    """F199: records.toml의 ch14 표 레코드 열이 코드 표 열과 같다."""
    import bench.run_ch14_structured as runner

    records = _records()
    assert records["ch14-regex-valid-rate-smollm2-135m-cpu"]["columns"] == [
        column["name"] for column in runner.VALID_RATE_COLUMNS]
    assert records["ch14-index-build-time-smollm2-135m-cpu"]["columns"] == [
        column["name"] for column in runner.INDEX_BUILD_COLUMNS]
    assert records["ch14-tpot-overhead-smollm2-135m-cpu"]["columns"] == [
        column["name"] for column in runner.TPOT_COLUMNS]
    assert records["ch14-json-valid-rate-smollm2-135m-cpu"]["columns"] == [
        column["name"] for column in runner.JSON_VALID_RATE_COLUMNS]
    # 결정 1의 표본 계약: 프롬프트 8개 이상 × 시드 5개 이상이 등록 명령에 있다.
    command = _records()["ch14-regex-valid-rate-smollm2-135m-cpu"]["command"]
    assert "--prompts 8" in command and "--seeds 5" in command
    json_command = _records()["ch14-json-valid-rate-smollm2-135m-cpu"]["command"]
    assert "--json-valid-rate" in json_command
    assert "--prompts 8" in json_command and "--seeds 5" in json_command


def test_f174_q3_ch10_boolean_cells_become_strings(monkeypatch):
    from bench import run_ch10_chunked as runner

    monkeypatch.setattr(
        runner, "_metrics",
        lambda results: {
            "ttft_long_p50_s": 1.0, "ttft_long_p95_s": 2.0, "itl_p95_s": 3.0,
            "prefill_tokens_between_p50": 4, "prefill_tokens_between_p95": 5,
            "prefill_tokens_between_max": 6,
        },
    )
    import mie.engine.paged_serve as paged
    monkeypatch.setattr(paged, "serve_offline", lambda *args, **kwargs: [])
    args = SimpleNamespace(token_budget=256, device="cpu")
    rows = runner._compare_rows(
        object(), object(), object(), object(), args,
        config_column="chunked_prefill", flag_column="chunked_prefill",
    )
    assert [row[0] for row in rows] == ["off", "on"]
    assert all(isinstance(row[0], str) for row in rows)


def _stage_document(input_id):
    columns = ["combo", "prefill", "decode", "sched", "other", "total"]
    document = {
        "columns": [{"name": name} for name in columns],
        "rows": [["nocache", 8, 4, 2, 6, 20]],
        "meta": {"inputs": input_id, "batch_size": 1},
    }
    payload = {"columns": document["columns"], "rows": document["rows"]}
    text = json.dumps(payload, ensure_ascii=False) + "\n"
    document["meta"].update({
        "command": (
            "python bench/run_ch12_stage_time.py --threads 4 --trials 5 "
            "--table-out ch12_stage_time.json"
        ),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    })
    return document


def test_f174_q4_amdahl_run1_and_run2_use_their_input_ids(tmp_path, capsys):
    from bench import run_ch12_amdahl as runner

    command = _records()["ch12-amdahl-smollm2-135m-cpu"]["command"]
    assert "--input-id ch12-stage-time-smollm2-135m-cpu" in command
    outputs = []
    for run, input_id in ((1, "ch12-stage-time-smollm2-135m-cpu"),
                          (2, "ch12-stage-time-smollm2-135m-cpu-r2")):
        path = tmp_path / f"stage-run{run}.json"
        path.write_text(json.dumps(_stage_document(input_id)), encoding="utf-8")
        assert runner.main([
            "--inputs", str(path), "--input-id", input_id,
        ]) == 0
        outputs.append(json.loads(capsys.readouterr().out))
    assert [output["meta"]["inputs"] for output in outputs] == [
        "ch12-stage-time-smollm2-135m-cpu",
        "ch12-stage-time-smollm2-135m-cpu-r2",
    ]


def test_f174_q5_overhead_record_has_no_url_placeholder():
    command = _records()["ch16-metrics-overhead-smollm2-135m-cpu"]["command"]
    assert command == (
        "python bench/run_ch16_overhead.py --trace bench/traces/ch08.jsonl "
        "--trials 5 --table-out ch16_overhead.json"
    )
    assert "<url>" not in command
    assert "thread_env" not in _records()["ch16-metrics-overhead-smollm2-135m-cpu"]["columns"]


def test_f174_q5_overhead_stops_each_server_it_started(monkeypatch, tmp_path):
    from bench import run_ch16_overhead as runner

    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        json.dumps({"generator": "test", "rate": 1.0}) + "\n"
        + json.dumps({"id": 0, "arrival": 0, "output_len": 1, "prompt_ids": [1]})
        + "\n", encoding="utf-8",
    )
    started = []
    stopped = []
    urls = []

    def start_server(metrics, model, threads):
        process = SimpleNamespace(pid=1000 + len(started))
        started.append((process, metrics))
        return process, f"http://127.0.0.1:{8000 + len(started)}"

    monkeypatch.setattr(runner, "_start_server", start_server)
    monkeypatch.setattr(runner, "_stop_mie", lambda process: stopped.append(process.pid))

    def replay(requests, url):
        urls.append(url)
        return [{"id": 0, "ok": True, "ttft_s": 0.001, "e2e_s": 0.001, "error": None}], 1.0

    monkeypatch.setattr(runner.loadgen, "replay", replay)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert runner.main(["--trace", str(trace), "--table-out", "overhead.json"]) == 0
    # 기본 한 쌍도 조건별 준비 실행 두 번과 측정 두 번을 모두 자기 PID로 종료한다.
    assert len(started) == 4
    assert stopped == [process.pid for process, _metrics in started]
    assert len(urls) == 4
    assert all(url.startswith("http://127.0.0.1:") for url in urls)
    _doc, meta = _assert_table_and_sidecar(tmp_path, "overhead.json", "runs")
    assert meta["round_order"] == [["off", "on"]]
    assert len(meta["runs"]) == 2
    assert len(meta["warmups"]) == 2


def test_f174_q6_ch16_table_columns_exclude_thread_env():
    from bench import loadgen
    from bench import run_ch16_saturation as runner

    assert "thread_env" not in loadgen.LOADGEN_COLUMNS
    assert "thread_env" not in runner.SATURATION_COLUMNS


def test_f174_q6_saturation_meta_sidecar_contains_thread_env(monkeypatch, tmp_path):
    from bench import run_ch16_saturation as runner

    row = {name: 1 for name in runner.SATURATION_COLUMNS}
    row.update({"rate": 1.0, "thread_env": {"OMP_NUM_THREADS": "4"}})
    monkeypatch.setattr(runner, "run_sweep", lambda *args, **kwargs: [row])
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert runner.main("unused.jsonl", "1", table_out="saturation.json") == 0
    doc, meta = _assert_table_and_sidecar(tmp_path, "saturation.json", "thread_env")
    assert "thread_env" not in [column["name"] for column in doc["columns"]]
    assert meta["thread_env"] == {"OMP_NUM_THREADS": "4"}


@pytest.mark.parametrize("module_name,argv,default_prefix", [
    ("bench.run_ch11_engine_batch", ["--engine", "vllm", "--gpu", "0"], "kb-f170"),
    ("bench.run_ch12_vs_vllm", ["--gpu", "0"], "kb-f164"),
    ("bench.run_ch12_vs_engine", ["--engine", "vllm", "--gpu", "0"], "kb-f170"),
])
def test_f174_q7_container_prefix_reaches_container_name(module_name, argv, default_prefix):
    module = importlib.import_module(module_name)
    parser = module._parser()
    args = parser.parse_args([*argv, "--container-prefix", "kb-f175"])
    if module_name == "bench.run_ch11_engine_batch":
        name = module._container_name(args, "spec")
    else:
        name = module._container_name(args)
    assert name.startswith("kb-f175-")
    default_args = parser.parse_args(argv)
    if module_name == "bench.run_ch11_engine_batch":
        default_name = module._container_name(default_args, "spec")
    else:
        default_name = module._container_name(default_args)
    assert default_name.startswith(default_prefix + "-")


def test_f174_q8_json_valid_rate_record_has_command_and_table_contract():
    record = _records()["ch14-json-valid-rate-smollm2-135m-cpu"]
    assert record["command"] == (
        "python bench/run_ch14_structured.py --json-valid-rate "
        "--prompts 8 --seeds 5 --json"
    )
    assert record["columns"] == [
        "schema", "constraint", "n_prompts", "n_seeds", "n_samples",
        "n_matched_eos", "n_matched_at_limit", "valid_rate", "n_length_limited",
    ]
