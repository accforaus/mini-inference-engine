"""F178 command repetition and output contract tests (GPU-free)."""

import json
import shlex
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _records():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        return {row["id"]: row for row in tomllib.load(stream)["record"]}


def test_f178_trials_use_cell_medians_and_sidecar_stats(monkeypatch, tmp_path):
    from mie import cli

    tables = iter([
        {"columns": [{"name": "label"}, {"name": "value"}],
         "rows": [["x", 10]], "meta": {"threads": 4}},
        {"columns": [{"name": "label"}, {"name": "value"}],
         "rows": [["x", 20]], "meta": {"threads": 4}},
        {"columns": [{"name": "label"}, {"name": "value"}],
         "rows": [["x", 30]], "meta": {"threads": 4}},
    ])
    monkeypatch.setattr(cli, "bandwidth_table", lambda *args, **kwargs: next(tables))
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert cli.main([
        "bench", "bandwidth", "--size", "1", "--repeat", "10",
        "--trials", "3", "--table-out", "trials.json",
    ]) == 0

    document = json.loads((tmp_path / "trials.json").read_text(encoding="utf-8"))
    assert set(document) == {"columns", "rows"}
    assert document["rows"] == [["x", 20]]
    meta = json.loads((tmp_path / "trials.json.meta.json").read_text(encoding="utf-8"))
    assert meta["threads"] == 4
    assert meta["trials"]["n"] == 3
    assert meta["trials"]["min"] == 10
    assert meta["trials"]["max"] == 30


def test_f178_gemm_trials_use_medians_and_sidecar(monkeypatch, tmp_path):
    from bench import sysinfo
    from mie import cli

    tables = iter([
        {"columns": [{"name": "label"}, {"name": "value"}],
         "rows": [["x", 10]], "meta": {"threads": 4}},
        {"columns": [{"name": "label"}, {"name": "value"}],
         "rows": [["x", 20]], "meta": {"threads": 4}},
        {"columns": [{"name": "label"}, {"name": "value"}],
         "rows": [["x", 30]], "meta": {"threads": 4}},
    ])
    monkeypatch.setattr(sysinfo, "read_llc", lambda root: ({"size_bytes": 1024}, None))
    monkeypatch.setattr(cli, "gemm_sweep_table", lambda *args, **kwargs: next(tables))
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert cli.main([
        "bench", "gemm", "--sweep", "--trials", "3", "--table-out", "gemm.json",
    ]) == 0

    document = json.loads((tmp_path / "gemm.json").read_text(encoding="utf-8"))
    assert document["rows"] == [["x", 20]]
    meta = json.loads((tmp_path / "gemm.json.meta.json").read_text(encoding="utf-8"))
    assert meta["trials"]["n"] == 3
    assert meta["trials"]["min"] == 10
    assert meta["trials"]["max"] == 30


def test_f178_trial_record_commands_cover_measured_targets_only():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = {row["id"]: row for row in tomllib.load(stream)["record"]}

    trial_ids = {
        "ch03-copy-bw-cpu",
        "ch03-gemm-sweep-llc-cpu",
        "ch03-gemv-resident-cpu",
        "ch03-gemv-llc-cpu",
        "ch03-gemm-peak-cpu",
        "ch03-gemm-m-sweep-resident-cpu",
        "ch03-gemm-m-sweep-llc-cpu",
        "ch03-gemv-rotate-cpu",
        "ch03-warmup-effect-cpu",
        "ch03-warmup-time-cpu",
        "ch05-tpot-vs-batch-smollm2-135m-cpu",
        "ch05-throughput-vs-batch-smollm2-135m-cpu",
        "ch06-peak-mem-naive-cpu",
        "ch06-peak-mem-tiled-cpu",
        "ch06-time-naive-vs-tiled-cpu",
        "ch06-sdpa-backend-time-gpu",
        "ch06-sdpa-backend-mem-gpu",
        "ch08-throughput-static-vs-cont-smollm2-135m-cpu",
        "ch08-latency-pctl-static-vs-cont-smollm2-135m-cpu",
        "ch08-variance-sweep-smollm2-135m-cpu",
        "ch09-step-latency-vs-blocksize-smollm2-135m-cpu",
        "ch09-serving-paged-qwen3-8b-gpu",
        "ch09-max-concurrency-smollm2-135m-cpu",
        "ch09-waste-vs-blocksize-cpu",
        "ch10-ttft-vs-prefix-ratio-smollm2-135m-cpu",
        "ch11-speedup-smollm2-360m-135m-cpu",
        "ch11-speedup-vs-batch-qwen3-8b-gpu",
        "ch12-ablation-smollm2-135m-chat-cpu",
        "ch12-ablation-smollm2-135m-sharedprefix-cpu",
        "ch12-ablation-smollm2-135m-longdoc-cpu",
        "ch12-stage-time-smollm2-135m-cpu",
        "ch12-ablation-qwen3-8b-chat-gpu",
        "ch12-ablation-qwen3-8b-sharedprefix-gpu",
        "ch12-ablation-qwen3-8b-longdoc-gpu",
        "ch12-vs-vllm-qwen3-8b-gpu",
        "ch13-decode-step-smollm2-135m-cpu",
        "ch14-index-build-time-smollm2-135m-cpu",
        "ch14-tpot-overhead-smollm2-135m-cpu",
        "ch16-metrics-overhead-smollm2-135m-cpu",
        "ch16-saturation-sweep-smollm2-135m-cpu",
        "ch16-kv-pressure-smollm2-135m-cpu",
    }
    for record_id in sorted(trial_ids):
        argv = shlex.split(records[record_id]["command"])
        assert "--trials" in argv, record_id
        assert int(argv[argv.index("--trials") + 1]) >= 5, record_id

    assert "ch16-metrics-vs-log-smollm2-135m-cpu" not in trial_ids
    vs_log_argv = shlex.split(records["ch16-metrics-vs-log-smollm2-135m-cpu"]["command"])
    assert "--trials" not in vs_log_argv

    computed_ids = {
        "ch03-ridge-point-cpu",
        "ch03-gemv-intensity-model",
        "ch07-plan-vs-actual-qwen3-8b-gpu",
        "ch07-alloc-rounding-qwen3-8b-model",
        "ch07-kv-delta-qwen3-8b-gpu",
        "ch07-plan-quant-qwen3-8b-24gib-model",
        "ch08-static-waste-model",
        "ch09-waste-contig-vs-paged-model",
        "ch09-cow-blocks-cpu",
        "ch10-hit-rate-model",
        "ch11-expected-tokens-model",
        "ch12-amdahl-smollm2-135m-cpu",
    }
    for record_id in sorted(computed_ids):
        assert "--trials" not in shlex.split(records[record_id]["command"]), record_id

    non_timing_ids = {
        "ch03-llc-size-cpu",
        "ch07-rss-breakdown-smollm2-135m-cpu",
        "ch07-peak-qwen3-8b-gpu",
        "ch07-rss-split-smollm2-135m-cpu",
    }
    for record_id in sorted(non_timing_ids):
        assert "--trials" not in shlex.split(records[record_id]["command"]), record_id


CH03_TABLE_RECORD_IDS = [
    "ch03-copy-bw-cpu",
    "ch03-gemm-sweep-llc-cpu",
    "ch03-gemv-resident-cpu",
    "ch03-gemv-llc-cpu",
    "ch03-gemm-peak-cpu",
    "ch03-gemm-m-sweep-resident-cpu",
    "ch03-gemm-m-sweep-llc-cpu",
    "ch03-gemv-rotate-cpu",
    "ch03-warmup-effect-cpu",
    "ch03-warmup-time-cpu",
]


@pytest.mark.parametrize("record_id", CH03_TABLE_RECORD_IDS)
def test_f178_ch03_tables_keep_meta_in_sidecar(monkeypatch, tmp_path, record_id):
    from bench import sysinfo
    from mie import cli

    record = _records()[record_id]
    columns = record["columns"]

    def fake_table(*args, **kwargs):
        return {
            "columns": [{"name": name} for name in columns],
            "rows": [[10 for _ in columns]],
            "meta": {"threads": 4},
        }

    monkeypatch.setattr(cli, "bandwidth_table", fake_table)
    monkeypatch.setattr(cli, "warmup_table", fake_table)
    monkeypatch.setattr(cli, "warmup_time_table", fake_table, raising=False)
    monkeypatch.setattr(cli, "gemm_sweep_table", fake_table)
    monkeypatch.setattr(cli, "gemm_m_sweep_table", fake_table)
    monkeypatch.setattr(cli, "gemv_compare_table", fake_table)
    monkeypatch.setattr(
        sysinfo, "read_llc", lambda root: ({"size_bytes": 1024}, None),
    )
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    argv = shlex.split(record["command"])
    assert argv[0] == "mie"
    assert cli.main(argv[1:]) == 0

    output_name = argv[argv.index("--table-out") + 1]
    document = json.loads((tmp_path / output_name).read_text(encoding="utf-8"))
    assert set(document) == {"columns", "rows"}
    assert [column["name"] for column in document["columns"]] == columns
    sidecar = tmp_path / (output_name + ".meta.json")
    assert sidecar.is_file()
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    assert meta["threads"] == 4
    assert meta["trials"]["n"] == 5


def test_f222_ch03_trials_aggregate_warmup_meta(monkeypatch, tmp_path):
    from bench import sysinfo
    from mie import cli

    counts = [
        {"8": 3, "16": 5},
        {"8": 9, "16": 7},
        {"8": 5, "16": 11},
        {"8": 7, "16": 13},
        {"8": 11, "16": 15},
    ]
    tables = iter([
        {
            "columns": [{"name": "M"}, {"name": "GFLOP/s"}],
            "rows": [[8, 10 + trial], [16, 20 + trial]],
            "meta": {
                "threads": 4,
                "min_warmup_s": 0.2,
                "warmup_calls": count,
            },
        }
        for trial, count in enumerate(counts)
    ])
    monkeypatch.setattr(cli, "gemm_sweep_table", lambda *args, **kwargs: next(tables))
    monkeypatch.setattr(sysinfo, "read_llc", lambda root: ({"size_bytes": 1024}, None))
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert cli.main([
        "bench", "gemm", "--sweep", "--trials", "5",
        "--table-out", "gemm.json",
    ]) == 0

    document = json.loads((tmp_path / "gemm.json").read_text(encoding="utf-8"))
    assert document["rows"] == [[8, 12], [16, 22]]
    meta = json.loads((tmp_path / "gemm.json.meta.json").read_text(encoding="utf-8"))
    assert meta["warmup_calls"] == {"8": 7, "16": 11}
    assert meta["min_warmup_s"] == 0.2
    assert meta["threads"] == 4
    assert meta["trials"]["n"] == 5


def test_f222_bandwidth_trials_aggregate_scalar_warmup_meta(monkeypatch, tmp_path):
    from mie import cli

    counts = [3, 9, 5, 7, 11]
    tables = iter([
        {
            "columns": [{"name": "bytes"}, {"name": "n"}, {"name": "median"}],
            "rows": [[1, 10, 100 + 10 * trial]],
            "meta": {"min_warmup_s": 0.1, "warmup_calls": count},
        }
        for trial, count in enumerate(counts)
    ])
    monkeypatch.setattr(cli, "bandwidth_table", lambda *args, **kwargs: next(tables))
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert cli.main([
        "bench", "bandwidth", "--size", "1", "--repeat", "10", "--trials", "5",
        "--table-out", "bandwidth.json",
    ]) == 0

    document = json.loads((tmp_path / "bandwidth.json").read_text(encoding="utf-8"))
    assert document["rows"] == [[1, 10, 120]]
    meta = json.loads(
        (tmp_path / "bandwidth.json.meta.json").read_text(encoding="utf-8")
    )
    assert meta["warmup_calls"] == 7
    assert meta["min_warmup_s"] == 0.1
    assert meta["trials"]["n"] == 5


def test_f222_by_time_trials_keep_row_identifiers_and_sidecar(monkeypatch, tmp_path):
    from bench import sysinfo
    from mie import cli

    warmup_seconds = [0, 0.01, 0.03, 0.1, 0.3, 1, 2]
    columns = [
        {"name": "warmup_s"}, {"name": "warmup_calls"},
        {"name": "median_us"}, {"name": "GFLOP/s"},
    ]
    tables = iter([
        {
            "columns": columns,
            "rows": [
                [
                    warmup_s,
                    0 if row_index == 0 else trial + row_index,
                    100 + 10 * trial + row_index,
                    1 + trial + row_index,
                ]
                for row_index, warmup_s in enumerate(warmup_seconds)
            ],
            "meta": {"K": 8, "N": 8, "row_sleep_s": 1.0},
        }
        for trial in range(5)
    ])
    monkeypatch.setattr(cli, "warmup_time_table", lambda *args, **kwargs: next(tables))
    monkeypatch.setattr(sysinfo, "read_llc", lambda root: ({"size_bytes": 1024}, None))
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert cli.main([
        "bench", "warmup", "--by-time", "--threads", "4", "--trials", "5",
        "--table-out", "time.json",
    ]) == 0

    document = json.loads((tmp_path / "time.json").read_text(encoding="utf-8"))
    assert [row[0] for row in document["rows"]] == warmup_seconds
    assert [row[1] for row in document["rows"]] == [
        0 if row_index == 0 else 2 + row_index
        for row_index in range(len(warmup_seconds))
    ]
    assert [row[2] for row in document["rows"]] == [
        120 + row_index for row_index in range(len(warmup_seconds))
    ]
    meta = json.loads((tmp_path / "time.json.meta.json").read_text(encoding="utf-8"))
    assert meta["K"] == 8 and meta["N"] == 8
    assert meta["row_sleep_s"] == 1.0
    assert meta["trials"]["n"] == 5


def test_f178_ch03_ridge_point_stdout_contract(capsys):
    from mie import cli

    record = _records()["ch03-ridge-point-cpu"]
    command = record["command"].replace("<traffic GB/s>", "50")
    argv = shlex.split(command)
    argv[argv.index("--peak-gflops") + 1] = "100"
    assert argv[0] == "mie"

    assert cli.main(argv[1:]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert json.loads(lines[-1]) == {"value": 2.0, "unit": "FLOP/byte"}


def test_f178_ch03_llc_size_record_emits_one_value(monkeypatch, capsys, tmp_path):
    from bench import sysinfo
    from mie import cli

    record = _records()["ch03-llc-size-cpu"]
    entries = [{
        "level": 3, "type": "Unified", "id": 0, "size": 123456,
        "shared_cpu_list": "0-7",
    }]
    monkeypatch.setattr(sysinfo, "read_llcs", lambda root: (entries, None))
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    argv = shlex.split(record["command"])
    assert argv[0] == "mie"

    assert cli.main(argv[1:]) == 0
    out_name = argv[argv.index("--table-out") + 1]
    doc = json.loads((tmp_path / out_name).read_text(encoding="utf-8"))
    assert [c["name"] for c in doc["columns"]] == record["columns"]
    assert doc["rows"] == [[3, "Unified", 0, 123456, "0-7"]]


def test_f178_env_redacts_actual_cpu_model(monkeypatch, capsys):
    from bench import sysinfo
    from mie import cli

    actual_model = "Example CPU @ 3.0GHz"
    monkeypatch.setattr(
        sysinfo, "collect", lambda: {"cpu": {"model": actual_model}},
    )

    assert cli.main(["env"]) == 0
    captured = capsys.readouterr()
    assert actual_model not in captured.out
    assert json.loads(captured.out)["cpu"]["model"] == "x86_64 server CPU"


def test_f212_ch11_gpu_record_emits_speedup_value(monkeypatch, capsys, tmp_path):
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
    monkeypatch.setattr(
        runner, "_baseline_run", lambda *args, **kwargs: (8, 1_000_000_000),
    )
    monkeypatch.setattr(
        spec_engine, "spec_generate",
        lambda *args, **kwargs: SimpleNamespace(
            tokens_per_s=16.0, acceptance=0.5, tokens_per_verify=4,
        ),
    )
    monkeypatch.setattr(contiguous, "ContiguousKVCache", lambda *args, **kwargs: object())

    record = _records()["ch11-speedup-vs-batch-qwen3-8b-gpu"]
    argv = shlex.split(record["command"])
    assert argv[:2] == ["python", "bench/run_ch11_spec.py"]
    assert argv[argv.index("--main") + 1] == "speedup"
    argv[argv.index("--device") + 1] = "cpu"
    argv[argv.index("--trials") + 1] = "1"
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert runner.main(argv[2:]) == 0
    assert (tmp_path / argv[argv.index("--table-out") + 1]).is_file()
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert json.loads(lines[-1]) == {"value": 2.0}
