"""F187 computed memory tables and measurement entry-point contracts."""

import json
import shlex
from pathlib import Path

import pytest

from mie.config import ModelConfig


ROOT = Path(__file__).resolve().parents[1]
QWEN_CONFIG = ROOT / "tests" / "fixtures" / "configs" / "qwen3-8b" / "config.json"
ALLOC_ID = "ch07-alloc-breakdown-qwen3-8b-gpu"
PLAN_ID = "ch07-plan-qwen3-8b-24gib-model"
MEMORY_COLUMNS = [
    "stage", "rss_bytes", "allocated_bytes", "reserved_bytes", "plan_bytes", "diff_bytes",
]
PLAN_COLUMNS = [
    "budget", "usable", "weights", "activation_assumed", "overhead_assumed", "kv_cache",
    "max_tokens", "requests_128", "requests_512", "requests_1024", "requests_2048",
]


def _document(columns, rows, meta=None):
    document = {
        "columns": [{"name": name} for name in columns],
        "rows": rows,
    }
    if meta is not None:
        document["meta"] = meta
    return document


ALLOC_COMMAND = (
    "mie bench memory --threads 4 --model Qwen/Qwen3-8B --device cuda "
    "--dtype bf16 --seq 1024 --table-out memory_alloc.json"
)
PLAN_COMMAND = (
    "mie plan --model Qwen/Qwen3-8B --budget 24GiB --util 0.9 "
    "--dtype bf16 --config-only --table-out plan.json"
)
COMMANDS = {ALLOC_ID: ALLOC_COMMAND, PLAN_ID: PLAN_COMMAND}


def _alloc_document():
    return _document(MEMORY_COLUMNS, [
        ["loaded", 690692096, 16383586304, 16536043520, 16918341632, -534755328],
        ["prefill", 1193406464, 16534736896, 17811111936, 17119668224, -584931328],
        ["decode", 1244934144, 16534737408, 17811111936, 17119864832, -585127424],
    ])


def _plan_document():
    return _document(PLAN_COLUMNS, [[
        25769803776, 23192823398, 16381470720, 2013265920, 536870912,
        4261183488, 28898, 225, 56, 28, 14,
    ]])


def _make_record(record_id, command, table, *, status="ok", commit="a" * 40):
    return {
        "id": record_id,
        "status": status,
        "lab": {"commit": commit},
        "command": command,
        "table": {
            "columns": table["columns"],
            "rows": table["rows"],
        },
    }


def _record_document(record_id, command, table, *, status="ok", commit="a" * 40,
                     extra_records=None):
    record = _make_record(record_id, command, table, status=status, commit=commit)
    records = [*(extra_records or []), record]
    return {"records": records}


def _write_input(path, document, record_id=ALLOC_ID, *, command=None, status="ok",
                 commit="a" * 40, extra_records=None):
    path.write_text(json.dumps(_record_document(
        record_id, command or COMMANDS[record_id], document,
        status=status, commit=commit, extra_records=extra_records,
    )), encoding="utf-8")


def _by_item(table, item):
    return next(row for row in table["rows"] if row[0] == item)


def test_alloc_rounding_uses_allocator_units():
    from bench import run_ch07_computed as computed

    assert computed.round_requested_bytes(513) == 1024
    assert computed.round_requested_bytes(1025) == 1536

    cfg = ModelConfig.from_hf(QWEN_CONFIG)
    table = computed.build_alloc_rounding_table(
        _alloc_document(), _plan_document(), cfg, dtype="bf16",
        input_id=ALLOC_ID, plan_input_id=PLAN_ID,
    )

    assert [column["name"] for column in table["columns"]] == [
        "item", "requested_bytes", "rounded_bytes", "delta_bytes",
    ]
    norm = _by_item(table, "model.layers.0.self_attn.q_norm.weight")
    assert norm[1:] == [256, 512, 256]
    embedding = _by_item(table, "model.embed_tokens.weight")
    assert embedding[1] == 151936 * 4096 * 2
    assert _by_item(table, "large_block_padding")[3] == 2097152
    assert [row[0] for row in table["rows"]][-2:] == [
        "large_block_padding", "unexplained_remainder",
    ]
    assert _by_item(table, "unexplained_remainder")[3] == 0
    assert sum(row[3] for row in table["rows"] if row[0] != "unexplained_remainder") == 2115584
    assert 16383586304 - 16381470720 == 2115584


def test_kv_delta_reserves_next_token():
    from bench import run_ch07_computed as computed

    cfg = ModelConfig.from_hf(QWEN_CONFIG)
    table = computed.build_kv_delta_table(
        _alloc_document(), cfg, seq=1024, dtype="bf16", input_id=ALLOC_ID,
    )

    assert [column["name"] for column in table["columns"]] == [
        "delta_allocated_bytes", "kv_reserved_bytes", "input_ids_bytes", "residual_bytes",
    ]
    assert table["rows"] == [[151150592, 151142400, 8192, 0]]


def test_plan_vs_actual_reads_tables_without_measurement(monkeypatch):
    from bench import run_ch07_computed as computed
    import bench.run_ch07_memory as memory_runner

    def fail_measurement(*args, **kwargs):
        raise AssertionError("computed plan-vs-actual must not measure")

    monkeypatch.setattr(memory_runner, "memory_table", fail_measurement)
    monkeypatch.setattr(computed, "memory_table", fail_measurement, raising=False)
    cfg = ModelConfig.from_hf(QWEN_CONFIG)
    table = computed.build_plan_vs_actual_table(
        _alloc_document(), _plan_document(), cfg, seq=1024, dtype="bf16",
        input_id=ALLOC_ID, plan_input_id=PLAN_ID,
    )

    assert [column["name"] for column in table["columns"]] == MEMORY_COLUMNS
    assert [row[0] for row in table["rows"]] == ["loaded", "prefill", "decode"]
    assert table["rows"][0] == [
        "loaded", 690692096, 16383586304, 16536043520, 16918341632, -534755328,
    ]
    assert table["rows"][1][4] == 17119668224
    assert table["rows"][2][4] == 17119864832


def test_computed_cli_reads_relative_inputs_and_writes_sidecar(monkeypatch, tmp_path, capsys):
    from bench import run_ch07_computed as computed

    _write_input(tmp_path / f"{ALLOC_ID}.json", _alloc_document())
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert computed.main([
        "kv-delta", "--inputs", f"{ALLOC_ID}.json", "--input-id", ALLOC_ID,
        "--config", str(QWEN_CONFIG), "--seq", "1024", "--table-out", "kv_delta.json",
    ]) == 0

    document = json.loads((tmp_path / "kv_delta.json").read_text(encoding="utf-8"))
    assert set(document) == {"columns", "rows"}
    meta = json.loads((tmp_path / "kv_delta.json.meta.json").read_text(encoding="utf-8"))
    assert meta["inputs"] == ALLOC_ID
    output = json.loads(capsys.readouterr().out)
    assert output["rows"] == [[151150592, 151142400, 8192, 0]]


@pytest.mark.parametrize("extra_target", ["allocated", "plan"])
def test_computed_cli_rejects_extra_top_level_input_keys(monkeypatch, tmp_path, extra_target):
    from bench import run_ch07_computed as computed

    alloc_path = tmp_path / "memory_alloc.json"
    plan_path = tmp_path / "plan.json"
    _write_input(alloc_path, _alloc_document())
    _write_input(plan_path, _plan_document(), record_id=PLAN_ID)
    target = alloc_path if extra_target == "allocated" else plan_path
    document = json.loads(target.read_text(encoding="utf-8"))
    document["unexpected_top_level"] = True
    target.write_text(json.dumps(document), encoding="utf-8")
    output = tmp_path / "alloc_rounding.json"
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    with pytest.raises(SystemExit) as exc_info:
        computed.main([
            "alloc-rounding", "--inputs", str(alloc_path),
            "--plan-input", str(plan_path), "--config", str(QWEN_CONFIG),
            "--table-out", output.name,
        ])

    assert exc_info.value.code != 0
    assert not output.exists()
    assert not Path(str(output) + ".meta.json").exists()


def _assert_rejected(monkeypatch, tmp_path, capsys, argv, output_name="rejected.json", message=None):
    from bench import run_ch07_computed as computed

    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    output = tmp_path / output_name
    with pytest.raises(SystemExit) as exc_info:
        computed.main([*argv, "--table-out", output_name])
    assert exc_info.value.code != 0
    captured = capsys.readouterr()
    assert captured.err
    if message is not None:
        assert message in captured.err
    assert not output.exists()
    assert not Path(str(output) + ".meta.json").exists()
    return captured.err


@pytest.mark.parametrize("mutation", ["missing", "renamed", "added", "duplicate", "reordered"])
def test_computed_cli_rejects_invalid_stage_names(monkeypatch, tmp_path, capsys, mutation):
    alloc = _alloc_document()
    if mutation == "missing":
        alloc["rows"].pop(1)
    elif mutation == "renamed":
        alloc["rows"][1][0] = "preefill"
    elif mutation == "added":
        alloc["rows"].append(["extra", 0, 0, 0, 0, 0])
    elif mutation == "duplicate":
        alloc["rows"].append(list(alloc["rows"][1]))
    else:
        alloc["rows"][1], alloc["rows"][2] = alloc["rows"][2], alloc["rows"][1]
    alloc_path = tmp_path / f"{ALLOC_ID}.json"
    plan_path = tmp_path / f"{PLAN_ID}.json"
    _write_input(alloc_path, alloc)
    _write_input(plan_path, _plan_document(), record_id=PLAN_ID)

    error = _assert_rejected(monkeypatch, tmp_path, capsys, [
        "alloc-rounding", "--inputs", str(alloc_path), "--input-id", ALLOC_ID,
        "--plan-input", str(plan_path), "--plan-input-id", PLAN_ID,
        "--config", str(QWEN_CONFIG),
    ])
    assert "단계" in error


def test_computed_cli_rejects_old_table_input(monkeypatch, tmp_path, capsys):
    path = tmp_path / f"{ALLOC_ID}.json"
    path.write_text(json.dumps(_alloc_document()), encoding="utf-8")
    _assert_rejected(monkeypatch, tmp_path, capsys, [
        "kv-delta", "--inputs", str(path), "--input-id", ALLOC_ID,
        "--config", str(QWEN_CONFIG), "--seq", "1024",
    ], message="레코드")


def test_computed_cli_rejects_missing_requested_record(monkeypatch, tmp_path, capsys):
    path = tmp_path / f"{ALLOC_ID}.json"
    _write_input(path, _alloc_document())
    _assert_rejected(monkeypatch, tmp_path, capsys, [
        "kv-delta", "--inputs", str(path), "--input-id", "not-present",
        "--config", str(QWEN_CONFIG), "--seq", "1024",
    ], message="id")


def test_computed_cli_rejects_duplicate_requested_record(monkeypatch, tmp_path, capsys):
    path = tmp_path / f"{ALLOC_ID}.json"
    duplicate = _make_record(ALLOC_ID, ALLOC_COMMAND, _alloc_document())
    _write_input(path, _alloc_document(), extra_records=[duplicate])
    _assert_rejected(monkeypatch, tmp_path, capsys, [
        "kv-delta", "--inputs", str(path), "--input-id", ALLOC_ID,
        "--config", str(QWEN_CONFIG), "--seq", "1024",
    ], message="id")


def test_computed_cli_rejects_non_ok_requested_record(monkeypatch, tmp_path, capsys):
    path = tmp_path / f"{ALLOC_ID}.json"
    _write_input(path, _alloc_document(), status="error")
    _assert_rejected(monkeypatch, tmp_path, capsys, [
        "kv-delta", "--inputs", str(path), "--input-id", ALLOC_ID,
        "--config", str(QWEN_CONFIG), "--seq", "1024",
    ], message="status")


def test_computed_cli_selects_requested_record_instead_of_first(monkeypatch, tmp_path, capsys):
    from bench import run_ch07_computed as computed

    other = _alloc_document()
    other["rows"][0][2] += 1
    extra = _make_record("other", ALLOC_COMMAND, other)
    path = tmp_path / f"{ALLOC_ID}.json"
    _write_input(path, _alloc_document(), extra_records=[extra])

    assert computed.main([
        "kv-delta", "--inputs", str(path), "--input-id", ALLOC_ID,
        "--config", str(QWEN_CONFIG), "--seq", "1024",
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["rows"] == [[151150592, 151142400, 8192, 0]]


@pytest.mark.parametrize("option", ["--model", "--device", "--dtype", "--seq"])
def test_computed_cli_rejects_missing_alloc_conditions(monkeypatch, tmp_path, capsys, option):
    tokens = shlex.split(ALLOC_COMMAND)
    index = tokens.index(option)
    del tokens[index:index + 2]
    path = tmp_path / f"{ALLOC_ID}.json"
    _write_input(path, _alloc_document(), command=shlex.join(tokens))

    error = _assert_rejected(monkeypatch, tmp_path, capsys, [
        "kv-delta", "--inputs", str(path), "--input-id", ALLOC_ID,
        "--config", str(QWEN_CONFIG), "--seq", "1024",
    ])
    assert "입력 표에 측정 조건이 없다" in error


def test_computed_cli_rejects_condition_without_value(monkeypatch, tmp_path, capsys):
    path = tmp_path / f"{ALLOC_ID}.json"
    _write_input(path, _alloc_document(), command=ALLOC_COMMAND.replace("--seq 1024", "--seq"))
    error = _assert_rejected(monkeypatch, tmp_path, capsys, [
        "kv-delta", "--inputs", str(path), "--input-id", ALLOC_ID,
        "--config", str(QWEN_CONFIG), "--seq", "1024",
    ])
    assert "입력 표에 측정 조건이 없다" in error


@pytest.mark.parametrize("option", ["--model", "--dtype", "--budget", "--util"])
def test_computed_cli_rejects_missing_plan_conditions(monkeypatch, tmp_path, capsys, option):
    tokens = shlex.split(PLAN_COMMAND)
    index = tokens.index(option)
    del tokens[index:index + 2]
    alloc_path = tmp_path / f"{ALLOC_ID}.json"
    plan_path = tmp_path / f"{PLAN_ID}.json"
    _write_input(alloc_path, _alloc_document())
    _write_input(plan_path, _plan_document(), record_id=PLAN_ID, command=shlex.join(tokens))

    error = _assert_rejected(monkeypatch, tmp_path, capsys, [
        "alloc-rounding", "--inputs", str(alloc_path), "--input-id", ALLOC_ID,
        "--plan-input", str(plan_path), "--plan-input-id", PLAN_ID,
        "--config", str(QWEN_CONFIG),
    ])
    assert "입력 표에 측정 조건이 없다" in error


def test_computed_cli_accepts_equals_condition_syntax(monkeypatch, tmp_path, capsys):
    from bench import run_ch07_computed as computed

    alloc_command = ALLOC_COMMAND
    plan_command = PLAN_COMMAND
    for option, value in (
        ("--model", "Qwen/Qwen3-8B"), ("--device", "cuda"),
        ("--dtype", "bf16"), ("--seq", "1024"),
    ):
        alloc_command = alloc_command.replace(f"{option} {value}", f"{option}={value}")
    for option, value in (
        ("--model", "Qwen/Qwen3-8B"), ("--dtype", "bf16"),
        ("--budget", "24GiB"), ("--util", "0.9"),
    ):
        plan_command = plan_command.replace(f"{option} {value}", f"{option}={value}")
    alloc_path = tmp_path / f"{ALLOC_ID}.json"
    plan_path = tmp_path / f"{PLAN_ID}.json"
    _write_input(alloc_path, _alloc_document(), command=alloc_command)
    _write_input(plan_path, _plan_document(), record_id=PLAN_ID, command=plan_command)

    assert computed.main([
        "alloc-rounding", "--inputs", str(alloc_path), "--input-id", ALLOC_ID,
        "--plan-input", str(plan_path), "--plan-input-id", PLAN_ID,
        "--config", str(QWEN_CONFIG),
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert _by_item(output, "large_block_padding")[3] == 2097152


@pytest.mark.parametrize("extra", [["--seq", "2048"], ["--dtype", "fp32"]])
def test_computed_cli_rejects_own_condition_mismatch(monkeypatch, tmp_path, capsys, extra):
    path = tmp_path / f"{ALLOC_ID}.json"
    _write_input(path, _alloc_document())
    _assert_rejected(monkeypatch, tmp_path, capsys, [
        "kv-delta", "--inputs", str(path), "--input-id", ALLOC_ID,
        "--config", str(QWEN_CONFIG), "--seq", "1024", *extra,
    ], message=extra[0])


def test_computed_cli_rejects_model_config_mismatch(monkeypatch, tmp_path, capsys):
    path = tmp_path / f"{ALLOC_ID}.json"
    _write_input(path, _alloc_document())
    smol_config = ROOT / "tests" / "fixtures" / "configs" / "smollm2-135m" / "config.json"
    error = _assert_rejected(monkeypatch, tmp_path, capsys, [
        "kv-delta", "--inputs", str(path), "--input-id", ALLOC_ID,
        "--config", str(smol_config), "--seq", "1024",
    ])
    assert "모델" in error


def test_computed_cli_rejects_unknown_input_model(monkeypatch, tmp_path, capsys):
    path = tmp_path / f"{ALLOC_ID}.json"
    _write_input(path, _alloc_document(), command=ALLOC_COMMAND.replace(
        "Qwen/Qwen3-8B", "Unknown/Model",
    ))
    error = _assert_rejected(monkeypatch, tmp_path, capsys, [
        "kv-delta", "--inputs", str(path), "--input-id", ALLOC_ID,
        "--config", str(QWEN_CONFIG), "--seq", "1024",
    ])
    assert "모델" in error


@pytest.mark.parametrize("field", ["model", "dtype"])
def test_computed_cli_rejects_different_input_conditions(monkeypatch, tmp_path, capsys, field):
    alloc_path = tmp_path / f"{ALLOC_ID}.json"
    plan_path = tmp_path / f"{PLAN_ID}.json"
    command = PLAN_COMMAND
    if field == "model":
        command = command.replace("Qwen/Qwen3-8B", "HuggingFaceTB/SmolLM2-135M")
    else:
        command = command.replace("--dtype bf16", "--dtype fp32")
    _write_input(alloc_path, _alloc_document())
    _write_input(plan_path, _plan_document(), record_id=PLAN_ID, command=command)
    _assert_rejected(monkeypatch, tmp_path, capsys, [
        "alloc-rounding", "--inputs", str(alloc_path), "--input-id", ALLOC_ID,
        "--plan-input", str(plan_path), "--plan-input-id", PLAN_ID,
        "--config", str(QWEN_CONFIG),
    ], message=field)


def test_computed_cli_warns_once_for_different_record_commits(monkeypatch, tmp_path, capsys):
    from bench import run_ch07_computed as computed

    alloc_path = tmp_path / f"{ALLOC_ID}.json"
    plan_path = tmp_path / f"{PLAN_ID}.json"
    _write_input(alloc_path, _alloc_document(), commit="a" * 40)
    _write_input(plan_path, _plan_document(), record_id=PLAN_ID, commit="b" * 40)

    assert computed.main([
        "alloc-rounding", "--inputs", str(alloc_path), "--input-id", ALLOC_ID,
        "--plan-input", str(plan_path), "--plan-input-id", PLAN_ID,
        "--config", str(QWEN_CONFIG),
    ]) == 0
    captured = capsys.readouterr()
    assert len(captured.err.splitlines()) == 1
    assert "lab.commit" in captured.err
    json.loads(captured.out)


def test_f187_notes_describe_padding_and_quant_assumptions():
    import tomllib

    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = {row["id"]: row for row in tomllib.load(stream)["record"]}
    alloc_note = records["ch07-alloc-rounding-qwen3-8b-model"]["note"]
    quant_note = records["ch07-plan-quant-qwen3-8b-24gib-model"]["note"]
    assert "embed_tokens" in alloc_note
    assert "lm_head" in alloc_note
    assert "1,048,576" in alloc_note
    assert "등록한 버퍼" in alloc_note
    assert "max_position_embeddings" in quant_note
    assert "512 MiB" in quant_note
    assert "네 계획" in quant_note


def test_output_projection_bias_uses_hidden_size():
    from math import prod
    from sim import memory_budget as sim_mem
    from mie.cost import memory

    cfg = ModelConfig(
        vocab_size=32,
        hidden_size=4096,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        max_position_embeddings=16,
        qk_norm=False,
        attention_bias=True,
    )
    assert cfg.num_attention_heads * cfg.head_dim != cfg.hidden_size
    shapes = memory.weight_tensor_shapes(cfg)
    assert shapes["model.layers.0.self_attn.o_proj.bias"] == (4096,)
    without_output_bias = sum(
        prod(shape)
        for name, shape in shapes.items()
        if not name.endswith("self_attn.o_proj.bias")
    )
    expected_bytes = (without_output_bias + cfg.hidden_size) * 2
    assert memory.weight_bytes(cfg, dtype="bf16") == expected_bytes
    assert sim_mem.weight_bytes(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        tie_word_embeddings=cfg.tie_word_embeddings,
        qk_norm=cfg.qk_norm,
        attention_bias=cfg.attention_bias,
        dtype="bf16",
    ) == expected_bytes


def test_quant_plan_uses_unclamped_available_bytes():
    from mie.cost import memory
    from sim.memory_budget import quantization_plan_comparison

    cfg = ModelConfig.from_hf(QWEN_CONFIG)
    arguments = {
        "budget_bytes": 24 * 2**30,
        "util": 0.9,
        "weight_bytes": memory.weight_bytes(cfg, dtype="bf16"),
        "activation_bytes": memory.activation_peak_estimate(cfg, dtype="bf16"),
        "runtime_overhead_bytes": memory.RUNTIME_OVERHEAD_BYTES,
        "layers": cfg.num_hidden_layers,
        "kv_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "dtype": "bf16",
    }
    rows = quantization_plan_comparison(**arguments)
    assert [row["plan"] for row in rows] == ["baseline", "weights_only", "kv_only", "both"]
    assert [row["max_tokens"] for row in rows] == [28898, 84445, 57796, 168890]
    assert rows[1]["weights_bytes"] == 8190735360
    assert rows[2]["kv_bytes_per_token"] == 73728

    low_budget_rows = quantization_plan_comparison(**{**arguments, "budget_bytes": 16 * 2**30})
    assert low_budget_rows[1]["max_tokens"] == 32016


def test_quant_plan_cli_writes_four_plan_rows(monkeypatch, tmp_path, capsys):
    from bench import run_ch07_computed as computed

    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert computed.main([
        "quant-plan", "--config", str(QWEN_CONFIG), "--budget", "24GiB",
        "--util", "0.9", "--dtype", "bf16", "--table-out", "quant_plan.json",
    ]) == 0
    document = json.loads((tmp_path / "quant_plan.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in document["columns"]] == [
        "plan", "weights_bytes", "kv_bytes_per_token", "max_tokens",
    ]
    assert [row[0] for row in document["rows"]] == ["baseline", "weights_only", "kv_only", "both"]
    assert [row[3] for row in document["rows"]] == [28898, 84445, 57796, 168890]
    meta = json.loads((tmp_path / "quant_plan.json.meta.json").read_text(encoding="utf-8"))
    assert meta["weight_reduction"] == 0.5
    assert meta["kv_reduction"] == 0.5
    output = json.loads(capsys.readouterr().out)
    assert output["rows"] == document["rows"]


def test_existing_plan_fixtures_keep_weight_values():
    from mie.cost import memory

    qwen = ModelConfig.from_hf(QWEN_CONFIG)
    smol = ModelConfig.from_hf(ROOT / "tests" / "fixtures" / "configs" / "smollm2-135m" / "config.json")
    assert memory.weight_bytes(qwen, dtype="bf16") == 16381470720
    assert memory.weight_bytes(smol, dtype="bf16") == 269030016
    assert memory.memory_plan(qwen, 24 * 2**30, 0.9)["max_tokens"] == 28898
    assert memory.memory_plan(smol, 1 * 2**30, 0.9)["max_tokens"] == 4780
    assert memory.memory_plan(smol, 2 * 2**30, 0.9)["max_tokens"] == 46723


def test_peak_resets_stats_before_each_stage():
    from bench import run_ch07_peak as peak

    class FakeCuda:
        def __init__(self):
            self.events = []
            self.current_allocated = 1000
            self.current_requested = 900
            self.max_allocated = 1000
            self.max_reserved = 1100

        def synchronize(self):
            self.events.append("synchronize")

        def memory_allocated(self):
            self.events.append("memory_allocated")
            return self.current_allocated

        def reset_peak_memory_stats(self):
            self.events.append("reset")
            self.max_allocated = self.current_allocated
            self.max_reserved = self.current_allocated

        def max_memory_allocated(self):
            self.events.append("max_allocated")
            return self.max_allocated

        def max_memory_reserved(self):
            self.events.append("max_reserved")
            return self.max_reserved

        def memory_stats(self):
            self.events.append("memory_stats")
            return {"requested_bytes.all.current": self.current_requested}

    class FakeTorch:
        def __init__(self):
            self.cuda = FakeCuda()

    fake = FakeTorch()

    def prefill():
        fake.cuda.events.append("prefill")
        fake.cuda.current_allocated = 2000
        fake.cuda.current_requested = 1800
        fake.cuda.max_allocated = 2000
        fake.cuda.max_reserved = 2500

    def decode():
        fake.cuda.events.append("decode")
        fake.cuda.current_allocated = 2500
        fake.cuda.current_requested = 2300
        fake.cuda.max_allocated = 2500
        fake.cuda.max_reserved = 2800

    readings = peak.measure_peak_stages(fake, prefill, decode)

    assert readings == [
        {
            "stage": "prefill",
            "prev_allocated_bytes": 1000,
            "max_allocated_bytes": 2000,
            "max_reserved_bytes": 2500,
            "requested_bytes": 1800,
        },
        {
            "stage": "decode",
            "prev_allocated_bytes": 2000,
            "max_allocated_bytes": 2500,
            "max_reserved_bytes": 2800,
            "requested_bytes": 2300,
        },
    ]
    events = fake.cuda.events
    assert events.count("reset") == 2
    first_reset = events.index("reset")
    second_reset = events.index("reset", first_reset + 1)
    assert events[first_reset + 1] == "prefill"
    assert events[second_reset + 1] == "decode"


def test_rss_split_reads_status_and_smaps(tmp_path):
    from bench import run_ch07_rss_split as rss

    status = tmp_path / "status"
    status.write_text(
        "VmRSS: 1000 kB\nRssAnon: 600 kB\nRssFile: 300 kB\nRssShmem: 100 kB\n",
        encoding="utf-8",
    )
    smaps = tmp_path / "smaps_rollup"
    smaps.write_text("Rss: 1000 kB\nAnonymous: 600 kB\n", encoding="utf-8")

    reading = rss.read_rss_split(status, smaps)

    assert reading["rss_bytes"] == 1000 * 1024
    assert reading["rss_anon_bytes"] == 600 * 1024
    assert reading["rss_file_bytes"] == 300 * 1024
    assert reading["rss_shmem_bytes"] == 100 * 1024
    assert reading["smaps_rollup"] == {
        "rss_bytes": 1000 * 1024,
        "anonymous_bytes": 600 * 1024,
    }
    assert reading["rss_delta_bytes"] == 0
    assert reading["anonymous_delta_bytes"] == 0

    table = rss.build_rss_split_table({
        "loaded": reading,
        "prefill": reading,
        "decode": reading,
    })
    assert [column["name"] for column in table["columns"]] == [
        "stage", "rss_bytes", "rss_anon_bytes", "rss_file_bytes", "rss_shmem_bytes",
    ]
    assert table["rows"][0] == [
        "loaded", 1000 * 1024, 600 * 1024, 300 * 1024, 100 * 1024,
    ]


def test_rss_split_uses_status_when_smaps_is_missing(tmp_path):
    from bench import run_ch07_rss_split as rss

    status = tmp_path / "status"
    status.write_text(
        "VmRSS: 10 kB\nRssAnon: 6 kB\nRssFile: 3 kB\nRssShmem: 1 kB\n",
        encoding="utf-8",
    )
    reading = rss.read_rss_split(status, tmp_path / "missing")

    assert reading["smaps_rollup"] is None
    assert reading["smaps_rollup_available"] is False
    assert reading["rss_bytes"] == 10 * 1024
    assert reading["rss_anon_bytes"] == 6 * 1024


def test_f187_measured_record_notes_describe_measurement_limits():
    import tomllib

    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = {row["id"]: row for row in tomllib.load(stream)["record"]}
    peak = records["ch07-peak-qwen3-8b-gpu"]
    rss = records["ch07-rss-split-smollm2-135m-cpu"]
    assert "reset_peak_memory_stats" in peak["note"]
    assert "확정하지 못함" in peak["note"]
    assert "/proc/self/status" in rss["note"]
    assert "smaps_rollup" in rss["note"]
    assert "없으면" in rss["note"]
