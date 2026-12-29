"""ch13 메모리 예산 시험: dtype별 바이트와 같은 예산의 문맥·동시 요청 수.

int8 KV dtype, weight_tensor_shapes와 weight_bytes의 정수 일치, quantized_weight_bytes의
그룹 스케일·zero point 바이트, memory_plan의 손계산 값과 경계, mie plan CLI를 고정한다.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import mie.cost.memory as memory
from mie.config import ModelConfig

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "configs"
SMOLLM2 = FIXTURES / "smollm2-135m" / "config.json"
QWEN3_8B = FIXTURES / "qwen3-8b" / "config.json"


def run_cli(*args, env=None):
    return subprocess.run(
        [sys.executable, "-m", "mie.cli", *args], capture_output=True, text=True, cwd=ROOT, env=env
    )


def tiny_cfg(**overrides) -> ModelConfig:
    base = dict(
        vocab_size=8, hidden_size=4, intermediate_size=8, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=2,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=16, qk_norm=False, attention_bias=False,
    )
    base.update(overrides)
    return ModelConfig(**base)


# --- int8 KV dtype ---


def test_int8_kv_bytes_matches_fp8_per_element():
    from sim.kv_cache import DTYPE_BYTES, kv_breakdown, kv_bytes

    assert str(DTYPE_BYTES["int8"]) == "1"
    args = dict(layers=30, kv_heads=3, head_dim=64, seq=2048, batch=1)
    breakdown = kv_breakdown(dtype="int8", **args)
    assert breakdown["per_element_bytes"] == kv_bytes(dtype="fp8", **args) == 23_592_960
    assert kv_bytes(dtype="int8", **args) == breakdown["bytes"]
    cfg = ModelConfig.from_hf(SMOLLM2)
    assert memory.kv_bytes_for(cfg, seq=2048, batch=1, dtype="int8") == breakdown["bytes"]
    assert memory.kv_bytes_per_token(cfg, dtype="int8") == 2 * 30 * 3 * 64


# --- weight_tensor_shapes ---


def test_weight_tensor_shapes_elements_equal_weight_bytes():
    for path in (SMOLLM2, QWEN3_8B):
        cfg = ModelConfig.from_hf(path)
        shapes = memory.weight_tensor_shapes(cfg)
        elements = sum(_prod(shape) for shape in shapes.values())
        for dtype in ("fp32", "bf16", "fp16", "fp8"):
            assert elements * int(memory.DTYPE_BYTES[dtype]) == memory.weight_bytes(cfg, dtype=dtype), (path, dtype)


def test_weight_tensor_shapes_hf_keys_and_optional_parts():
    cfg = ModelConfig.from_hf(QWEN3_8B)
    shapes = memory.weight_tensor_shapes(cfg)
    assert shapes["model.embed_tokens.weight"] == (151936, 4096)
    assert shapes["model.layers.0.self_attn.q_proj.weight"] == (32 * 128, 4096)
    assert shapes["model.layers.0.self_attn.k_proj.weight"] == (8 * 128, 4096)
    assert shapes["model.layers.0.self_attn.q_norm.weight"] == (128,)
    assert shapes["model.layers.0.mlp.gate_proj.weight"] == (12288, 4096)
    assert shapes["model.norm.weight"] == (4096,)
    assert "lm_head.weight" in shapes  # tie_word_embeddings=false
    assert len([k for k in shapes if k.startswith("model.layers.0.")]) == 11
    tied = memory.weight_tensor_shapes(ModelConfig.from_hf(SMOLLM2))
    assert "lm_head.weight" not in tied
    assert "model.layers.0.self_attn.q_norm.weight" not in tied

    biased = tiny_cfg(attention_bias=True, qk_norm=True, tie_word_embeddings=False)
    b_shapes = memory.weight_tensor_shapes(biased)
    assert b_shapes["model.layers.0.self_attn.q_proj.bias"] == (4,)
    assert b_shapes["model.layers.0.self_attn.k_proj.bias"] == (2,)
    assert b_shapes["model.layers.0.self_attn.q_norm.weight"] == (2,)
    assert b_shapes["lm_head.weight"] == (8, 4)
    assert sum(_prod(s) for s in b_shapes.values()) == memory.weight_bytes(biased, dtype="bf16") // 2


def _prod(shape):
    out = 1
    for d in shape:
        out *= d
    return out


def test_weight_bytes_tiny_hand_and_dtype_order():
    cfg = tiny_cfg()
    shapes = memory.weight_tensor_shapes(cfg)
    # embed 8x4=32, norm 4, layer: q 4x4=16, k 2x4=8, v 2x4=8, o 4x4=16,
    # norm 4+4, gate 8x4=32, up 8x4=32, down 4x8=32 -> 188
    assert sum(_prod(s) for s in shapes.values()) == 188
    assert memory.weight_bytes(cfg, dtype="fp32") == 752
    assert memory.weight_bytes(cfg, dtype="bf16") == 376
    assert memory.weight_bytes(cfg, dtype="int8") == 188


# --- quantized_weight_bytes ---


def test_quantized_weight_bytes_tiny_hand():
    from mie.quantization import quantized_weight_bytes

    cfg = tiny_cfg()
    # group_size 128이면 각 행이 1그룹: embed 8, norm 1, q 4, k 2, v 2, o 4,
    # norm 1+1, gate 8, up 8, down 4 -> 그룹 43
    assert quantized_weight_bytes(cfg, scheme="symmetric", group_size=128) == 188 * 1 + 43 * 4
    assert quantized_weight_bytes(cfg, scheme="asymmetric", group_size=128) == 188 * 1 + 43 * 4 + 43 * 4
    # group_size 4: embed 8*(4/4)=8, norm 1*ceil(4/4)=1, q 4*1=4, k 2*1=2, v 2, o 4,
    # norms 1+1, gate 8, up 8, down 4*ceil(8/4)=8 -> 47
    assert quantized_weight_bytes(cfg, scheme="symmetric", group_size=4) == 188 + 47 * 4


def test_quantized_weight_bytes_partial_group_and_errors():
    from mie.quantization import quantized_weight_bytes

    # 마지막 차원이 그룹 크기로 나뉘지 않으면 행마다 그룹을 하나 더 센다.
    cfg = tiny_cfg(vocab_size=4, hidden_size=130, num_attention_heads=2, num_key_value_heads=1,
                   head_dim=65, intermediate_size=260, num_hidden_layers=1)
    shapes = memory.weight_tensor_shapes(cfg)
    elements = sum(_prod(s) for s in shapes.values())
    groups = sum((_prod(s[:-1]) if len(s) > 1 else 1) * -(-s[-1] // 128) for s in shapes.values())
    assert quantized_weight_bytes(cfg, scheme="symmetric", group_size=128) == elements + groups * 4
    assert quantized_weight_bytes(cfg, scheme="asymmetric", group_size=128) == elements + 2 * groups * 4
    with pytest.raises(ValueError):
        quantized_weight_bytes(cfg, scheme="bad", group_size=128)
    with pytest.raises(ValueError):
        quantized_weight_bytes(cfg, scheme="symmetric", group_size=0)


def test_quantized_weight_bytes_smaller_than_bf16_for_smollm2():
    from mie.quantization import quantized_weight_bytes

    cfg = ModelConfig.from_hf(SMOLLM2)
    int8 = quantized_weight_bytes(cfg, scheme="symmetric", group_size=128)
    asym = quantized_weight_bytes(cfg, scheme="asymmetric", group_size=128)
    bf16 = memory.weight_bytes(cfg, dtype="bf16")
    assert 0 < int8 < asym < bf16


# --- memory_plan ---


def test_memory_plan_qwen3_8b_24gib_by_hand():
    cfg = ModelConfig.from_hf(QWEN3_8B)
    budget = 24 * 2**30
    bf16 = memory.memory_plan(cfg, budget, 0.9, dtype="bf16", kv_dtype="bf16")
    assert bf16["budget_bytes"] == budget
    assert bf16["usable_bytes"] == 23_192_823_398
    assert bf16["weights_bytes"] == 16_381_470_720
    assert bf16["activation_bytes"] == 2_013_265_920
    assert bf16["runtime_overhead_bytes"] == 512 * 2**20
    assert bf16["kv_bytes_per_token"] == 147_456
    assert bf16["max_tokens"] == 28_898
    assert bf16["kv_bytes"] == 4_261_183_488
    assert bf16["remaining_bytes"] == 32_358
    assert bf16["requests_by_avg_seq"] == {128: 225, 512: 56, 1024: 28, 2048: 14}

    # kv_dtype을 주지 않으면 dtype을 따른다(ch07 계약 보존).
    assert memory.memory_plan(cfg, budget, 0.9, dtype="bf16") == bf16

    int8 = memory.memory_plan(cfg, budget, 0.9, dtype="bf16", kv_dtype="int8")
    assert int8["usable_bytes"] == bf16["usable_bytes"]
    assert int8["weights_bytes"] == bf16["weights_bytes"]
    assert int8["activation_bytes"] == bf16["activation_bytes"]
    assert int8["kv_bytes_per_token"] == 73_728
    available = int8["usable_bytes"] - int8["weights_bytes"] - int8["activation_bytes"] - int8["runtime_overhead_bytes"]
    assert int8["kv_bytes"] == memory.kv_bytes_for(
        cfg, seq=int8["max_tokens"], batch=1, dtype="int8",
    )
    assert int8["kv_bytes"] <= available
    assert available < memory.kv_bytes_for(
        cfg, seq=int8["max_tokens"] + 1, batch=1, dtype="int8",
    )
    assert int8["remaining_bytes"] == available - int8["kv_bytes"]
    # 각 요청의 캐시와 잔여 버퍼는 따로 사용하므로 평균 길이까지의 최대 바이트로 센다.
    assert int8["requests_by_avg_seq"] == {128: 318, 512: 97, 1024: 50, 2048: 25}

    # fp32 가중치는 bf16의 2배이고 남는 토큰 수가 줄어든다.
    fp32 = memory.memory_plan(cfg, budget, 0.9, dtype="fp32", kv_dtype="int8")
    assert fp32["weights_bytes"] == 2 * bf16["weights_bytes"]
    assert fp32["activation_bytes"] == 2 * bf16["activation_bytes"]
    assert fp32["max_tokens"] < int8["max_tokens"]


def test_memory_plan_boundaries_and_zero():
    cfg = ModelConfig.from_hf(QWEN3_8B)
    fixed = (
        memory.weight_bytes(cfg, dtype="bf16")
        + memory.activation_peak_estimate(cfg, dtype="bf16")
        + memory.RUNTIME_OVERHEAD_BYTES
    )
    for budget in (fixed - 1, fixed):
        plan = memory.memory_plan(cfg, budget, 1.0, dtype="bf16", kv_dtype="int8")
        assert plan["max_tokens"] == 0 and plan["kv_bytes"] == 0 and plan["remaining_bytes"] == 0
    seven_bytes = memory.kv_bytes_for(cfg, seq=7, batch=1, dtype="int8")
    exact = memory.memory_plan(cfg, fixed + seven_bytes, 1.0, dtype="bf16", kv_dtype="int8")
    assert exact["max_tokens"] == 7
    assert exact["kv_bytes"] == seven_bytes
    assert exact["remaining_bytes"] == 0
    short = memory.memory_plan(cfg, fixed + seven_bytes - 1, 1.0, dtype="bf16", kv_dtype="int8")
    assert short["max_tokens"] == 6
    assert memory.memory_plan(cfg, 24 * 2**30, 0.0, dtype="bf16", kv_dtype="int8")["max_tokens"] == 0


def test_memory_plan_util_monotonic_and_validation():
    cfg = ModelConfig.from_hf(QWEN3_8B)
    budget = 24 * 2**30
    low = memory.memory_plan(cfg, budget, 0.5, dtype="bf16", kv_dtype="int8")
    high = memory.memory_plan(cfg, budget, 0.9, dtype="bf16", kv_dtype="int8")
    assert low["max_tokens"] <= high["max_tokens"]
    assert low["usable_bytes"] <= high["usable_bytes"]
    # 가중치 dtype을 int8로 낮추면 남는 예산이 늘어난다.
    w8 = memory.memory_plan(cfg, budget, 0.9, dtype="int8", kv_dtype="int8")
    assert w8["weights_bytes"] < high["weights_bytes"]
    assert w8["max_tokens"] > high["max_tokens"]
    # KV int8은 같은 가중치 dtype에서 상주 토큰 수를 늘린다.
    kv_bf16 = memory.memory_plan(cfg, budget, 0.9, dtype="bf16", kv_dtype="bf16")
    kv_int8 = memory.memory_plan(cfg, budget, 0.9, dtype="bf16", kv_dtype="int8")
    assert kv_int8["max_tokens"] > kv_bf16["max_tokens"]

    for util in (-0.1, 1.5, True):
        with pytest.raises(ValueError):
            memory.memory_plan(cfg, budget, util)
    with pytest.raises(ValueError):
        memory.memory_plan(cfg, budget, 0.9, kv_dtype="int9")
    with pytest.raises(ValueError):
        memory.memory_plan(cfg, budget, 0.9, dtype="int9")
    with pytest.raises((TypeError, ValueError)):
        memory.memory_plan(cfg, -1, 0.9)


# --- mie plan CLI ---


PLAN_COLUMNS = [
    "kv_dtype", "weights_dtype", "budget_gib", "util", "weight_bytes",
    "activation_assumed", "overhead_assumed", "available_bytes", "per_token_bytes",
    "max_context", "kv_bytes_at_max_context", "bf16_bytes_at_max_context",
    "per_element_bytes_at_max_context", "max_concurrent_requests",
]


def test_cli_plan_table_matches_memory_plan(tmp_path):
    env = {"EVIDENCE_TABLE_DIR": str(tmp_path)}
    r = run_cli("plan", "--config", str(QWEN3_8B), "--kv-dtype", "int8",
                "--config-only", "--table-out", "plan.json", env={**__import__("os").environ, **env})
    assert r.returncode == 0, r.stderr
    doc = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in doc["columns"]] == PLAN_COLUMNS
    units = {c["name"]: c.get("unit") for c in doc["columns"]}
    assert units["budget_gib"] == "GiB"
    assert units["weight_bytes"] == "B" and units["available_bytes"] == "B" and units["per_token_bytes"] == "B"
    assert units["kv_bytes_at_max_context"] == "B"
    assert units["bf16_bytes_at_max_context"] == "B"
    assert units["per_element_bytes_at_max_context"] == "B"
    assert units["activation_assumed"] == "B" and units["overhead_assumed"] == "B"
    assert units["max_context"] == "token" and units["max_concurrent_requests"] == "count"
    rows = {row[0]: row for row in doc["rows"]}
    assert list(rows) == ["bf16", "int8"]
    assert rows["bf16"][1] == "bf16"
    assert rows["int8"][1] == "bf16"
    assert rows["bf16"][2] == 24 and rows["bf16"][3] == 0.9

    cfg = ModelConfig.from_hf(QWEN3_8B)
    for kv in ("bf16", "int8"):
        plan = memory.memory_plan(cfg, 24 * 2**30, 0.9, dtype="bf16", kv_dtype=kv)
        available = max(
            0,
            plan["usable_bytes"] - plan["weights_bytes"]
            - plan["activation_bytes"] - plan["runtime_overhead_bytes"],
        )
        assert available == plan["kv_bytes"] + plan["remaining_bytes"]
        max_context = min(cfg.max_position_embeddings, plan["max_tokens"])
        context_bytes = memory.kv_bytes_for(
            cfg, seq=max_context, batch=1, dtype=kv,
        )
        bf16_context_bytes = memory.kv_bytes_for(
            cfg, seq=max_context, batch=1, dtype="bf16",
        )
        per_element_context_bytes = (
            memory.kv_bytes_for(cfg, seq=max_context, batch=1, dtype="fp8")
            if kv == "int8" else context_bytes
        )
        max_concurrent = (
            available // context_bytes
            if plan["max_tokens"] >= cfg.max_position_embeddings and context_bytes > 0 else 0
        )
        expected = [
            plan["weights_bytes"], plan["activation_bytes"], plan["runtime_overhead_bytes"],
            available, plan["kv_bytes_per_token"], max_context, context_bytes,
            bf16_context_bytes, per_element_context_bytes, max_concurrent,
        ]
        assert rows[kv][4:] == expected


def test_cli_plan_same_kv_as_baseline_single_row_and_defaults(tmp_path, capsys):
    env = {**__import__("os").environ, "EVIDENCE_TABLE_DIR": str(tmp_path)}
    r = run_cli("plan", "--config", str(QWEN3_8B), "--dtype", "bf16", "--kv-dtype", "bf16",
                "--table-out", "plan.json", env=env)
    assert r.returncode == 0, r.stderr
    doc = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert [row[0] for row in doc["rows"]] == ["bf16"]
    # 기본 예산 24GiB, 기본 util 0.9, 기본 가중치 bf16
    assert doc["rows"][0][2] == 24 and doc["rows"][0][3] == 0.9


def test_cli_plan_accepts_numeric_budget_and_no_config_only(tmp_path):
    env = {**__import__("os").environ, "EVIDENCE_TABLE_DIR": str(tmp_path)}
    r = run_cli("plan", "--config", str(QWEN3_8B), "--budget", "25769803776", "--util", "1",
                "--kv-dtype", "int8", "--table-out", "plan.json", env=env)
    assert r.returncode == 0, r.stderr
    doc = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert doc["rows"][0][2] == 24 and doc["rows"][0][3] == 1.0


def test_cli_plan_without_kv_dtype_keeps_ch07_table(tmp_path):
    env = {**__import__("os").environ, "EVIDENCE_TABLE_DIR": str(tmp_path)}
    r = run_cli("plan", "--config", str(QWEN3_8B), "--budget", "24GiB", "--dtype", "bf16",
                "--table-out", "plan_ch07.json", env=env)
    assert r.returncode == 0, r.stderr
    doc = json.loads((tmp_path / "plan_ch07.json").read_text(encoding="utf-8"))
    columns = [
        "budget", "usable", "weights", "activation_assumed", "overhead_assumed", "kv_cache",
        "max_tokens", "requests_128", "requests_512", "requests_1024", "requests_2048",
    ]
    assert [c["name"] for c in doc["columns"]] == columns
    row = doc["rows"][0]
    assert row[0] == 24 * 2**30 and row[6] == 28_898 and row[7] == 225
    assert row[3] == 2_013_265_920 and row[4] == memory.RUNTIME_OVERHEAD_BYTES


@pytest.mark.parametrize("extra", [
    ["--config", str(QWEN3_8B), "--model", "qwen3-8b"],
    ["--config", str(QWEN3_8B), "--util", "0"],
    ["--config", str(QWEN3_8B), "--util", "1.5"],
    ["--config", str(QWEN3_8B), "--budget", "0GiB"],
    ["--config", str(QWEN3_8B), "--budget", "abc"],
    ["--config", str(QWEN3_8B), "--kv-dtype", "int9"],
    ["--config", str(QWEN3_8B), "--dtype", "int8"],
    ["--config", str(ROOT / "tests/fixtures/configs/nope/config.json")],
])
def test_cli_plan_rejects_bad_input(extra):
    r = run_cli("plan", *extra)
    assert r.returncode != 0
    assert r.stdout == ""
    assert r.stderr.strip()


def test_cli_kv_bytes_int8_table(tmp_path):
    env = {**__import__("os").environ, "EVIDENCE_TABLE_DIR": str(tmp_path)}
    r = run_cli("kv-bytes", "--config", str(SMOLLM2), "--seq-list", "16,32,48,64",
                "--batch", "1", "--dtype", "int8", "--table-out", "kv_bytes_int8.json", env=env)
    assert r.returncode == 0, r.stderr
    doc = json.loads((tmp_path / "kv_bytes_int8.json").read_text(encoding="utf-8"))
    names = [
        "seq", "k_code_bytes", "k_scale_bytes", "k_residual_bytes",
        "v_code_bytes", "v_scale_bytes", "bytes", "bf16_bytes", "per_element_bytes",
    ]
    assert [c["name"] for c in doc["columns"]] == names
    from sim.kv_cache import kv_breakdown
    cfg = ModelConfig.from_hf(SMOLLM2)
    expected = kv_breakdown(
        layers=cfg.num_hidden_layers, kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim, seq=16, batch=1, dtype="int8",
    )
    assert doc["rows"][0] == [16, *[expected[name] for name in names[1:]]]
