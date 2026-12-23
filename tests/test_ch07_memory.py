"""ch07 GPU 메모리 예산 계산 시험.

손계산 3건(Qwen3-8B 24GiB, SmolLM2-135M 2GiB, 활성값·가중치 축), 경계(예산 부족 시 0),
단조성, 새 CLI(plan·bench memory)의 실패 경로를 본다.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mie.config import ModelConfig
from mie.cost.memory import (
    PLAN_AVG_SEQS,
    RUNTIME_OVERHEAD_BYTES,
    activation_peak_estimate,
    kv_bytes_for,
    kv_bytes_per_token,
    memory_plan,
    weight_bytes,
)
from sim import memory_budget as sim_mem

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "configs"
SMOLLM2 = FIXTURES / "smollm2-135m"
QWEN3_8B = FIXTURES / "qwen3-8b"
GIB = 2**30

PLAN_COLUMNS = [
    "budget",
    "usable",
    "weights",
    "activation_assumed",
    "overhead_assumed",
    "kv_cache",
    "max_tokens",
    "requests_128",
    "requests_512",
    "requests_1024",
    "requests_2048",
]
MEMORY_COLUMNS = [
    "stage",
    "rss_bytes",
    "allocated_bytes",
    "reserved_bytes",
    "plan_bytes",
    "diff_bytes",
]


def smollm2_cfg() -> ModelConfig:
    return ModelConfig.from_hf(SMOLLM2 / "config.json")


def qwen3_8b_cfg() -> ModelConfig:
    return ModelConfig.from_hf(QWEN3_8B / "config.json")


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "mie.cli", *args],
        capture_output=True, text=True, cwd=ROOT,
    )


def _fake_snapshot_in(monkeypatch, calls, fixture_dir, tmp_path):
    """models.snapshot_download를 가짜로 바꿔 config.json만 복사한다."""
    import mie.models as models

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        dest = tmp_path / f"snap{len(calls)}"
        dest.mkdir(parents=True)
        shutil.copy(fixture_dir / "config.json", dest / "config.json")
        return str(dest)

    monkeypatch.setattr(models, "snapshot_download", fake_snapshot_download)


# ── 손계산 3건 ──────────────────────────────────────────────────────────────


def test_memory_plan_qwen3_8b_24gib_by_hand():
    # Qwen3-8B bf16: 가중치 16,381,470,720, KV 147,456/token,
    # 활성값 2*40960*12288*2 = 2,013,265,920, 오버헤드 512MiB.
    # 24GiB*0.9 = 23,192,823,398.4 -> 23,192,823,398.
    # 남은 4,261,215,846 // 147,456 = 28,898.
    cfg = qwen3_8b_cfg()
    plan = memory_plan(cfg, 24 * GIB, 0.9)
    assert plan["budget_bytes"] == 24 * GIB
    assert plan["usable_bytes"] == 23_192_823_398
    assert plan["weights_bytes"] == 16_381_470_720
    assert plan["activation_bytes"] == 2_013_265_920
    assert plan["runtime_overhead_bytes"] == RUNTIME_OVERHEAD_BYTES == 512 * 2**20
    assert plan["kv_bytes_per_token"] == 147_456
    assert plan["max_tokens"] == 28_898
    assert plan["kv_bytes"] == 4_261_183_488
    assert plan["remaining_bytes"] == 32_358
    assert plan["requests_by_avg_seq"] == {128: 225, 512: 56, 1024: 28, 2048: 14}


def test_memory_plan_smollm2_135m_2gib_by_hand():
    # SmolLM2-135M bf16: 가중치 269,030,016, KV 23,040/token,
    # 활성값 2*8192*1536*2 = 50,331,648.
    # 2GiB*0.9 = 1,932,735,283.2 -> 1,932,735,283.
    # 남은 1,076,502,707 // 23,040 = 46,723.
    cfg = smollm2_cfg()
    plan = memory_plan(cfg, 2 * GIB, 0.9)
    assert plan["usable_bytes"] == 1_932_735_283
    assert plan["weights_bytes"] == 269_030_016
    assert plan["activation_bytes"] == 50_331_648
    assert plan["kv_bytes_per_token"] == 23_040
    assert plan["max_tokens"] == 46_723
    assert plan["kv_bytes"] == 1_076_497_920
    assert plan["remaining_bytes"] == 4_787
    assert plan["requests_by_avg_seq"] == {128: 365, 512: 91, 1024: 45, 2048: 22}


def test_activation_weight_axes_by_hand():
    # 활성값은 2*batch*seq*intermediate*bytes. 배치·seq·dtype 축을 각각 바꿔 본다.
    qwen = qwen3_8b_cfg()
    smol = smollm2_cfg()
    assert activation_peak_estimate(qwen, dtype="bf16") == 2 * 40960 * 12288 * 2 == 2_013_265_920
    assert activation_peak_estimate(qwen, seq=1024, dtype="bf16") == 2 * 1024 * 12288 * 2 == 50_331_648
    assert activation_peak_estimate(qwen, seq=1024, batch=2, dtype="bf16") == 2 * 50_331_648
    assert activation_peak_estimate(qwen, seq=1024, dtype="fp32") == 2 * 50_331_648
    assert activation_peak_estimate(smol, dtype="bf16") == 2 * 8192 * 1536 * 2 == 50_331_648
    assert activation_peak_estimate(smol, seq=1024, dtype="bf16") == 6_291_456
    # 기준 구현 weight_bytes가 ModelConfig 경로와 정수로 같다.
    assert sim_mem.weight_bytes(
        vocab_size=qwen.vocab_size,
        hidden_size=qwen.hidden_size,
        intermediate_size=qwen.intermediate_size,
        num_hidden_layers=qwen.num_hidden_layers,
        num_attention_heads=qwen.num_attention_heads,
        num_key_value_heads=qwen.num_key_value_heads,
        head_dim=qwen.head_dim,
        dtype="bf16",
        tie_word_embeddings=qwen.tie_word_embeddings,
        qk_norm=qwen.qk_norm,
        attention_bias=qwen.attention_bias,
    ) == weight_bytes(qwen, dtype="bf16") == 16_381_470_720


# ── 경계 ────────────────────────────────────────────────────────────────────


def test_memory_plan_zero_when_budget_insufficient():
    cfg = qwen3_8b_cfg()
    fixed = (
        weight_bytes(cfg, dtype="bf16")
        + activation_peak_estimate(cfg, dtype="bf16")
        + RUNTIME_OVERHEAD_BYTES
    )
    per_token = kv_bytes_per_token(cfg, dtype="bf16")
    for budget in (fixed - 1, fixed):
        assert memory_plan(cfg, budget, 1.0)["max_tokens"] == 0
    exact = memory_plan(cfg, fixed + 7 * per_token, 1.0)
    assert exact["max_tokens"] == 7
    assert exact["kv_bytes"] == 7 * per_token
    assert exact["remaining_bytes"] == 0
    short = memory_plan(cfg, fixed + 7 * per_token - 1, 1.0)
    assert short["max_tokens"] == 6
    assert memory_plan(cfg, 24 * GIB, 0.0)["max_tokens"] == 0
    assert sim_mem.max_resident_tokens(
        budget_bytes=fixed - 1, util=1.0,
        weight_bytes=weight_bytes(cfg, dtype="bf16"),
        activation_bytes=activation_peak_estimate(cfg, dtype="bf16"),
        runtime_overhead_bytes=RUNTIME_OVERHEAD_BYTES,
        layers=cfg.num_hidden_layers, kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim, dtype="bf16",
    ) == 0


def test_max_concurrent_requests_boundaries():
    assert sim_mem.max_concurrent_requests(28_898, 128) == 225
    assert sim_mem.max_concurrent_requests(0, 128) == 0
    assert sim_mem.max_concurrent_requests(127, 128) == 0
    assert sim_mem.max_concurrent_requests(128, 128) == 1


def test_memory_plan_rejects_bad_inputs():
    cfg = smollm2_cfg()
    with pytest.raises(ValueError):
        memory_plan(cfg, 2 * GIB, 1.5)
    with pytest.raises(ValueError):
        memory_plan(cfg, -1, 0.9)
    with pytest.raises(ValueError):
        activation_peak_estimate(cfg, dtype="nope")
    with pytest.raises(ValueError):
        sim_mem.max_concurrent_requests(10, 0)


# ── 단조성 ──────────────────────────────────────────────────────────────────


def test_memory_plan_is_monotonic():
    cfg = qwen3_8b_cfg()
    budgets = [16, 24, 32, 48]
    tokens = [memory_plan(cfg, b * GIB, 0.9)["max_tokens"] for b in budgets]
    assert all(a <= b for a, b in zip(tokens, tokens[1:])), tokens
    assert tokens[0] < tokens[-1]

    plan = memory_plan(cfg, 24 * GIB, 0.9)
    assert tuple(plan["requests_by_avg_seq"]) == PLAN_AVG_SEQS
    reqs = [plan["requests_by_avg_seq"][s] for s in PLAN_AVG_SEQS]
    assert all(a >= b for a, b in zip(reqs, reqs[1:])), reqs

    small = memory_plan(cfg, 24 * GIB, 0.9, seq=1024)
    large = memory_plan(cfg, 24 * GIB, 0.9, seq=40960)
    assert small["max_tokens"] > large["max_tokens"]

    bf16 = memory_plan(cfg, 24 * GIB, 0.9, dtype="bf16")
    fp32 = memory_plan(cfg, 24 * GIB, 0.9, dtype="fp32")
    assert bf16["max_tokens"] > fp32["max_tokens"]

    low = memory_plan(cfg, 24 * GIB, 0.5)
    high = memory_plan(cfg, 24 * GIB, 0.9)
    assert high["max_tokens"] >= low["max_tokens"]


# ── mie plan CLI ────────────────────────────────────────────────────────────


def test_cli_plan_config_only_table(monkeypatch, tmp_path):
    from mie import cli

    calls = []
    _fake_snapshot_in(monkeypatch, calls, QWEN3_8B, tmp_path)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main([
        "plan", "--model", "Qwen/Qwen3-8B", "--budget", "24GiB",
        "--util", "0.9", "--dtype", "bf16", "--config-only",
        "--table-out", "plan.json",
    ])
    assert rc == 0
    assert len(calls) == 1
    assert calls[0]["allow_patterns"] == ["config.json"]
    doc = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in doc["columns"]] == PLAN_COLUMNS
    assert len(doc["rows"]) == 1
    row = dict(zip(PLAN_COLUMNS, doc["rows"][0]))
    assert row["budget"] == 24 * GIB
    assert row["usable"] == 23_192_823_398
    assert row["weights"] == 16_381_470_720
    assert row["activation_assumed"] == 2_013_265_920
    assert row["overhead_assumed"] == RUNTIME_OVERHEAD_BYTES
    assert row["kv_cache"] == 4_261_183_488
    assert row["max_tokens"] == 28_898
    assert row["requests_128"] == 225
    assert row["requests_2048"] == 14


def test_plan_columns_mark_assumptions(monkeypatch, tmp_path):
    from mie import cli

    calls = []
    _fake_snapshot_in(monkeypatch, calls, QWEN3_8B, tmp_path)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main([
        "plan", "--model", "Qwen/Qwen3-8B", "--budget", "24GiB",
        "--config-only", "--table-out", "plan.json",
    ])
    assert rc == 0
    doc = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    names = [c["name"] for c in doc["columns"]]
    assert "activation_assumed" in names
    assert "overhead_assumed" in names
    assert "activation" not in names and "overhead" not in names


def test_ch07_record_notes_mark_assumptions():
    import tomllib

    legacy_ids = {
        "ch07-plan-smollm2-135m-model",
        "ch07-plan-qwen3-8b-24gib-model",
        "ch07-rss-breakdown-smollm2-135m-cpu",
        "ch07-alloc-breakdown-qwen3-8b-gpu",
        "ch07-plan-vs-actual-qwen3-8b-gpu",
    }
    doc = tomllib.loads((ROOT / "bench" / "records.toml").read_text(encoding="utf-8"))
    recs = [r for r in doc["record"] if r["id"] in legacy_ids]
    assert len(recs) == 5
    for r in recs:
        note = r["note"]
        assert "가정" in note, (r["id"], note)
        assert "512 MiB" in note, (r["id"], note)
        assert "활성값" in note, (r["id"], note)


def test_cli_plan_without_config_only_requests_full_snapshot(monkeypatch, tmp_path):
    from mie import cli

    calls = []
    _fake_snapshot_in(monkeypatch, calls, SMOLLM2, tmp_path)
    rc = cli.main([
        "plan", "--model", "HuggingFaceTB/SmolLM2-135M", "--budget", "2GiB",
    ])
    assert rc == 0
    assert len(calls) == 1
    assert calls[0].get("allow_patterns") is None


def test_cli_plan_budget_list_rows(monkeypatch, tmp_path):
    from mie import cli

    calls = []
    _fake_snapshot_in(monkeypatch, calls, SMOLLM2, tmp_path)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main([
        "plan", "--model", "HuggingFaceTB/SmolLM2-135M",
        "--budget", "1GiB,2GiB", "--config-only", "--table-out", "plan.json",
    ])
    assert rc == 0
    doc = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in doc["columns"]] == PLAN_COLUMNS
    assert [row[0] for row in doc["rows"]] == [1 * GIB, 2 * GIB]
    by_budget = {row[0]: dict(zip(PLAN_COLUMNS, row)) for row in doc["rows"]}
    assert by_budget[2 * GIB]["max_tokens"] == 46_723


def test_cli_plan_rejects_bad_budget(monkeypatch, capsys):
    from mie import cli

    def _no_snapshot(*args, **kwargs):
        raise AssertionError("예산 검증 전에 모델을 받으면 안 된다")

    import mie.models as models

    monkeypatch.setattr(models, "snapshot_download", _no_snapshot)
    with pytest.raises(SystemExit) as exc:
        cli.main([
            "plan", "--model", "HuggingFaceTB/SmolLM2-135M",
            "--budget", "24XB", "--config-only",
        ])
    assert exc.value.code != 0
    assert "budget" in capsys.readouterr().err


def test_cli_plan_rejects_bad_util(monkeypatch, capsys):
    from mie import cli

    def _no_snapshot(*args, **kwargs):
        raise AssertionError("util 검증 전에 모델을 받으면 안 된다")

    import mie.models as models

    monkeypatch.setattr(models, "snapshot_download", _no_snapshot)
    with pytest.raises(SystemExit) as exc:
        cli.main([
            "plan", "--model", "HuggingFaceTB/SmolLM2-135M",
            "--budget", "2GiB", "--util", "1.5", "--config-only",
        ])
    assert exc.value.code != 0
    assert "util" in capsys.readouterr().err


def test_cli_plan_missing_budget_is_error():
    r = run_cli("plan", "--model", "HuggingFaceTB/SmolLM2-135M", "--config-only")
    assert r.returncode != 0
    assert "--budget" in r.stderr


# ── bench memory 계산·CLI ────────────────────────────────────────────────────


def test_stage_plan_bytes_by_hand():
    from bench.run_ch07_memory import plan_bytes_for_stage

    cfg = qwen3_8b_cfg()
    assert plan_bytes_for_stage(cfg, "loaded", seq=1024, dtype="bf16") == 16_918_341_632
    assert plan_bytes_for_stage(cfg, "prefill", seq=1024, dtype="bf16") == 17_119_668_224
    assert plan_bytes_for_stage(cfg, "decode", seq=1024, dtype="bf16") == 17_119_864_832
    # prefill과 decode의 차이는 KV 1토큰 + 활성값 1토큰만큼이다.
    per_token = kv_bytes_per_token(cfg, dtype="bf16")
    kv_one = kv_bytes_for(cfg, seq=1025, batch=1, dtype="bf16") - kv_bytes_for(cfg, seq=1024, batch=1, dtype="bf16")
    act_one = (
        activation_peak_estimate(cfg, seq=1025, dtype="bf16")
        - activation_peak_estimate(cfg, seq=1024, dtype="bf16")
    )
    assert kv_one == per_token
    assert plan_bytes_for_stage(cfg, "decode", seq=1024, dtype="bf16") - plan_bytes_for_stage(
        cfg, "prefill", seq=1024, dtype="bf16"
    ) == kv_one + act_one


def test_build_memory_table_columns_and_diff():
    from bench.run_ch07_memory import build_memory_table

    cfg = qwen3_8b_cfg()
    readings = {
        "loaded": {"rss": 1000, "allocated": 100, "reserved": 200},
        "prefill": {"rss": 2000, "allocated": 200, "reserved": 300},
        "decode": {"rss": 2500, "allocated": 250, "reserved": 350},
    }
    table = build_memory_table(cfg, seq=1024, dtype="bf16", device="cuda", readings=readings)
    assert [c["name"] for c in table["columns"]] == MEMORY_COLUMNS
    assert [row[0] for row in table["rows"]] == ["loaded", "prefill", "decode"]
    loaded, prefill, decode = table["rows"]
    assert loaded == [
        "loaded", 1000, 100, 200, 16_918_341_632, 100 - 16_918_341_632,
    ]
    assert prefill[4] == 17_119_668_224
    assert prefill[5] == 200 - 17_119_668_224
    assert decode[4] == 17_119_864_832
    assert decode[5] == 250 - 17_119_864_832

    cpu_table = build_memory_table(cfg, seq=1024, dtype="bf16", device="cpu", readings=readings)
    assert cpu_table["rows"][0][5] == 1000 - 16_918_341_632


def test_cli_and_script_bench_memory_pass_threads_and_write_meta(
        monkeypatch, tmp_path, capsys):
    from mie import cli
    import bench.run_ch07_memory as runner

    seen = {}

    def fake_memory_table(model_name, **kwargs):
        seen.update(kwargs)
        threads = kwargs["threads"]
        return {
            "columns": [{"name": "stage"}],
            "rows": [],
            "meta": {"requested_threads": threads, "torch_threads": threads},
        }

    monkeypatch.setattr(runner, "memory_table", fake_memory_table)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert cli.main([
        "bench", "memory", "--model", "smollm2-135m", "--seq", "8",
        "--threads", "2", "--table-out", "memory.json",
    ]) == 0
    assert seen["threads"] == 2
    doc = json.loads((tmp_path / "memory.json").read_text(encoding="utf-8"))
    # 메타는 표 파일 안에 넣지 않고 표 옆 형제 파일에 쓴다(F172).
    assert set(doc) == {"columns", "rows"}
    meta = json.loads((tmp_path / "memory.json.meta.json").read_text(encoding="utf-8"))
    assert meta["requested_threads"] == 2
    assert meta["torch_threads"] == 2

    capsys.readouterr()
    assert runner.main([
        "--model", "smollm2-135m", "--seq", "8", "--threads", "2", "--json",
    ]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["meta"]["requested_threads"] == 2
    assert printed["meta"]["torch_threads"] == 2


def test_cli_bench_memory_rejects_seq_zero(monkeypatch, capsys):
    from mie import cli

    def _no_load(*args, **kwargs):
        raise AssertionError("seq 검증 전에 모델을 읽으면 안 된다")

    import bench.run_ch07_memory as runner

    monkeypatch.setattr(runner, "memory_table", _no_load)
    with pytest.raises(SystemExit) as exc:
        cli.main(["bench", "memory", "--model", "smollm2-135m", "--seq", "0"])
    assert exc.value.code != 0
    assert "seq" in capsys.readouterr().err


def test_cli_bench_memory_cuda_unavailable_errors(monkeypatch, capsys):
    import torch
    from mie import cli
    import bench.run_ch07_memory as runner

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _no_load(*args, **kwargs):
        raise AssertionError("cuda 확인 전에 모델을 읽으면 안 된다")

    monkeypatch.setattr(runner, "memory_table", _no_load)
    rc = cli.main([
        "bench", "memory", "--model", "smollm2-135m", "--seq", "8", "--device", "cuda",
    ])
    captured = capsys.readouterr()
    assert rc != 0
    lines = captured.err.strip().splitlines()
    assert len(lines) == 1 and "cuda" in lines[0], captured.err
    assert captured.out == ""


# ── 벡터 ────────────────────────────────────────────────────────────────────


def test_memory_budget_vectors_match_reference():
    doc = json.loads((ROOT / "vectors" / "memory_budget.json").read_text(encoding="utf-8"))
    funcs = {
        "weight_bytes": sim_mem.weight_bytes,
        "kv_bytes_per_token": sim_mem.kv_bytes_per_token,
        "max_resident_tokens": sim_mem.max_resident_tokens,
        "max_concurrent_requests": sim_mem.max_concurrent_requests,
        "memory_breakdown": sim_mem.memory_breakdown,
    }
    assert doc["tolerance"] == {"abs": 0, "rel": 0}
    assert doc["version"] == 1
    assert doc["generator"] == "sim/make_vectors.py"
    assert len(doc["cases"]) >= 15
    names = [c["name"] for c in doc["cases"]]
    assert len(names) == len(set(names))
    seen = set()
    for case in doc["cases"]:
        assert {"name", "input", "func", "expected"} == set(case)
        assert case["func"] in funcs, case["name"]
        seen.add(case["func"])
        assert funcs[case["func"]](**case["input"]) == case["expected"], case["name"]
    assert seen == set(funcs)
