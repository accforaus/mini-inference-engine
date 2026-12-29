"""F198 결정별 회귀 시험."""

import dataclasses
import json
import shlex
import statistics
import tomllib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import mie.cli as cli
from mie.config import ModelConfig
from mie.cost import memory
from mie.kv_quant import QuantizedKVCache

ROOT = Path(__file__).resolve().parents[1]


def _cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=16,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=2,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        max_position_embeddings=64,
        qk_norm=False,
        attention_bias=False,
    )


def _values(seq: int) -> tuple[torch.Tensor, torch.Tensor]:
    k = torch.arange(seq * 2, dtype=torch.float32).reshape(1, 1, seq, 2) / 100
    v = (torch.arange(seq * 2, dtype=torch.float32).reshape(1, 1, seq, 2) + 1) / 100
    return k, v


def _append(cache: QuantizedKVCache, k: torch.Tensor, v: torch.Tensor, start: int, end: int):
    return cache.append(0, k[:, :, start:end], v[:, :, start:end])


def _assert_same_storage(left: QuantizedKVCache, right: QuantizedKVCache) -> None:
    assert len(left._k[0]) == len(right._k[0])
    for (lq, ls), (rq, rs) in zip(left._k[0], right._k[0]):
        assert torch.equal(lq, rq)
        assert torch.equal(ls, rs)
    assert len(left._v[0]) == len(right._v[0])
    for (lvq, lvs), (rvq, rvs) in zip(left._v[0], right._v[0]):
        assert torch.equal(lvq, rvq)
        assert torch.equal(lvs, rvs)
    left_residual = getattr(left, "_k_residual", [None])[0]
    right_residual = getattr(right, "_k_residual", [None])[0]
    if left_residual is None or right_residual is None:
        assert left_residual is right_residual
    else:
        assert torch.equal(left_residual, right_residual)


def test_k_groups_and_view_do_not_depend_on_append_chunks():
    k, v = _values(35)
    whole = QuantizedKVCache(_cfg(), dtype=torch.float32, impl="prealloc", max_seq=35)
    streamed = QuantizedKVCache(_cfg(), dtype=torch.float32, impl="prealloc", max_seq=35)
    _append(whole, k, v, 0, 35)
    for start, end in ((0, 1), (1, 32), (32, 35)):
        _append(streamed, k, v, start, end)

    assert whole.seq_len == streamed.seq_len == 35
    assert getattr(whole, "group_size", None) == 32
    _assert_same_storage(whole, streamed)
    whole_k, whole_v = whole.view(0)
    streamed_k, streamed_v = streamed.view(0)
    assert torch.equal(whole_k, streamed_k)
    assert torch.equal(whole_v, streamed_v)
    assert whole.nbytes == streamed.nbytes


def test_generate_parser_accepts_kv_group_size():
    args, unknown = cli.build_parser().parse_known_args([
        "generate", "--kv-dtype", "int8", "--kv-group-size", "4",
    ])
    assert unknown == []
    assert args.kv_group_size == 4


def test_decision4_bench_forwards_kv_group_size(monkeypatch):
    from bench import run_ch13_quant as runner

    calls = []
    monkeypatch.setattr(runner, "_load", lambda *args, **kwargs: (None, object(), object()))
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())

    def fake_ppl(_model, _tokenizer, **kwargs):
        calls.append(kwargs)
        return {"ppl": 1.0, "n_tokens": 3, "k_quantized_tokens": 0}

    monkeypatch.setattr(runner, "perplexity_details", fake_ppl)
    try:
        rc = runner.main([
            "--mode", "ppl", "--weights", "fp32", "--kv-dtype", "int8",
            "--kv-group-size", "7",
        ])
    except SystemExit as exc:
        rc = exc.code
    assert rc == 0
    assert calls == [{}, {"kv_dtype": "int8", "group_size": 7}]


def _expected_int8_bytes(seq: int, *, group_size: int = 32,
                         compute_dtype_bytes: int = 4) -> dict[str, int]:
    layers = 1
    heads = 1
    head_dim = 2
    batch = 1
    groups = seq // group_size
    residual = seq % group_size
    k_code = layers * heads * batch * groups * group_size * head_dim
    k_scale = layers * heads * batch * groups * head_dim * 4
    k_residual = layers * heads * batch * residual * head_dim * compute_dtype_bytes
    v_code = layers * heads * batch * seq * head_dim
    v_scale = layers * heads * batch * seq * 4
    return {
        "k_code_bytes": k_code,
        "k_scale_bytes": k_scale,
        "k_residual_bytes": k_residual,
        "v_code_bytes": v_code,
        "v_scale_bytes": v_scale,
        "bytes": k_code + k_scale + k_residual + v_code + v_scale,
    }


def test_int8_byte_formula_matches_cache_at_group_boundaries():
    from sim.kv_cache import kv_bytes, kv_breakdown

    for seq in (0, 1, 31, 32, 33, 65, 70):
        expected = _expected_int8_bytes(seq)
        kwargs = dict(
            layers=1, kv_heads=1, head_dim=2, seq=seq, batch=1,
            dtype="int8", group_size=32, compute_dtype="fp32",
        )
        assert kv_bytes(**kwargs) == expected["bytes"]
        breakdown = kv_breakdown(**kwargs)
        for name, value in expected.items():
            assert breakdown[name] == value, (seq, name)
        cache = QuantizedKVCache(_cfg(), dtype=torch.float32, impl="prealloc", max_seq=max(seq, 1))
        if seq:
            k, v = _values(seq)
            cache.append(0, k, v)
        assert cache.nbytes == expected["bytes"], seq


def test_non_quantized_kv_formula_is_unchanged():
    from sim.kv_cache import kv_bytes

    assert kv_bytes(
        layers=2, kv_heads=3, head_dim=4, seq=7, batch=2, dtype="bf16",
    ) == 2 * 2 * 3 * 4 * 7 * 2 * 2


def _write_config(tmp_path: Path, cfg: ModelConfig) -> Path:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(dataclasses.asdict(cfg)), encoding="utf-8")
    return path


def test_decision3_kv_table_has_exact_parts_and_naive_comparisons(tmp_path, monkeypatch):
    from sim.kv_cache import kv_breakdown

    cfg = _cfg()
    config = _write_config(tmp_path, cfg)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main([
        "kv-bytes", "--config", str(config), "--seq-list", "31,32,33,65",
        "--batch", "1", "--dtype", "int8", "--kv-group-size", "32",
        "--table-out", "kv_int8.json",
    ])
    assert rc == 0
    doc = json.loads((tmp_path / "kv_int8.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in doc["columns"]] == [
        "seq", "k_code_bytes", "k_scale_bytes", "k_residual_bytes",
        "v_code_bytes", "v_scale_bytes", "bytes", "bf16_bytes", "per_element_bytes",
    ]
    names = [column["name"] for column in doc["columns"]]
    for row in doc["rows"]:
        seq = row[0]
        expected = kv_breakdown(
            layers=1, kv_heads=1, head_dim=2, seq=seq, batch=1,
            dtype="int8", group_size=32, compute_dtype="fp32",
        )
        assert row == [seq, *[expected[name] for name in names[1:]]]


def _plan_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=16,
        hidden_size=128,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        max_position_embeddings=64,
        qk_norm=False,
        attention_bias=False,
    )


def _plan_fixed_bytes(cfg: ModelConfig) -> int:
    return (
        memory.weight_bytes(cfg, dtype="bf16")
        + memory.activation_peak_estimate(cfg, dtype="bf16")
        + memory.RUNTIME_OVERHEAD_BYTES
    )


def test_decision2_context_requires_every_length_before_group_boundary():
    from sim.kv_cache import kv_bytes, max_context_for_budget

    kwargs = dict(
        layers=1, kv_heads=1, head_dim=64, batch=1, dtype="int8",
        group_size=32, compute_dtype="fp32",
    )
    budget = kv_bytes(seq=32, **kwargs)
    assert kv_bytes(seq=31, **kwargs) > budget
    assert max_context_for_budget(budget_bytes=budget, weight_bytes=0, **kwargs) == 13


def test_decision2_context_rejects_later_fit_after_earlier_failure():
    from sim.kv_cache import kv_bytes, max_context_for_budget

    kwargs = dict(
        layers=30, kv_heads=3, head_dim=64, batch=1, dtype="int8",
        group_size=32, compute_dtype="fp32",
    )
    budget = 806_400
    assert kv_bytes(seq=28, **kwargs) > budget
    assert kv_bytes(seq=63, **kwargs) == 1_307_160
    assert kv_bytes(seq=64, **kwargs) == budget
    assert max_context_for_budget(budget_bytes=budget, weight_bytes=0, **kwargs) == 27


@pytest.mark.parametrize("kwargs,budgets", [
    (
        dict(layers=1, kv_heads=1, head_dim=2, batch=1, dtype="int8",
             group_size=4, compute_dtype="fp32"),
        (200, 400, 800),
    ),
    (
        dict(layers=1, kv_heads=1, head_dim=64, batch=1, dtype="int8",
             group_size=32, compute_dtype="fp32"),
        (5_000, 10_000),
    ),
    (
        dict(layers=2, kv_heads=1, head_dim=2, batch=2, dtype="int8",
             group_size=4, compute_dtype="bf16"),
        (1_000, 2_000),
    ),
])
def test_decision2_context_matches_direct_prefix_count(kwargs, budgets):
    from sim.kv_cache import kv_bytes, max_context_for_budget

    for budget in budgets:
        upper = budget // (
            2 * kwargs["layers"] * kwargs["kv_heads"] * kwargs["head_dim"] * kwargs["batch"]
        )
        expected = 0
        for seq in range(1, upper + 1):
            if any(kv_bytes(seq=other, **kwargs) > budget for other in range(1, seq + 1)):
                break
            expected = seq
        assert max_context_for_budget(
            budget_bytes=budget, weight_bytes=0, **kwargs,
        ) == expected, (kwargs, budget)


def test_decision2_int8_requests_use_peak_bytes_for_each_request():
    cfg = _plan_cfg()
    available = 100_000
    plan = memory.memory_plan(
        cfg, _plan_fixed_bytes(cfg) + available, 1.0, dtype="bf16", kv_dtype="int8",
    )
    # 평균 길이 128까지의 요청 하나는 seq 127에서 23,484 B가 최대다.
    # 따라서 100,000 B에서는 토큰 합을 128로 나눈 5개가 아니라 4개가 들어간다.
    assert plan["requests_by_avg_seq"] == {128: 4, 512: 1, 1024: 0, 2048: 0}


def _baseline_non_quantized_plan(
    cfg: ModelConfig, *, dtype: str, batch: int, available: int,
    weight_dtype: str | None = None,
) -> dict:
    """기준 3266d1f의 비양자화 memory_plan 값을 같은 입력으로 다시 계산한다."""
    weight_dtype = dtype if weight_dtype is None else weight_dtype
    weights = memory.weight_bytes(cfg, dtype=weight_dtype)
    activation = memory.activation_peak_estimate(cfg, dtype=weight_dtype, batch=batch)
    budget = (
        weights + activation + memory.RUNTIME_OVERHEAD_BYTES + available
    )
    per_token = (
        2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim
        * int(memory.DTYPE_BYTES[dtype])
    )
    if available <= 0:
        max_tokens = 0
        kv_bytes = 0
        remaining = 0
    else:
        max_tokens = available // per_token
        kv_bytes = max_tokens * per_token
        remaining = available - kv_bytes
    result = {
        "budget_bytes": budget,
        "usable_bytes": budget,
        "weights_bytes": weights,
        "activation_bytes": activation,
        "runtime_overhead_bytes": memory.RUNTIME_OVERHEAD_BYTES,
        "kv_bytes_per_token": per_token,
        "kv_bytes": kv_bytes,
        "max_tokens": max_tokens,
        "remaining_bytes": remaining,
    }
    result["requests_by_avg_seq"] = {
        avg_seq: max_tokens // avg_seq for avg_seq in memory.PLAN_AVG_SEQS
    }
    return result


def test_decision3_non_quantized_resident_tokens_do_not_use_batch():
    from sim.memory_budget import max_resident_tokens

    kwargs = dict(
        budget_bytes=43_402 * 256,
        util=1.0,
        weight_bytes=0,
        activation_bytes=0,
        runtime_overhead_bytes=0,
        layers=1,
        kv_heads=1,
        head_dim=64,
        dtype="bf16",
    )
    assert max_resident_tokens(batch=1, **kwargs) == 43_402
    for batch in (2, 4):
        assert max_resident_tokens(batch=batch, **kwargs) == 43_402


def test_decision3_memory_breakdown_matches_baseline_for_non_quantized_batches():
    from sim.memory_budget import memory_breakdown

    cfg = _plan_cfg()
    for dtype in ("fp32", "bf16", "fp16"):
        per_token = (
            2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim
            * int(memory.DTYPE_BYTES[dtype])
        )
        for batch in (1, 2, 4):
            for available in (-1, 0, 1, per_token * 7 + 3, per_token * 130 + 5):
                expected = _baseline_non_quantized_plan(
                    cfg, dtype=dtype, batch=batch, available=available,
                )
                weights = expected["weights_bytes"]
                activation = expected["activation_bytes"]
                actual = memory_breakdown(
                    budget_bytes=expected["budget_bytes"], util=1.0,
                    weight_bytes=weights, activation_bytes=activation,
                    runtime_overhead_bytes=memory.RUNTIME_OVERHEAD_BYTES,
                    layers=cfg.num_hidden_layers, kv_heads=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim, dtype=dtype, batch=batch,
                )
                expected_breakdown = {
                    key: value for key, value in expected.items()
                    if key != "requests_by_avg_seq"
                }
                assert actual == expected_breakdown, (dtype, batch, available)


def test_decision3_memory_plan_matches_baseline_for_non_quantized_batches():
    cfg = _plan_cfg()
    for dtype in ("fp32", "bf16", "fp16"):
        per_token = (
            2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim
            * int(memory.DTYPE_BYTES[dtype])
        )
        for batch in (1, 2, 4):
            for available in (-1, 0, 1, per_token * 7 + 3, per_token * 130 + 5):
                expected = _baseline_non_quantized_plan(
                    cfg, dtype=dtype, batch=batch, available=available,
                )
                actual = memory.memory_plan(
                    cfg, expected["budget_bytes"], 1.0, dtype=dtype, batch=batch,
                )
                assert actual == expected, (dtype, batch, available)


@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_decision3_cli_plan_preserves_non_quantized_baseline(dtype, tmp_path, monkeypatch):
    cfg = _plan_cfg()
    config = _write_config(tmp_path, cfg)
    per_token = (
        2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim
        * int(memory.DTYPE_BYTES[dtype])
    )
    expected = _baseline_non_quantized_plan(
        cfg, dtype=dtype, batch=1, available=per_token * 130 + 5,
    )
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main([
        "plan", "--config", str(config), "--budget", f"{expected['budget_bytes']}B",
        "--util", "1", "--dtype", dtype, "--table-out", "plan.json",
    ])
    assert rc == 0
    document = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert document["rows"] == [[
        expected["budget_bytes"], expected["usable_bytes"], expected["weights_bytes"],
        expected["activation_bytes"], expected["runtime_overhead_bytes"],
        expected["kv_bytes"], expected["max_tokens"],
        *[expected["requests_by_avg_seq"][avg_seq] for avg_seq in memory.PLAN_AVG_SEQS],
    ]]


@pytest.mark.parametrize("dtype", ["fp32", "bf16", "fp16"])
def test_decision3_cli_plan_preserves_non_quantized_kv_baseline(
    dtype, tmp_path, monkeypatch,
):
    cfg = _plan_cfg()
    config = _write_config(tmp_path, cfg)
    per_token = (
        2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim
        * int(memory.DTYPE_BYTES[dtype])
    )
    available = per_token * 130 + 5
    expected = _baseline_non_quantized_plan(
        cfg, dtype=dtype, batch=1, available=available, weight_dtype="bf16",
    )
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main([
        "plan", "--config", str(config), "--budget", f"{expected['budget_bytes']}B",
        "--util", "1", "--dtype", "bf16", "--kv-dtype", dtype,
        "--table-out", "plan.json",
    ])
    assert rc == 0
    document = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    names = [column["name"] for column in document["columns"]]
    row = next(
        row for row in document["rows"]
        if row[0] == dtype and row[1] == "bf16"
    )
    values = dict(zip(names, row))
    max_context = min(cfg.max_position_embeddings, expected["max_tokens"])
    context_bytes = per_token * max_context
    bf16_per_token = (
        2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * 2
    )
    assert values["available_bytes"] == available
    assert values["per_token_bytes"] == per_token
    assert values["max_context"] == max_context
    assert values["kv_bytes_at_max_context"] == context_bytes
    assert values["bf16_bytes_at_max_context"] == bf16_per_token * max_context
    assert values["per_element_bytes_at_max_context"] == context_bytes
    assert values["max_concurrent_requests"] == (
        available // context_bytes
        if expected["max_tokens"] >= cfg.max_position_embeddings else 0
    )


def _run_int8_plan(tmp_path: Path, monkeypatch, *extra: str):
    cfg = _cfg()
    config = _write_config(tmp_path, cfg)
    fixed = (
        memory.weight_bytes(cfg, dtype="bf16")
        + memory.activation_peak_estimate(cfg, dtype="bf16")
        + memory.RUNTIME_OVERHEAD_BYTES
    )
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    argv = [
        "plan", "--config", str(config), "--budget", f"{fixed + 14}B",
        "--util", "1", "--dtype", "bf16", "--kv-dtype", "int8",
        "--kv-group-size", "32", "--table-out", "plan.json", *extra,
    ]
    try:
        rc = cli.main(argv)
    except SystemExit as exc:
        rc = exc.code
    assert rc == 0
    document = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    row = next(row for row in document["rows"] if row[0] == "int8")
    values = dict(zip([column["name"] for column in document["columns"]], row))
    return cfg, fixed, values


def test_decision2_plan_matches_bf16_cache_compute_dtype(tmp_path, monkeypatch):
    cfg, fixed, values = _run_int8_plan(tmp_path, monkeypatch)
    assert values["max_context"] == 1
    # seq=1: bf16 K residual 4 B + V code 2 B + V scale 4 B = 10 B.
    assert values["kv_bytes_at_max_context"] == 10

    plan = memory.memory_plan(
        cfg, fixed + 14, 1.0, dtype="bf16", kv_dtype="int8", compute_dtype="bf16",
    )
    assert plan["max_tokens"] == 1
    assert plan["kv_bytes"] == 10
    cache = QuantizedKVCache(
        cfg, batch=1, dtype=torch.bfloat16, impl="prealloc", max_seq=1, group_size=32,
    )
    k, v = _values(1)
    cache.append(0, k.to(torch.bfloat16), v.to(torch.bfloat16))
    assert cache.nbytes == 10


def test_decision2_plan_compute_dtype_option_is_explicit(tmp_path, monkeypatch):
    _cfg, _fixed, values = _run_int8_plan(
        tmp_path, monkeypatch, "--compute-dtype", "fp32",
    )
    # 명시적 fp32 잔여 버퍼는 seq=1에서 8 B + 2 B + 4 B = 14 B다.
    assert values["kv_bytes_at_max_context"] == 14


def test_decision3_memory_plan_searches_with_grouped_int8_bytes():
    cfg = _plan_cfg()
    available = 17_919
    plan = memory.memory_plan(
        cfg, _plan_fixed_bytes(cfg) + available, 1.0, dtype="bf16", kv_dtype="int8",
    )
    # seq=91은 17,708 B고 seq=92는 18,032 B다. 그 전에 예산을 넘는 길이가 있어
    # 이후에 다시 들어가는 seq=109을 상한으로 받지 않는다.
    assert plan["max_tokens"] == 91
    assert plan["kv_bytes"] == 17_708
    assert plan["remaining_bytes"] == 211


def test_decision2_plan_table_uses_peak_request_bytes(tmp_path, monkeypatch):
    cfg = _plan_cfg()
    config = _write_config(tmp_path, cfg)
    available = 100_000
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main([
        "plan", "--config", str(config), "--budget", f"{_plan_fixed_bytes(cfg) + available}B",
        "--util", "1", "--dtype", "bf16", "--kv-dtype", "int8",
        "--kv-group-size", "32", "--compute-dtype", "fp32", "--table-out", "plan.json",
    ])
    assert rc == 0
    doc = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in doc["columns"]] == [
        "kv_dtype", "weights_dtype", "budget_gib", "util", "weight_bytes",
        "activation_assumed", "overhead_assumed", "available_bytes", "per_token_bytes",
        "max_context", "kv_bytes_at_max_context", "bf16_bytes_at_max_context",
        "per_element_bytes_at_max_context", "max_concurrent_requests",
    ]
    row = next(row for row in doc["rows"] if row[0] == "int8")
    values = dict(zip([column["name"] for column in doc["columns"]], row))
    assert values["available_bytes"] == available
    assert values["per_token_bytes"] == 128
    assert values["max_context"] == 64
    assert values["kv_bytes_at_max_context"] == 8_960
    assert values["bf16_bytes_at_max_context"] == 16_384
    assert values["per_element_bytes_at_max_context"] == 8_192
    # 요청 하나가 64토큰까지 가는 동안 최대 14,524 B를 쓰므로 최종 seq=64의
    # 8,960 B로 나누면 안 된다. 100,000 B에서는 요청 6개가 들어간다.
    assert values["max_concurrent_requests"] == 6


def test_decision5_outlier_thresholds_are_applied_together():
    import mie.eval as eval_module

    table_fn = getattr(eval_module, "activation_outlier_table", None)
    assert callable(table_fn), "activation_outlier_table가 아직 없다"

    # 8개 층, 10개 토큰, 3개 특징 차원. 특징 0은 한 층에만, 특징 2는
    # 토큰 비율이 부족하다. 특징 1만 정확히 25% 층과 6% 이상의 토큰을 만족한다.
    layers = [torch.full((1, 10, 3), 0.125) for _ in range(8)]
    layers[0][0, :, 0] = 7.0
    layers[0][0, :, 1] = 6.0
    layers[1][0, :, 1] = 6.0
    layers[0][0, 0, 2] = 8.0
    layers[1][0, 0, 2] = 8.0

    table = table_fn(layers)
    assert [column["name"] for column in table["columns"]] == [
        "layer", "max_abs", "median_abs", "outlier_feature_dims", "n_tokens",
    ]
    rows = table["rows"]
    assert [row[3] for row in rows] == [1, 1, 0, 0, 0, 0, 0, 0]
    assert [row[4] for row in rows] == [10] * 8
    for layer, row in enumerate(rows):
        assert row[0] == layer
        assert row[1] == layers[layer].abs().max().item()
        assert row[2] == statistics.median(layers[layer].abs().flatten().tolist())


def test_decision5_bench_mode_uses_eval_text_and_writes_table(tmp_path, monkeypatch):
    import mie.eval as eval_module
    from bench import run_ch13_quant as runner

    class FakeModel:
        cfg = SimpleNamespace(num_hidden_layers=2)
        device = torch.device("cpu")
        dtype = torch.float32

        def __call__(self, ids, *, return_hidden=False, return_projection_inputs=False):
            assert return_hidden or return_projection_inputs
            logits = torch.zeros(1, ids.shape[1], 16)
            if return_projection_inputs:
                projection = [
                    [torch.full((1, ids.shape[1], 2), value) for _ in range(3)]
                    for value in (0.25, 0.5)
                ]
                return logits, projection
            hidden = [
                torch.zeros(1, ids.shape[1], 2),
                torch.full((1, ids.shape[1], 2), 0.25),
                torch.full((1, ids.shape[1], 2), 0.5),
                torch.zeros(1, ids.shape[1], 2),
            ]
            return logits, hidden

    class FakeTokenizer:
        def __init__(self):
            self.texts = []

        def encode(self, text):
            self.texts.append(text)
            return [1, 2, 3]

    model = FakeModel()
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(runner, "_load", lambda *args, **kwargs: (None, model, tokenizer))
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    try:
        rc = runner.main([
            "--mode", "activation-outliers", "--weights", "fp32",
            "--table-out", "activation_outliers.json",
        ])
    except SystemExit as exc:
        rc = exc.code
    assert rc == 0
    assert tokenizer.texts == [eval_module.EVAL_TEXT]
    document = json.loads((tmp_path / "activation_outliers.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in document["columns"]] == [
        "layer", "max_abs", "median_abs", "outlier_feature_dims", "n_tokens",
    ]
    assert len(document["rows"]) == 2
    assert [row[3] for row in document["rows"]] == [0, 0]
    assert [row[4] for row in document["rows"]] == [3, 3]


def _outlier_scope_model() -> tuple[ModelConfig, torch.nn.Module]:
    from mie.model.transformer import Transformer

    cfg = ModelConfig(
        vocab_size=16, hidden_size=4, intermediate_size=8, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=2,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=64, qk_norm=False, attention_bias=False,
    )
    embed = torch.ones(cfg.vocab_size, cfg.hidden_size)
    weights = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": embed.clone(),
    }
    for layer in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{layer}."
        weights[prefix + "input_layernorm.weight"] = torch.full((cfg.hidden_size,), 10.0)
        weights[prefix + "post_attention_layernorm.weight"] = torch.full((cfg.hidden_size,), 10.0)
        weights[prefix + "self_attn.q_proj.weight"] = torch.zeros(
            cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size)
        weights[prefix + "self_attn.k_proj.weight"] = torch.zeros(
            cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size)
        weights[prefix + "self_attn.v_proj.weight"] = torch.eye(
            cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size)
        weights[prefix + "self_attn.o_proj.weight"] = torch.zeros(
            cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim)
        weights[prefix + "mlp.gate_proj.weight"] = torch.eye(
            cfg.intermediate_size, cfg.hidden_size)
        weights[prefix + "mlp.up_proj.weight"] = torch.eye(
            cfg.intermediate_size, cfg.hidden_size)
        # contraction 입력은 크지만 down projection이 0이므로 block 출력은 1로 유지된다.
        weights[prefix + "mlp.down_proj.weight"] = torch.zeros(
            cfg.hidden_size, cfg.intermediate_size)
    return cfg, Transformer(cfg, weights).eval()


@pytest.mark.parametrize("policy_cache", [False, True])
def test_transformer_omits_none_projection_inputs_for_legacy_blocks(policy_cache):
    cfg, model = _outlier_scope_model()

    class LegacyBlock(torch.nn.Module):
        def forward(self, x, cos, sin, *, cache=None, layer=0, start_pos=0):
            if cache is not None and layer == 0:
                cache.seq_len += x.shape[1]
            return x

    model.blocks = torch.nn.ModuleList(
        [LegacyBlock() for _ in range(cfg.num_hidden_layers)]
    )
    ids = torch.tensor([[1, 3, 4]], dtype=torch.long)
    cache = SimpleNamespace(
        policy="full", seq_len=0, scale_positions=lambda positions: positions
    )
    with torch.no_grad():
        if policy_cache:
            model(ids, cache=cache)
        else:
            model(ids)


def test_decision5_captures_only_target_projection_inputs():
    cfg, model = _outlier_scope_model()
    ids = torch.tensor([[1, 3, 4]], dtype=torch.long)
    with torch.no_grad():
        _logits, captured = model(ids, return_projection_inputs=True)

    assert len(captured) == cfg.num_hidden_layers
    combined = []
    for layer_inputs in captured:
        # q/k/v 입력, output projection 입력, FFN expansion 입력을 구분해 세 개를 모은다.
        assert len(layer_inputs) == 3
        for tensor in layer_inputs:
            assert tensor.shape == (1, 3, cfg.hidden_size)
            assert float(tensor.abs().max()) == pytest.approx(9.99995, abs=1e-4)
        combined.append(torch.cat(layer_inputs, dim=1))

    from mie.eval import activation_outlier_table

    table = activation_outlier_table(combined, n_tokens=3)
    assert [row[3] for row in table["rows"]] == [4, 4]
    assert [row[4] for row in table["rows"]] == [3, 3]
    # contraction 입력은 약 100이지만 대상 입력에 섞이면 안 된다.
    assert all(row[1] < 50 for row in table["rows"])


def test_decision5_bench_mode_uses_target_projection_inputs(tmp_path, monkeypatch):
    from bench import run_ch13_quant as runner

    cfg, model = _outlier_scope_model()

    class FakeTokenizer:
        def encode(self, _text):
            return [1, 3, 4]

    monkeypatch.setattr(runner, "_load", lambda *args, **kwargs: (cfg, model, FakeTokenizer()))
    monkeypatch.setattr(runner, "pinned_threads", lambda _threads: nullcontext())
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = runner.main([
        "--mode", "activation-outliers", "--weights", "fp32",
        "--table-out", "activation_outliers.json",
    ])
    assert rc == 0
    document = json.loads((tmp_path / "activation_outliers.json").read_text(encoding="utf-8"))
    assert len(document["rows"]) == cfg.num_hidden_layers
    assert [row[3] for row in document["rows"]] == [4, 4]
    assert [row[4] for row in document["rows"]] == [3, 3]
    assert all(row[1] == pytest.approx(9.99995, abs=1e-4) for row in document["rows"])


def test_decision5_record_has_measurement_command_and_columns():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = {row["id"]: row for row in tomllib.load(stream)["record"]}
    record = records.get("ch13-activation-outliers-smollm2-135m-cpu")
    assert record is not None, "결정 5 레코드가 없다"
    assert record["kind"] == "measured"
    assert record["columns"] == ["layer", "max_abs", "median_abs", "outlier_feature_dims", "n_tokens"]
    argv = shlex.split(record["command"])
    assert argv[argv.index("--mode") + 1] == "activation-outliers"
    assert "--table-out" in argv


def test_decision6_decode_step_aggregation_exposes_trial_ranges():
    from bench import run_ch13_quant as runner

    aggregate = getattr(runner, "_aggregate_decode_step_tables", None)
    assert callable(aggregate), "ch13 decode-step 회차 집계 함수가 아직 없다"
    names = ["position", "mode", "n", "median"]
    columns = [{"name": name} for name in names]
    medians = [
        [1.0, 10.0],
        [3.0, 12.0],
        [5.0, 14.0],
        [7.0, 16.0],
        [9.0, 18.0],
    ]
    tables = [
        {
            "columns": columns,
            "rows": [
                [11, "fp32", 10, fp32_median],
                [11, "bf16", 10, bf16_median],
            ],
        }
        for fp32_median, bf16_median in medians
    ]

    table = aggregate(tables)

    assert [column["name"] for column in table["columns"]] == [
        "position", "mode", "n", "median", "trial_min", "trial_max",
    ]
    assert table["rows"] == [
        [11, "fp32", 10, 5.0, 1.0, 9.0],
        [11, "bf16", 10, 14.0, 10.0, 18.0],
    ]


def test_decision6_decode_step_command_matches_record_and_changes_trial_order(
    tmp_path, monkeypatch,
):
    from bench import run_ch13_quant as runner

    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = {row["id"]: row for row in tomllib.load(stream)["record"]}
    record = records["ch13-decode-step-smollm2-135m-cpu"]
    argv = shlex.split(record["command"])
    assert argv[:2] == ["python", "bench/run_ch13_quant.py"]
    for option, value in (
        ("--max-new-tokens", "3"),
        ("--warmup", "0"),
        ("--repeat", "10"),
        ("--trials", "5"),
    ):
        argv[argv.index(option) + 1] = value

    class FakeModel:
        def __init__(self, weight_name):
            self.weight_name = weight_name

    class FakeTokenizer:
        def encode(self, _text):
            return [1, 2]

    models = {name: FakeModel(name) for name in ("fp32", "bf16", "int8")}
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        runner, "_load",
        lambda _model, weight_name, **_kwargs: (None, models[weight_name], tokenizer),
    )
    monkeypatch.setattr(runner, "pinned_threads", lambda _threads: nullcontext())
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    # The old generic trial runner creates its scratch directory below Path.home().
    monkeypatch.setenv("HOME", str(tmp_path))
    calls = []

    def fake_generate(forward, _prompt_ids, *, max_new_tokens, **_kwargs):
        weight_name = forward.__defaults__[0].weight_name
        call_index = len(calls)
        calls.append(weight_name)
        base_ns = 1_000_000 + call_index * 1000
        return SimpleNamespace(
            step_ns=[base_ns + step for step in range(max_new_tokens - 1)],
        )

    monkeypatch.setattr(runner, "generate", fake_generate)
    try:
        rc = runner.main(argv[2:])
    except SystemExit as exc:
        rc = exc.code
    assert rc == 0

    output_name = argv[argv.index("--table-out") + 1]
    document = json.loads((tmp_path / output_name).read_text(encoding="utf-8"))
    expected_columns = ["position", "mode", "n", "median", "trial_min", "trial_max"]
    assert [column["name"] for column in document["columns"]] == expected_columns
    assert record["columns"] == expected_columns
    assert document["rows"]
    assert all(row[2] == 10 for row in document["rows"])
    assert all(row[4] <= row[3] <= row[5] for row in document["rows"])

    # Each outer trial has ten repeats and three weight modes.  The complete
    # measurement sequence must differ between outer trials, not merely within
    # one invocation.
    assert len(calls) == 5 * 10 * 3
    trial_sequences = [
        tuple(calls[trial * 30:(trial + 1) * 30])
        for trial in range(5)
    ]
    assert len(set(trial_sequences)) == 5
