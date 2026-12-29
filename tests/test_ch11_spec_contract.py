"""F212 ch11 table, prediction, and alternating measurement contracts."""

import json
from types import SimpleNamespace

import pytest

from mie.spec.spec_engine import SpecResult


def _truncated_result():
    # Round 1 accepts position 0 and rejects position 1, emitting two tokens.
    # Round 2 accepts all three draft tokens but max_new_tokens stops after one.
    return SpecResult(
        new_ids=[2, 2, 2], rounds=2, proposed=6, accepted=4, wall_ns=1000,
        reviewed_by_position=[2, 2, 1], accepted_by_position=[2, 1, 1],
        complete_reviewed_by_position=[1, 1, 0],
        complete_accepted_by_position=[1, 0, 0],
        complete_rounds=1, complete_tokens=2, truncated_rounds=1,
    )


def test_tokens_per_verify_excludes_prefill_and_counts_final_empty_round():
    from bench import run_ch11_spec as runner

    result = SpecResult(
        new_ids=[2] * 5, rounds=2, proposed=4, accepted=2, wall_ns=1000,
        decode_ns=500, reviewed_by_position=[2, 2], accepted_by_position=[1, 1],
        complete_rounds=1, complete_tokens=2, truncated_rounds=1,
    )

    assert result.tokens_per_verify == pytest.approx(2.0)
    metrics = runner._aggregate_spec_results([result], gamma=2)
    assert metrics["tokens_per_verify"] == pytest.approx(2.0)


def test_spec_metrics_use_only_complete_rounds_for_both_predictions():
    from bench import run_ch11_spec as runner

    assert hasattr(runner, "_spec_metrics")
    result = _truncated_result()
    metrics = runner._spec_metrics(result, gamma=3)

    assert metrics["acceptance"] == result.acceptance
    assert metrics["tokens_per_verify"] == result.tokens_per_verify
    assert metrics["reviewed_by_position"] == [2, 2, 1]
    assert metrics["accepted_by_position"] == [2, 1, 1]
    assert metrics["complete_reviewed_by_position"] == [1, 1, 0]
    assert metrics["complete_accepted_by_position"] == [1, 0, 0]
    assert metrics["truncated_rounds"] == 1
    assert metrics["p_hat"] == 0.8
    assert metrics["complete_p_hat"] == 0.5
    # Complete rounds reviewed one position once and accepted it once:
    # p_hat=1/2, so the i.i.d. prediction is (1-(1/2)^4)/(1-1/2)=1.875.
    # Position rates are (1, 0, undefined), so their product sum is 1+1+0=2.
    assert metrics["expected_iid"] == 1.875
    assert "expected_position" not in metrics
    assert metrics["complete_tokens_per_verify"] == 2.0


def test_spec_metrics_return_none_when_there_are_no_complete_rounds():
    from bench import run_ch11_spec as runner

    result = SpecResult(
        new_ids=[2], rounds=1, proposed=2, accepted=0, wall_ns=1000,
        reviewed_by_position=[1, 0], accepted_by_position=[0, 0],
        complete_reviewed_by_position=[0, 0],
        complete_accepted_by_position=[0, 0],
        complete_rounds=0, complete_tokens=0, truncated_rounds=1,
    )

    metrics = runner._spec_metrics(result, gamma=2)

    assert metrics["complete_p_hat"] is None
    assert metrics["expected_iid"] is None
    assert "expected_position" not in metrics
    assert metrics["complete_tokens_per_verify"] is None


def test_alternating_measure_warms_up_and_reverses_each_round():
    from bench import run_ch11_spec as runner

    assert hasattr(runner, "_alternating_measure")
    events = []

    def baseline():
        events.append("base")
        return {"tokens": 8, "wall_ns": 100, "decode_ns": 50}

    def speculative():
        events.append("spec")
        return {"tokens": 8, "wall_ns": 200, "decode_ns": 100}

    samples = runner._alternating_measure(
        baseline, speculative, warmup=1, repeat=2,
    )

    assert events == ["base", "spec", "spec", "base", "base", "spec"]
    assert len(samples["base"]) == 2
    assert len(samples["spec"]) == 2


def test_alternating_measure_can_continue_the_order_across_prompts():
    from bench import run_ch11_spec as runner

    events = []

    def baseline():
        events.append("base")
        return {"tokens": 8, "wall_ns": 100, "decode_ns": 50}

    def speculative():
        events.append("spec")
        return {"tokens": 8, "wall_ns": 200, "decode_ns": 100}

    runner._alternating_measure(
        baseline, speculative, warmup=0, repeat=2, start_round=1,
    )

    assert events == ["base", "spec", "spec", "base"]


def _complete_result(gamma):
    return SpecResult(
        new_ids=[2] * (gamma + 1), rounds=1, proposed=gamma, accepted=gamma,
        wall_ns=2000, prefill_ns=500, decode_ns=1500,
        reviewed_by_position=[1] * gamma,
        accepted_by_position=[1] * gamma,
        complete_reviewed_by_position=[1] * gamma,
        complete_accepted_by_position=[1] * gamma,
        complete_rounds=1, complete_tokens=gamma + 1, truncated_rounds=0,
    )


def test_aggregate_spec_results_separates_eos_rounds():
    from bench import run_ch11_spec as runner

    complete = _complete_result(1)
    eos = SpecResult(
        new_ids=[0], rounds=1, proposed=1, accepted=0, wall_ns=1000,
        reviewed_by_position=[1], accepted_by_position=[0],
        complete_reviewed_by_position=[0], complete_accepted_by_position=[0],
        complete_rounds=0, complete_tokens=0, truncated_rounds=0, eos_rounds=1,
    )

    metrics = runner._aggregate_spec_results([complete, eos], gamma=1)

    assert metrics["eos_rounds"] == 1
    assert metrics["complete_rounds"] == 1
    assert metrics["complete_p_hat"] == 1.0
    assert metrics["p_hat"] == 0.5


def test_aggregate_spec_results_pins_hand_calculated_prediction_inputs():
    from bench import run_ch11_spec as runner

    first = SpecResult(
        new_ids=[2, 2, 2], rounds=2, proposed=6, accepted=3, wall_ns=1000,
        reviewed_by_position=[2, 2, 1], accepted_by_position=[2, 1, 0],
        complete_reviewed_by_position=[1, 1, 0],
        complete_accepted_by_position=[1, 0, 0],
        complete_rounds=1, complete_tokens=2, truncated_rounds=1,
    )
    second = SpecResult(
        new_ids=[2, 2, 2, 2], rounds=2, proposed=6, accepted=2, wall_ns=1200,
        reviewed_by_position=[2, 1, 1], accepted_by_position=[1, 1, 0],
        complete_reviewed_by_position=[1, 1, 1],
        complete_accepted_by_position=[1, 1, 0],
        complete_rounds=1, complete_tokens=3, truncated_rounds=1,
    )

    metrics = runner._aggregate_spec_results([first, second], gamma=3)

    # Hand calculation for γ=3: acceptance=(3+2)/(6+6)=5/12.
    # Overall reviewed=[4,3,2] and accepted=[3,2,0], so p_hat=5/9.
    # Complete reviewed=[2,2,1] and accepted=[2,1,0], so complete_p_hat=3/5.
    # expected_iid depends on the input: complete_p_hat=3/5 gives 272/125=2.176,
    # overall p_hat=5/9 gives 1484/729, and acceptance=5/12 gives 2873/1728.
    # The three expected_iid values are distinct.
    assert metrics["acceptance"] == pytest.approx(5 / 12)
    assert metrics["p_hat"] == pytest.approx(5 / 9)
    assert metrics["complete_p_hat"] == pytest.approx(3 / 5)
    assert metrics["expected_iid"] == pytest.approx(2.176)
    assert "expected_position" not in metrics
    assert metrics["complete_tokens_per_verify"] == pytest.approx(2.5)


@pytest.mark.parametrize("gamma", [1, 2])
def test_cli_writes_all_rows_with_position_predictions_and_decode_speedup(
    monkeypatch, capsys, tmp_path, gamma,
):
    from bench import run_ch11_spec as runner
    import mie.kv.contiguous as contiguous
    import mie.spec.spec_engine as spec_engine

    assert len(runner.PROMPTS) >= 8
    monkeypatch.setattr(runner, "PROMPTS", ("first prompt", "second prompt"))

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
    monkeypatch.setattr(contiguous, "ContiguousKVCache", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        runner, "_baseline_run",
        lambda *args, **kwargs: {
            "tokens": kwargs["max_new_tokens"],
            "decode_tokens": kwargs["max_new_tokens"] - 1,
            "wall_ns": 1000, "prefill_ns": 200, "decode_ns": 800,
        },
    )
    monkeypatch.setattr(
        spec_engine, "spec_generate",
        lambda *args, **kwargs: _complete_result(kwargs["gamma"]),
    )
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    rc = runner.main([
        "--gammas", str(gamma), "--temps", "0,1",
        "--max-new-tokens", str(gamma + 1), "--json",
        "--table-out", "ch11.json",
    ])

    assert rc == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 2
    assert {(row["gamma"], row["temperature"]) for row in rows} == {
        (gamma, 0.0), (gamma, 1.0),
    }
    first = rows[0]
    tokens = gamma + 1
    assert first["base_tokens"] == 2 * tokens
    assert first["spec_tokens"] == 2 * tokens
    assert first["speedup"] == pytest.approx((tokens / 2) / (tokens / 1))
    assert first["decode_speedup"] == pytest.approx(
        ((tokens - 1) / 1.5) / ((tokens - 1) / 0.8)
    )
    assert first["decode_speedup_min"] == first["decode_speedup"]
    assert first["decode_speedup_max"] == first["decode_speedup"]
    assert first["expected_iid"] == tokens
    assert "expected_position" not in first
    assert first["acceptance_min"] == first["acceptance"]
    assert first["acceptance_max"] == first["acceptance"]
    assert first["tokens_per_verify_min"] == first["tokens_per_verify"]
    assert first["tokens_per_verify_max"] == first["tokens_per_verify"]
    assert first["speedup_min"] == first["speedup"]
    assert first["speedup_max"] == first["speedup"]
    assert first["first_diff"] is None
    assert first["complete_tokens_per_verify"] == tokens
    assert first["eos_rounds"] == 0
    assert first["reviewed_pos_1"] == 2
    assert first["accepted_pos_1"] == 2
    assert first.get("reviewed_pos_2") == (2 if gamma == 2 else None)
    document = json.loads((tmp_path / "ch11.json").read_text(encoding="utf-8"))
    assert len(document["rows"]) == 2
    names = [column["name"] for column in document["columns"]]
    assert "decode_speedup" in names
    assert "decode_speedup_min" in names
    assert "decode_speedup_max" in names
    assert "reviewed_pos_1" in names
    assert "eos_rounds" in names
    assert "base_tokens" in names
    assert "spec_tokens" in names
    meta = json.loads((tmp_path / "ch11.json.meta.json").read_text(encoding="utf-8"))
    assert meta["prompt_count"] == 2


def test_baseline_run_ignores_eos_for_fixed_length_measurement(monkeypatch):
    from bench import run_ch11_spec as runner
    import mie.generate as generate_module
    import mie.kv.contiguous as contiguous

    captured = {}

    def fake_generate(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(new_ids=[2, 3], prefill_ns=10, step_ns=[20])

    monkeypatch.setattr(generate_module, "generate", fake_generate)
    monkeypatch.setattr(contiguous, "ContiguousKVCache", lambda *args, **kwargs: object())
    model = SimpleNamespace(cfg=SimpleNamespace(vocab_size=8), forward=None)
    tokenizer = SimpleNamespace(eos_id=0)

    result = runner._baseline_run(
        model, tokenizer, [1], 0.0, max_new_tokens=2, seed=0,
        dtype_name="fp32", device="cpu", detailed=True,
    )

    assert captured["eos_id"] is None
    assert result["tokens"] == 2
    assert result["decode_tokens"] == 1


def test_decode_speedup_uses_baseline_decode_token_count():
    from bench import run_ch11_spec as runner

    baseline = runner._aggregate_baseline([{
        "tokens": 2,
        "decode_tokens": 1,
        "wall_ns": 200,
        "prefill_ns": 100,
        "decode_ns": 100,
    }])
    speculative = runner._aggregate_spec_results([
        SpecResult(
            new_ids=[2, 2], rounds=1, proposed=1, accepted=1,
            wall_ns=300, prefill_ns=100, decode_ns=200,
            reviewed_by_position=[1], accepted_by_position=[1],
            complete_reviewed_by_position=[1],
            complete_accepted_by_position=[1],
            complete_rounds=1, complete_tokens=2, truncated_rounds=0,
        )
    ], gamma=1)

    assert baseline["decode_tokens_per_s"] == 10_000_000.0
    assert speculative["decode_tokens_per_s"] == 5_000_000.0
    assert runner._ratio(
        speculative["decode_tokens_per_s"], baseline["decode_tokens_per_s"],
    ) == 0.5


def test_decode_speedup_is_none_when_baseline_decode_tokens_are_zero():
    from bench import run_ch11_spec as runner

    baseline = runner._aggregate_baseline([{
        "tokens": 1,
        "decode_tokens": 0,
        "wall_ns": 200,
        "prefill_ns": 100,
        "decode_ns": 100,
    }])
    speculative = runner._aggregate_spec_results([
        SpecResult(
            new_ids=[2], rounds=1, proposed=1, accepted=0,
            wall_ns=200, decode_ns=100,
            reviewed_by_position=[1], accepted_by_position=[0],
            complete_reviewed_by_position=[0],
            complete_accepted_by_position=[0],
            complete_rounds=0, complete_tokens=0, truncated_rounds=1,
        )
    ], gamma=1)

    assert baseline["decode_tokens_per_s"] is None
    assert runner._ratio(
        speculative["decode_tokens_per_s"], baseline["decode_tokens_per_s"],
    ) is None


def test_decode_speedup_uses_pair_median_and_range(monkeypatch, capsys):
    from bench import run_ch11_spec as runner

    monkeypatch.setattr(runner, "PROMPTS", ("0", "1", "2"))

    class Tokenizer:
        eos_id = 0

        def encode(self, text):
            return [int(text)]

    tokenizer = Tokenizer()
    model = SimpleNamespace(cfg=SimpleNamespace(vocab_size=1))
    monkeypatch.setattr(
        runner, "_load_pair",
        lambda *args: (model, model.cfg, tokenizer, model, tokenizer),
    )
    base_decode_ns = {0: 100, 1: 200, 2: 300}
    spec_decode_ns = {0: 50, 1: 50, 2: 30}

    def fake_base(_model, _tokenizer, prompt_ids, _temperature, **_kwargs):
        prompt = prompt_ids[0]
        elapsed = base_decode_ns[prompt]
        return {
            "tokens": 5, "decode_tokens": 4, "wall_ns": elapsed,
            "prefill_ns": 0, "decode_ns": elapsed, "new_ids": [1] * 5,
        }

    def fake_spec(_model, _cfg, _draft, _tokenizer, prompt_ids, **_kwargs):
        elapsed = spec_decode_ns[prompt_ids[0]]
        return {"result": SpecResult(
            new_ids=[2] * 5, rounds=1, proposed=1, accepted=1,
            wall_ns=elapsed, decode_ns=elapsed,
            reviewed_by_position=[1], accepted_by_position=[1],
            complete_reviewed_by_position=[1], complete_accepted_by_position=[1],
            complete_rounds=1, complete_tokens=4, truncated_rounds=0,
        )}

    monkeypatch.setattr(runner, "_baseline_run", fake_base)
    monkeypatch.setattr(runner, "_spec_run", fake_spec)

    assert runner.main([
        "--gammas", "1", "--temps", "0", "--max-new-tokens", "5",
        "--trials", "1", "--json",
    ]) == 0
    row = json.loads(capsys.readouterr().out)

    # Pair ratios are 100/50=2, 200/50=4, 300/30=10. Their median is 4.
    # The ratio of summed rates is (12/130)/(12/600)=600/130, not 4.
    assert row["speedup"] == pytest.approx(4.0)
    assert row["speedup_min"] == pytest.approx(2.0)
    assert row["speedup_max"] == pytest.approx(10.0)
    assert row["speedup"] != pytest.approx(600 / 130)
    assert row["decode_speedup"] == pytest.approx(4.0)
    assert row["decode_speedup_min"] == pytest.approx(2.0)
    assert row["decode_speedup_max"] == pytest.approx(10.0)
    assert row["decode_speedup"] != pytest.approx(600 / 130)


def test_spec_run_ignores_eos_for_fixed_length_measurement(monkeypatch):
    from bench import run_ch11_spec as runner
    import mie.kv.contiguous as contiguous
    import mie.spec.spec_engine as spec_engine

    captured = {}

    def fake_spec_generate(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(new_ids=[2, 3], wall_ns=100)

    monkeypatch.setattr(contiguous, "ContiguousKVCache", lambda *args, **kwargs: object())
    monkeypatch.setattr(spec_engine, "spec_generate", fake_spec_generate)
    model = SimpleNamespace(cfg=SimpleNamespace(vocab_size=8))
    tokenizer = SimpleNamespace(eos_id=0)

    runner._spec_run(
        model, model.cfg, model, tokenizer, [1], gamma=1, temperature=0.0,
        max_new_tokens=2, seed=0, dtype_name="fp32", device="cpu",
    )

    assert captured["eos_id"] is None


@pytest.mark.parametrize("base_tokens,spec_tokens", [(1, 2), (1, 1)])
def test_cli_rejects_generation_that_is_not_the_requested_fixed_length(
    monkeypatch, base_tokens, spec_tokens,
):
    from bench import run_ch11_spec as runner
    import mie.kv.contiguous as contiguous
    import mie.spec.spec_engine as spec_engine

    monkeypatch.setattr(runner, "PROMPTS", ("prompt",))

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
    monkeypatch.setattr(contiguous, "ContiguousKVCache", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        runner, "_baseline_run",
        lambda *args, **kwargs: {
            "tokens": base_tokens, "wall_ns": 1000,
            "prefill_ns": 200, "decode_ns": 800,
        },
    )
    result = _complete_result(1)
    result.new_ids = [2] * spec_tokens
    monkeypatch.setattr(spec_engine, "spec_generate", lambda *args, **kwargs: result)

    with pytest.raises(ValueError, match="생성 토큰 수"):
        runner.main([
            "--gammas", "1", "--temps", "0", "--max-new-tokens", "2",
        ])


def test_expected_mode_uses_p_hat(capsys):
    from bench import run_ch11_spec as runner

    assert runner.main(["--expected", "--p-hat", "0.5", "--gamma", "3"]) == 0

    output = json.loads(capsys.readouterr().out)
    assert output["value"] == 1.875
    assert output["params"]["p_hat"] == 0.5
