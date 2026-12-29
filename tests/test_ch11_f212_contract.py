"""F212 bench contracts that need fixed inputs rather than real engines."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from mie.spec.spec_engine import SpecResult


def _result(new_ids, *, rounds=1, proposed=1, accepted=1, wall_ns=100, decode_ns=50):
    return SpecResult(
        new_ids=list(new_ids), rounds=rounds, proposed=proposed, accepted=accepted,
        wall_ns=wall_ns, decode_ns=decode_ns,
        reviewed_by_position=[proposed], accepted_by_position=[accepted],
    )


def test_first_diff_uses_zero_based_generated_token_index():
    from bench import run_ch11_spec as runner

    assert runner._first_diff([1, 2, 3], [1, 2, 3]) is None
    assert runner._first_diff([1, 2, 3], [9, 2, 3]) == 0
    assert runner._first_diff([1, 2, 3], [1, 9, 3]) == 1
    assert runner._first_diff([1, 2, 3], [1, 2, 9]) == 2


def test_trials_use_trial_seed_order_and_count_aggregation(monkeypatch, capsys):
    from bench import run_ch11_spec as runner

    monkeypatch.setattr(runner, "PROMPTS", ("first", "second"))

    class Tokenizer:
        eos_id = 0

        def encode(self, text):
            return [1] if text == "first" else [2]

    tokenizer = Tokenizer()
    model = SimpleNamespace(cfg=SimpleNamespace(vocab_size=8), forward=None)
    monkeypatch.setattr(
        runner, "_load_pair",
        lambda *args: (model, model.cfg, tokenizer, model, tokenizer),
    )
    events = []

    def fake_base(_model, _tokenizer, prompt_ids, _temperature, *, max_new_tokens,
                  seed, **_kwargs):
        events.append(("base", tuple(prompt_ids), seed))
        return {
            "tokens": max_new_tokens, "wall_ns": 100, "decode_ns": 100,
            "new_ids": [1] * max_new_tokens,
        }

    def fake_spec(_model, _cfg, _draft, _tokenizer, prompt_ids, *, gamma,
                  temperature, max_new_tokens, seed, **_kwargs):
        assert gamma == 1 and temperature == 1
        events.append(("spec", tuple(prompt_ids), seed))
        proposed = (2, 4, 6)[seed]
        accepted = (1, 3, 2)[seed]
        rounds = (1, 2, 3)[seed]
        return {"result": _result(
            [2] * max_new_tokens, rounds=rounds, proposed=proposed,
            accepted=accepted, wall_ns=100 * (seed + 1),
            decode_ns=50 * (seed + 1),
        )}

    monkeypatch.setattr(runner, "_baseline_run", fake_base)
    monkeypatch.setattr(runner, "_spec_run", fake_spec)

    assert runner.main([
        "--gammas", "1", "--temps", "1", "--trials", "3",
        "--max-new-tokens", "2", "--json",
    ]) == 0

    # The first prompt gets one discarded warmup pair. Measured order is
    # (prompt + trial) % 2, with even rounds running speculative first.
    assert events[:2] == [("base", (1,), 0), ("spec", (1,), 0)]
    assert events[2:] == [
        ("spec", (1,), 0), ("base", (1,), 0),
        ("base", (1,), 1), ("spec", (1,), 1),
        ("spec", (1,), 2), ("base", (1,), 2),
        ("base", (2,), 0), ("spec", (2,), 0),
        ("spec", (2,), 1), ("base", (2,), 1),
        ("base", (2,), 2), ("spec", (2,), 2),
    ]

    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 1
    row = rows[0]
    # Counts are summed before division, not averaged as trial ratios.
    assert row["acceptance"] == pytest.approx(12 / 24)
    assert row["acceptance_min"] == pytest.approx(1 / 3)
    assert row["acceptance_max"] == pytest.approx(3 / 4)
    # Each of the six runs has one prefill token, so six decode tokens remain.
    # The twelve rounds therefore give 6/12=0.5; trial ranges are 1, 1/2, 1/3.
    assert row["tokens_per_verify"] == pytest.approx(0.5)
    assert row["tokens_per_verify_min"] == pytest.approx(1 / 3)
    assert row["tokens_per_verify_max"] == pytest.approx(1.0)
    # Each prompt+trial pair contributes 100/wall_ns to the paired ratios.
    assert row["speedup"] == pytest.approx(0.5)
    assert row["speedup_min"] == pytest.approx(1 / 3)
    assert row["speedup_max"] == pytest.approx(1.0)
    assert row["first_diff"] is None
    assert "expected_position" not in row


def test_temperature_zero_repeats_seed_and_allows_first_difference(monkeypatch, capsys):
    from bench import run_ch11_spec as runner

    monkeypatch.setattr(runner, "PROMPTS", ("prompt",))

    class Tokenizer:
        eos_id = 0

        def encode(self, _text):
            return [1]

    tokenizer = Tokenizer()
    model = SimpleNamespace(cfg=SimpleNamespace(vocab_size=8), forward=None)
    monkeypatch.setattr(
        runner, "_load_pair",
        lambda *args: (model, model.cfg, tokenizer, model, tokenizer),
    )
    seeds = []

    def fake_base(_model, _tokenizer, _prompt_ids, _temperature, *, max_new_tokens,
                  seed, **_kwargs):
        seeds.append(seed)
        return {
            "tokens": max_new_tokens, "wall_ns": 100, "decode_ns": 100,
            "new_ids": [1, 2],
        }

    def fake_spec(_model, _cfg, _draft, _tokenizer, _prompt_ids, *, gamma,
                  temperature, max_new_tokens, seed, **_kwargs):
        assert gamma == 1 and temperature == 0
        seeds.append(seed)
        return {"result": _result([1, 3], wall_ns=200, decode_ns=100)}

    monkeypatch.setattr(runner, "_baseline_run", fake_base)
    monkeypatch.setattr(runner, "_spec_run", fake_spec)

    assert runner.main([
        "--gammas", "1", "--temps", "0", "--trials", "2", "--seed", "7",
        "--max-new-tokens", "2", "--json",
    ]) == 0

    assert seeds and set(seeds) == {7}
    row = json.loads(capsys.readouterr().out.splitlines()[-1])
    # The first generated token is index 0; a difference is valid at temperature 0.
    assert row["first_diff"] == 1
    assert row["base_tokens"] == 4
    assert row["spec_tokens"] == 4


def test_external_batch_warms_up_each_batch_with_same_concurrency(monkeypatch, tmp_path):
    from bench import run_ch11_engine_batch as module

    args = SimpleNamespace(
        gpu=2, model="Qwen/Qwen3-8B", engine="vllm", output_len=128,
        request_timeout=300,
    )
    monkeypatch.setattr(module, "_free_port", lambda: 8000)
    monkeypatch.setattr(module, "_start_container", lambda *args: "engine")
    monkeypatch.setattr(module, "_stop_container", lambda _name: None)
    calls = []

    def fake_run_batch(_url, _model, _engine, batch, _output_len, _speculative, _timeout):
        calls.append(batch)
        return {"tps": 1.0}

    monkeypatch.setattr(module, "_run_batch", fake_run_batch)
    samples = module._measure_mode(
        args, {}, True, tmp_path, [], {}, batches=(1, 2),
    )

    assert calls == [1, 1, 2, 2]
    assert set(samples) == {1, 2}


def test_external_batch_rotates_batch_order_each_round(monkeypatch, tmp_path):
    from bench import run_ch11_engine_batch as module

    parser = module._parser()
    args = parser.parse_args(["--engine", "vllm", "--gpu", "2", "--table-out", "batch.json"])
    args.rounds = 3
    plan = module._validate_args(args, parser)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setenv("F170_HF_CACHE_HOST", str(tmp_path))
    monkeypatch.setattr(module, "_assert_gpu_empty", lambda _gpu: None)
    monkeypatch.setattr(module, "_gpu_metadata", lambda gpu: {"gpu_index": gpu})
    events = []

    def measure(_args, _plan, speculative, *_rest, batches=None):
        events.append((speculative, tuple(batches)))
        return {
            batch: {
                "tps": 8.0 if speculative else 4.0,
                "acceptance": 0.5 if speculative else None,
                "length_match": True,
            }
            for batch in batches
        }

    monkeypatch.setattr(module, "_measure_mode", measure)
    assert module._execute(args, parser, plan) == 0
    assert events == [
        (True, (1, 2, 4, 8, 16)), (False, (1, 2, 4, 8, 16)),
        (False, (2, 4, 8, 16, 1)), (True, (2, 4, 8, 16, 1)),
        (True, (4, 8, 16, 1, 2)), (False, (4, 8, 16, 1, 2)),
    ]


def test_distribution_wrapper_writes_sorted_gamma_table_and_keeps_value(
    monkeypatch, tmp_path, capsys,
):
    from bench import run_ch11_distribution as module

    assert module.PYTEST_ARGS[0] == "tests/test_ch11_engine_distribution.py"
    output_rows = [
        {"gamma": 2, "chi2": 20.0, "p_value": 0.2, "df": 242, "n": 5000, "min_expected": 6.0},
        {"gamma": 1, "chi2": 10.0, "p_value": 0.1, "df": 242, "n": 5000, "min_expected": 5.5},
        {"gamma": 3, "chi2": 30.0, "p_value": 0.3, "df": 242, "n": 5000, "min_expected": 7.0},
    ]
    stdout = "\n".join(
        f"tests/test_ch11_engine_distribution.py {json.dumps(row)}"
        for row in output_rows
    )
    monkeypatch.setattr(
        module.subprocess, "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout, ""),
    )
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    assert module.main(["--table-out", "distribution.json"]) == 0
    document = json.loads((tmp_path / "distribution.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in document["columns"]] == [
        "gamma", "chi2", "p_value", "df", "n", "min_expected",
    ]
    assert document["rows"] == [
        [1, 10.0, 0.1, 242, 5000, 5.5],
        [2, 20.0, 0.2, 242, 5000, 6.0],
        [3, 30.0, 0.3, 242, 5000, 7.0],
    ]
    meta = json.loads((tmp_path / "distribution.json.meta.json").read_text(encoding="utf-8"))
    assert meta["gammas"] == [1, 2, 3]
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {"value": 10.0}


def test_legacy_trials_do_not_rerun_baselines_outside_pairs(monkeypatch):
    from bench import run_ch11_spec as runner

    monkeypatch.setattr(runner, "PROMPTS", ("first", "second"))

    class Tokenizer:
        eos_id = 0

        def encode(self, text):
            return [1] if text == "first" else [2]

    tokenizer = Tokenizer()
    model = SimpleNamespace(cfg=SimpleNamespace(vocab_size=8))
    monkeypatch.setattr(
        runner, "_load_pair",
        lambda *args: (model, model.cfg, tokenizer, model, tokenizer),
    )
    events = []

    def fake_base(_model, _tokenizer, prompt_ids, _temperature, *, seed, **_kwargs):
        events.append(("base", tuple(prompt_ids), seed))
        return (1, 100)

    def fake_spec(_model, _cfg, _draft, _tokenizer, prompt_ids, *, seed, **_kwargs):
        events.append(("spec", tuple(prompt_ids), seed))
        return {"legacy": SimpleNamespace(
            tokens_per_s=2.0, acceptance=0.5, tokens_per_verify=1.0,
        )}

    monkeypatch.setattr(runner, "_baseline_run", fake_base)
    monkeypatch.setattr(runner, "_spec_run", fake_spec)

    # Legacy stubs have no counts or token sequences for F212 aggregation.
    # Multi-trial use must fail instead of silently reporting the first result.
    with pytest.raises(ValueError, match="레거시"):
        runner.main([
            "--gammas", "1", "--temps", "1", "--trials", "2",
            "--max-new-tokens", "1", "--json",
        ])

    # One warmup plus one measured baseline for each prompt+trial pair. The
    # legacy output stub must not trigger a second baseline pass.
    assert [event for event in events if event[0] == "base"] == [
        ("base", (1,), 0),
        ("base", (1,), 0),
        ("base", (1,), 1),
        ("base", (2,), 0),
        ("base", (2,), 1),
    ]
