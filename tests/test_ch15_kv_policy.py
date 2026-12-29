"""ch15 KV 정책, 위치 재부여와 새 CLI 시험."""

import importlib
import json
import math
import shlex
import subprocess
import sys
import tomllib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import mie.cli as cli
from mie.config import ModelConfig
from mie.model.transformer import Transformer
from sim.kv_cache import kv_bytes

ROOT = Path(__file__).resolve().parent.parent

PASSKEY_INTRO = (
    "There is an important info hidden inside a lot of irrelevant text. "
    "Find it and memorize them. I will quiz you about the important information there. "
)
PASSKEY_ENDING = "What is the pass key? The pass key is"


def _assert_figure_3a_prompt(prompt, key):
    key_prompt = f"The pass key is {key}. Remember it. {key} is the pass key."
    assert prompt.startswith(PASSKEY_INTRO)
    assert prompt.endswith(PASSKEY_ENDING)
    assert key_prompt in prompt
    key_start = prompt.index(key_prompt)
    ending_start = prompt.index(PASSKEY_ENDING)
    assert " x " in prompt[:key_start]
    assert " x " in prompt[key_start + len(key_prompt):ending_start]


def _eviction():
    try:
        return importlib.import_module("mie.kv.eviction")
    except ModuleNotFoundError as exc:
        pytest.fail(f"mie.kv.eviction을 찾을 수 없다: {exc}")


def _cfg(layers=1):
    return ModelConfig(
        vocab_size=64,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        max_position_embeddings=64,
        qk_norm=False,
        attention_bias=False,
    )


def _tiny_model(cfg):
    torch.manual_seed(15)
    weights = {
        "model.embed_tokens.weight": torch.randn(cfg.vocab_size, cfg.hidden_size),
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": torch.randn(cfg.vocab_size, cfg.hidden_size),
    }
    for i in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{i}."
        weights.update({
            prefix + "input_layernorm.weight": torch.ones(cfg.hidden_size),
            prefix + "post_attention_layernorm.weight": torch.ones(cfg.hidden_size),
            prefix + "self_attn.q_proj.weight": torch.randn(
                cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size
            ),
            prefix + "self_attn.k_proj.weight": torch.randn(
                cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size
            ),
            prefix + "self_attn.v_proj.weight": torch.randn(
                cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size
            ),
            prefix + "self_attn.o_proj.weight": torch.randn(
                cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim
            ),
            prefix + "mlp.gate_proj.weight": torch.randn(cfg.intermediate_size, cfg.hidden_size),
            prefix + "mlp.up_proj.weight": torch.randn(cfg.intermediate_size, cfg.hidden_size),
            prefix + "mlp.down_proj.weight": torch.randn(cfg.hidden_size, cfg.intermediate_size),
        })
    return Transformer(cfg, weights).eval()


def _append_tokens(cache, count):
    for i in range(count):
        k = torch.full((1, 1, 1, 4), float(i + 1))
        v = torch.full((1, 1, 1, 4), float(100 + i + 1))
        cache.append(0, k, v)


class _SyntheticTokenizer:
    eos_id = None

    def encode(self, _text):
        return [1, 2, 3, 4, 5, 6]

    def decode(self, ids):
        return " ".join(str(i) for i in ids)

    def token_strings(self, ids):
        return [str(i) for i in ids]


class _CharacterTokenizer:
    eos_id = None

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8")

    def token_strings(self, ids):
        return [chr(i) for i in ids]


def test_retained_positions_cover_full_window_and_sink_window():
    mod = _eviction()
    assert mod.retained_positions(10, "full", 3, 2) == list(range(10))
    assert mod.retained_positions(10, "window", 3, 2) == [7, 8, 9]
    assert mod.retained_positions(10, "sink-window", 3, 2) == [0, 1, 7, 8, 9]
    assert mod.retained_positions(4, "sink-window", 3, 2) == [0, 1, 2, 3]


def test_policy_parameters_are_validated():
    mod = _eviction()
    with pytest.raises(ValueError):
        mod.retained_positions(10, "bogus", 3, 2)
    with pytest.raises(ValueError):
        mod.retained_positions(10, "window", 0, 2)
    with pytest.raises(ValueError):
        mod.retained_positions(10, "sink-window", 3, 0)


def test_policy_cache_normalizes_cuda_device(monkeypatch):
    mod = _eviction()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    cache = mod.PolicyKVCache(
        _cfg(), policy="full", dtype=torch.float32, device="cuda",
    )
    assert cache.device == torch.device("cuda:0")


def test_policy_cache_bounds_length_blocks_and_bytes():
    mod = _eviction()
    cache = mod.PolicyKVCache(
        _cfg(), policy="sink-window", window=3, sinks=2,
        dtype=torch.float32, block_size=2,
    )
    _append_tokens(cache, 10)
    assert cache.seq_len == 10
    assert cache.cached_len == 5
    assert cache.remaining_blocks == 3
    assert cache.nbytes == kv_bytes(
        layers=1, kv_heads=1, head_dim=4, seq=5, batch=1, dtype="fp32"
    )
    assert cache.original_positions(0) == [0, 1, 7, 8, 9]


def test_policy_cache_remaining_blocks_counts_original_blocks():
    mod = _eviction()
    cache = mod.PolicyKVCache(
        _cfg(), policy="sink-window", window=2, sinks=1,
        dtype=torch.float32, block_size=4,
    )
    _append_tokens(cache, 10)
    assert cache.original_positions(0) == [0, 8, 9]
    assert cache.remaining_blocks == 2


def test_sink_window_stores_raw_keys_and_reassigns_positions():
    mod = _eviction()
    cache = mod.PolicyKVCache(
        _cfg(), policy="sink-window", window=2, sinks=1,
        dtype=torch.float32, reassign_positions=True,
    )
    _append_tokens(cache, 4)
    assert cache.raw_keys is True
    assert cache.original_positions(0) == [0, 2, 3]
    assert cache.position_ids(0) == [0, 1, 2]
    keys, _values = cache.view(0)
    assert torch.equal(keys[:, :, -1, :], torch.full((1, 1, 4), 4.0))


def test_position_reassignment_has_a_no_reassignment_contrast():
    mod = _eviction()
    kwargs = dict(policy="sink-window", window=2, sinks=1, dtype=torch.float32)
    reassigned = mod.PolicyKVCache(_cfg(), reassign_positions=True, **kwargs)
    original = mod.PolicyKVCache(_cfg(), reassign_positions=False, **kwargs)
    _append_tokens(reassigned, 6)
    _append_tokens(original, 6)
    assert reassigned.original_positions(0) == original.original_positions(0) == [0, 4, 5]
    assert reassigned.position_ids(0) == [0, 1, 2]
    assert original.position_ids(0) == [0, 4, 5]


def test_sink_window_refuses_prefix_cache_at_cache_layer():
    mod = _eviction()
    with pytest.raises(ValueError, match="prefix cache"):
        mod.PolicyKVCache(
            _cfg(), policy="sink-window", window=3, sinks=2,
            dtype=torch.float32, prefix_cache=object(),
        )


def test_transformer_policy_cache_runs_and_stays_bounded():
    mod = _eviction()
    cfg = _cfg(layers=2)
    model = _tiny_model(cfg)
    cache = mod.PolicyKVCache(
        cfg, policy="sink-window", window=3, sinks=2, dtype=torch.float32,
    )
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    with torch.no_grad():
        logits = model(ids, cache=cache, start_pos=0)
    assert logits.shape == (1, 8, cfg.vocab_size)
    assert torch.isfinite(logits).all()
    assert cache.cached_len <= 5


def test_transformer_position_reassignment_changes_the_attention_input():
    mod = _eviction()
    cfg = _cfg(layers=1)
    model = _tiny_model(cfg)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    outputs = []
    for reassign in (True, False):
        cache = mod.PolicyKVCache(
            cfg, policy="sink-window", window=3, sinks=2,
            dtype=torch.float32, reassign_positions=reassign,
        )
        with torch.no_grad():
            outputs.append(model(ids, cache=cache, start_pos=0))
    assert not torch.allclose(outputs[0], outputs[1], rtol=1e-6, atol=1e-6)


def test_attention_cached_positions_masks_future_original_positions():
    from mie.model.attention import attention_cached_positions

    q = torch.zeros(1, 1, 1, 4)
    k = torch.zeros(1, 1, 2, 4)
    v = torch.tensor([[[[1.0, 1.0, 1.0, 1.0], [100.0, 100.0, 100.0, 100.0]]]])
    for k_positions in ([0, 9], [5, 9]):
        output = attention_cached_positions(
            q, k, v, q_positions=[5], k_positions=k_positions,
        )
        torch.testing.assert_close(output, v[:, :, :1])


def test_generate_parser_accepts_policy_sweep_and_rejects_bad_values(capsys):
    args = cli.build_parser().parse_args([
        "generate", "--kv-policy", "full,window,sink-window", "--window", "4", "--sinks", "2",
    ])
    assert args.kv_policy == ["full", "window", "sink-window"]
    for argv, text in [
        (["generate", "--kv-policy", "bogus"], "kv-policy"),
        (["generate", "--kv-policy", "window", "--window", "0"], "window"),
        (["generate", "--kv-policy", "sink-window", "--sinks", "0"], "sinks"),
        (["generate", "--engine", "hf", "--kv-policy", "full"], "hf"),
    ]:
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code != 0
        assert text in capsys.readouterr().err


def test_generate_policy_command_emits_result_json(monkeypatch, capsys):
    cfg = _cfg(layers=1)
    model = _tiny_model(cfg)

    class Tokenizer:
        eos_id = None

        def encode(self, _text):
            return [1, 2, 3, 4, 5, 6]

        def decode(self, ids):
            return " ".join(str(i) for i in ids)

        def token_strings(self, ids):
            return [str(i) for i in ids]

    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", lambda *args: (model, cfg, Tokenizer()))
    rc = cli.main([
        "generate", "--kv-policy", "window", "--window", "2", "--sinks", "1",
        "--max-new-tokens", "2", "--prompt", "synthetic",
    ])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert doc["rows"][0]["policy"] == "window"
    assert doc["rows"][0]["seq_len"] == 7
    assert doc["rows"][0]["remaining_tokens"] == 2
    assert doc["rows"][0]["remaining_blocks"] == 2
    assert doc["generations"][0]["new_ids"]


def test_eval_ppl_parser_and_failure_paths(capsys):
    args = cli.build_parser().parse_args([
        "eval", "ppl", "--lengths", "32,64", "--kv-policy", "full,window",
    ])
    assert args.lengths == [32, 64]
    assert args.kv_policy == ["full", "window"]
    for argv, text in [
        (["eval", "ppl", "--lengths", ""], "lengths"),
        (["eval", "ppl", "--lengths", "32", "--kv-policy", "bogus"], "kv-policy"),
        (["eval", "ppl", "--lengths", "32", "--window", "0"], "window"),
    ]:
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code != 0
        assert text in capsys.readouterr().err


def test_kv_eviction_vectors_match_simulator():
    from sim import kv_eviction as sim

    path = ROOT / "vectors" / "kv_eviction.json"
    assert path.is_file()
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["cases"]
    for case in doc["cases"]:
        inp = case["input"]
        expected = case["expected"]
        positions = list(range(inp["length"]))
        window = sim.apply_window(positions, inp["window"])
        sink_window = sim.apply_sink_window(positions, inp["window"], inp["sinks"])
        assert window == expected["window_positions"]
        assert sink_window == expected["sink_window_positions"]
        assert sim.block_indexes(window, inp["block_size"]) == expected["window_blocks"]
        assert sim.block_indexes(sink_window, inp["block_size"]) == expected["sink_window_blocks"]
        assert sim.heavy_hitter_scores(inp["scores"], inp["k"]) == expected["heavy_hitter"]


def test_ch15_record_entries_have_commands_and_kinds():
    records = tomllib.loads((ROOT / "bench" / "records.toml").read_text(encoding="utf-8"))["record"]
    by_id = {record["id"]: record for record in records}
    expected = {
        "ch15-rope-wavelength-smollm2-135m-model": "computed",
        "ch15-passkey-smollm2-135m-cpu": "measured",
        "ch15-ppl-vs-length-smollm2-135m-cpu": "measured",
        "ch15-kv-bytes-policy-smollm2-135m-cpu": "measured",
        "ch15-passkey-policy-smollm2-135m-cpu": "measured",
    }
    for rid, kind in expected.items():
        assert rid in by_id
        assert by_id[rid]["kind"] == kind
        assert by_id[rid]["command"] != "없음"


def test_kv_record_command_crosses_window_and_measures_eviction():
    records = tomllib.loads((ROOT / "bench" / "records.toml").read_text(encoding="utf-8"))["record"]
    by_id = {record["id"]: record for record in records}
    assert by_id["ch15-kv-bytes-policy-smollm2-135m-cpu"]["command"] == (
        "mie generate --threads 4 --kv-policy full,window,sink-window --window 16 --sinks 2 "
        "--max-new-tokens 63 --table-out kv_bytes_policy.json --json"
    )


def test_rope_record_command_emits_json():
    result = subprocess.run(
        [sys.executable, "bench/run_ch15_longctx.py", "rope", "--json"],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    doc = json.loads(result.stdout.strip().splitlines()[-1])
    assert doc["rows"]
    assert [column["name"] for column in doc["columns"]] == ["dimension", "wavelength"]
    for row in doc["rows"]:
        assert row["wavelength"] > 0
        assert math.isfinite(row["wavelength"])


def test_eval_passkey_command_emits_measured_json(monkeypatch, capsys):
    cfg = _cfg(layers=1)
    model = _tiny_model(cfg)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args: (model, cfg, _SyntheticTokenizer()),
    )
    rc = cli.main([
        "eval", "passkey", "--lengths", "8,16",
        "--rope-scaling", "none,linear", "--kv-policy", "full",
        "--cases", "1", "--original-context", "4", "--json",
    ])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert len(doc["rows"]) == 4
    for row in doc["rows"]:
        assert row["length"] in (8, 16)
        assert row["rope_scaling"] in ("none", "linear")
        assert 0.0 <= row["accuracy"] <= 1.0
        assert row["total"] == 1


def test_synthetic_passkey_prompt_is_natural_and_exact_length():
    tokenizer = _CharacterTokenizer()
    ids, target = cli._synthetic_ids(tokenizer, 512, case=0)
    prompt = tokenizer.decode(ids)
    assert target == 7351
    assert len(ids) == 512
    _assert_figure_3a_prompt(prompt, 7351)
    assert "synthetic passkey passkey" not in prompt


def test_passkey_padding_preserves_figure_3a_ending():
    tokenizer = _CharacterTokenizer()
    key_prompt = "The pass key is 7351. Remember it. 7351 is the pass key."
    base = PASSKEY_INTRO + key_prompt + " " + PASSKEY_ENDING
    length = len(tokenizer.encode(base)) + 3
    ids = cli._passkey_ids(tokenizer, length, case=0)
    prompt = tokenizer.decode(ids)
    assert len(ids) == length
    assert prompt.startswith(PASSKEY_INTRO)
    assert key_prompt in prompt
    assert prompt.endswith(PASSKEY_ENDING)


def test_eval_passkey_uses_full_prompt_and_first_integer_judging(monkeypatch, capsys):
    cfg = _cfg(layers=1)
    model = _tiny_model(cfg)
    tokenizer = _CharacterTokenizer()
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer", lambda *args: (model, cfg, tokenizer),
    )
    calls = []

    def fake_generate(_forward, ids, max_new_tokens, **_kwargs):
        case = len(calls) % 2
        calls.append((list(ids), max_new_tokens))
        text = "The pass key is 7351" if case == 0 else "999 The pass key is 7352"
        return SimpleNamespace(new_ids=tokenizer.encode(text))

    monkeypatch.setattr("mie.generate.generate", fake_generate)
    rc = cli.main([
        "eval", "passkey", "--lengths", "512", "--cases", "2", "--json",
    ])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    row = doc["rows"][0]
    assert row["correct"] == 1
    assert row["total"] == 2
    assert row["accuracy"] == 0.5
    assert len(calls) == 2
    for index, (ids, max_new_tokens) in enumerate(calls):
        assert max_new_tokens > 1
        assert len(ids) == 512
        prompt = tokenizer.decode(ids)
        _assert_figure_3a_prompt(prompt, 7351 + index)
        assert str(7351 + index) in prompt


def test_eval_passkey_judges_integer_only_within_first_100_tokens(monkeypatch, capsys):
    cfg = _cfg(layers=1)
    model = _tiny_model(cfg)
    tokenizer = _CharacterTokenizer()
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer", lambda *args: (model, cfg, tokenizer),
    )
    generated_texts = [
        "x" * 86 + "7351" + "y" * 10,
        "x" * 100 + "7352",
    ]
    calls = []

    def fake_generate(_forward, ids, max_new_tokens, **_kwargs):
        case = len(calls)
        calls.append((list(ids), max_new_tokens))
        return SimpleNamespace(new_ids=tokenizer.encode(generated_texts[case]))

    monkeypatch.setattr("mie.generate.generate", fake_generate)
    rc = cli.main([
        "eval", "passkey", "--lengths", "512", "--cases", "2", "--json",
    ])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    row = doc["rows"][0]
    assert row["correct"] == 1
    assert row["total"] == 2
    assert row["accuracy"] == 0.5
    assert len(calls) == 2
    assert [max_new_tokens for _ids, max_new_tokens in calls] == [100, 100]


def test_eval_ppl_command_emits_measured_json(monkeypatch, capsys):
    cfg = _cfg(layers=1)
    model = _tiny_model(cfg)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args: (model, cfg, _SyntheticTokenizer()),
    )
    rc = cli.main([
        "eval", "ppl", "--lengths", "8,16",
        "--kv-policy", "full,window,sink-window", "--window", "2", "--sinks", "1",
        "--json",
    ])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert len(doc["rows"]) == 6
    assert {row["policy"] for row in doc["rows"]} == {"full", "window", "sink-window"}
    for row in doc["rows"]:
        assert math.isfinite(row["ppl"])
        assert row["ppl"] > 0


def test_simulator_eviction_examples_are_explicit():
    from sim import kv_eviction as sim

    positions = list(range(6))
    assert sim.apply_window(positions, 2) == [4, 5]
    assert sim.apply_sink_window(positions, 2, 1) == [0, 4, 5]
    assert sim.block_indexes([0, 1, 4, 5], 2) == [0, 2]
    assert sim.heavy_hitter_scores([0.1, 0.9, 0.5], 2) == [1, 2]


def test_measured_record_commands_request_json():
    records = tomllib.loads((ROOT / "bench" / "records.toml").read_text(encoding="utf-8"))["record"]
    by_id = {record["id"]: record for record in records}
    for rid in (
        "ch15-passkey-smollm2-135m-cpu",
        "ch15-ppl-vs-length-smollm2-135m-cpu",
        "ch15-kv-bytes-policy-smollm2-135m-cpu",
        "ch15-passkey-policy-smollm2-135m-cpu",
    ):
        assert "--json" in by_id[rid]["command"], rid


def _common_thread_fakes(monkeypatch):
    calls = []

    def fake_pinned_threads(threads):
        calls.append(("pinned_threads", threads))
        return nullcontext()

    def fake_thread_metadata(threads):
        calls.append(("thread_metadata", threads))
        return {"requested_threads": threads, "torch_threads": threads}

    monkeypatch.setattr(cli, "pinned_threads", fake_pinned_threads)
    monkeypatch.setattr(cli, "thread_metadata", fake_thread_metadata)
    return calls


@pytest.mark.parametrize(
    "argv",
    [
        ["eval", "passkey", "--lengths", "8"],
        ["eval", "ppl", "--lengths", "8"],
        ["generate", "--kv-policy", "full"],
    ],
)
def test_ch15_measurement_parsers_use_common_thread_option(argv):
    args = cli.build_parser().parse_args(argv)
    assert args.threads == 4
    args = cli.build_parser().parse_args([*argv, "--threads", "2"])
    assert args.threads == 2


def test_ch15_measured_record_commands_use_common_thread_option():
    records = tomllib.loads((ROOT / "bench" / "records.toml").read_text(encoding="utf-8"))["record"]
    by_id = {record["id"]: record for record in records}
    for rid in (
        "ch15-passkey-smollm2-135m-cpu",
        "ch15-ppl-vs-length-smollm2-135m-cpu",
        "ch15-kv-bytes-policy-smollm2-135m-cpu",
        "ch15-passkey-policy-smollm2-135m-cpu",
    ):
        assert "--threads 4" in by_id[rid]["command"], rid


def test_ch15_passkey_uses_common_thread_handling(monkeypatch, capsys):
    cfg = _cfg(layers=1)
    model = _tiny_model(cfg)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args: (model, cfg, _SyntheticTokenizer()),
    )
    monkeypatch.setattr(
        cli, "_synthetic_ids",
        lambda _tokenizer, _length, case=0, **_kwargs: ([1, 2, 3, 4], 7351 + case),
    )
    monkeypatch.setattr(cli, "_make_policy_cache", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        "mie.generate.generate",
        lambda *args, **kwargs: SimpleNamespace(new_ids=[7351]),
    )
    calls = _common_thread_fakes(monkeypatch)

    rc = cli.main(["eval", "passkey", "--lengths", "4", "--cases", "1", "--json"])

    assert rc == 0
    doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert calls == [("pinned_threads", 4), ("thread_metadata", 4)]
    assert doc["threads"] == 4
    assert doc["meta"] == {"requested_threads": 4, "torch_threads": 4}


def test_ch15_ppl_uses_common_thread_handling(monkeypatch, capsys):
    cfg = _cfg(layers=1)
    model = _tiny_model(cfg)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args: (model, cfg, _SyntheticTokenizer()),
    )
    monkeypatch.setattr(
        cli, "_synthetic_ids",
        lambda _tokenizer, _length, case=0, **_kwargs: ([1, 2, 3, 4], 2),
    )
    calls = _common_thread_fakes(monkeypatch)

    rc = cli.main([
        "eval", "ppl", "--lengths", "4", "--kv-policy", "full", "--json",
    ])

    assert rc == 0
    doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert calls == [("pinned_threads", 4), ("thread_metadata", 4)]
    assert doc["threads"] == 4
    assert doc["meta"] == {"requested_threads": 4, "torch_threads": 4}
    assert len(doc["rows"]) == 1


def test_ch15_generate_policy_uses_common_thread_handling(monkeypatch, capsys):
    cfg = _cfg(layers=1)
    model = _tiny_model(cfg)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args: (model, cfg, _SyntheticTokenizer()),
    )
    calls = _common_thread_fakes(monkeypatch)

    rc = cli.main([
        "generate", "--kv-policy", "window", "--window", "2", "--sinks", "1",
        "--max-new-tokens", "1", "--prompt", "synthetic", "--json",
    ])

    assert rc == 0
    doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert calls == [("pinned_threads", 4), ("thread_metadata", 4)]
    assert doc["threads"] == 4
    assert doc["meta"] == {"requested_threads": 4, "torch_threads": 4}


def _decision7_records():
    records = tomllib.loads((ROOT / "bench" / "records.toml").read_text(encoding="utf-8"))["record"]
    return {record["id"]: record for record in records}


def _assert_decision7_table(tmp_path, output_name, record_id, stdout_doc):
    table = json.loads((tmp_path / output_name).read_text(encoding="utf-8"))
    record = _decision7_records()[record_id]
    assert set(table) == {"columns", "rows"}
    assert [column["name"] for column in table["columns"]] == record["columns"]
    assert table["rows"] == [
        [row[column] for column in record["columns"]] for row in stdout_doc["rows"]
    ]


def test_decision7_all_ch15_records_request_table_output():
    expected = {
        "ch15-rope-wavelength-smollm2-135m-model": "rope_wavelength.json",
        "ch15-passkey-smollm2-135m-cpu": "passkey.json",
        "ch15-ppl-vs-length-smollm2-135m-cpu": "ppl_vs_length.json",
        "ch15-kv-bytes-policy-smollm2-135m-cpu": "kv_bytes_policy.json",
        "ch15-passkey-policy-smollm2-135m-cpu": "passkey_policy.json",
    }
    records = _decision7_records()
    for record_id, output_name in expected.items():
        argv = shlex.split(records[record_id]["command"])
        assert "--table-out" in argv, record_id
        assert argv[argv.index("--table-out") + 1] == output_name, record_id


def test_decision7_ch15_notes_remove_missing_evidence_pointers():
    records = _decision7_records()
    for record_id in (
        "ch15-rope-wavelength-smollm2-135m-model",
        "ch15-passkey-smollm2-135m-cpu",
        "ch15-ppl-vs-length-smollm2-135m-cpu",
        "ch15-kv-bytes-policy-smollm2-135m-cpu",
        "ch15-passkey-policy-smollm2-135m-cpu",
    ):
        note = records[record_id]["note"]
        assert "kb-F154-fix1" not in note, record_id
        assert "~/" not in note, record_id


def test_decision7_passkey_tape_has_record_measurement_conditions():
    tape = (ROOT / "recordings" / "ch15-longctx-passkey.tape").read_text(encoding="utf-8")
    command = next(line for line in tape.splitlines() if "mie eval passkey" in line)
    for condition in ("--kv-policy full", "--cases 2", "--original-context 32"):
        assert condition in command


def test_decision7_passkey_table_out_preserves_json_rows(monkeypatch, tmp_path, capsys):
    cfg = _cfg(layers=1)
    model = _tiny_model(cfg)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args: (model, cfg, _SyntheticTokenizer()),
    )
    monkeypatch.setattr(
        cli, "_synthetic_ids",
        lambda _tokenizer, _length, case=0, **_kwargs: ([1, 2, 3, 4], 7351 + case),
    )
    monkeypatch.setattr(cli, "_make_policy_cache", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        "mie.generate.generate",
        lambda *args, **kwargs: SimpleNamespace(new_ids=[7351]),
    )
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    rc = cli.main([
        "eval", "passkey", "--lengths", "4", "--cases", "1", "--json",
        "--table-out", "passkey.json",
    ])

    assert rc == 0
    stdout_doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    _assert_decision7_table(
        tmp_path, "passkey.json", "ch15-passkey-smollm2-135m-cpu", stdout_doc,
    )


def test_decision7_ppl_table_out_preserves_json_rows(monkeypatch, tmp_path, capsys):
    cfg = _cfg(layers=1)
    model = _tiny_model(cfg)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args: (model, cfg, _SyntheticTokenizer()),
    )
    monkeypatch.setattr(
        cli, "_synthetic_ids",
        lambda _tokenizer, _length, case=0, **_kwargs: ([1, 2, 3, 4], 2),
    )
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    rc = cli.main([
        "eval", "ppl", "--lengths", "4", "--kv-policy", "full", "--json",
        "--table-out", "ppl_vs_length.json",
    ])

    assert rc == 0
    stdout_doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    _assert_decision7_table(
        tmp_path, "ppl_vs_length.json", "ch15-ppl-vs-length-smollm2-135m-cpu", stdout_doc,
    )


def test_decision7_generate_policy_table_out_preserves_json_rows(
    monkeypatch, tmp_path, capsys,
):
    cfg = _cfg(layers=1)
    model = _tiny_model(cfg)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args: (model, cfg, _SyntheticTokenizer()),
    )
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    rc = cli.main([
        "generate", "--kv-policy", "full", "--max-new-tokens", "1",
        "--prompt", "synthetic", "--json", "--table-out", "kv_bytes_policy.json",
    ])

    assert rc == 0
    stdout_doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    _assert_decision7_table(
        tmp_path, "kv_bytes_policy.json", "ch15-kv-bytes-policy-smollm2-135m-cpu", stdout_doc,
    )


def test_decision7_rope_table_out_preserves_json_rows(monkeypatch, tmp_path, capsys):
    from bench import run_ch15_longctx as runner

    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = runner.main(["rope", "--json", "--table-out", "rope_wavelength.json"])

    assert rc == 0
    stdout_doc = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    table = json.loads((tmp_path / "rope_wavelength.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in table["columns"]] == ["dimension", "wavelength"]
    assert table["rows"] == [
        [row["dimension"], row["wavelength"]] for row in stdout_doc["rows"]
    ]
