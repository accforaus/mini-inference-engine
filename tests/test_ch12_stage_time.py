"""ch12 single-request stage-time table and CLI contract tests."""

from contextlib import nullcontext
import hashlib
import json
import math

import pytest


COLUMNS = ["combo", "prefill", "decode", "sched", "other", "total"]


def _tiny_model():
    import torch
    from mie.config import ModelConfig
    from mie.model.transformer import Transformer

    cfg = ModelConfig(
        vocab_size=16, hidden_size=4, intermediate_size=8, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=2,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=64, qk_norm=False, attention_bias=False,
    )
    generator = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float32) * 0.2

    embed = rand(cfg.vocab_size, cfg.hidden_size)
    weights = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": embed,
        "model.layers.0.input_layernorm.weight": torch.ones(cfg.hidden_size),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(cfg.hidden_size),
        "model.layers.0.self_attn.q_proj.weight": rand(4, 4),
        "model.layers.0.self_attn.k_proj.weight": rand(2, 4),
        "model.layers.0.self_attn.v_proj.weight": rand(2, 4),
        "model.layers.0.self_attn.o_proj.weight": rand(4, 4),
        "model.layers.0.mlp.gate_proj.weight": rand(8, 4),
        "model.layers.0.mlp.up_proj.weight": rand(8, 4),
        "model.layers.0.mlp.down_proj.weight": rand(4, 8),
    }
    return Transformer(cfg, weights).eval()


def _sample(combo, prefill, decode, sched, other, total=None):
    if total is None:
        total = math.fsum((prefill, decode, sched, other))
    return {
        "combo": combo,
        "prefill": prefill,
        "decode": decode,
        "sched": sched,
        "other": other,
        "total": total,
    }


def test_stage_time_table_has_fixed_columns_and_four_stage_sum():
    from bench.run_ch12_stage_time import build_stage_time_table

    measurements = {
        "nocache": [
            _sample("nocache", 8, 4, 2, 6, 20),
            _sample("nocache", 10, 4, 2, 6, 22),
        ],
        "nocache+kv": [
            _sample("nocache+kv", 4, 2, 2, 6, 14),
            _sample("nocache+kv", 6, 2, 2, 6, 16),
        ],
    }
    table = build_stage_time_table(measurements)

    assert [column["name"] for column in table["columns"]] == COLUMNS
    assert [row[0] for row in table["rows"]] == ["nocache", "nocache+kv"]
    assert table["meta"]["batch_size"] == 1
    assert len(table["meta"]["measurements"]["nocache"]) == 2
    for row in table["rows"]:
        assert math.fsum(row[1:5]) == pytest.approx(row[5], abs=1e-12)
        assert all(value >= 0 for value in row[1:])


def test_stage_time_row_rejects_an_inconsistent_total():
    from bench.run_ch12_stage_time import stage_time_row

    with pytest.raises(ValueError):
        stage_time_row("nocache", 8, 4, 2, 6, total=21)


def test_special_generation_records_non_compute_time_as_sched(monkeypatch):
    from bench import run_ch12_stage_time
    from mie.engine import paged_serve

    class FakeClock:
        def __init__(self):
            self.value = 0.0

        def __call__(self):
            return self.value

        def advance(self, seconds):
            self.value += seconds

    clock = FakeClock()

    def prefill(*args, **kwargs):
        clock.advance(2.0)

    def decode(*args, **kwargs):
        clock.advance(3.0)

    monkeypatch.setattr(paged_serve, "_prefill_step", prefill)
    monkeypatch.setattr(paged_serve, "_decode_step", decode)

    class FakeEngine:
        def step(self, requests):
            return {}

        def step_logits(self, requests):
            return {}

        def _generate_paged_special(self, prompt_ids, output_len, emit):
            clock.advance(4.0)
            paged_serve._prefill_step()
            paged_serve._decode_step()
            clock.advance(1.0)
            return [1]

    engine = FakeEngine()
    with run_ch12_stage_time._timed_engine(engine, clock) as records:
        engine._generate_paged_special([1], 1, lambda token: None)

    assert records == {"prefill": 2.0, "decode": 3.0, "sched": 5.0, "other": 0.0}


def test_stage_time_cli_rejects_invalid_repeats_before_model_loading(monkeypatch):
    from bench import run_ch12_stage_time
    from mie import cli

    loaded = []
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", lambda *args: loaded.append(args))
    with pytest.raises(SystemExit) as exc_info:
        run_ch12_stage_time.main(["--repeats", "0"])
    assert exc_info.value.code == 2
    assert loaded == []


def test_stage_time_cli_uses_common_threads_and_dependency_injection(monkeypatch, capsys):
    from bench import run_ch12_stage_time
    from mie import cli

    row = _sample("nocache", 8, 4, 2, 6, 20)
    table = {
        "columns": [{"name": name} for name in COLUMNS],
        "rows": [[row[name] for name in COLUMNS]],
        "meta": {"batch_size": 1, "measurements": {"nocache": [row]}},
    }
    monkeypatch.setattr(run_ch12_stage_time, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(
        run_ch12_stage_time, "thread_metadata", lambda threads: {"requested_threads": threads}
    )
    monkeypatch.setattr(run_ch12_stage_time, "run_stage_time", lambda *args, **kwargs: table)

    class FakeTokenizer:
        def encode(self, text):
            return [1, 2, 3]

    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer", lambda *args: (object(), object(), FakeTokenizer())
    )

    assert run_ch12_stage_time.main(["--threads", "2", "--repeats", "1"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["rows"] == [["nocache", 8, 4, 2, 6, 20]]
    assert output["meta"]["threads"] == {"requested_threads": 2}


def test_special_path_charges_prepare_and_policy_to_sched(monkeypatch):
    from bench.run_ch12_stage_time import _measure_engine
    from mie.engine import paged_serve
    from mie.engine.scheduler import ChunkedPrefillPolicy

    class Clock:
        def __init__(self):
            self.now = 0.0

        def __call__(self):
            return self.now

        def advance(self, seconds):
            self.now += seconds

    clock = Clock()

    def prepare(*args):
        clock.advance(2.0)

    def schedule(self, jobs):
        clock.advance(3.0)
        return []

    def prefill(*args):
        clock.advance(5.0)

    def decode(*args):
        clock.advance(7.0)

    monkeypatch.setattr(paged_serve, "_prepare", prepare)
    monkeypatch.setattr(ChunkedPrefillPolicy, "schedule", schedule)
    monkeypatch.setattr(paged_serve, "_prefill_step", prefill)
    monkeypatch.setattr(paged_serve, "_decode_step", decode)

    class SpecialEngine:
        def generate(self, prompt_ids, output_len, *, on_token=None):
            paged_serve._prepare(None, None, None, None)
            ChunkedPrefillPolicy(10).schedule([])
            paged_serve._prefill_step(None, None, 1, 0.0)
            on_token(1)
            paged_serve._decode_step(None, None, 0.0)
            on_token(2)
            return [1, 2]

    row = _measure_engine(SpecialEngine(), "prefix+chunked", clock, [1, 2], 2)

    assert row == {
        "combo": "prefix+chunked",
        "prefill": 5.0,
        "decode": 7.0,
        "sched": 5.0,
        "other": 0.0,
        "total": 17.0,
    }


def test_nested_special_sched_timers_count_each_interval_once(monkeypatch):
    from bench.run_ch12_stage_time import _timed_engine
    from mie.engine import paged_serve
    from mie.engine.scheduler import ChunkedPrefillPolicy

    class Clock:
        def __init__(self):
            self.now = 0.0

        def __call__(self):
            return self.now

        def advance(self, seconds):
            self.now += seconds

    clock = Clock()

    def schedule(self, jobs):
        clock.advance(3.0)
        return []

    def prepare(*args):
        ChunkedPrefillPolicy(10).schedule([])
        clock.advance(2.0)

    monkeypatch.setattr(ChunkedPrefillPolicy, "schedule", schedule)
    monkeypatch.setattr(paged_serve, "_prepare", prepare)

    class Engine:
        def _generate_paged_special(self, prompt_ids, output_len, emit):
            paged_serve._prepare()
            return [1]

    engine = Engine()
    with _timed_engine(engine, clock) as records:
        engine._generate_paged_special([1], 1, lambda token: None)

    assert records == {"prefill": 0.0, "decode": 0.0, "sched": 5.0, "other": 0.0}


@pytest.mark.parametrize("combo", ["paged", "prefix", "chunked"])
def test_block_storage_and_allocation_are_charged_to_sched(monkeypatch, combo):
    from bench.run_ch12_stage_time import _measure_engine
    from mie.engine import paged_serve
    from mie.kv import paged_cache as offline_paged_cache
    from mie.kv.block_allocator import BlockAllocator

    class Clock:
        def __init__(self):
            self.now = 0.0

        def __call__(self):
            return self.now

        def advance(self, seconds):
            self.now += seconds

    clock = Clock()
    allocator = BlockAllocator(1, 1)

    def storage_init(*args, **kwargs):
        clock.advance(2.0)

    def allocate(self):
        clock.advance(3.0)
        return 0

    monkeypatch.setattr(paged_serve.PagedKVCache, "__init__", storage_init)
    monkeypatch.setattr(offline_paged_cache.PagedKVCache, "__init__", storage_init)
    monkeypatch.setattr(BlockAllocator, "allocate", allocate)

    storage_cls = (
        offline_paged_cache.PagedKVCache if combo == "paged"
        else paged_serve.PagedKVCache
    )

    def operations():
        storage_cls()
        allocator.allocate()
        clock.advance(5.0)

    def prefill(*args, **kwargs):
        operations()

    monkeypatch.setattr(paged_serve, "_prefill_step", prefill)

    class FakeEngine:
        def step(self, requests):
            return self.step_logits(requests)

        def step_logits(self, requests):
            if combo == "paged":
                operations()
            return {}

        def _generate_paged_special(self, prompt_ids, output_len, emit):
            paged_serve._prefill_step()
            return [1]

        def generate(self, prompt_ids, output_len, *, on_token=None):
            if combo == "paged":
                self.step([])
            else:
                self._generate_paged_special(prompt_ids, output_len, lambda token: None)
            if on_token is not None:
                on_token(1)
            return [1]

    row = _measure_engine(FakeEngine(), combo, clock, [1], 1, device="cpu")

    assert row == {
        "combo": combo,
        "prefill": 5.0,
        "decode": 0.0,
        "sched": 5.0,
        "other": 0.0,
        "total": 10.0,
    }


def test_stage_time_record_stamps_input_identity_hash_and_raw_samples(
    monkeypatch, tmp_path,
):
    from bench import run_ch12_stage_time as runner
    from mie import cli

    row = _sample("nocache", 8, 4, 2, 6, 20)
    table = {
        "columns": [{"name": name} for name in COLUMNS],
        "rows": [[row[name] for name in COLUMNS]],
        "meta": {"batch_size": 1, "measurements": {"nocache": [row]}},
    }
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {})
    monkeypatch.setattr(runner, "run_stage_time", lambda *args, **kwargs: table)
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args: (object(), object(), type("Tokenizer", (), {
            "encode": lambda self, text: [1],
        })()),
    )

    assert runner.main([
        "--threads", "4", "--trials", "1", "--table-out", "ch12_stage_time.json",
    ]) == 0
    table_path = tmp_path / "ch12_stage_time.json"
    sidecar = json.loads((tmp_path / "ch12_stage_time.json.meta.json").read_text(
        encoding="utf-8"
    ))
    assert sidecar["inputs"] == "ch12-stage-time-smollm2-135m-cpu"
    assert sidecar["command"] == (
        "python bench/run_ch12_stage_time.py --threads 4 --trials 1 "
        "--table-out ch12_stage_time.json"
    )
    assert sidecar["sha256"] == hashlib.sha256(table_path.read_bytes()).hexdigest()
    assert sidecar["measurements"]["nocache"] == [row]


def test_token_selection_is_charged_to_other_for_generic_and_special_paths(monkeypatch):
    import torch
    from types import SimpleNamespace
    from bench import run_ch12_stage_time
    from mie.engine import paged_serve

    class Clock:
        def __init__(self):
            self.now = 0.0

        def __call__(self):
            return self.now

        def advance(self, seconds):
            self.now += seconds

    real_argmax = torch.argmax

    def run_generic():
        clock = Clock()

        def slow_argmax(*args, **kwargs):
            clock.advance(1.0)
            return real_argmax(*args, **kwargs)

        monkeypatch.setattr(torch, "argmax", slow_argmax)

        class GenericEngine:
            def step(self, requests):
                self.step_logits(requests)
                torch.argmax(torch.tensor([0.0, 1.0]))
                return {}

            def step_logits(self, requests):
                clock.advance(2.0)
                return {}

        engine = GenericEngine()
        with run_ch12_stage_time._timed_engine(engine, clock) as records:
            engine.step([SimpleNamespace(generated=[])])
        return records

    assert run_generic() == {
        "prefill": 2.0, "decode": 0.0, "sched": 0.0, "other": 1.0,
    }

    clock = Clock()

    def slow_argmax(*args, **kwargs):
        clock.advance(1.0)
        return real_argmax(*args, **kwargs)

    monkeypatch.setattr(torch, "argmax", slow_argmax)

    def prefill(*args, **kwargs):
        clock.advance(2.0)
        torch.argmax(torch.tensor([0.0, 1.0]))

    def decode(*args, **kwargs):
        clock.advance(3.0)
        torch.argmax(torch.tensor([0.0, 1.0]))

    monkeypatch.setattr(paged_serve, "_prefill_step", prefill)
    monkeypatch.setattr(paged_serve, "_decode_step", decode)

    class SpecialEngine:
        def _generate_paged_special(self, prompt_ids, output_len, emit):
            clock.advance(0.5)
            paged_serve._prefill_step()
            paged_serve._decode_step()
            clock.advance(0.5)
            return [1]

    engine = SpecialEngine()
    with run_ch12_stage_time._timed_engine(engine, clock) as records:
        engine._generate_paged_special([1], 1, lambda token: None)

    assert records == {
        "prefill": 2.0, "decode": 3.0, "sched": 1.0, "other": 2.0,
    }


def test_stage_time_warms_up_each_combination_and_rotates_round_order():
    from bench import run_ch12_stage_time as runner

    design = [combo for _step, _flags, combo in runner.cumulative_configs()]
    calls = []
    values = {
        combo: (10.0 + index, 2.0, 1.0, 1.0)
        for index, combo in enumerate(design)
    }

    def fake_measure(_model, _flags, _prompt_ids, _output_len, *, combo, **_kwargs):
        calls.append(combo)
        if len(calls) <= len(design):
            prefill = 999.0
        else:
            prefill = values[combo][0]
        _prefill, decode, sched, other = values[combo] if len(calls) > len(design) else (
            999.0, 999.0, 999.0, 999.0,
        )
        return _sample(combo, prefill, decode, sched, other)

    table = runner.run_stage_time(
        object(), [1, 2, 3], 4, repeats=3, measure_fn=fake_measure,
    )

    expected_orders = [
        design[index % len(design):] + design[:index % len(design)]
        for index in range(3)
    ]
    assert calls[:len(design)] == design
    assert table["meta"]["warmup"] == design
    assert table["meta"]["round_order"] == expected_orders
    assert len(calls) == len(design) + 3 * len(design)
    for index in range(3):
        start = len(design) + index * len(design)
        assert calls[start:start + len(design)] == expected_orders[index]
    assert [row[0] for row in table["rows"]] == design
    for row in table["rows"]:
        combo = row[0]
        assert row[1] == values[combo][0]
        assert row[2] == 2.0
        assert row[3] == 1.0
        assert row[4] == 1.0
        assert row[5] == values[combo][0] + 4.0
    for combo in design:
        samples = table["meta"]["measurements"][combo]
        assert len(samples) == 3
        assert all(sample["prefill"] != 999.0 for sample in samples)


def test_stage_time_runs_all_combinations_with_real_engine_and_tiny_model():
    import torch
    from bench import run_ch12_stage_time as runner
    from mie.engine.engine import Engine, EngineConfig

    torch.set_num_threads(1)
    design = [combo for _step, _flags, combo in runner.cumulative_configs()]
    table = runner.run_stage_time(
        _tiny_model(), [1, 2, 3], 2, repeats=1,
        engine_cls=Engine, config_factory=EngineConfig,
        config_kwargs={"token_budget": 2, "block_size": 2, "num_blocks": 32},
    )

    assert len(design) == 7
    assert [row[0] for row in table["rows"]] == design
    assert table["meta"]["warmup"] == design
    assert all(
        len(table["meta"]["measurements"][combo]) == 1
        for combo in design
    )
