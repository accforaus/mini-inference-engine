"""ch12 ablation calculation, CLI, and committed-trace contract tests."""

import json
from pathlib import Path

import pytest

from bench.workload import load_trace, trace_from_header, trace_to_text
from mie import cli


ROOT = Path(__file__).resolve().parents[1]
STEPS = ("nocache", "kv", "static", "continuous", "paged", "prefix", "chunked")


def _row(throughput, ttft, tpot):
    return {
        "throughput_req_s": throughput,
        "ttft_p50_s": ttft,
        "ttft_p95_s": ttft + 1,
        "tpot_p50_s": tpot,
        "tpot_p95_s": tpot + 1,
    }


def test_cumulative_contributions_use_step_order_and_improvement_sign():
    from bench.run_ch12_ablation import cumulative_contributions

    steps = ("nocache", "kv", "static", "continuous")
    measurements = {
        "nocache": _row(10, 8, 4),
        "kv": _row(14, 6, 3),
        "static": _row(21, 3, 1),
        "continuous": _row(30, 2, 0.5),
    }

    throughput = cumulative_contributions(measurements, steps, "throughput_req_s")
    ttft = cumulative_contributions(
        measurements, steps, "ttft_p50_s", higher_is_better=False
    )
    tpot = cumulative_contributions(
        measurements, steps, "tpot_p50_s", higher_is_better=False
    )

    assert throughput == {
        "nocache": 0.0, "kv": 4, "static": 7, "continuous": 9,
    }
    assert ttft == {"nocache": 0.0, "kv": 2, "static": 3, "continuous": 1}
    assert tpot == {"nocache": 0.0, "kv": 1, "static": 2, "continuous": 0.5}


def test_removal_contributions_use_before_after_pairs_and_reverse_design():
    from bench.run_ch12_ablation import removal_contributions

    steps = STEPS
    before = {
        "nocache": _row(10, 8, 4),
        "continuous": _row(30, 4, 3),
        "prefix": _row(28, 5, 3),
        "chunked": _row(25, 6, 4),
    }
    after = {
        "nocache": _row(10, 8, 4),
        "continuous": _row(18, 8, 5),
        "prefix": _row(24, 7, 4),
        "chunked": _row(20, 8, 5),
    }

    throughput = removal_contributions(before, after, steps, "throughput_req_s")
    ttft = removal_contributions(
        before, after, steps, "ttft_p50_s", higher_is_better=False
    )

    assert throughput == {
        "nocache": 0.0,
        "kv": None,
        "static": None,
        "continuous": 12,
        "paged": None,
        "prefix": 4,
        "chunked": 5,
    }
    assert ttft == {
        "nocache": 0.0,
        "kv": None,
        "static": None,
        "continuous": 4,
        "paged": None,
        "prefix": 2,
        "chunked": 2,
    }
    assert list(throughput) == list(steps)


def test_ablation_table_contains_both_contribution_families():
    from bench.run_ch12_ablation import build_ablation_table

    steps = STEPS
    cumulative = {
        step: _row(10 + index, 8 - index, 4 - index)
        for index, step in enumerate(steps)
    }
    before = dict(cumulative)
    after = {
        step: _row(9 + index, 9 - index, 5 - index)
        for index, step in enumerate(steps)
    }

    table = build_ablation_table(cumulative, before, after, steps)

    assert [row[0] for row in table["rows"]] == list(steps)
    assert [row[1] for row in table["rows"]] == [
        "nocache",
        "nocache+kv",
        "nocache+kv+static",
        "nocache+kv+static+continuous",
        "nocache+kv+static+continuous+paged",
        "nocache+kv+static+continuous+paged+prefix",
        "nocache+kv+static+continuous+paged+prefix+chunked",
    ]
    names = [column["name"] for column in table["columns"]]
    assert "cumulative_throughput_req_s_contribution" in names
    assert "removal_throughput_req_s_contribution" in names
    assert "cumulative_ttft_p50_s_contribution" in names
    assert "removal_ttft_p50_s_contribution" in names
    kv_row = table["rows"][1]
    assert kv_row[names.index("cumulative_throughput_req_s_contribution")] == 1
    assert kv_row[names.index("removal_throughput_req_s_contribution")] is None
    assert kv_row[names.index("cumulative_ttft_p50_s_contribution")] == 1
    assert kv_row[names.index("removal_ttft_p50_s_contribution")] is None
    continuous_row = table["rows"][3]
    assert continuous_row[names.index("removal_throughput_req_s_contribution")] == 1
    assert continuous_row[names.index("removal_ttft_p50_s_contribution")] == 1


def test_ablation_table_adds_without_rows_with_null_contributions():
    from bench.run_ch12_ablation import build_ablation_table

    steps = STEPS
    cumulative = {
        step: _row(10 + index, 8 - index, 4 - index)
        for index, step in enumerate(steps)
    }
    before = dict(cumulative)
    after = {
        step: _row(9 + index, 9 - index, 5 - index)
        for index, step in enumerate(steps)
    }
    extras = [
        (
            "without_continuous",
            "nocache+kv+static+paged+prefix+chunked",
            {**_row(77, 7, 3), "max_concurrency": 8, "prefix_hit_rate": 0.5,
             "prefill_chunks": 4},
        ),
        (
            "without_prefix",
            "nocache+kv+static+continuous+paged+chunked",
            {**_row(88, 6, 2), "max_concurrency": 8, "prefix_hit_rate": 0.0,
             "prefill_chunks": 4},
        ),
    ]

    table = build_ablation_table(
        cumulative, before, after, steps, extras=extras,
    )
    names = [column["name"] for column in table["columns"]]
    assert [row[0] for row in table["rows"]] == [
        *steps, "without_continuous", "without_prefix",
    ]
    assert [row[1] for row in table["rows"]][-2:] == [
        "nocache+kv+static+paged+prefix+chunked",
        "nocache+kv+static+continuous+paged+chunked",
    ]
    contribution_columns = [
        index for index, name in enumerate(names)
        if "_contribution" in name
    ]
    for row in table["rows"][-2:]:
        assert row[names.index("throughput_req_s")] in (77, 88)
        assert all(row[index] is None for index in contribution_columns)
    assert table["rows"][-2][names.index("max_concurrency")] == 8
    # prefix, without_prefix, chunked and paged are all present in one table.
    combos = [row[1] for row in table["rows"]]
    assert "nocache+kv+static+continuous+paged" in combos
    assert "nocache+kv+static+continuous+paged+prefix" in combos
    assert "nocache+kv+static+continuous+paged+chunked" in combos
    assert "nocache+kv+static+continuous+paged+prefix+chunked" in combos


def test_cumulative_configs_keep_each_flag_axis():
    from bench.run_ch12_ablation import cumulative_configs

    configs = cumulative_configs()

    assert [step for step, _flags, _combo in configs] == list(STEPS)
    assert configs[1][1] == {
        "kv_cache": True,
        "static": False,
        "continuous": False,
        "paged": False,
        "prefix_cache": False,
        "chunked_prefill": False,
    }
    assert configs[2][1]["static"] is True
    assert configs[2][1]["continuous"] is False
    assert configs[3][1]["static"] is True
    assert configs[3][1]["continuous"] is True
    assert configs[4][1]["paged"] is True
    assert configs[5][1]["prefix_cache"] is True
    assert configs[5][1]["chunked_prefill"] is False
    assert configs[6][1]["chunked_prefill"] is True


def test_removal_pairs_remove_only_single_flags_from_final_config():
    from bench.run_ch12_ablation import removal_pairs

    pairs = removal_pairs()

    assert [removed for removed, _before, _after in pairs] == [
        "chunked", "prefix", "continuous",
    ]
    final = "nocache+kv+static+continuous+paged+prefix+chunked"
    assert [before[2] for _removed, before, _after in pairs] == [final] * 3
    assert [after[2] for _removed, _before, after in pairs] == [
        "nocache+kv+static+continuous+paged+prefix",
        "nocache+kv+static+continuous+paged+chunked",
        "nocache+kv+static+paged+prefix+chunked",
    ]
    for removed, before, after in pairs:
        assert removed in before[2].split("+")
        assert removed not in after[2].split("+")
    continuous_after = pairs[2][2][1]
    assert continuous_after["continuous"] is False
    assert continuous_after["static"] is True
    assert continuous_after["paged"] is True
    assert continuous_after["prefix_cache"] is True
    assert continuous_after["chunked_prefill"] is True
    chunked_after = pairs[0][2]
    assert chunked_after[2] == "nocache+kv+static+continuous+paged+prefix"


def test_extra_rows_keep_other_flags_when_removing_one():
    from bench.run_ch12_ablation import _extra_rows

    rows = dict(_extra_rows(STEPS))
    assert set(rows) == {"without_continuous", "without_prefix"}

    _label, without_continuous, combo = rows["without_continuous"]
    assert combo == "nocache+kv+static+paged+prefix+chunked"
    assert without_continuous == {
        "kv_cache": True,
        "static": True,
        "continuous": False,
        "paged": True,
        "prefix_cache": True,
        "chunked_prefill": True,
    }

    _label, without_prefix, combo = rows["without_prefix"]
    assert combo == "nocache+kv+static+continuous+paged+chunked"
    assert without_prefix == {
        "kv_cache": True,
        "static": True,
        "continuous": True,
        "paged": True,
        "prefix_cache": False,
        "chunked_prefill": True,
    }


def test_ablation_parser_accepts_the_design_step_axis():
    args = cli.build_parser().parse_args([
        "bench", "ablation", "--trace", "bench/traces/ch08.jsonl",
        "--steps", ",".join(STEPS),
    ])

    assert args.bench_command == "ablation"
    assert args.steps == ",".join(STEPS)


def test_ablation_cli_omitted_options_pass_interpretation_with_script_defaults():
    from bench.run_ch12_ablation import STEP_NAMES, parse_steps

    args = cli.build_parser().parse_args([
        "bench", "ablation", "--trace", "bench/traces/ch12-chat.jsonl",
    ])

    assert parse_steps(args.steps) == STEP_NAMES
    assert "static" in args.steps.split(",")
    assert args.token_budget == 128


def test_ablation_cli_rejects_bad_steps_before_loading_trace(capsys):
    with pytest.raises(SystemExit) as exc_info:
        cli.main([
            "bench", "ablation", "--trace", "does-not-exist.jsonl",
            "--steps", "nocache,bogus",
        ])

    assert exc_info.value.code == 2
    assert "--steps" in capsys.readouterr().err


def test_ablation_cli_prints_cumulative_and_removal_contributions(monkeypatch, capsys):
    from contextlib import nullcontext

    from bench import run_ch12_ablation

    table = {
        "columns": [
            {"name": "step"},
            {"name": "cumulative_throughput_req_s_contribution"},
            {"name": "removal_throughput_req_s_contribution"},
        ],
        "rows": [["kv", 4.0, 3.0]],
        "meta": {},
    }
    monkeypatch.setattr(run_ch12_ablation, "run_ablation", lambda *args, **kwargs: table)
    monkeypatch.setattr(run_ch12_ablation, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(run_ch12_ablation, "thread_metadata", lambda threads: {})
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer", lambda *args: (object(), object(), None)
    )

    rc = cli.main([
        "bench", "ablation", "--trace", "bench/traces/ch12-chat.jsonl",
        "--steps", "nocache,kv", "--limit", "1",
    ])

    assert rc == 0
    output = json.loads(capsys.readouterr().out)
    assert output["rows"] == [["kv", 4.0, 3.0]]
    assert [column["name"] for column in output["columns"]] == [
        "step", "cumulative_throughput_req_s_contribution",
        "removal_throughput_req_s_contribution",
    ]


def test_ablation_script_rejects_bad_steps():
    from bench import run_ch12_ablation

    with pytest.raises(SystemExit) as exc_info:
        run_ch12_ablation.main([
            "--trace", "does-not-exist.jsonl", "--steps", "nocache,bogus",
        ])

    assert exc_info.value.code == 2


def test_committed_ch12_traces_and_generation_commands_are_reproducible():
    expected_seeds = {
        "ch12-chat.jsonl": 12012,
        "ch12-sharedprefix.jsonl": 12013,
        "ch12-longdoc.jsonl": 12014,
    }
    expected_commands = {
        "ch12-trace-chat": (
            "mie trace make --seed 12012 --n 32 --prompt-tokens 16 "
            "--output-len-min 16 --output-len-max 48 --out bench/traces/ch12-chat.jsonl"
        ),
        "ch12-trace-sharedprefix": (
            "mie trace make --seed 12013 --n 32 --prompt-tokens 64 "
            "--output-len-min 16 --output-len-max 48 "
            "--shared-prefix-ratio 0.75 --out bench/traces/ch12-sharedprefix.jsonl"
        ),
        "ch12-trace-longdoc": (
            "mie trace make --seed 12014 --n 32 --prompt-tokens 16 "
            "--output-len-min 16 --output-len-max 48 "
            "--long-prompt-ratio 0.25 --long-prompt-len 512 "
            "--out bench/traces/ch12-longdoc.jsonl"
        ),
    }
    for name, seed in expected_seeds.items():
        path = ROOT / "bench" / "traces" / name
        assert path.is_file(), name
        document = load_trace(path)
        assert document["header"]["seed"] == seed
        assert document["header"]["output_len_min"] == 16
        assert document["header"]["output_len_max"] == 48
        assert trace_to_text(trace_from_header(document["header"])) == path.read_text(
            encoding="utf-8"
        )

    import tomllib

    with open(ROOT / "bench" / "records.toml", "rb") as stream:
        commands = tomllib.load(stream).get("command", [])
    by_id = {row["id"]: row["command"] for row in commands}
    for command_id, command in expected_commands.items():
        assert by_id.get(command_id) == command, command_id
    for name in expected_seeds:
        assert any(
            command.endswith(f"--out bench/traces/{name}")
            for command in by_id.values()
        ), name
    assert any("run_ch12_ablation.py" in command for command in by_id.values())
    assert any("run_ch12_flags.py" in command for command in by_id.values())


def test_gpu_ablation_records_gpu_name_and_driver(monkeypatch, capsys):
    from contextlib import nullcontext

    import torch

    from bench import run_ch12_ablation

    table = {
        "columns": [{"name": "step"}],
        "rows": [["nocache"]],
        "meta": {},
    }
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(run_ch12_ablation, "run_ablation", lambda *args, **kwargs: table)
    monkeypatch.setattr(run_ch12_ablation, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(run_ch12_ablation, "thread_metadata", lambda threads: {})
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer", lambda *args: (object(), object(), None)
    )
    monkeypatch.setattr(
        run_ch12_ablation, "_gpu_metadata",
        lambda: {"gpu_name": "DUMMY-GPU", "driver_version": "DUMMY-DRIVER"},
        raising=False,
    )

    rc = run_ch12_ablation.main([
        "--trace", "bench/traces/ch12-chat.jsonl", "--steps", "nocache,kv",
        "--limit", "1", "--device", "cuda", "--dtype", "bf16",
    ])

    assert rc == 0
    output = json.loads(capsys.readouterr().out)
    assert output["meta"]["gpu"] == {
        "gpu_name": "DUMMY-GPU", "driver_version": "DUMMY-DRIVER",
    }


def test_trace_make_output_len_range_is_seeded_and_fixed_default_unchanged(tmp_path):
    ranged = tmp_path / "ranged.jsonl"
    assert cli.main([
        "trace", "make", "--seed", "12012", "--n", "32", "--prompt-tokens", "16",
        "--output-len-min", "16", "--output-len-max", "48", "--out", str(ranged),
    ]) == 0
    document = load_trace(ranged)
    assert document["header"]["output_len"] == 32
    assert document["header"]["output_len_min"] == 16
    assert document["header"]["output_len_max"] == 48
    lengths = [row["output_len"] for row in document["rows"]]
    assert all(16 <= length <= 48 for length in lengths)
    assert sum(lengths) == 32 * len(lengths)
    assert all(row["arrival"] == 0.0 for row in document["rows"])
    assert trace_to_text(trace_from_header(document["header"])) == ranged.read_text(
        encoding="utf-8"
    )

    fixed = tmp_path / "fixed.jsonl"
    assert cli.main([
        "trace", "make", "--seed", "12012", "--n", "32", "--prompt-tokens", "16",
        "--output-len", "32", "--out", str(fixed),
    ]) == 0
    fixed_document = load_trace(fixed)
    assert "output_len_min" not in fixed_document["header"]
    assert "output_len_max" not in fixed_document["header"]
    assert all(row["output_len"] == 32 for row in fixed_document["rows"])


def test_trace_make_output_len_range_rejects_partial_or_reversed_bounds(tmp_path):
    for extra in (
        ["--output-len-min", "16"],
        ["--output-len-max", "48"],
        ["--output-len-min", "48", "--output-len-max", "16"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli.main([
                "trace", "make", "--seed", "1", "--n", "2", *extra,
                "--out", str(tmp_path / "bad.jsonl"),
            ])
        assert exc_info.value.code == 2


def _trace_model():
    import torch

    from mie.config import ModelConfig
    from mie.model.transformer import Transformer

    cfg = ModelConfig(
        vocab_size=4096, hidden_size=4, intermediate_size=8, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=2,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=1024, qk_norm=False, attention_bias=False,
    )
    generator = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=generator) * 0.2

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


def _trace_requests(rows):
    from mie.engine.request import Request

    return [
        Request(
            int(row["id"]), float(row["arrival"]), list(row["prompt_ids"]),
            int(row["output_len"]),
        )
        for row in rows
    ]


@pytest.mark.parametrize("name", [
    "ch12-chat.jsonl", "ch12-sharedprefix.jsonl", "ch12-longdoc.jsonl",
])
def test_ch12_trace_static_and_continuous_batch_orders_differ(name, monkeypatch):
    from mie.engine import offline
    from mie.engine.scheduler import ContinuousScheduler, StaticScheduler

    rows = load_trace(ROOT / "bench" / "traces" / name)["rows"]
    model = _trace_model()
    original_step = offline._OfflineEngine.step
    orders = {}
    for scheduler_cls in (StaticScheduler, ContinuousScheduler):
        seen = []

        def tracked(self, requests, _seen=seen):
            _seen.append(tuple(request.id for request in requests))
            return original_step(self, requests)

        monkeypatch.setattr(offline._OfflineEngine, "step", tracked)
        scheduler = scheduler_cls(8, kv="contiguous", block_size=16)
        result = offline.replay_offline(
            model, _trace_requests(rows), scheduler, kv="contiguous",
            block_size=16, step_cost_ns=1_000_000,
        )
        assert len(result["requests"]) == len(rows)
        orders[scheduler_cls.__name__] = seen
    assert orders["StaticScheduler"] != orders["ContinuousScheduler"]


def test_longdoc_without_budget_mixes_prefill_and_decode_and_budget_caps_inputs(monkeypatch):
    from mie.engine import offline
    from mie.engine.scheduler import ContinuousScheduler

    rows = load_trace(ROOT / "bench" / "traces" / "ch12-longdoc.jsonl")["rows"]
    model = _trace_model()
    original_forward = offline._OfflineEngine._forward_segments
    input_tokens = []

    def tracked(self, segments):
        input_tokens.append(
            sum(len(tokens) for _request_id, tokens, _start, _cache in segments)
        )
        return original_forward(self, segments)

    monkeypatch.setattr(offline._OfflineEngine, "_forward_segments", tracked)

    def run(token_budget):
        input_tokens.clear()
        scheduler = ContinuousScheduler(8, kv="paged", block_size=16)
        result = offline.replay_offline(
            model, _trace_requests(rows), scheduler, kv="paged",
            block_size=16, token_budget=token_budget, step_cost_ns=1_000_000,
        )
        return result, list(input_tokens)

    unbudgeted, unbudgeted_tokens = run(None)
    assert any(
        timing["kind"] == "mixed" for timing in unbudgeted["step_timings"]
    )
    assert max(unbudgeted_tokens) > 128

    budgeted, budgeted_tokens = run(128)
    assert len(budgeted["requests"]) == len(rows)
    assert max(budgeted_tokens) <= 128


def test_measure_configuration_selects_batch_and_scheduler_for_each_step(monkeypatch):
    from bench import run_ch12_ablation as runner
    from mie.engine import offline

    calls = []

    def fake_replay(model, requests, scheduler, **kwargs):
        calls.append((scheduler, kwargs))
        return {
            "requests": [
                {"ttft": 1.0, "first_token": 1.0, "finish": 2.0, "tokens": 2}
                for _ in requests
            ],
            "summary": {
                "n": len(requests), "time_s": 2.0,
                "max_concurrency": scheduler.max_batch,
                "kv": kwargs["kv"],
                "prefix_hit_rate": 0.5 if kwargs.get("prefix_cache") else None,
                "prefill_chunks": 4 if kwargs.get("token_budget") is not None else None,
            },
        }

    monkeypatch.setattr(offline, "replay_offline", fake_replay)
    rows = [{"id": 0, "arrival": 0.0, "prompt_ids": [1, 2], "output_len": 2}]
    for _step, flags, _combo in runner.cumulative_configs():
        runner.measure_configuration(
            object(), object(), rows, flags, max_batch=4, token_budget=3,
            block_size=2, num_blocks=32,
        )

    assert [type(call[0]).__name__ for call in calls] == [
        "StaticScheduler", "StaticScheduler", "StaticScheduler",
        "ContinuousScheduler", "ContinuousScheduler",
        "ContinuousScheduler", "ContinuousScheduler",
    ]
    assert [call[0].max_batch for call in calls] == [1, 1, 4, 4, 4, 4, 4]
    assert [call[1]["kv"] for call in calls] == [
        "none", "contiguous", "contiguous", "contiguous", "paged", "paged", "paged",
    ]
    assert calls[5][1]["prefix_cache"] is True
    assert calls[5][1]["token_budget"] is None
    assert calls[6][1]["token_budget"] == 3

    final_flags = runner.cumulative_configs()[-1][1]
    without_continuous = dict(final_flags, continuous=False)
    runner.measure_configuration(
        object(), object(), rows, without_continuous, max_batch=4, token_budget=3,
        block_size=2, num_blocks=32,
    )
    assert type(calls[-1][0]).__name__ == "StaticScheduler"
    assert calls[-1][0].max_batch == 4
    assert calls[-1][1]["kv"] == "paged"
    assert calls[-1][1]["prefix_cache"] is True
    assert calls[-1][1]["token_budget"] == 3


def test_ablation_measures_each_unique_config_once_per_rotated_round(monkeypatch):
    from bench import run_ch12_ablation as runner

    steps = STEPS
    configs = runner.cumulative_configs(steps)
    cumulative_combos = {combo for _step, _flags, combo in configs}
    combo_by_flags = {
        tuple(sorted(flags.items())): combo for _step, flags, combo in configs
    }
    for _removed, _before, after in runner.removal_pairs(steps):
        if after[2] not in cumulative_combos:
            combo_by_flags[tuple(sorted(after[1].items()))] = after[2]

    design_order = [combo for _step, _flags, combo in configs] + [
        "nocache+kv+static+paged+prefix+chunked",
        "nocache+kv+static+continuous+paged+chunked",
    ]
    throughput = {
        combo: 10.0 + index for index, combo in enumerate(design_order)
    }
    calls = []

    def fake_measure(_model, _cfg, _rows, flags, **_kwargs):
        combo = combo_by_flags[tuple(sorted(flags.items()))]
        calls.append(combo)
        value = throughput[combo]
        return {
            "throughput_req_s": value,
            "ttft_p50_s": 100.0 - value,
            "ttft_p95_s": 101.0 - value,
            "tpot_p50_s": 100.0 - value,
            "tpot_p95_s": 101.0 - value,
            "max_concurrency": 1,
            "prefix_hit_rate": None,
            "prefill_chunks": None,
        }

    monkeypatch.setattr(runner, "measure_configuration", fake_measure)
    trace = {"rows": [{"id": 0, "arrival": 0.0, "prompt_ids": [1], "output_len": 1}]}
    table = runner.run_ablation(
        object(), object(), trace, steps, num_blocks=1, trials=3,
    )

    assert calls[:len(design_order)] == design_order
    assert table["meta"]["warmup"] == design_order
    expected_round_orders = []
    for round_index in range(3):
        shift = round_index % len(design_order)
        expected_round_orders.append(design_order[shift:] + design_order[:shift])
    assert table["meta"]["round_order"] == expected_round_orders
    assert len(calls) == len(design_order) + 3 * len(design_order)
    for index in range(3):
        start = len(design_order) + index * len(design_order)
        assert calls[start:start + len(design_order)] == expected_round_orders[index]
    assert len(table["meta"]["measurements"]["cumulative"]["nocache"]) == 3
    assert len(table["meta"]["measurements"]["removal"]["nocache"]) == 3

    names = [column["name"] for column in table["columns"]]
    by_step = {
        row[names.index("step")]: dict(zip(names, row))
        for row in table["rows"]
    }
    assert list(by_step) == [
        *steps, "without_continuous", "without_prefix",
    ]
    assert by_step["without_continuous"]["combo"] == design_order[-2]
    assert by_step["without_prefix"]["combo"] == design_order[-1]
    assert by_step["without_continuous"]["throughput_req_s"] == throughput[
        "nocache+kv+static+paged+prefix+chunked"
    ]
    assert by_step["without_prefix"]["throughput_req_s"] == throughput[
        "nocache+kv+static+continuous+paged+chunked"
    ]
    final_combo = design_order[len(steps) - 1]
    prefix_combo = design_order[steps.index("prefix")]
    assert (
        by_step["chunked"]["removal_throughput_req_s_contribution"]
        == by_step["chunked"]["cumulative_throughput_req_s_contribution"]
    )
    assert by_step["chunked"]["removal_throughput_req_s_contribution"] == (
        throughput[final_combo] - throughput[prefix_combo]
    )
    assert by_step["prefix"]["removal_throughput_req_s_contribution"] == (
        throughput[final_combo] - throughput[design_order[-1]]
    )
    assert by_step["continuous"]["removal_throughput_req_s_contribution"] == (
        throughput[final_combo] - throughput[design_order[-2]]
    )
    for step in ("kv", "static", "paged"):
        assert by_step[step]["removal_throughput_req_s_contribution"] is None
    assert "unavailable_configs" not in table["meta"]


@pytest.mark.parametrize("label,error_type", [
    ("without_continuous", ValueError),
    ("without_continuous", RuntimeError),
    ("without_prefix", ValueError),
    ("without_prefix", RuntimeError),
])
def test_ablation_extra_failure_is_not_silently_omitted(monkeypatch, label, error_type):
    from bench import run_ch12_ablation as runner

    steps = STEPS
    configs = runner.cumulative_configs(steps)
    extras = runner._extra_rows(steps)
    all_configs = list(configs) + [config for _label, config in extras]
    combo_by_flags = {
        tuple(sorted(flags.items())): combo
        for _step, flags, combo in all_configs
    }
    extra_combos = {extra_label: config[2] for extra_label, config in extras}
    calls = []

    def fake_measure(_model, _cfg, _rows, flags, **_kwargs):
        combo = combo_by_flags[tuple(sorted(flags.items()))]
        calls.append(combo)
        if combo == extra_combos[label]:
            raise error_type("extra configuration failed")
        return _row(10.0, 8.0, 4.0)

    monkeypatch.setattr(runner, "measure_configuration", fake_measure)
    trace = {"rows": [{"id": 0, "arrival": 0.0, "prompt_ids": [1], "output_len": 1}]}
    with pytest.raises(error_type, match="extra configuration failed"):
        runner.run_ablation(
            object(), object(), trace, steps, num_blocks=1, trials=1,
        )

    expected_calls = [combo for _step, _flags, combo in configs]
    for extra_label, config in extras:
        expected_calls.append(config[2])
        if extra_label == label:
            break
    assert calls == expected_calls
