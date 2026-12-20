"""ch12 ablation calculation, CLI, and committed-trace contract tests."""

import json
from pathlib import Path

import pytest

from bench.workload import load_trace, trace_from_header, trace_to_text
from mie import cli


ROOT = Path(__file__).resolve().parents[1]
STEPS = ("nocache", "kv", "continuous", "paged", "prefix", "chunked")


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

    steps = ("nocache", "kv", "continuous")
    measurements = {
        "nocache": _row(10, 8, 4),
        "kv": _row(14, 6, 3),
        "continuous": _row(21, 3, 1),
    }

    throughput = cumulative_contributions(measurements, steps, "throughput_req_s")
    ttft = cumulative_contributions(
        measurements, steps, "ttft_p50_s", higher_is_better=False
    )
    tpot = cumulative_contributions(
        measurements, steps, "tpot_p50_s", higher_is_better=False
    )

    assert throughput == {"nocache": 0.0, "kv": 4, "continuous": 7}
    assert ttft == {"nocache": 0.0, "kv": 2, "continuous": 3}
    assert tpot == {"nocache": 0.0, "kv": 1, "continuous": 2}


def test_removal_contributions_use_before_after_pairs_and_reverse_design():
    from bench.run_ch12_ablation import removal_contributions

    steps = ("nocache", "kv", "continuous")
    before = {
        "kv": _row(20, 6, 4),
        "continuous": _row(30, 4, 3),
    }
    after = {
        "kv": _row(12, 9, 7),
        "continuous": _row(18, 8, 5),
    }

    throughput = removal_contributions(before, after, steps, "throughput_req_s")
    ttft = removal_contributions(
        before, after, steps, "ttft_p50_s", higher_is_better=False
    )

    assert throughput == {"nocache": 0.0, "kv": 8, "continuous": 12}
    assert ttft == {"nocache": 0.0, "kv": 3, "continuous": 4}
    assert list(throughput) == list(steps)


def test_ablation_table_contains_both_contribution_families():
    from bench.run_ch12_ablation import build_ablation_table

    steps = ("nocache", "kv", "continuous")
    cumulative = {
        "nocache": _row(10, 8, 4),
        "kv": _row(14, 6, 3),
        "continuous": _row(21, 3, 1),
    }
    before = {
        "nocache": _row(10, 8, 4),
        "kv": _row(14, 6, 3),
        "continuous": _row(21, 3, 1),
    }
    after = {
        "nocache": _row(10, 8, 4),
        "kv": _row(10, 8, 4),
        "continuous": _row(14, 6, 3),
    }

    table = build_ablation_table(cumulative, before, after, steps)

    assert [row[0] for row in table["rows"]] == list(steps)
    assert [row[1] for row in table["rows"]] == [
        "nocache", "nocache+kv", "nocache+kv+continuous",
    ]
    names = [column["name"] for column in table["columns"]]
    assert "cumulative_throughput_req_s_contribution" in names
    assert "removal_throughput_req_s_contribution" in names
    assert "cumulative_ttft_p50_s_contribution" in names
    assert "removal_ttft_p50_s_contribution" in names
    kv_row = table["rows"][1]
    assert kv_row[names.index("cumulative_throughput_req_s_contribution")] == 4
    assert kv_row[names.index("removal_throughput_req_s_contribution")] == 4
    assert kv_row[names.index("cumulative_ttft_p50_s_contribution")] == 2
    assert kv_row[names.index("removal_ttft_p50_s_contribution")] == 2


def test_cumulative_configs_keep_each_flag_axis():
    from bench.run_ch12_ablation import cumulative_configs

    configs = cumulative_configs()

    assert [step for step, _flags, _combo in configs] == list(STEPS)
    assert configs[1][1] == {
        "kv_cache": True,
        "continuous": False,
        "paged": False,
        "prefix_cache": False,
        "chunked_prefill": False,
    }
    assert configs[2][1]["continuous"] is True
    assert configs[3][1]["paged"] is True
    assert configs[4][1]["prefix_cache"] is True
    assert configs[4][1]["chunked_prefill"] is False
    assert configs[5][1]["chunked_prefill"] is True


def test_removal_pairs_are_reverse_order_and_use_adjacent_configs():
    from bench.run_ch12_ablation import removal_pairs

    pairs = removal_pairs()

    assert [removed for removed, _before, _after in pairs] == [
        "chunked", "prefix", "paged", "continuous", "kv",
    ]
    combos = [before[2] for _removed, before, _after in pairs]
    assert combos == [
        "nocache+kv+continuous+paged+prefix+chunked",
        "nocache+kv+continuous+paged+prefix",
        "nocache+kv+continuous+paged",
        "nocache+kv+continuous",
        "nocache+kv",
    ]
    for removed, before, after in pairs:
        assert removed in before[2].split("+")
        assert removed not in after[2].split("+")


def test_ablation_parser_accepts_the_design_step_axis():
    args = cli.build_parser().parse_args([
        "bench", "ablation", "--trace", "bench/traces/ch08.jsonl",
        "--steps", ",".join(STEPS),
    ])

    assert args.bench_command == "ablation"
    assert args.steps == ",".join(STEPS)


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
            "mie trace make --seed 12012 --n 4 --prompt-tokens 16 --output-len 4 "
            "--out bench/traces/ch12-chat.jsonl"
        ),
        "ch12-trace-sharedprefix": (
            "mie trace make --seed 12013 --n 4 --prompt-tokens 32 --output-len 4 "
            "--shared-prefix-ratio 0.75 --out bench/traces/ch12-sharedprefix.jsonl"
        ),
        "ch12-trace-longdoc": (
            "mie trace make --seed 12014 --n 4 --prompt-tokens 16 --output-len 4 "
            "--long-prompt-ratio 0.25 --long-prompt-len 128 "
            "--out bench/traces/ch12-longdoc.jsonl"
        ),
    }
    for name, seed in expected_seeds.items():
        path = ROOT / "bench" / "traces" / name
        assert path.is_file(), name
        document = load_trace(path)
        assert document["header"]["seed"] == seed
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
