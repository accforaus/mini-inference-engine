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
    for name, seed in expected_seeds.items():
        path = ROOT / "bench" / "traces" / name
        assert path.is_file(), name
        document = load_trace(path)
        assert document["header"]["seed"] == seed
        assert trace_to_text(trace_from_header(document["header"])) == path.read_text(
            encoding="utf-8"
        )

    import tomllib

    with open(ROOT / "bench" / "ch12-record-commands.toml", "rb") as stream:
        commands = tomllib.load(stream)["command"]
    by_id = {row["id"]: row["command"] for row in commands}
    for name in expected_seeds:
        assert any(
            command.endswith(f"--out bench/traces/{name}")
            for command in by_id.values()
        ), name
    assert any("run_ch12_ablation.py" in command for command in by_id.values())
    assert any("run_ch12_flags.py" in command for command in by_id.values())
