"""ch09 burst trace literals, CLI options, and header replay contracts."""

import json
from pathlib import Path

import pytest

from bench import workload
from mie import cli

ROOT = Path(__file__).resolve().parents[1]
PROMPT_LENGTHS = [
    122, 147, 83, 248, 77, 41, 85, 184, 176, 155, 30, 67, 138, 157,
    158, 206, 242, 36, 44, 80, 70, 228, 79, 181, 252, 96, 182, 102,
    166, 16, 36, 43,
]
OUTPUT_LENGTHS = [
    85, 121, 45, 44, 50, 86, 55, 61, 18, 86, 81, 72, 37, 122, 53, 62,
    31, 98, 81, 115, 41, 113, 66, 31, 55, 60, 100, 29, 125, 21, 40, 123,
]


def _make():
    return workload.make_ch09_burst_trace(
        seed=0, n=32, vocab_limit=4096,
        prompt_len_min=16, prompt_len_max=256,
        output_len_min=16, output_len_max=128,
    )


def _cli_args(out):
    return [
        "trace", "make", "--ch09-burst", "--n", "32", "--seed", "0",
        "--vocab-limit", "4096", "--prompt-len-min", "16",
        "--prompt-len-max", "256", "--output-len-min", "16",
        "--output-len-max", "128", "--out", str(out),
    ]


def test_ch09_burst_literal_lengths_and_header_roundtrip():
    document = _make()
    header = document["header"]
    rows = document["rows"]

    assert header == {
        "format": "mie-trace-v1", "trace_kind": "ch09-burst", "seed": 0,
        "n": 32, "arrival": 0.0, "prompt_len_min": 16, "prompt_len_max": 256,
        "output_len_min": 16, "output_len_max": 128, "vocab_limit": 4096,
    }
    assert [len(row["prompt_ids"]) for row in rows] == PROMPT_LENGTHS
    assert [row["output_len"] for row in rows] == OUTPUT_LENGTHS
    assert all(row["arrival"] == 0.0 and row["long"] is False for row in rows)
    assert max(range(32), key=lambda index: len(rows[index]["prompt_ids"]) + rows[index]["output_len"]) == 21
    assert len(rows[21]["prompt_ids"]) + rows[21]["output_len"] == 341
    assert all(0 <= token < 4096 for row in rows for token in row["prompt_ids"])
    assert workload.trace_to_text(workload.trace_from_header(header)) == workload.trace_to_text(document)


def test_committed_ch09_trace_matches_generator():
    path = ROOT / "bench" / "traces" / "ch09-burst.jsonl"
    document = workload.load_trace(path)

    assert path.read_text(encoding="utf-8") == workload.trace_to_text(_make())
    assert workload.trace_to_text(workload.trace_from_header(document["header"])) == path.read_text(
        encoding="utf-8"
    )


def test_ch09_cli_writes_committed_trace(tmp_path):
    out = tmp_path / "ch09-burst.jsonl"

    assert cli.main(_cli_args(out)) == 0
    assert out.read_text(encoding="utf-8") == (
        ROOT / "bench" / "traces" / "ch09-burst.jsonl"
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "extra",
    [
        ["--prompt-tokens", "128"], ["--output-len", "16"],
        ["--shared-prefix-ratio", "0"], ["--long-prompt-ratio", "0"],
        ["--long-prompt-len", "2048"], ["--arrival-mean-interval", "1"],
        ["--rate", "2"], ["--len-dist", "fixed"], ["--prompt-len", "8"],
    ],
)
def test_ch09_burst_rejects_existing_trace_options(tmp_path, extra):
    with pytest.raises(SystemExit) as exc:
        cli.main([*_cli_args(tmp_path / "conflict.jsonl"), *extra])
    assert exc.value.code != 0


def test_ch09_burst_requires_complete_valid_ranges(tmp_path):
    args = _cli_args(tmp_path / "range.jsonl")
    del args[args.index("--output-len-max") : args.index("--output-len-max") + 2]
    with pytest.raises(SystemExit):
        cli.main(args)

    args = _cli_args(tmp_path / "range.jsonl")
    args[args.index("--prompt-len-min") + 1] = "257"
    with pytest.raises(SystemExit):
        cli.main(args)


def test_ch09_header_rejects_nonzero_arrival():
    header = dict(_make()["header"])
    header["arrival"] = 1.0
    with pytest.raises(ValueError):
        workload.trace_from_header(header)


def test_existing_trace_make_defaults_are_unchanged(tmp_path):
    out = tmp_path / "ch10-default.jsonl"
    assert cli.main(["trace", "make", "--n", "2", "--out", str(out)]) == 0
    document = workload.load_trace(out)
    assert document["header"]["prompt_tokens"] == 128
    assert document["header"]["output_len"] == 32
    assert document["header"]["shared_prefix_ratio"] == 0.0
    assert document["header"]["long_prompt_ratio"] == 0.0
    assert document["header"]["long_prompt_len"] == 2048
    assert workload.trace_to_text(workload.trace_from_header(document["header"])) == out.read_text(
        encoding="utf-8"
    )
