"""F186 fix2 computed fixed-mean step-model contracts."""

import json
import os
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from bench import run_ch08_serving as runner
from sim.batching import LENGTH_DISTS


ROOT = Path(__file__).resolve().parent.parent
RECORDS_TOML = ROOT / "bench" / "records.toml"
EXPECTED_REVIEW_RATIOS = {
    (0, "fixed"): 1.0,
    (0, "narrow"): 143.0 / 133.0,
    (0, "lognormal"): 390.0 / 219.0,
    (0, "wide"): 208.0 / 151.0,
    (1, "fixed"): 1.0,
    (1, "narrow"): 141.0 / 135.0,
    (1, "lognormal"): 408.0 / 252.0,
    (1, "wide"): 189.0 / 155.0,
}


def _rows(lengths):
    return [
        {"id": index, "arrival": 0.0, "output_len": length, "prompt_ids": [1] * 8}
        for index, length in enumerate(lengths)
    ]


def _model_args(**updates):
    values = {
        "mode": "fixed-mean-steps-model",
        "max_batch": 8,
        "prompt_len": 8,
        "n": 32,
        "seed": 0,
        "rate": 2.0,
        "len_dist": "fixed",
        "trace": None,
        "device": "cpu",
        "dtype": "fp32",
        "warmup": 0,
        "trial_index": 0,
        "seeds": "0,1",
        "mean_output_len": 32,
        "observation_start": None,
        "observation_end": None,
        "arrival": "burst",
        "threads": 4,
    }
    values.update(updates)
    from types import SimpleNamespace

    return SimpleNamespace(**values)


def test_steps_model_hand_example_counts_output_steps_without_prefill():
    result = runner._steps_model(_rows([1, 1, 1, 8]), max_batch=2)

    assert result["static_steps"] == pytest.approx(9.0)
    assert result["continuous_steps"] == pytest.approx(9.0)
    assert result["ratio"] == pytest.approx(1.0)
    assert result["static_slot_use"] == pytest.approx(11.0 / 18.0)
    assert result["continuous_slot_use"] == pytest.approx(11.0 / 18.0)


def test_steps_model_refills_on_the_next_step_and_keeps_ratio_direction():
    result = runner._steps_model(_rows([1, 8, 1, 1]), max_batch=2)

    assert result["static_steps"] == pytest.approx(9.0)
    assert result["continuous_steps"] == pytest.approx(8.0)
    assert result["ratio"] == pytest.approx(9.0 / 8.0)
    assert result["static_slot_use"] == pytest.approx(11.0 / 18.0)
    assert result["continuous_slot_use"] == pytest.approx(11.0 / 16.0)


def test_spearman_rank_correlation_averages_ties_and_handles_constants():
    assert runner._spearman_rank_correlation([1, 1, 2], [1, 2, 2]) == pytest.approx(0.5)
    assert runner._spearman_rank_correlation([5, 5], [1, 2]) is None


def test_fixed_mean_steps_model_200_seeds_and_review_values():
    seeds = ",".join(str(seed) for seed in range(200))
    table = runner._serving_table(_model_args(seeds=seeds))
    names = [column["name"] for column in table["columns"]]

    assert names == [
        "len_dist", "seeds", "variance_mean", "static_steps_median",
        "continuous_steps_median", "ratio_median", "ratio_p5", "ratio_p95",
        "static_slot_use_mean", "continuous_slot_use_mean",
    ]
    assert [row[0] for row in table["rows"]] == list(LENGTH_DISTS)
    assert all(row[1] == 200 for row in table["rows"])
    expected_p5_p95 = {
        "fixed": (1.0, 1.0),
        "narrow": (1.0072463768115942, 1.0769230769230769),
        "lognormal": (1.409375, 2.3058823529411763),
        "wide": (1.2758620689655173, 1.7218543046357615),
    }
    for row in table["rows"]:
        p5, p95 = expected_p5_p95[row[0]]
        assert row[6] == pytest.approx(p5, rel=1e-12, abs=0.0)
        assert row[7] == pytest.approx(p95, rel=1e-12, abs=0.0)
        if row[0] == "fixed":
            assert row[6] == row[7] == pytest.approx(1.0)
        else:
            assert row[6] < row[7]

    samples = table["meta"]["samples"]
    assert len(samples) == 200 * len(LENGTH_DISTS)
    assert all(
        sample["continuous_steps"] <= sample["static_steps"]
        for sample in samples
    )
    fixed = [sample for sample in samples if sample["len_dist"] == "fixed"]
    assert len(fixed) == 200
    assert all(sample["ratio"] == pytest.approx(1.0) for sample in fixed)

    by_seed_and_dist = {
        (sample["seed"], sample["len_dist"]): sample for sample in samples
    }
    for key, expected in EXPECTED_REVIEW_RATIOS.items():
        assert by_seed_and_dist[key]["ratio"] == pytest.approx(expected)

    correlations = table["meta"]["variance_ratio_spearman"]
    assert set(correlations) == set(LENGTH_DISTS)
    assert all(correlations[dist]["n"] == 200 for dist in LENGTH_DISTS)
    assert correlations["fixed"]["rho"] is None
    assert all(
        isinstance(correlations[dist]["rho"], (int, float))
        for dist in LENGTH_DISTS if dist != "fixed"
    )


def test_fixed_mean_steps_record_command_predefines_all_200_seeds():
    with RECORDS_TOML.open("rb") as stream:
        records = {record["id"]: record for record in tomllib.load(stream)["record"]}
    record = records["ch08-fixed-mean-steps-model"]
    argv = shlex.split(record["command"])
    args = runner._parser().parse_args(argv[2:])

    assert args.seeds == "0-199"
    assert runner._parse_seeds(args) == list(range(200))
    assert args.n == 32
    assert args.max_batch == 8
    assert args.mean_output_len == 32
    assert args.arrival == "burst"


def _record_command_argv():
    with RECORDS_TOML.open("rb") as stream:
        records = {record["id"]: record for record in tomllib.load(stream)["record"]}
    return shlex.split(records["ch08-fixed-mean-steps-model"]["command"])


def _run_record_with_seeds(tmp_path, seeds, table_name):
    argv = _record_command_argv()
    argv[argv.index("--seeds") + 1] = seeds
    argv[argv.index("--table-out") + 1] = table_name
    command = [sys.executable, *argv[1:]] if argv[0] == "python" else argv
    env = {
        **os.environ,
        "EVIDENCE_TABLE_DIR": str(tmp_path),
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT),
    }
    result = subprocess.run(
        command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600,
    )
    return result, tmp_path / table_name, tmp_path / (table_name + ".meta.json")


def test_seed_range_is_inclusive_and_comma_list_is_unchanged():
    assert runner._parse_seeds(_model_args(seeds="0-3")) == [0, 1, 2, 3]
    assert runner._parse_seeds(_model_args(seeds="0,1,2,3")) == [0, 1, 2, 3]


def test_seed_range_and_comma_list_emit_identical_record_tables(tmp_path):
    range_result, range_table, range_meta = _run_record_with_seeds(
        tmp_path, "0-199", "range.json"
    )
    assert range_result.returncode == 0, range_result.stderr
    comma_result, comma_table, comma_meta = _run_record_with_seeds(
        tmp_path, ",".join(str(seed) for seed in range(200)), "comma.json"
    )
    assert comma_result.returncode == 0, comma_result.stderr

    assert range_table.read_bytes() == comma_table.read_bytes()
    assert range_meta.read_bytes() == comma_meta.read_bytes()
    document = json.loads(range_table.read_text(encoding="utf-8"))
    sidecar = json.loads(range_meta.read_text(encoding="utf-8"))
    assert sidecar["inputs"]["seeds"] == list(range(200))
    assert document["rows"][0] == [
        "fixed", 200, 0.0, 128.0, 128.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    ]


@pytest.mark.parametrize("seeds", ["5-1", "3-", "-3"])
def test_invalid_seed_ranges_fail_through_record_command(tmp_path, seeds):
    result, table, _sidecar = _run_record_with_seeds(
        tmp_path, seeds, "invalid-" + seeds.replace("-", "minus") + ".json"
    )

    assert result.returncode != 0
    assert "--seeds" in result.stderr
    assert not table.exists()


def test_seeds_help_documents_inclusive_range_and_comma_list():
    help_text = runner._parser().format_help()
    seeds_help = help_text.rsplit("--seeds", 1)[1].split("\n\n", 1)[0]

    assert "start-end" in seeds_help
    assert "포함" in seeds_help
    assert "쉼표" in seeds_help


def test_duplicate_seeds_are_rejected_and_create_no_table(tmp_path):
    with pytest.raises(ValueError, match="중복"):
        runner._parse_seeds(_model_args(seeds="0,0,1"))
    with pytest.raises(ValueError, match="중복"):
        runner._parse_seeds(_model_args(seeds="0,1,0"))

    result, table, sidecar = _run_record_with_seeds(tmp_path, "0,0,1", "duplicate.json")

    assert result.returncode != 0
    assert "--seeds" in result.stderr
    assert not table.exists()
    assert not sidecar.exists()
