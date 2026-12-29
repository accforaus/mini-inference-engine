"""Deterministic, real ablation metadata for the interaction record tests."""

import hashlib
import json
from unittest.mock import patch

from bench import run_ch12_ablation as runner


INPUT_ID = "ch12-ablation-smollm2-135m-sharedprefix-cpu"
INPUT_COMMAND = (
    "python bench/run_ch12_ablation.py --trace bench/traces/ch12-sharedprefix.jsonl "
    "--steps nocache,kv,static,continuous,paged,prefix,chunked --threads 4 --trials 5 "
    "--table-out ch12_ablation_sharedprefix.json"
)
PAGED_COMBO = "nocache+kv+static+continuous+paged"
PREFIX_COMBO = "nocache+kv+static+continuous+paged+prefix"
WITHOUT_PREFIX_COMBO = "nocache+kv+static+continuous+paged+chunked"
CHUNKED_COMBO = "nocache+kv+static+continuous+paged+prefix+chunked"


def table_sha256(document):
    payload = {"columns": document["columns"], "rows": document["rows"]}
    text = json.dumps(payload, ensure_ascii=False) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_ablation_table():
    """Run run_ablation with fake samples, retaining its actual metadata shape."""
    steps = runner.STEP_NAMES
    configs = runner.cumulative_configs(steps)
    extras = runner._extra_rows(steps)
    combo_by_flags = {
        tuple(sorted(flags.items())): combo for _step, flags, combo in configs
    }
    for _label, config in extras:
        combo_by_flags[tuple(sorted(config[1].items()))] = config[2]
    design_order = [combo for _step, _flags, combo in configs] + [
        config[2] for _label, config in extras
    ]
    calls = []
    paged_ttft_values = [14.0, 4.0, 4.0, 14.0, 4.0]
    paged_tpot_values = [24.0, 14.0, 14.0, 24.0, 14.0]
    chunked_values = [4.0, 4.0, 14.0, 4.0, 14.0]

    def fake_measure(_model, _cfg, _rows, flags, **_kwargs):
        combo = combo_by_flags[tuple(sorted(flags.items()))]
        call_index = len(calls)
        calls.append(combo)
        if call_index < len(design_order):
            round_index = 0
        else:
            round_index = (call_index - len(design_order)) // len(design_order)
        if combo == PAGED_COMBO:
            ttft = paged_ttft_values[round_index]
            tpot = paged_tpot_values[round_index]
        elif combo == PREFIX_COMBO:
            ttft, tpot = 8.0, 10.0
        elif combo == WITHOUT_PREFIX_COMBO:
            ttft, tpot = 5.0, 5.0
        elif combo == CHUNKED_COMBO:
            ttft = tpot = chunked_values[round_index]
        else:
            ttft, tpot = 30.0 + round_index, 40.0 + round_index
        return {
            "throughput_req_s": 10.0 + round_index,
            "ttft_p50_s": ttft,
            "ttft_p95_s": ttft + 2.0,
            "tpot_p50_s": tpot - 1.0,
            "tpot_p95_s": tpot,
            "max_concurrency": 1,
            "kv": "paged",
            "prefix_hit_rate": 0.0,
            "prefill_chunks": 1,
        }

    trace = {
        "rows": [{"id": 0, "arrival": 0.0, "prompt_ids": [1], "output_len": 1}]
    }
    with patch.object(runner, "measure_configuration", fake_measure):
        return runner.run_ablation(
            object(), object(), trace, steps, num_blocks=1, trials=5,
        )


def make_input_document():
    """Add the identity fields that the measured record CLI writes."""
    document = make_ablation_table()
    document["meta"]["inputs"] = INPUT_ID
    document["meta"]["command"] = INPUT_COMMAND
    document["meta"]["sha256"] = table_sha256(document)
    return document
