"""ch12 flags record generation and mutation-sensitive contract tests."""

import json

import pytest


def test_flag_interpretation_covers_all_axes_and_asymmetric_combinations():
    from bench.run_ch12_flags import config_for_combo, flag_combinations

    combinations = flag_combinations()
    assert len(combinations) == 32
    assert len({combo for combo, _flags in combinations}) == 32

    asymmetric = "kv_cache=1-continuous=0-paged=1-prefix_cache=0-chunked_prefill=1"
    assert config_for_combo(asymmetric) == {
        "kv_cache": True,
        "continuous": False,
        "paged": True,
        "prefix_cache": False,
        "chunked_prefill": True,
    }
    assert config_for_combo(combinations[0][0]) == {
        "kv_cache": False,
        "continuous": False,
        "paged": False,
        "prefix_cache": False,
        "chunked_prefill": False,
    }
    assert config_for_combo(combinations[-1][0]) == {
        "kv_cache": True,
        "continuous": True,
        "paged": True,
        "prefix_cache": True,
        "chunked_prefill": True,
    }


def test_flag_record_comparison_has_fixed_columns_and_real_match_values():
    from bench.run_ch12_flags import COLUMNS, compare_flag_combinations

    class FakeEngine:
        def __init__(self, model, config):
            self.config = config

        def generate(self, prompt_ids, output_len, **callbacks):
            if self.config["kv_cache"]:
                return [4, 5, 6][:output_len]
            return [9, 9, 9][:output_len]

    rows = compare_flag_combinations(
        object(), [1, 2, 3], 3,
        engine_cls=FakeEngine,
        config_factory=dict,
        direct_greedy_fn=lambda model, prompt_ids, output_len: [4, 5, 6],
    )

    assert COLUMNS == ["combo", "match", "tokens"]
    assert len(rows) == 32
    assert sum(row["match"] for row in rows) == 16
    assert {row["tokens"] for row in rows} == {3}
    by_combo = {row["combo"]: row for row in rows}
    assert by_combo["kv_cache=0-continuous=0-paged=0-prefix_cache=0-chunked_prefill=0"]["match"] == 0
    assert by_combo["kv_cache=1-continuous=0-paged=0-prefix_cache=0-chunked_prefill=0"]["match"] == 1


def test_flag_record_table_has_exactly_the_record_columns():
    from bench.run_ch12_flags import flag_table

    table = flag_table([
        {"combo": "kv_cache=0-continuous=0-paged=0-prefix_cache=0-chunked_prefill=0",
         "match": 1, "tokens": 4},
    ], meta={"threads": 4})

    assert [column["name"] for column in table["columns"]] == ["combo", "match", "tokens"]
    assert table["rows"] == [[
        "kv_cache=0-continuous=0-paged=0-prefix_cache=0-chunked_prefill=0", 1, 4,
    ]]
    assert table["meta"] == {"threads": 4}
    json.dumps(table, allow_nan=False)


def test_flags_script_rejects_invalid_generation_length_before_loading_model():
    from bench import run_ch12_flags

    with pytest.raises(SystemExit) as exc_info:
        run_ch12_flags.main(["--max-new-tokens", "0"])

    assert exc_info.value.code == 2
