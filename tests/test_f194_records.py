"""F212 ch11 record IDs, table columns, commands, and notes."""

import shlex
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _records():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        return {row["id"]: row for row in tomllib.load(stream)["record"]}


def _argv(record):
    return shlex.split(record["command"])


def test_f194_cost_records_have_requested_columns_and_commands():
    from bench import run_ch11_cost as module

    records = _records()
    expected = {
        "ch11-cost-ratio-smollm2-360m-135m-cpu": (
            "HuggingFaceTB/SmolLM2-360M", "HuggingFaceTB/SmolLM2-135M", "cpu",
        ),
        "ch11-cost-ratio-qwen3-8b-06b-gpu": (
            "Qwen/Qwen3-8B", "Qwen/Qwen3-0.6B", "cuda",
        ),
    }
    for rid, (target, draft, device) in expected.items():
        record = records[rid]
        assert record["kind"] == "measured"
        assert record["columns"] == module.COLUMNS
        argv = _argv(record)
        assert argv[:2] == ["python", "bench/run_ch11_cost.py"]
        assert argv[argv.index("--model") + 1] == target
        assert argv[argv.index("--draft-model") + 1] == draft
        assert argv[argv.index("--device") + 1] == device
        assert "--table-out" in argv
        assert "--json" in argv
        note = record["note"].lower()
        assert "cache" in note
        assert "context" in note
        assert "warmup" in note
        assert "rotate" in note or "순환" in note


def test_f194_spec_records_write_their_complete_table_columns():
    from bench import run_ch11_spec as module

    records = _records()
    record_ids = [
        "ch11-acceptance-smollm2-360m-135m-cpu",
        "ch11-tokens-per-verify-smollm2-360m-135m-cpu",
        "ch11-speedup-smollm2-360m-135m-cpu",
        "ch11-speedup-vs-batch-qwen3-8b-gpu",
    ]
    for rid in record_ids:
        record = records[rid]
        argv = _argv(record)
        assert "--table-out" in argv, rid
        gammas = [int(value) for value in argv[argv.index("--gammas") + 1].split(",")]
        assert record["columns"] == module._columns_for_gamma(max(gammas)), rid
        assert record["columns"][-2:] == ["base_tokens", "spec_tokens"], rid
        assert "eos_rounds" in record["columns"], rid
        assert "EOS 를 무시하고 고정 길이로 생성한다" in record["note"], rid


def test_f194_spec_notes_distinguish_estimates_and_timing():
    records = _records()
    acceptance = records["ch11-acceptance-smollm2-360m-135m-cpu"]["note"]
    assert "accepted / proposed" in acceptance
    assert "reviewed" in acceptance
    tokens = records["ch11-tokens-per-verify-smollm2-360m-135m-cpu"]["note"]
    for name in ("complete_rounds", "truncated_rounds", "expected_iid"):
        assert name in tokens
    assert "expected_position" not in tokens
    expected = records["ch11-expected-tokens-model"]
    assert "--p-hat" in _argv(expected)
    assert "p_hat=1" in expected["note"]
    assert "γ+1" in expected["note"]
    speedup = records["ch11-speedup-smollm2-360m-135m-cpu"]["note"]
    assert "decode_speedup" in speedup
    assert "warmup" in speedup
    assert "alternat" in speedup
    assert "첫 토큰 고르기" in speedup
    assert "초안 모델 prefill" in speedup
    assert "first_diff" in speedup
    assert "acceptance_min" in speedup
    assert "speedup_min" in speedup
    gpu_note = records["ch11-speedup-vs-batch-qwen3-8b-gpu"]["note"]
    assert "D45" not in gpu_note
    assert "배치별 H3" in gpu_note
    assert "외부 엔진 레코드" in gpu_note
    assert "재측정" in gpu_note


def test_f194_speedup_notes_count_baseline_decode_tokens_after_prefill():
    records = _records()
    expected = "기준과 투기 모두 첫 토큰을 뺀 N-1개다"
    for rid in (
        "ch11-speedup-smollm2-360m-135m-cpu",
        "ch11-speedup-vs-batch-qwen3-8b-gpu",
    ):
        assert expected in records[rid]["note"]


def test_f194_tokens_note_names_complete_round_prediction_input():
    note = _records()["ch11-tokens-per-verify-smollm2-360m-135m-cpu"]["note"]
    assert "expected_iid는 완결 라운드의 complete_p_hat" in note


def test_f194_external_batch_records_include_round_and_length_contracts():
    from bench import run_ch11_engine_batch as module

    records = _records()
    for rid in (
        "ch11-speedup-vs-batch-vllm-qwen3-8b-gpu",
        "ch11-speedup-vs-batch-sglang-qwen3-8b-gpu",
    ):
        record = records[rid]
        assert record["columns"] == module.COLUMNS
        argv = _argv(record)
        assert int(argv[argv.index("--rounds") + 1]) >= 3
        assert "--table-out" in argv
        note = record["note"]
        assert "round_order" in note
        assert "batch_order" in note
        assert "length_match" in note
        assert "128" in note
        assert "ignore_eos" in note
        assert "warmup" in note
        assert ".meta.json" in note


def test_f219_acceptance_and_tokens_records_use_five_trials():
    records = _records()
    for rid in (
        "ch11-acceptance-smollm2-360m-135m-cpu",
        "ch11-tokens-per-verify-smollm2-360m-135m-cpu",
    ):
        argv = _argv(records[rid])
        assert argv[argv.index("--trials") + 1] == "5", rid


def test_f219_distribution_record_has_gamma_and_min_expected():
    record = _records()["ch11-distribution-test-cpu"]
    assert record["columns"] == [
        "gamma", "chi2", "p_value", "df", "n", "min_expected",
    ]


def test_f219_speedup_note_describes_warmup_per_gamma_temperature():
    note = _records()["ch11-speedup-smollm2-360m-135m-cpu"]["note"]
    assert (
        "γ·온도 조합마다 첫 프롬프트·첫 회차에 준비 실행 1쌍"
        "(기준·투기적 디코딩 각 1회)을 버리고"
    ) in note
