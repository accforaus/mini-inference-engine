"""F221: ch12 표 셀을 공용 표 셀 스키마로 검증한다.

표 셀에는 문자열, 숫자, null만 넣는다. bool, list, 범위 밖 정수와 유한하지 않은
수는 거절한다. 각 표 생성 함수를 작은 입력으로 호출하고 records.toml의 실제
레코드 필드로 문서를 만들어 검증한다. 표에는 ``columns``와 ``rows``만 넣는다.
실제 ``mie.report.write_table``이 ``meta``를 ``<표 이름>.meta.json`` 형제
파일로 분리하는 계약과 같다.
"""

import copy
import hashlib
import json
from pathlib import Path
import tomllib

from table_cell_schema import schema_errors, valid_cell

from bench import run_ch12_ablation as ablation
from bench import run_ch12_amdahl as amdahl
from bench import run_ch12_flags as flags
from bench import run_ch12_interaction as interaction
from bench import run_ch12_stage_time as stage_time
from bench import run_ch12_vs_engine as vs_engine
from bench import run_ch12_vs_vllm as vs_vllm
from ch12_interaction_fixtures import make_input_document


ROOT = Path(__file__).resolve().parents[1]

STAGE_TIME_ID = "ch12-stage-time-smollm2-135m-cpu"
ABLATION_ID = "ch12-ablation-smollm2-135m-sharedprefix-cpu"
AMDAHL_ID = "ch12-amdahl-smollm2-135m-cpu"
INTERACTION_ID = "ch12-interaction-smollm2-135m-sharedprefix-cpu"
FLAGS_ID = "ch12-flags-equivalence-smollm2-135m-cpu"
VS_VLLM_ID = "ch12-vs-vllm-qwen3-8b-gpu"
VS_SGLANG_ID = "ch12-vs-sglang-qwen3-8b-gpu"

STAGE_COMMAND = (
    "python bench/run_ch12_stage_time.py --threads 4 --trials 5 "
    "--table-out ch12_stage_time.json"
)


def _record_spec(record_id):
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = tomllib.load(stream)["record"]
    matches = [record for record in records if record["id"] == record_id]
    assert len(matches) == 1, f"레코드 id가 한 개가 아니다: {record_id}"
    return matches[0]


def _record_document(table, record_id):
    spec = _record_spec(record_id)
    record = {
        "id": spec["id"],
        "kind": spec["kind"],
        "status": "ok",
        "value": None,
        "unit": spec["unit"],
        "command": spec["command"],
        "lab": {
            "repo": "https://example.invalid/lab.git",
            "commit": "0" * 40,
        },
        "env": {"os": "Linux", "python": "3.12"},
        "created_at": "2026-12-29T00:00:00Z",
        "table": {"columns": table["columns"], "rows": table["rows"]},
    }
    if spec.get("inputs"):
        record["inputs"] = [spec["inputs"]]
    if "note" in spec:
        record["note"] = spec["note"]
    return {"records": [record]}


def _assert_columns_match_record(table, record_id):
    spec = _record_spec(record_id)
    assert [column["name"] for column in table["columns"]] == spec["columns"]


def _assert_schema_cells(table):
    for row in table["rows"]:
        assert len(row) == len(table["columns"])
        for cell in row:
            assert valid_cell(cell), cell


def _assert_record_schema_ok(table, record_id):
    _assert_columns_match_record(table, record_id)
    document = _record_document(table, record_id)
    assert schema_errors(document) == []
    _assert_schema_cells(table)


def _stage_time_table():
    return stage_time.build_stage_time_table([
        ("nocache", 4.0, 2.0, 1.0, 0.5, 7.5),
        ("nocache+kv", 2.0, 1.0, 0.5, 0.25, 3.75),
    ])


def _sample(throughput, *, ttft=1.0, tpot=0.5, concurrency=1,
            kv="contiguous", hit=None, chunks=None):
    return {
        "throughput_req_s": throughput,
        "ttft_p50_s": ttft,
        "ttft_p95_s": ttft + 1.0,
        "tpot_p50_s": tpot,
        "tpot_p95_s": tpot + 1.0,
        "max_concurrency": concurrency,
        "kv": kv,
        "prefix_hit_rate": hit,
        "prefill_chunks": chunks,
    }


def _ablation_table():
    steps = ("nocache", "kv")
    first = {"nocache": _sample(10.0), "kv": _sample(15.0, hit=0.25, chunks=2)}
    second = {"nocache": _sample(10.0), "kv": _sample(7.0)}
    rounds = [
        (first, first, first),
        (second, second, second),
    ]
    return ablation.build_ablation_table(first, first, first, steps, rounds=rounds)


def _stage_document(rows):
    names = ["combo", "prefill", "decode", "sched", "other", "total"]
    document = {
        "columns": [{"name": name} for name in names],
        "rows": [[row[name] for name in names] for row in rows],
        "meta": {
            "inputs": STAGE_TIME_ID,
            "command": STAGE_COMMAND,
            "batch_size": 1,
        },
    }
    payload = {"columns": document["columns"], "rows": document["rows"]}
    text = json.dumps(payload, ensure_ascii=False) + "\n"
    document["meta"]["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return document


def _amdahl_table():
    baseline = {
        "combo": "nocache", "prefill": 5.0, "decode": 3.0,
        "sched": 2.0, "other": 0.0, "total": 10.0,
    }
    optimized = {
        "combo": "nocache+kv", "prefill": 2.5, "decode": 1.5,
        "sched": 1.0, "other": 0.0, "total": 5.0,
    }
    return amdahl.build_amdahl_table(_stage_document([baseline, optimized]))


def _interaction_table():
    return interaction.build_interaction_table(make_input_document())


class _FakeRequest:
    def __init__(self, id, arrival, prompt_ids, output_len):
        self.id = id
        self.arrival = arrival
        self.prompt_ids = list(prompt_ids)
        self.output_len = output_len
        self.generated = []


def _flags_table():
    prompt_ids = list(range(1, 10))
    expected_by_length = {8: [1, 2], 9: [3, 4]}

    def direct_greedy(_model, prompt, _output_len):
        return list(expected_by_length[len(prompt)])

    def replay(_model, requests, _scheduler, **_options):
        generated = ([1, 2], [3, 4])
        for request, tokens in zip(requests, generated):
            request.generated = list(tokens)
        return {"summary": {"prefix_hit_rate": 0.5, "prefill_chunks": 5}}

    rows = flags.compare_flag_combinations(
        object(), prompt_ids, 2,
        request_cls=_FakeRequest, replay_fn=replay, direct_greedy_fn=direct_greedy,
    )
    return flags.flag_table(rows)


def _summary():
    results = [
        {"ok": True, "ttft_s": 0.10, "tpot_s": 0.02, "max_concurrency": 2},
        {"ok": True, "ttft_s": 0.20, "tpot_s": 0.03, "max_concurrency": 2},
    ]
    return vs_vllm.summarize_results(results, 1.0)


def _vs_vllm_table():
    summary = _summary()
    return vs_vllm.build_comparison_table({"mie": summary, "vllm": summary}, {})


def _vs_sglang_table():
    summary = _summary()
    return vs_engine.build_comparison_table(
        {"mie": summary, "sglang": summary}, "sglang", {},
    )


def test_stage_time_table_passes_real_evidence_schema():
    _assert_record_schema_ok(_stage_time_table(), STAGE_TIME_ID)


def test_ablation_table_passes_real_evidence_schema():
    _assert_record_schema_ok(_ablation_table(), ABLATION_ID)


def test_ablation_table_sign_changed_is_integer_one_or_zero():
    table = _ablation_table()
    names = [column["name"] for column in table["columns"]]
    kv_row = table["rows"][1]
    nocache_row = table["rows"][0]
    # 두 회차의 누적 기여도가 +5와 -3이므로 kv 행의 부호 변화는 1이어야 한다.
    sign = kv_row[names.index(
        "cumulative_throughput_req_s_contribution_sign_changed")]
    assert sign == 1
    assert not isinstance(sign, bool)
    # nocache는 기준 행이고 제거 기여도에는 혼자 뺄 수 없는 단계만 있으므로 0이다.
    baseline_sign = nocache_row[names.index(
        "cumulative_throughput_req_s_contribution_sign_changed")]
    assert baseline_sign == 0
    assert not isinstance(baseline_sign, bool)
    assert kv_row[names.index(
        "removal_throughput_req_s_contribution_sign_changed")] is None


def test_amdahl_table_passes_real_evidence_schema():
    _assert_record_schema_ok(_amdahl_table(), AMDAHL_ID)


def test_interaction_table_passes_real_evidence_schema():
    _assert_record_schema_ok(_interaction_table(), INTERACTION_ID)


def test_interaction_table_sign_changed_is_not_bool():
    table = _interaction_table()
    names = [column["name"] for column in table["columns"]]
    assert len(table["rows"]) == 2
    for row in table["rows"]:
        sign = row[names.index("sign_changed")]
        assert sign in (0, 1)
        assert not isinstance(sign, bool)


def test_flags_table_passes_real_evidence_schema():
    _assert_record_schema_ok(_flags_table(), FLAGS_ID)


def test_flags_table_match_is_not_bool():
    table = _flags_table()
    names = [column["name"] for column in table["columns"]]
    assert len(table["rows"]) == 32
    for row in table["rows"]:
        match = row[names.index("match")]
        assert match in (0, 1)
        assert not isinstance(match, bool)


def test_vs_vllm_table_passes_real_evidence_schema():
    _assert_record_schema_ok(_vs_vllm_table(), VS_VLLM_ID)


def test_vs_sglang_table_passes_real_evidence_schema():
    _assert_record_schema_ok(_vs_sglang_table(), VS_SGLANG_ID)


def test_extra_table_key_is_rejected_by_the_shared_schema():
    broken = copy.deepcopy(_record_document(_stage_time_table(), STAGE_TIME_ID))
    table = broken["records"][0]["table"]
    table["meta"] = {}
    table["rows"][0][1] = True
    errors = schema_errors(broken)
    assert any(error[:3] == (0, None, None) for error in errors)
    assert (0, 0, 1, True) in errors


def test_short_row_is_rejected_by_the_shared_schema():
    broken = copy.deepcopy(_record_document(_stage_time_table(), STAGE_TIME_ID))
    rows = broken["records"][0]["table"]["rows"]
    rows[0][1] = True
    rows[0].pop()
    errors = schema_errors(broken)
    assert any(error[:3] == (0, None, None) for error in errors)
    assert (0, 0, 1, True) in errors


def test_duplicate_column_name_is_rejected_by_the_shared_schema():
    broken = copy.deepcopy(_record_document(_stage_time_table(), STAGE_TIME_ID))
    table = broken["records"][0]["table"]
    columns = table["columns"]
    columns[1]["name"] = columns[0]["name"]
    table["rows"][0][1] = True
    errors = schema_errors(broken)
    assert any(error[:3] == (0, None, None) for error in errors)
    assert (0, 0, 1, True) in errors


def test_invalid_cells_are_rejected_by_the_shared_schema():
    document = _record_document(_stage_time_table(), STAGE_TIME_ID)
    assert schema_errors(document) == []

    invalid_values = (
        True,
        ["nocache"],
        2**53,
        2.0**53,
        float("inf"),
        float("nan"),
    )
    for value in invalid_values:
        broken = copy.deepcopy(document)
        broken["records"][0]["table"]["rows"][0][1] = value
        errors = schema_errors(broken)
        assert any(error[:3] == (0, 0, 1) for error in errors), value
        assert not valid_cell(value), value