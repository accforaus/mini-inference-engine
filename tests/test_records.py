"""증거 레코드 진입점 표(bench/records.toml) 검사.

장 태그 기준의 설계 메모(3.6절 ch01, 4.6절 ch02, 5.4절 ch03, 6.6절 ch04, ch09)와
ch06 레코드 표에 나오는 레코드 id 전부가 표에 있어야 한다(빠짐 0, 남음 0, 중복 0).
각 행은 id, kind, 명령, 단위, 출력 열을 가진다. 명령이 아직 없는 레코드는 명령을
"없음"으로 적는다.

메모의 id 목록은 아래 MEMO_IDS에 그대로 옮겨 적었다. 메모의 id가 바뀌면 이 목록과
표와 함께 고쳐야 한다.

표의 kind와 출력 열 이름은 메모 표를 그대로 옮긴 고정 파일
(tests/fixtures/memo_record_tables.md)과 대조한다. 메모 파일이 lab 저장소에
없으므로 고정 파일을 두며, 출처 경로와 커밋은 그 파일 머리에 적었다. computed
레코드 중 표를 내는 명령은 실제로 돌려 낸 열 이름과 표의 열을 대조한다.
"""

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORDS_TOML = ROOT / "bench" / "records.toml"

KINDS = {"measured", "computed", "illustrative"}
NO_COMMAND = "없음"

# 메모 3.6절(ch01 6개), 4.6절(ch02 6개), 5.4절(ch03 10개), 6.6절(ch04 11개),
# ch05 6개, ch06 레코드 표 7개, ch07 5개, 시리즈 문서 ch10 레코드 표 6개, ch11 레코드 표 6개, ch13 8개,
# 시리즈 문서 ch14 레코드 표 4개, ch16 레코드 표 4개, ch15 5개, ch09 7개, ch08 6개. MEMO_IDS 총 97개, F149_IDS 2개.
MEMO_IDS = [
    "ch01-step-latency-smollm2-135m-nocache-cpu",
    "ch01-tokens-per-sample-ko-en-cpu",
    "ch01-greedy-match-hf-smollm2-135m-cpu",
    "ch01-fwd-flops-smollm2-135m-model",
    "ch01-sampling-example-illustrative",
    "ch01-sampling-dist-test-cpu",
    "ch02-logits-maxabs-smollm2-135m-fp32-cpu",
    "ch02-logits-maxabs-smollm2-135m-bf16-cpu",
    "ch02-greedy-agree-smollm2-135m-bf16-cpu",
    "ch02-attn-flops-per-layer-smollm2-135m-model",
    "ch02-attn-matrix-example-illustrative",
    "ch02-gqa-equivalence-cpu",
    "ch03-llc-size-cpu",
    "ch03-copy-bw-cpu",
    "ch03-gemm-sweep-llc-cpu",
    "ch03-gemv-resident-cpu",
    "ch03-gemm-peak-cpu",
    "ch03-warmup-effect-cpu",
    "ch03-ridge-point-cpu",
    "ch03-gemv-intensity-model",
    "ch03-copy-bw-gpu",
    "ch03-gemm-sweep-gpu",
    "ch04-kv-bytes-smollm2-135m-bf16-model",
    "ch04-kv-bytes-qwen3-8b-bf16-model",
    "ch04-kv-bytes-qwen3-0-6b-head-dim-model",
    "ch04-kv-gqa-vs-mha-ratio-smollm2-135m-model",
    "ch04-max-context-qwen3-8b-bf16-24gib-model",
    "ch04-kv-bytes-actual-smollm2-135m-cpu",
    "ch04-logits-equivalence-smollm2-135m-cpu",
    "ch04-step-latency-smollm2-135m-cpu",
    "ch04-cache-impl-latency-smollm2-135m-cpu",
    "ch04-kv-alloc-delta-qwen3-8b-gpu",
    "ch04-step-latency-qwen3-8b-cache-gpu",
    "ch05-ttft-vs-prompt-smollm2-135m-cpu",
    "ch05-tpot-vs-batch-smollm2-135m-cpu",
    "ch05-throughput-vs-batch-smollm2-135m-cpu",
    "ch05-ttft-vs-prompt-qwen3-8b-gpu",
    "ch05-tpot-vs-batch-qwen3-8b-gpu",
    "ch05-intensity-prefill-decode-smollm2-135m-model",
    "ch06-tiled-maxabs-cpu",
    "ch06-peak-mem-naive-cpu",
    "ch06-peak-mem-tiled-cpu",
    "ch06-time-naive-vs-tiled-cpu",
    "ch06-sdpa-backend-time-gpu",
    "ch06-sdpa-backend-mem-gpu",
    "ch06-hbm-traffic-model",
    "ch07-plan-smollm2-135m-model",
    "ch07-plan-qwen3-8b-24gib-model",
    "ch07-rss-breakdown-smollm2-135m-cpu",
    "ch07-alloc-breakdown-qwen3-8b-gpu",
    "ch07-plan-vs-actual-qwen3-8b-gpu",
    "ch10-hit-rate-model",
    "ch10-hit-rate-cpu",
    "ch10-ttft-vs-prefix-ratio-smollm2-135m-cpu",
    "ch10-itl-p95-chunked-smollm2-135m-cpu",
    "ch10-ttft-long-chunked-smollm2-135m-cpu",
    "ch10-serving-qwen3-8b-gpu",
    "ch11-distribution-test-cpu",
    "ch11-acceptance-smollm2-360m-135m-cpu",
    "ch11-tokens-per-verify-smollm2-360m-135m-cpu",
    "ch11-expected-tokens-model",
    "ch11-speedup-smollm2-360m-135m-cpu",
    "ch11-speedup-vs-batch-qwen3-8b-gpu",
    "ch13-weight-bytes-smollm2-135m-model",
    "ch13-ppl-smollm2-135m-cpu",
    "ch13-greedy-agree-int8-smollm2-135m-cpu",
    "ch13-decode-step-smollm2-135m-cpu",
    "ch13-kv-bytes-int8-smollm2-135m-model",
    "ch13-kv-int8-logits-maxabs-smollm2-135m-cpu",
    "ch13-ppl-kv-int8-smollm2-135m-cpu",
    "ch13-plan-kv-int8-qwen3-8b-24gib-model",
    # ch14(시리즈 문서 ch14 레코드 표): 구조화 출력.
    "ch14-regex-valid-rate-smollm2-135m-cpu",
    "ch14-index-build-time-smollm2-135m-cpu",
    "ch14-json-valid-rate-smollm2-135m-cpu",
    "ch14-tpot-overhead-smollm2-135m-cpu",
    "ch16-metrics-vs-log-smollm2-135m-cpu",
    "ch16-metrics-overhead-smollm2-135m-cpu",
    "ch16-saturation-sweep-smollm2-135m-cpu",
    "ch16-kv-pressure-smollm2-135m-cpu",
    "ch15-rope-wavelength-smollm2-135m-model",
    "ch15-passkey-smollm2-135m-cpu",
    "ch15-ppl-vs-length-smollm2-135m-cpu",
    "ch15-kv-bytes-policy-smollm2-135m-cpu",
    "ch15-passkey-policy-smollm2-135m-cpu",
    "ch09-waste-contig-vs-paged-model",
    "ch09-max-concurrency-smollm2-135m-cpu",
    "ch09-waste-vs-blocksize-cpu",
    "ch09-step-latency-vs-blocksize-smollm2-135m-cpu",
    "ch09-cow-blocks-cpu",
    "ch09-serving-paged-qwen3-8b-gpu",
    "ch09-sim-example-illustrative",
    "ch08-throughput-static-vs-cont-smollm2-135m-cpu",
    "ch08-latency-pctl-static-vs-cont-smollm2-135m-cpu",
    "ch08-variance-sweep-smollm2-135m-cpu",
    "ch08-serving-qwen3-8b-gpu",
    "ch08-static-waste-model",
    "ch08-sim-example-illustrative",
]

# F149 후속: 메모 표 밖에서 티켓이 정한 레코드 id 두 개.
F149_IDS = [
    "ch02-greedy-same-context-smollm2-135m-bf16-cpu",
    "ch02-layer-error-smollm2-135m-bf16-cpu",
]

# F198 결정 5가 지시서부터 추가하는 ch13 측정 레코드.
F198_IDS = [
    "ch13-activation-outliers-smollm2-135m-cpu",
]

AUXILIARY_RECORD_IDS = [
    "ch01-sampling-dist-test-cpu",
    "ch02-greedy-same-context-smollm2-135m-bf16-cpu",
    "ch02-layer-error-smollm2-135m-bf16-cpu",
    "ch02-gqa-equivalence-cpu",
    "ch03-warmup-effect-cpu",
]
AUXILIARY_RECORD_NOTE = "설계¦서 표 밖 보조 레코드".replace("¦", "")

# ch12 record table: seven CPU entries and four GPU follow-up entries.
CH12_IDS = [
    "ch12-ablation-smollm2-135m-chat-cpu",
    "ch12-ablation-smollm2-135m-sharedprefix-cpu",
    "ch12-ablation-smollm2-135m-longdoc-cpu",
    "ch12-flags-equivalence-smollm2-135m-cpu",
    "ch12-stage-time-smollm2-135m-cpu",
    "ch12-amdahl-smollm2-135m-cpu",
    "ch12-interaction-smollm2-135m-sharedprefix-cpu",
    "ch12-ablation-qwen3-8b-chat-gpu",
    "ch12-ablation-qwen3-8b-sharedprefix-gpu",
    "ch12-ablation-qwen3-8b-longdoc-gpu",
    "ch12-vs-vllm-qwen3-8b-gpu",
]

# F170 adds external-engine records without changing the earlier memo rows.
F170_IDS = [
    "ch11-speedup-vs-batch-vllm-qwen3-8b-gpu",
    "ch11-speedup-vs-batch-sglang-qwen3-8b-gpu",
    "ch12-vs-sglang-qwen3-8b-gpu",
]

# F178 adds the H1 GEMV record without changing the historical memo fixture.
F178_IDS = [
    "ch03-gemv-llc-cpu",
]

# F183 adds the large-SRAM HBM traffic record without changing the memo fixture.
F183_IDS = [
    "ch06-hbm-traffic-model-large-sram",
]

# F194 adds the two direct cost-ratio records without changing the memo fixture.
F194_IDS = [
    "ch11-cost-ratio-smollm2-360m-135m-cpu",
    "ch11-cost-ratio-qwen3-8b-06b-gpu",
]

# F184 adds M sweep and GEMV rotate comparison records without changing the memo fixture.
F184_IDS = [
    "ch03-gemm-m-sweep-resident-cpu",
    "ch03-gemm-m-sweep-llc-cpu",
    "ch03-gemv-rotate-cpu",
]

# F222 adds the time-based warmup record without changing the historical memo fixture.
F222_IDS = [
    "ch03-warmup-time-cpu",
]

# F187 adds computed ch07 records without changing the historical memo fixture.
F187_IDS = [
    "ch07-alloc-rounding-qwen3-8b-model",
    "ch07-kv-delta-qwen3-8b-gpu",
    "ch07-plan-quant-qwen3-8b-24gib-model",
    "ch07-peak-qwen3-8b-gpu",
    "ch07-rss-split-smollm2-135m-cpu",
]

# F186 adds five ch08 records without changing the historical memo fixture.
F186_IDS = [
    "ch08-trace-summary-cpu",
    "ch08-little-law-check-smollm2-135m-cpu",
    "ch08-queue-breakdown-smollm2-135m-cpu",
    "ch08-variance-fixed-mean-smollm2-135m-cpu",
    "ch08-variance-fixed-mean-burst-smollm2-135m-cpu",
    "ch08-fixed-mean-steps-model",
]


BURST_ADMISSION_NOTE = "모든 요청이 0초에 도착해 입장할 때 자리가 비지 않는 조건이며, 실행 내내 8자리가 차 있다는 뜻은 아니다"

# F193 adds the current-block admission and recomputation preemption record.
F193_IDS = [
    "ch09-preemption-count-smollm2-135m-cpu",
]

# F208 adds the combined prefix-cache/chunked-prefill record.  The fixture is
# historical, so the ticket's kind and column changes stay in this test file.
F208_IDS = [
    "ch10-prefix-chunked-combined-smollm2-135m-cpu",
]
F208_KIND_OVERRIDES = {
    "ch10-hit-rate-cpu": "computed",
    F208_IDS[0]: "measured",
}
F208_COLUMN_OVERRIDES = {
    "ch10-ttft-vs-prefix-ratio-smollm2-135m-cpu": [
        "shared_prefix_ratio", "prefix_cache", "ttft_p50_s", "ttft_p95_s",
        "prefill_p50_s", "prefill_p95_s", "hit_token_ratio",
    ],
    "ch10-itl-p95-chunked-smollm2-135m-cpu": [
        "token_budget", "itl_p50_s", "itl_p95_s", "itl_p99_s", "itl_max_s",
        "prefill_tokens_between_p50", "prefill_tokens_between_p95",
        "prefill_tokens_between_max", "n_long", "n_itl",
    ],
    "ch10-ttft-long-chunked-smollm2-135m-cpu": [
        "token_budget", "ttft_long_p50_s", "ttft_long_p95_s",
        "wait_long_p50_s", "wait_long_p95_s", "prefill_long_p50_s",
        "prefill_long_p95_s", "itl_p95_other_s",
        "prefill_tokens_between_p50", "prefill_tokens_between_p95",
        "prefill_tokens_between_max", "n_long", "n_itl",
    ],
    "ch10-serving-qwen3-8b-gpu": [
        "token_budget", "ttft_long_p50_s", "ttft_long_p95_s",
        "wait_long_p50_s", "wait_long_p95_s", "prefill_long_p50_s",
        "prefill_long_p95_s", "itl_p95_other_s",
        "prefill_tokens_between_p50", "prefill_tokens_between_p95",
        "prefill_tokens_between_max", "n_long", "n_itl",
    ],
    F208_IDS[0]: [
        "config", "itl_p50_s", "itl_p95_s", "itl_p99_s", "itl_max_s",
        "ttft_long_p50_s", "ttft_long_p95_s", "hit_rate",
    ],
}


def _load():
    with open(RECORDS_TOML, "rb") as f:
        return tomllib.load(f)


def test_table_exists_and_has_records():
    assert RECORDS_TOML.is_file(), f"{RECORDS_TOML} 이(가) 없다"
    records = _load().get("record", [])
    assert records, "표에 record 행이 하나도 없다"


def test_record_and_command_tables_document_separate_namespaces():
    header = RECORDS_TOML.read_text(encoding="utf-8").split("[[record]]", 1)[0]
    assert "command 표와 record 표는 별도 이름공간" in header
    assert "같은 id는 같은 command 문자열" in header


def test_same_id_has_same_command_in_record_and_command_tables():
    data = _load()
    records = {r["id"]: r for r in data["record"]}
    commands = {c["id"]: c for c in data.get("command", [])}
    shared = set(records) & set(commands)
    assert shared, "비교할 같은 id가 없다"
    for rid in shared:
        assert records[rid]["command"] == commands[rid]["command"], rid


def test_auxiliary_records_have_public_note():
    records = {r["id"]: r for r in _load()["record"]}
    for rid in AUXILIARY_RECORD_IDS:
        assert AUXILIARY_RECORD_NOTE in records[rid].get("note", ""), rid


def test_f186_records_have_commands_and_columns():
    records = {r["id"]: r for r in _load()["record"]}
    for rid in F186_IDS:
        assert rid in records, rid
        assert records[rid]["command"] != NO_COMMAND, rid
        assert records[rid]["columns"], rid


def test_f186_fixed_mean_record_uses_population_variance_column():
    records = {r["id"]: r for r in _load()["record"]}
    record = records["ch08-variance-fixed-mean-smollm2-135m-cpu"]
    assert "population_variance_output_len" in record["columns"]
    assert "sample_variance_output_len" not in record["columns"]


def test_f186_burst_fixed_mean_record_matches_fixed_mean_contract():
    records = {r["id"]: r for r in _load()["record"]}
    fixed_mean = records["ch08-variance-fixed-mean-smollm2-135m-cpu"]
    burst = records["ch08-variance-fixed-mean-burst-smollm2-135m-cpu"]

    assert burst["kind"] == fixed_mean["kind"]
    assert burst["unit"] == fixed_mean["unit"]
    assert burst["columns"] == fixed_mean["columns"]
    assert "population_variance_output_len" in burst["columns"]
    assert "sample_variance_output_len" not in burst["columns"]
    note = burst["note"]
    assert "원래 분포에서 뽑은 길이를 목표 평균에 맞춰 늘리거나 줄이고" in note
    assert "정수로 만든 뒤 합을 맞춘다" in note
    assert "분포의 모양과 분산이 원래와 달라지며" in note
    assert "실제로 쓴 길이의 모집단 분산(n으로 나눔)" in note
    assert "모든 요청이 0초에 함께 도착" in note
    assert BURST_ADMISSION_NOTE in note


def test_f186_fixed_mean_record_note_describes_adjustment_and_population_variance():
    records = {r["id"]: r for r in _load()["record"]}
    note = records["ch08-variance-fixed-mean-smollm2-135m-cpu"]["note"]
    assert "원래 분포에서 뽑은 길이를 목표 평균에 맞춰 늘리거나 줄이고" in note
    assert "정수로 만든 뒤 합을 맞춘다" in note
    assert "분포의 모양과 분산이 원래와 달라지며" in note
    assert "실제로 쓴 길이의 모집단 분산(n으로 나눔)" in note


def test_f186_fixed_mean_steps_model_record_contract():
    records = {r["id"]: r for r in _load()["record"]}
    record = records["ch08-fixed-mean-steps-model"]

    assert record["kind"] == "computed"
    assert record["columns"] == [
        "len_dist", "seeds", "variance_mean", "static_steps_median",
        "continuous_steps_median", "ratio_median", "ratio_p5", "ratio_p95",
        "static_slot_use_mean", "continuous_slot_use_mean",
    ]
    note = record["note"]
    assert note.startswith("한 단계 비용은 배치 크기와 관계없이 1로 둔다.")
    assert "prefill은 단계로 세지 않고" in note
    assert "두 스케줄러에 동일하게 적용" in note
    assert BURST_ADMISSION_NOTE in note
    assert "자리 사용률은 최대 배치 수와 makespan" in note
    assert "분모" in note
    assert "nearest-rank" in note
    assert "ceil(p*N/100)" in note
    assert "순위-1" in note


def test_ch08_comparison_commands_use_warmup_and_gpu_trials():
    from bench.run_ch08_serving import _parser

    expected = {
        "ch08-throughput-static-vs-cont-smollm2-135m-cpu": (1, 5),
        "ch08-latency-pctl-static-vs-cont-smollm2-135m-cpu": (1, 5),
        "ch08-variance-sweep-smollm2-135m-cpu": (1, 5),
        "ch08-serving-qwen3-8b-gpu": (1, 5),
    }
    records = {r["id"]: r for r in _load()["record"]}
    for rid, (warmup, trials) in expected.items():
        argv = shlex.split(records[rid]["command"])
        args = _parser().parse_args(argv[2:])
        assert (args.warmup, args.trials) == (warmup, trials), rid


def test_ids_match_memo_exactly():
    """표의 id가 메모의 id와 같다: 빠짐 0, 남음 0, 중복 0."""
    records = _load()["record"]
    ids = [r["id"] for r in records]
    expected = (
        set(MEMO_IDS) | set(F149_IDS) | set(F198_IDS) | set(CH12_IDS)
        | set(F170_IDS) | set(F178_IDS) | set(F183_IDS) | set(F184_IDS)
        | set(F186_IDS) | set(F187_IDS) | set(F193_IDS) | set(F194_IDS)
        | set(F208_IDS) | set(F222_IDS)
    )
    missing = sorted(expected - set(ids))
    extra = sorted(set(ids) - expected)
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    assert not missing, f"표에 없는 메모 id(빠짐): {missing}"
    assert not extra, f"메모에 없는 표 id(남음): {extra}"
    assert not duplicates, f"중복된 id: {duplicates}"


def test_f208_combined_record_exists_with_contract_columns():
    records = {row["id"]: row for row in _load()["record"]}
    record = records[F208_IDS[0]]

    assert record["kind"] == "measured"
    assert record["columns"] == F208_COLUMN_OVERRIDES[F208_IDS[0]]
    assert "--trace bench/traces/ch10-long-shared.jsonl" in record["command"]
    assert "ch10-long-mixed.jsonl" not in record["command"]
    assert "256" in record["note"]
    assert "prefix cache" in record["note"]
    assert "chunked" in record["note"]


def test_f208_fix1_notes_name_fixed_input_and_remove_stale_gpu_claim():
    records = {row["id"]: row for row in _load()["record"]}
    combined = records[F208_IDS[0]]
    gpu = records["ch10-serving-qwen3-8b-gpu"]

    assert "ch10-long-shared.jsonl" in combined["note"]
    assert "준비 실행" in combined["note"]
    assert "회차" in combined["note"]
    for record_id in [
        "ch10-itl-p95-chunked-smollm2-135m-cpu",
        "ch10-ttft-long-chunked-smollm2-135m-cpu",
        "ch10-serving-qwen3-8b-gpu",
    ]:
        note = records[record_id]["note"]
        assert "고정 입력" in note
        assert "F193 고정 입력" not in note
    assert "GPU는 실행하지 않았다." not in gpu["note"]
    for record_id in [
        "ch10-itl-p95-chunked-smollm2-135m-cpu",
        "ch10-ttft-long-chunked-smollm2-135m-cpu",
        "ch10-serving-qwen3-8b-gpu",
    ]:
        assert "--trace bench/traces/ch10-long-mixed.jsonl" in records[record_id]["command"]


def test_f208_shared_trace_note_reproduces_committed_bytes(tmp_path):
    records = {row["id"]: row for row in _load()["record"]}
    note = records["ch10-prefix-chunked-combined-smollm2-135m-cpu"]["note"]

    assert "복원된" not in note
    assert "잘못된 `shared_prefix_ratio=0.5`" not in note
    match = re.search(r"재생성 명령: `([^`]+)`", note)
    assert match is not None
    tokens = shlex.split(match.group(1))
    assert tokens[:3] == ["mie", "trace", "make"]
    output = tmp_path / "ch10-long-shared.jsonl"
    tokens[tokens.index("--out") + 1] = str(output)
    completed = subprocess.run(
        [sys.executable, "-m", "mie.cli", *tokens[1:]],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    assert output.read_bytes() == (
        ROOT / "bench" / "traces" / "ch10-long-shared.jsonl"
    ).read_bytes()


def test_f208_changed_kinds_columns_and_notes():
    records = {row["id"]: row for row in _load()["record"]}

    for record_id, columns in F208_COLUMN_OVERRIDES.items():
        assert records[record_id]["columns"] == columns, record_id
    assert records["ch10-hit-rate-cpu"]["kind"] == "computed"
    hit_rate_note = records["ch10-hit-rate-cpu"]["note"]
    assert "첫 요청" in hit_rate_note
    assert "(n−1)/n · r" in hit_rate_note

    prefix_note = records[
        "ch10-ttft-vs-prefix-ratio-smollm2-135m-cpu"
    ]["note"]
    assert "prefix cache 끔" in prefix_note
    assert "준비 실행" in prefix_note
    assert "순서" in prefix_note

    for record_id in [
        "ch10-itl-p95-chunked-smollm2-135m-cpu",
        "ch10-ttft-long-chunked-smollm2-135m-cpu",
    ]:
        note = records[record_id]["note"]
        assert "무제한" in note
        assert "도착 배율" in note
        assert "도착 평균 간격" in note

    cpu_ttft = records["ch10-ttft-long-chunked-smollm2-135m-cpu"]
    gpu = records["ch10-serving-qwen3-8b-gpu"]
    assert gpu["columns"] == cpu_ttft["columns"]
    assert "--trials 5" in gpu["command"]
    assert "--trace bench/traces/ch10-long-mixed.jsonl" in gpu["command"]
    assert "n_long과 n_itl은 표본 수이다" in cpu_ttft["note"]
    assert "n_long과 n_itl은 표본 수이다" in gpu["note"]
    for record in records.values():
        if record["id"].startswith("ch10-"):
            assert "ch10-long-f193.jsonl" not in record["command"]


def test_each_record_has_required_fields():
    for r in _load()["record"]:
        rid = r["id"]
        assert r["kind"] in KINDS, f"{rid}: kind {r['kind']!r}가 KINDS에 없다"
        assert isinstance(r["command"], str) and r["command"].strip(), \
            f"{rid}: 명령이 비어 있다(명령이 없으면 '{NO_COMMAND}'로 적는다)"
        assert isinstance(r["unit"], str) and r["unit"].strip(), f"{rid}: 단위가 비어 있다"
        assert isinstance(r["columns"], list), f"{rid}: 출력 열이 목록이 아니다"
        assert all(isinstance(c, str) and c for c in r["columns"]), \
            f"{rid}: 출력 열 이름이 비어 있다"


def test_ch02_gqa_equivalence_record_unit_is_abs_error():
    record = next(r for r in _load()["record"] if r["id"] == "ch02-gqa-equivalence-cpu")
    assert record["unit"] == "abs error"


def test_command_is_relative_or_absent():
    """명령은 저장소 기준 상대 경로 또는 설치된 진입점 이름만 쓴다(홈 경로 금지)."""
    for r in _load()["record"]:
        command = r["command"]
        if command == NO_COMMAND:
            continue
        assert not command.startswith("/"), f"{r['id']}: 명령에 절대 경로가 있다: {command}"
        assert "://" not in command, f"{r['id']}: 명령에 URL이 있다: {command}"

MEMO_FIXTURE = ROOT / "tests" / "fixtures" / "memo_record_tables.md"

FIXTURE_NO_KIND_SECTION = "메모가 kind를 주지 않는 id"
FIXTURE_MEMO_66_SECTION = "설계 메모 6.6절 ch04 표"
FIXTURE_SERIES_PREFIX = "series 01 문서"


def _column_names(cell):
    """메모 cell에서 열 이름만 뽑는다.

    괄호 속 단위 설명(`(token)`, `(문자열: ...)`)을 걷어내고 백틱 낱말을 이름으로 본다.
    "`p95` 또는 `max`"처럼 쉼표 하나가 둘 중 하나인 열은 대체 목록 하나로 둔다.
    열 이름 뒤에 오는 해설 문장("행 순서 explicit, derived. ...")은 첫 마침표에서 자른다.
    """
    cell = cell.split(". ")[0]
    names = []
    for part in cell.split(", "):
        part = re.sub(r"\([^)]*\)", "", part).strip()
        if "`" not in part:
            continue
        if " 또는 " in part:
            names.append([a.strip().strip("`").strip() for a in part.split(" 또는 ")])
        else:
            names.append(part.strip().strip("`").strip())
    return names


def _parse_memo_fixture():
    """메모 표 고정 파일을 읽는다. (kind, columns, no_kind)를 돌려준다.

    kind    id -> 메모의 kind. "computed (측정 파생, 4.1절)"은 괄호 앞까지 취한다.
    columns id -> 메모가 준 출력 열 이름 목록. 원소는 문자열(이름 하나) 또는
            목록(이름 둘 중 하나)이다. 메모 형식이 스칼라인 id는 "scalar"이고,
            메모가 열 이름을 주지 않는 표 형식 id는 None이 아니라 오류로 막는다.
    no_kind 메모가 kind를 주지 않는 id 모음.
    """
    assert MEMO_FIXTURE.is_file(), f"{MEMO_FIXTURE} 이(가) 없다"
    kind = {}
    columns = {}
    no_kind = set()
    section = ""
    prev_columns = None
    for line in MEMO_FIXTURE.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
            prev_columns = None
            continue
        # 행의 첫 칸이 레코드 id인 행만 본다. ch10·ch16처럼 장 번호가 두 자리인 id도 잡아야 한다.
        if not line.startswith("| `ch"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rid = cells[0].strip().strip("`")
        if section == FIXTURE_NO_KIND_SECTION:
            no_kind.add(rid)
            continue
        memo_kind = cells[1].split(" (")[0].strip()
        if rid in kind:
            assert kind[rid] == memo_kind, (
                f"{rid}: 메모 두 표가 kind를 다르게 준다({kind[rid]!r}, {memo_kind!r})"
            )
        kind[rid] = memo_kind
        if section == FIXTURE_MEMO_66_SECTION:
            fmt, col_cell = cells[2], cells[3]
            if fmt.startswith("스칼라"):
                columns[rid] = "scalar"
            elif col_cell.startswith("같음") or col_cell.startswith("위"):
                # "같음", "위 지연 표와 같은 열"은 앞 행의 열과 같다.
                # 스칼라 행은 열을 못 물려주므로 prev_columns는 목록 행만 갱신한다.
                assert prev_columns, f"{rid}: '같음'인데 앞 행의 열을 못 읽었다"
                columns[rid] = prev_columns
            else:
                columns[rid] = _column_names(col_cell)
                assert columns[rid], f"{rid}: 메모 열 (단위) cell에서 열 이름을 못 읽었다: {col_cell!r}"
            if isinstance(columns[rid], list):
                prev_columns = columns[rid]
        elif section.startswith(FIXTURE_SERIES_PREFIX) and "ch12" in section:
            if rid == "ch12-stage-time-smollm2-135m-cpu":
                # 조합과 전체 지연은 구조 열이고, 연재 원문은 네 단계 열을 명시한다.
                m = re.search(r"단계 열은 (.+?)다\. 네 열의 합", cells[2])
                assert m, f"{rid}: 단계 열 목록을 읽지 못했다"
                columns[rid] = ["combo", *re.findall(r"`([^`]+)`", m.group(1)), "total"]
            else:
                m = re.search(r"열: (`[^`]+`.+?)(?:\. |$)", cells[2])
                if m:
                    columns[rid] = _column_names(m.group(1))
        elif section.startswith(FIXTURE_SERIES_PREFIX) and "ch04" not in section:
            # ch01~ch03 메모 표에서는 "열 `이름`, ..."이라고 쓴 행만 열 이름을 준다.
            # "토큰열 일치" 같은 낱말 속 "열 "에 걸리지 않게 백틱으로 시작하는지 본다.
            m = re.search(r"열 (`[^`]+`.+)$", cells[2])
            if m:
                columns[rid] = _column_names(m.group(1))
    return kind, columns, no_kind


def test_kinds_match_memo():
    """레코드마다 kind가 메모의 kind와 같다. 메모가 kind를 안 주는 id는 대조에서 뺀다."""
    records = {r["id"]: r for r in _load()["record"]}
    kind, _columns, no_kind = _parse_memo_fixture()
    kind.update(F208_KIND_OVERRIDES)
    covered = (
        set(kind) | no_kind | set(F149_IDS) | set(F198_IDS) | set(CH12_IDS)
        | set(F170_IDS) | set(F178_IDS) | set(F183_IDS) | set(F184_IDS)
        | set(F186_IDS) | set(F187_IDS) | set(F193_IDS) | set(F194_IDS)
        | set(F208_IDS) | set(F222_IDS)
    )
    assert set(records) == covered, (
        f"표와 메모의 id가 다르다: 빠짐 {sorted(covered - set(records))}, "
        f"남음 {sorted(set(records) - covered)}"
    )
    for rid, memo_kind in sorted(kind.items()):
        assert records[rid]["kind"] == memo_kind, (
            f"{rid}: 표 kind {records[rid]['kind']!r} != 메모 kind {memo_kind!r}"
        )


def test_columns_match_memo():
    """메모가 출력 열을 정한 레코드는 열 이름과 개수가 메모와 같다."""
    records = {r["id"]: r for r in _load()["record"]}
    _kind, columns, _no_kind = _parse_memo_fixture()
    columns.update(F208_COLUMN_OVERRIDES)
    checked = 0
    for rid, memo in sorted(columns.items()):
        table_cols = records[rid]["columns"]
        if memo == "scalar":
            assert table_cols == [], (
                f"{rid}: 메모는 스칼라 레코드인데 표에 열이 있다: {table_cols}"
            )
        else:
            assert memo, f"{rid}: 고정 파일이 열 이름 None을 적었다"
            assert len(table_cols) == len(memo), (
                f"{rid}: 열 개수 불일치 표 {table_cols} != 메모 {memo}"
            )
            for table_col, memo_col in zip(table_cols, memo):
                if isinstance(memo_col, list):
                    assert table_col in memo_col, (
                        f"{rid}: 열 {table_col!r}가 메모의 대체 열 {memo_col}에 없다"
                    )
                else:
                    assert table_col == memo_col, (
                        f"{rid}: 열 {table_col!r} != 메모 {memo_col!r}"
                    )
        checked += 1
    assert checked, "메모 열 대조가 한 번도 돌지 않았다"


def test_ch12_memo_fixture_has_current_stage_classification_and_interaction():
    lines = MEMO_FIXTURE.read_text(encoding="utf-8").splitlines()
    stage = next(
        line for line in lines
        if line.startswith("| `ch12-stage-time-smollm2-135m-cpu`")
    )
    assert "블록 저장소와 블록 할당 시간" in stage
    assert "토큰화는 측정 시작 전에 끝나므로 제외" in stage

    interaction_id = "ch12-interaction-smollm2-135m-sharedprefix-cpu"
    interaction = next(
        (line for line in lines if line.startswith(f"| `{interaction_id}`")),
        None,
    )
    assert interaction is not None
    assert "computed (측정 파생, 4.1절)" in interaction
    assert "`inputs` = `ch12-ablation-smollm2-135m-sharedprefix-cpu`" in interaction
    _kind, columns, _no_kind = _parse_memo_fixture()
    assert columns[interaction_id] == ["metric", "median", "min", "max", "sign_changed"]


def test_ch16_fixture_rows_start_with_new_marker():
    section = "series 01 문서 ch16 레코드 표"
    expected_ids = {
        "ch16-metrics-vs-log-smollm2-135m-cpu",
        "ch16-metrics-overhead-smollm2-135m-cpu",
        "ch16-saturation-sweep-smollm2-135m-cpu",
        "ch16-kv-pressure-smollm2-135m-cpu",
    }
    rows = []
    current_section = ""
    for line in MEMO_FIXTURE.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            current_section = line[3:].strip()
            continue
        if current_section != section or not line.startswith("| `ch"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append((cells[0].strip().strip("`"), cells[2]))

    assert sorted(rid for rid, _cell in rows) == sorted(expected_ids)
    for rid, cell in rows:
        assert cell.startswith("**(신규)** "), rid


def test_ch16_record_contracts_match_final_commands():
    records = {r["id"]: r for r in _load()["record"]}
    contracts = {
        "ch16-metrics-vs-log-smollm2-135m-cpu": (
            "python bench/run_ch16_saturation.py --table-out ch16_metrics_vs_log.json",
            ["rate", "n", "completed", "errors", "throughput_req_s", "p95_ttft_ms_log", "p95_ttft_ms_hist", "queue_length_max", "threads"],
            ("도착률에 따라 볼 신호는 `queue_length_max`와 TTFT입니다.", "두 p95 열은 실패한 요청을 뺀 성공 요청만으로 계산합니다."),
        ),
        "ch16-metrics-overhead-smollm2-135m-cpu": (
            "python bench/run_ch16_overhead.py --trace bench/traces/ch08.jsonl --trials 5 --table-out ch16_overhead.json",
            ["metrics", "round", "n", "completed", "errors", "throughput_req_s", "p50_ttft_ms", "p95_ttft_ms", "threads", "delta_metric", "delta_pct_median", "delta_pct_min", "delta_pct_max", "sign_flipped"],
            ("준비 실행 1회", "round_order", "pair_deltas", "원 표본"),
        ),
        "ch16-saturation-sweep-smollm2-135m-cpu": (
            "python bench/run_ch16_saturation.py --trials 5 --table-out ch16_saturation.json",
            ["rate", "n", "completed", "errors", "throughput_req_s", "p95_ttft_ms_log", "p95_ttft_ms_hist", "queue_length_max", "threads"],
            ("도착률에 따라 볼 신호는 `queue_length_max`와 TTFT입니다.", "`errors`가 실패 요청 수이며"),
        ),
        "ch16-kv-pressure-smollm2-135m-cpu": (
            "python bench/run_ch16_kv_pressure.py --trace bench/traces/ch08.jsonl --rates 1,2,4 --kv-budget 16MiB --trials 5 --table-out ch16_kv_pressure.json",
            ["rate", "kv_budget", "n", "completed", "errors", "block_usage_max", "queue_length_max", "preemptions", "recomputed_tokens", "p95_ttft_ms", "threads"],
            ("같은 kv_budget", "len(usage())", "회차별 원 값"),
        ),
    }
    for record_id, (command, columns, note_parts) in contracts.items():
        record = records[record_id]
        assert record["command"] == command, record_id
        assert record["columns"] == columns, record_id
        for part in note_parts:
            assert part in record["note"], (record_id, part)


def test_series_column_contracts_include_inherited_and_structural_columns():
    records = {r["id"]: r for r in _load()["record"]}
    _kind, columns, _no_kind = _parse_memo_fixture()
    expected = {
        "ch04-step-latency-smollm2-135m-cpu": ["position", "mode", "n", "median", ["p95", "max"]],
        "ch04-cache-impl-latency-smollm2-135m-cpu": ["position", "mode", "n", "median", ["p95", "max"]],
        "ch12-flags-equivalence-smollm2-135m-cpu": [
            "combo", "match", "tokens", "prefix_hit_tokens", "prefill_chunks", "effective",
        ],
        "ch12-stage-time-smollm2-135m-cpu": ["combo", "prefill", "decode", "sched", "other", "total"],
        "ch12-amdahl-smollm2-135m-cpu": ["combo", "predicted_speedup", "measured_latency_ratio", "limit_speedup"],
    }
    for rid, memo_columns in expected.items():
        table_columns = records[rid]["columns"]
        assert len(table_columns) == len(memo_columns)
        for table_col, memo_col in zip(table_columns, memo_columns):
            if isinstance(memo_col, list):
                assert table_col in memo_col
            else:
                assert table_col == memo_col
        assert columns[rid] == memo_columns


def _write_ch07_input_fixtures(directory):
    memory_columns = ["stage", "rss_bytes", "allocated_bytes", "reserved_bytes", "plan_bytes", "diff_bytes"]
    memory_document = {
        "columns": [{"name": name} for name in memory_columns],
        "rows": [
            ["loaded", 690692096, 16383586304, 16536043520, 16918341632, -534755328],
            ["prefill", 1193406464, 16534736896, 17811111936, 17119668224, -584931328],
            ["decode", 1244934144, 16534737408, 17811111936, 17119864832, -585127424],
        ],
    }
    plan_columns = [
        "budget", "usable", "weights", "activation_assumed", "overhead_assumed", "kv_cache",
        "max_tokens", "requests_128", "requests_512", "requests_1024", "requests_2048",
    ]
    plan_document = {
        "columns": [{"name": name} for name in plan_columns],
        "rows": [[
            25769803776, 23192823398, 16381470720, 2013265920, 536870912,
            4261183488, 28898, 225, 56, 28, 14,
        ]],
    }
    records = {row["id"]: row for row in _load()["record"]}
    for record_id, document in (
        ("ch07-alloc-breakdown-qwen3-8b-gpu", memory_document),
        ("ch07-plan-qwen3-8b-24gib-model", plan_document),
    ):
        record = {
            "id": record_id,
            "status": "ok",
            "lab": {"commit": "a" * 40},
            "command": records[record_id]["command"],
            "table": document,
        }
        (directory / f"{record_id}.json").write_text(
            json.dumps({"records": [record]}), encoding="utf-8"
        )


def test_computed_table_commands_emit_table_columns(tmp_path):
    """computed이고 --table-out이 있는 명령을 실제로 돌려 낸 열 이름이 표의 열과 같다."""
    _write_ch07_input_fixtures(tmp_path)
    ran = 0
    for r in _load()["record"]:
        if r["kind"] != "computed":
            continue
        command = r["command"]
        if command == NO_COMMAND or "--table-out" not in command:
            continue
        argv = shlex.split(command)
        if argv[0] == "mie":
            cmd = [sys.executable, "-m", "mie.cli", *argv[1:]]
        elif argv[0] == "python":
            cmd = [sys.executable, *argv[1:]]
        else:
            raise AssertionError(f"{r['id']}: 지원하지 않는 명령 시작: {command}")
        out_name = argv[argv.index("--table-out") + 1]
        if r["id"] == "ch12-amdahl-smollm2-135m-cpu":
            stage_columns = ["combo", "prefill", "decode", "sched", "other", "total"]
            stage_doc = {
                "columns": [{"name": name} for name in stage_columns],
                "rows": [["nocache", 8, 4, 2, 6, 20]],
                "meta": {"inputs": r["inputs"], "batch_size": 1},
            }
            payload = {
                "columns": stage_doc["columns"],
                "rows": stage_doc["rows"],
            }
            stage_doc["meta"].update({
                "command": (
                    "python bench/run_ch12_stage_time.py --threads 4 --trials 5 "
                    "--table-out ch12_stage_time.json"
                ),
                "sha256": hashlib.sha256(
                    (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
                ).hexdigest(),
            })
            (tmp_path / "ch12_stage_time.json").write_text(
                json.dumps(stage_doc), encoding="utf-8"
            )
        if r["id"] == "ch12-interaction-smollm2-135m-sharedprefix-cpu":
            from ch12_interaction_fixtures import make_input_document

            ablation_doc = make_input_document()
            ablation_meta = ablation_doc.pop("meta")
            input_name = "ch12_ablation_sharedprefix.json"
            (tmp_path / input_name).write_text(
                json.dumps({
                    "columns": ablation_doc["columns"],
                    "rows": ablation_doc["rows"],
                }),
                encoding="utf-8",
            )
            (tmp_path / (input_name + ".meta.json")).write_text(
                json.dumps(ablation_meta), encoding="utf-8",
            )
        env = {**os.environ, "EVIDENCE_TABLE_DIR": str(tmp_path)}
        result = subprocess.run(
            cmd,
            capture_output=True, text=True, cwd=ROOT, env=env, timeout=600,
        )
        assert result.returncode == 0, (
            f"{r['id']}: 명령 exit {result.returncode}: {result.stderr}"
        )
        doc = json.loads((tmp_path / out_name).read_text(encoding="utf-8"))
        names = [c["name"] for c in doc["columns"]]
        assert names == r["columns"], (
            f"{r['id']}: 돌려 낸 열 {names} != 표 열 {r['columns']}"
        )
        ran += 1
    assert ran, "돌릴 computed --table-out 명령이 하나도 없다"


# --- 티켓 F78: 명령이 "없음"이었던 비 GPU 레코드 6개의 진입점 ---

F78_IDS = [
    "ch01-sampling-example-illustrative",
    "ch02-attn-flops-per-layer-smollm2-135m-model",
    "ch03-gemv-resident-cpu",
    "ch03-gemm-peak-cpu",
    "ch03-ridge-point-cpu",
    "ch03-gemv-intensity-model",
]


def _run_mie(argv, *, env_extra=None, timeout=900):
    env = {**os.environ, **(env_extra or {})}
    return subprocess.run(
        [sys.executable, "-m", "mie.cli", *argv],
        capture_output=True, text=True, cwd=ROOT, env=env, timeout=timeout,
    )


def _run_table_command(rec, extra_argv, tmp_path):
    """레코드 명령을 그대로 두고 $EVIDENCE_TABLE_DIR만 주어 돌려 쓴 JSON을 확인한다.

    증거 수집기는 명령을 바꾸지 않고 EVIDENCE_TABLE_DIR만 주고 돌린 뒤
    $EVIDENCE_TABLE_DIR/<이름>의 JSON을 읽는다. 표에는 columns·rows만 있고
    측정 메타는 표 옆 형제 파일 <이름>.meta.json에 있다(F172, 증거 스키마는
    표 문서에서 columns·rows 외 키를 거부한다). 시험은 그 경로를 그대로 읽는다
    (--table-out을 시험이 덧붙이지 않는다).
    """
    argv = shlex.split(rec["command"]) + list(extra_argv)
    assert argv[0] == "mie", rec["command"]
    assert "--table-out" in argv, f"{rec['id']}: 명령에 --table-out이 없다(증거 수집기가 읽을 수 없다)"
    out_name = argv[argv.index("--table-out") + 1]
    result = _run_mie(argv[1:], env_extra={"EVIDENCE_TABLE_DIR": str(tmp_path)})
    assert result.returncode == 0, f"{rec['id']}: exit {result.returncode}: {result.stderr}"
    path = tmp_path / out_name
    assert path.is_file(), f"{rec['id']}: $EVIDENCE_TABLE_DIR에 {out_name}이(가) 쓰이지 않았다"
    doc = json.loads(path.read_text(encoding="utf-8"))
    expected_keys = {"columns", "rows"}
    assert set(doc) == expected_keys, f"{rec['id']}: 표 JSON의 키가 {expected_keys}가 아니다"
    return doc


def _llc_size_bytes() -> int:
    """CLI와 같은 경로(sysfs)에서 읽은 LLC 바이트 수."""
    from bench import sysinfo

    llc, reason = sysinfo.read_llc(Path("/sys"))
    assert llc is not None, f"LLC를 읽지 못했다: {reason}"
    return llc["size_bytes"]


def test_f78_records_have_commands():
    """F78의 6개 레코드에 명령이 붙었다(아직 '없음'이 아니다)."""
    records = {r["id"]: r for r in _load()["record"]}
    for rid in F78_IDS:
        assert records[rid]["command"] != NO_COMMAND, f"{rid}: 명령이 아직 '없음'이다"


def test_ch09_r1_records_have_executable_commands_and_columns():
    records = {r["id"]: r for r in _load()["record"]}
    step = records["ch09-step-latency-vs-blocksize-smollm2-135m-cpu"]
    assert step["command"] != NO_COMMAND
    assert shlex.split(step["command"])[0] == "mie"
    assert "--step-latency" in shlex.split(step["command"])
    assert step["columns"] == ["block_size", "position", "n", "trials", "median", "max", "kv"]
    waste = records["ch09-waste-contig-vs-paged-model"]
    assert waste["command"] == (
        "mie kv-sim --scenario waste --samples 1 --lengths 6,9,5 --max-length 16 "
        "--current-length 4 --block-size 4 --block-size 8 --block-size 16 "
        "--table-out ch09_waste_model.json"
    )
    waste_argv = shlex.split(waste["command"])
    assert "--lengths" in waste_argv
    assert [value for index, value in enumerate(waste_argv)
            if index > 0 and waste_argv[index - 1] == "--block-size"] == [
        "4", "8", "16",
    ]
    assert waste["columns"] == [
        "block_size", "samples", "length", "max_length", "current_length",
        "reserved", "internal", "external", "paged_internal", "n",
    ]


def test_ch09_fix2_records_use_one_repeated_axis_per_command():
    records = {row["id"]: row for row in _load()["record"]}
    cases = (
        (
            "ch09-max-concurrency-smollm2-135m-cpu", "--kv",
            ["contiguous", "paged"], ["kv"],
        ),
        (
            "ch09-waste-vs-blocksize-cpu", "--block-size",
            ["4", "8", "16", "32"], ["block_size", "kv"],
        ),
        (
            "ch09-preemption-count-smollm2-135m-cpu", "--kv-budget",
            ["70778880B", "35389440B", "17694720B"], ["kv_budget", "kv"],
        ),
    )
    for record_id, option, expected_values, axis_columns in cases:
        record = records[record_id]
        argv = shlex.split(record["command"])
        values = [
            value for index, value in enumerate(argv)
            if index and argv[index - 1] == option
        ]
        assert values == expected_values, record_id
        assert record["columns"][-len(axis_columns):] == axis_columns
        assert "계약만 정한다" not in record["note"]
        assert "측정값은 만들지 않는다" not in record["note"]


def test_ch09_cow_blocks_record_command_and_columns():
    records = {r["id"]: r for r in _load()["record"]}
    record = records["ch09-cow-blocks-cpu"]
    assert record["kind"] == "computed"
    assert "갈라진 횟수" in record["note"]
    assert "답의 수보다 하나 적" in record["note"]
    assert record["command"] == (
        "mie kv-sim --scenario cow-blocks --samples 4 "
        "--table-out ch09_cow_blocks.json"
    )
    assert record["columns"] == [
        "samples", "shared_blocks", "independent_blocks", "used_blocks",
    ]


def _manual_softmax(logits: list[float], temperature: float) -> list[float]:
    """torch 없이 손으로 계산한 softmax(logits/temperature)(float64)."""
    import math

    scaled = [value / temperature for value in logits]
    top = max(scaled)
    exps = [math.exp(value - top) for value in scaled]
    total = sum(exps)
    return [value / total for value in exps]


def test_f78_sampling_example_runs(tmp_path):
    """ch01-sampling-example-illustrative: 레코드 명령 그대로 + EVIDENCE_TABLE_DIR.

    온도 0.5와 2.0의 확률이 apply_temperature 후 softmax와 같다(손계산 값과 대조).
    온도를 무시한 출력이 통과하지 못하게 온도별 분포 차이를 함께 단언한다(뮤턴트 O2).
    """
    from mie.sampling import SAMPLING_EXAMPLE_LOGITS, SAMPLING_EXAMPLE_TEMPERATURES

    records = {r["id"]: r for r in _load()["record"]}
    rec = records["ch01-sampling-example-illustrative"]
    doc = _run_table_command(rec, [], tmp_path)
    assert [c["name"] for c in doc["columns"]] == rec["columns"]
    rows = doc["rows"]
    assert rows, "행이 없다"
    by_temp: dict[float, dict[float, float]] = {}
    for temp, logit, prob in rows:
        by_temp.setdefault(float(temp), {})[float(logit)] = float(prob)
    assert sorted(by_temp) == sorted(SAMPLING_EXAMPLE_TEMPERATURES), sorted(by_temp)
    for temperature, probs in sorted(by_temp.items()):
        assert len(probs) == 5, f"온도 {temperature}의 로짓은 5개다"
        # 표 값은 소수 6자리로 반올림하므로 오차는 0.5e-6을 넘지 않는다.
        assert abs(sum(probs.values()) - 1.0) < 5e-6, f"온도 {temperature} 확률의 합은 1이다"
        expected = _manual_softmax(SAMPLING_EXAMPLE_LOGITS, temperature)
        for logit, want in zip(SAMPLING_EXAMPLE_LOGITS, expected):
            assert abs(probs[logit] - want) < 1e-6, (
                f"온도 {temperature} 로짓 {logit}: 표 {probs[logit]} != 손계산 {want}"
            )
    # 온도 0.5와 2.0의 분포는 실제로 다르다(온도를 무시하면 둘이 같아져 실패한다).
    # 가장 큰 로짓의 확률은 온도가 낮을수록 커진다.
    top_logit = max(SAMPLING_EXAMPLE_LOGITS)
    assert by_temp[0.5][top_logit] > by_temp[2.0][top_logit], (by_temp[0.5], by_temp[2.0])
    assert abs(by_temp[0.5][top_logit] - by_temp[2.0][top_logit]) > 0.05, (by_temp[0.5], by_temp[2.0])


def test_f78_attn_flops_per_layer_runs(tmp_path):
    """ch02-attn-flops-per-layer-…: 레이어당 어텐션 FLOPs = 4·n_ctx·H_q·d(config 대조)."""
    records = {r["id"]: r for r in _load()["record"]}
    rec = records["ch02-attn-flops-per-layer-smollm2-135m-model"]
    argv = shlex.split(rec["command"])
    doc = _run_table_command(rec, [], tmp_path)
    assert [c["name"] for c in doc["columns"]] == rec["columns"]
    # 메모 3.2절: attention 항(4·L·n_ctx·H_q·d, 전체 레이어 합)을 레이어 수로 나눈 값.
    from transformers import AutoConfig

    from mie.models import snapshot

    config = AutoConfig.from_pretrained(snapshot("smollm2-135m", config_only=True))
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    n_ctx_list = [int(p) for p in argv[argv.index("--n-ctx-list") + 1].split(",")]
    assert [row[0] for row in doc["rows"]] == n_ctx_list
    for n_ctx, per_layer in doc["rows"]:
        assert per_layer == 4 * n_ctx * config.num_attention_heads * head_dim, (n_ctx, per_layer)


def test_f78_gemv_resident_runs(tmp_path):
    """ch03-gemv-resident-cpu: 레코드 명령 그대로(스윕 없음 → resident 최대 변 한 행).

    M=1에서 workset = (2·side + side²)·4 바이트, GFLOP/s = 2·M·side²/시간이 맞는지
    workset/llc 열과 GFLOP/s·GB/s 열의 비로 단언한다(뮤턴트 O3·O5: 한쪽만 2배가
    되면 두 단언이 모두 어긋난다).
    """
    from bench.run_ch03_gemm import ELEM_BYTES, sweep_sides

    records = {r["id"]: r for r in _load()["record"]}
    rec = records["ch03-gemv-resident-cpu"]
    doc = _run_table_command(rec, [], tmp_path)
    assert [c["name"] for c in doc["columns"]] == rec["columns"]
    assert doc["rows"], "행이 없다"
    llc_bytes = _llc_size_bytes()
    side = sweep_sides(llc_bytes, mode="resident")[-1]
    assert len(doc["rows"]) == 1, f"--sweep이 아닌 명령은 행 하나여야 하다: {doc['rows']}"
    m, gflops, gbps, ratio_llc = doc["rows"][0]
    assert m == 1, f"M=1(GEMV)이어야 하다: {doc['rows'][0]}"
    assert gflops > 0 and gbps > 0, doc["rows"][0]
    # workset = (M·K + K·N + M·N)·b, K = N = side, M = 1.
    workset = (m * side + side * side + m * side) * ELEM_BYTES
    # workset/llc 열은 소수 3자리 반올림이므로 1% 이내의 오차를 본다.
    assert abs(ratio_llc * llc_bytes - workset) / workset < 0.01, (ratio_llc, workset)
    # GFLOP/s = 2·M·side²/시간, GB/s = workset/시간이므로 비 = 2·M·side²/workset.
    # 두 열은 같은 시간으로 나눈 값이라 시간(중앙값 ns)은 약분된다. 3자리 반올림 오차를 고려해 3%로 둔다.
    expected_ratio = (2 * m * side * side) / workset
    assert abs(gflops / gbps - expected_ratio) / expected_ratio < 0.03, (gflops, gbps, expected_ratio)


def test_f78_gemm_peak_runs(tmp_path):
    """ch03-gemm-peak-cpu: 레코드 명령 그대로(스윕 없음 → llc 최대 정사각 변 한 행).

    정사각(M = K = N = side)에서 workset = 3·side²·4 바이트,
    GFLOP/s = 2·side³/시간이 맞는지 workset/llc 열과 두 성능 열의 비로 단언한다(뮤턴트 O3·O5).
    """
    from bench.run_ch03_gemm import ELEM_BYTES, sweep_sides

    records = {r["id"]: r for r in _load()["record"]}
    rec = records["ch03-gemm-peak-cpu"]
    doc = _run_table_command(rec, [], tmp_path)
    assert [c["name"] for c in doc["columns"]] == rec["columns"]
    assert doc["rows"], "행이 없다"
    llc_bytes = _llc_size_bytes()
    side = sweep_sides(llc_bytes, mode="llc")[-1]
    assert len(doc["rows"]) == 1, f"--sweep이 아닌 명령은 행 하나여야 하다: {doc['rows']}"
    m, gflops, gbps, ratio_llc = doc["rows"][0]
    assert m == side, f"정사각 GEMM이어야 하다(M = side = {side}): {doc['rows'][0]}"
    assert gflops > 0 and gbps > 0, doc["rows"][0]
    # workset = (M·K + K·N + M·N)·b, M = K = N = side → 3·side²·4.
    workset = (m * side + side * side + m * side) * ELEM_BYTES
    assert abs(ratio_llc * llc_bytes - workset) / workset < 0.01, (ratio_llc, workset)
    expected_ratio = (2 * m * side * side) / workset
    assert abs(gflops / gbps - expected_ratio) / expected_ratio < 0.03, (gflops, gbps, expected_ratio)


def test_f78_ridge_point_runs():
    """ch03-ridge-point-cpu: π/β. 자리표시자를 작은 값(π=8, β=4)으로 채워 돌린다."""
    records = {r["id"]: r for r in _load()["record"]}
    command = records["ch03-ridge-point-cpu"]["command"]
    assert "<GFLOP/s>" in command and "<traffic GB/s>" in command, command
    command = command.replace("<GFLOP/s>", "8").replace("<traffic GB/s>", "4")
    result = _run_mie(shlex.split(command)[1:])
    assert result.returncode == 0, result.stderr
    doc = json.loads(result.stdout.strip().splitlines()[-1])
    assert doc["value"] == 2.0, doc
    assert doc["unit"] == "FLOP/byte", doc


def test_f78_gemv_intensity_runs(tmp_path):
    """ch03-gemv-intensity-model: dtype별 M=1 연산 강도(2/b). fp32 0.5, bf16 1.0."""
    records = {r["id"]: r for r in _load()["record"]}
    rec = records["ch03-gemv-intensity-model"]
    doc = _run_table_command(rec, [], tmp_path)
    assert [c["name"] for c in doc["columns"]] == rec["columns"]
    values = {row[0]: row[1] for row in doc["rows"]}
    assert values.get("fp32") == 0.5, values
    assert values.get("bf16") == 1.0, values



def test_records_toml_has_final_newline():
    assert RECORDS_TOML.read_bytes().endswith(b"\n")


def test_ch15_passkey_record_marks_yarn_overview_scale():
    records = {r["id"]: r for r in _load()["record"]}
    note = records["ch15-passkey-smollm2-135m-cpu"]["note"]
    assert "yarn" in note
    assert "개관용 제곱근" in note


def test_f193_notes_keep_restored_input_and_comparison_reason():
    records = {r["id"]: r for r in _load()["record"]}
    record_ids = [
        "ch10-itl-p95-chunked-smollm2-135m-cpu",
        "ch10-ttft-long-chunked-smollm2-135m-cpu",
        "ch10-serving-qwen3-8b-gpu",
    ]
    for record_id in record_ids:
        note = records[record_id]["note"]
        assert "1024토큰" in note
        assert "SmolLM2-135M 문맥 8192토큰" in note
        assert "Qwen3-8B 문맥 40960토큰" in note
        assert "예산 512·256·64" in note
        assert "2·4·16" in note
        assert "2048→1024→640→544→520" not in note
        assert "5분" not in note
        assert "축소" not in note


def test_f222_warmup_time_record_contract():
    record = {r["id"]: r for r in _load()["record"]}["ch03-warmup-time-cpu"]
    assert record["kind"] == "measured"
    assert record["command"] == (
        "mie bench warmup --by-time --threads 4 --trials 5 --table-out warmup_time.json"
    )
    assert record["unit"] == "us"
    assert record["columns"] == ["warmup_s", "warmup_calls", "median_us", "GFLOP/s"]
    assert "30회" in record["note"]
    assert "1초" in record["note"]


def test_f222_ch03_records_note_effective_warmup():
    records = {r["id"]: r for r in _load()["record"]}
    record_ids = [
        "ch03-copy-bw-cpu",
        "ch03-gemm-sweep-llc-cpu",
        "ch03-gemv-resident-cpu",
        "ch03-gemv-llc-cpu",
        "ch03-gemm-m-sweep-resident-cpu",
        "ch03-gemm-m-sweep-llc-cpu",
        "ch03-gemv-rotate-cpu",
        "ch03-gemm-peak-cpu",
    ]
    for record_id in record_ids:
        note = records[record_id]["note"]
        assert "최소 1초" in note, record_id
        assert "0.05" in note, record_id
        assert "min_warmup_s" in note, record_id
    assert "required" in records["ch03-gemv-rotate-cpu"]["note"]
