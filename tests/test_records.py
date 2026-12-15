"""증거 레코드 진입점 표(bench/records.toml) 검사.

장 태그 기준의 설계 메모(3.6절 ch01, 4.6절 ch02, 5.4절 ch03, 6.6절 ch04)에 나오는
레코드 id 전부가 표에 있어야 한다(빠짐 0, 남음 0, 중복 0). 각 행은 id, kind, 명령,
단위, 출력 열을 가진다. 명령이 아직 없는 레코드는 명령을 "없음"으로 적는다.

메모의 id 목록은 아래 MEMO_IDS에 그대로 옮겨 적었다. 메모의 id가 바뀌면 이 목록과
표와 함께 고쳐야 한다.
"""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORDS_TOML = ROOT / "bench" / "records.toml"

KINDS = {"measured", "computed", "illustrative"}
NO_COMMAND = "없음"

# 메모 3.6절(ch01 6개), 4.6절(ch02 6개), 5.4절(ch03 10개), 6.6절(ch04 11개). 총 33개.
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
]


def _load():
    with open(RECORDS_TOML, "rb") as f:
        return tomllib.load(f)


def test_table_exists_and_has_records():
    assert RECORDS_TOML.is_file(), f"{RECORDS_TOML} 이(가) 없다"
    records = _load().get("record", [])
    assert records, "표에 record 행이 하나도 없다"


def test_ids_match_memo_exactly():
    """표의 id가 메모의 id와 같다: 빠짐 0, 남음 0, 중복 0."""
    records = _load()["record"]
    ids = [r["id"] for r in records]
    missing = sorted(set(MEMO_IDS) - set(ids))
    extra = sorted(set(ids) - set(MEMO_IDS))
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    assert not missing, f"표에 없는 메모 id(빠짐): {missing}"
    assert not extra, f"메모에 없는 표 id(남음): {extra}"
    assert not duplicates, f"중복된 id: {duplicates}"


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


def test_command_is_relative_or_absent():
    """명령은 저장소 기준 상대 경로 또는 설치된 진입점 이름만 쓴다(홈 경로 금지)."""
    for r in _load()["record"]:
        command = r["command"]
        if command == NO_COMMAND:
            continue
        assert not command.startswith("/"), f"{r['id']}: 명령에 절대 경로가 있다: {command}"
        assert "://" not in command, f"{r['id']}: 명령에 URL이 있다: {command}"