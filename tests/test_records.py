"""증거 레코드 진입점 표(bench/records.toml) 검사.

장 태그 기준의 설계 메모(3.6절 ch01, 4.6절 ch02, 5.4절 ch03, 6.6절 ch04)에 나오는
레코드 id 전부가 표에 있어야 한다(빠짐 0, 남음 0, 중복 0). 각 행은 id, kind, 명령,
단위, 출력 열을 가진다. 명령이 아직 없는 레코드는 명령을 "없음"으로 적는다.

메모의 id 목록은 아래 MEMO_IDS에 그대로 옮겨 적었다. 메모의 id가 바뀌면 이 목록과
표와 함께 고쳐야 한다.

표의 kind와 출력 열 이름은 메모 표를 그대로 옮긴 고정 파일
(tests/fixtures/memo_record_tables.md)과 대조한다. 메모 파일이 lab 저장소에
없으므로 고정 파일을 두며, 출처 경로와 커밋은 그 파일 머리에 적었다. computed
레코드 중 표를 내는 명령은 실제로 돌려 낸 열 이름과 표의 열을 대조한다.
"""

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
        if not line.startswith("| `ch0"):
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
    covered = set(kind) | no_kind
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


def test_computed_table_commands_emit_table_columns(tmp_path):
    """computed이고 --table-out이 있는 명령을 실제로 돌려 낸 열 이름이 표의 열과 같다."""
    ran = 0
    for r in _load()["record"]:
        if r["kind"] != "computed":
            continue
        command = r["command"]
        if command == NO_COMMAND or "--table-out" not in command:
            continue
        argv = shlex.split(command)
        assert argv[0] == "mie", f"{r['id']}: mie로 시작하는 명령이 아니다: {command}"
        out_name = argv[argv.index("--table-out") + 1]
        env = {**os.environ, "EVIDENCE_TABLE_DIR": str(tmp_path)}
        result = subprocess.run(
            [sys.executable, "-m", "mie.cli", *argv[1:]],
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
