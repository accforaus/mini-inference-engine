"""kb evidence CLI 출력 계약 시험(티켓 F172).

kb 쪽 계약은 바꾸지 않고 lab 쪽 출력과 records.toml을 맞춘다. 계약 근거는
증거 수집 도구의 소스(evidence.py)와 증거 스키마(evidence.schema.json)의
파일:줄이다.

- stdout 모드: 수집 도구는 명령 stdout의 마지막(비어 있지 않은) 줄을
  JSON 객체로 파싱한다. `value`가 있어야 하고 유한한 숫자여야 하며(bool 제외),
  `stats`가 있으면 키는 n/mean/std/min/max/p50/p95/p99만 허용이다
  (evidence.py 285-299 `_parse_last_line`).
- 표 모드: 수집 도구에 `--table-from <이름>`을 주면 EVIDENCE_TABLE_DIR 임시
  디렉터리를 만들어 명령에 넘기고(evidence.py 613-638), 그 안의 표 파일을
  읽어 `table`에 넣는다(evidence.py 511-525 `_read_table_file`). 표 문서는
  `columns`와 `rows`만 허용한다(schemas/evidence.schema.json의 table
  additionalProperties false). 행 길이는 열 수와 같고 열 이름은 중복되지
  않는다(evidence.py 86-98 `_table_errors`). 표 레코드는 `value: null`이고
  `stats`가 없다.
- 레코드 안에 meta를 넣을 자리는 없다: env는 CLI가 호스트에서 collect_env로
  만들고(evidence.py 247-271), 마지막 줄 파서는 value·stats만 읽으며
  (285-299), note는 작성자 --note·CLI 실패 사유·작업 트리 변경 메모 전용이다
  (674-682). 그래서 lab의 메타는 표 옆 형제 파일 `<표 이름>.meta.json`으로
  쓴다(mie/report.py write_table). 수집 도구가 만드는 임시 디렉터리는 실행 후
  사라지므로(637-638행) 형제 파일도 함께 사라진다. 재현성은 레코드의
  command·env·lab.commit이 보장한다.

각 시험은 records.toml의 명령을 그대로(shlex.split, 셸 없음, cwd=저장소
루트, 수집 도구와 같은 방식) subprocess로 실행한다. 표 6개는
EVIDENCE_TABLE_DIR을 주고 표 파일과 형제 meta 파일을 검사하고, stdout 10개는
마지막 줄이 계약 JSON이 되고 주값(레코드 unit의 대표 열)과 같은지 검사한다.
주값 고정은 뮤턴트(주값 열 변경, 주값 줄 제거, 마지막 줄 뒤 추가 출력,
표 JSON만 출력으로 되돌리기)를 잡는다.
"""

import json
import math
import os
import shlex
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# evidence.py _parse_last_line(285-299)의 stats 화이트리스트.
STATS_WHITELIST = {"n", "mean", "std", "min", "max", "p50", "p95", "p99"}

# 수집 도구가 표 파일을 읽는 방식으로 시험도 그렇게 한다. 각 명령의 시간 여유.
TIMEOUT = 3600


def _records():
    with open(ROOT / "bench" / "records.toml", "rb") as stream:
        return {record["id"]: record for record in tomllib.load(stream)["record"]}


def _table_errors(table) -> list[str]:
    """evidence.py 86-98 `_table_errors`의 옮긴 형태."""
    if not isinstance(table, dict) or not isinstance(table.get("columns"), list) \
            or not isinstance(table.get("rows"), list):
        return []
    errors = []
    names = [c.get("name") for c in table["columns"] if isinstance(c, dict)]
    dup = sorted({n for n in names if isinstance(n, str) and names.count(n) > 1})
    if dup:
        errors.append(f"table/columns: 열 이름이 겹침: {', '.join(dup)}")
    for i, row in enumerate(table["rows"]):
        if isinstance(row, list) and len(row) != len(table["columns"]):
            errors.append(f"table/rows/{i}: 칸 수 {len(row)} 가 열 수 "
                          f"{len(table['columns'])} 와 다름")
    return errors


def _run(rec, env_extra=None):
    argv = shlex.split(rec["command"])
    assert rec["command"] != "없음", f"{rec['id']}: 명령이 없다"
    env = {**os.environ, **(env_extra or {})}
    return subprocess.run(argv, cwd=ROOT, capture_output=True, text=True,
                          timeout=TIMEOUT, env=env)


def _assert_table_record(rec, tmp_path):
    """표 모드 계약: 표 파일은 columns·rows만, 형제 meta 파일이 있다."""
    argv = shlex.split(rec["command"])
    assert "--table-out" in argv, rec["command"]
    name = argv[argv.index("--table-out") + 1]
    result = _run(rec, env_extra={"EVIDENCE_TABLE_DIR": str(tmp_path)})
    assert result.returncode == 0, f"{rec['id']}: 종료 코드 {result.returncode}: {result.stderr}"
    path = tmp_path / name
    assert path.is_file(), f"{rec['id']}: $EVIDENCE_TABLE_DIR에 {name} 이(가) 없다"
    doc = json.loads(path.read_text(encoding="utf-8"))
    # schemas/evidence.schema.json: table은 columns·rows만 허용(additionalProperties false).
    assert set(doc) == {"columns", "rows"}, \
        f"{rec['id']}: 표 문서 키가 {{columns, rows}}가 아니다: {sorted(doc)}"
    assert _table_errors(doc) == [], f"{rec['id']}: {_table_errors(doc)}"
    # meta는 계약상 자리가 없으므로 표 옆 형제 파일로 쓴다(mie/report.py write_table).
    sibling = tmp_path / (name + ".meta.json")
    assert sibling.is_file(), f"{rec['id']}: 형제 meta 파일 {name}.meta.json 이(가) 없다"
    meta = json.loads(sibling.read_text(encoding="utf-8"))
    assert isinstance(meta, dict) and meta, f"{rec['id']}: 형제 meta가 객체가 아니거나 비어 있다"
    return doc


def _last_line_object(stdout: str) -> dict:
    """evidence.py 285-299 `_parse_last_line`의 옮긴 형태(값 검사까지)."""
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    assert lines, "stdout 이 비어 있음"
    obj = json.loads(lines[-1])
    assert isinstance(obj, dict), "마지막 줄이 JSON 객체가 아님"
    value = obj.get("value")
    assert not isinstance(value, bool) and isinstance(value, (int, float)), \
        f"value 가 유한한 숫자가 아님: {value!r}"
    assert math.isfinite(value), f"value 가 유한하지 않음: {value!r}"
    stats = obj.get("stats")
    if stats is not None:
        assert isinstance(stats, dict), "stats 가 객체가 아님"
        assert set(stats) <= STATS_WHITELIST, \
            f"stats 키가 화이트리스트 밖: {sorted(set(stats) - STATS_WHITELIST)}"
    return obj


def _assert_stdout_record(rec, pin):
    """stdout 모드 계약: 마지막 줄이 계약 JSON이고 주값이 레코드 대표 열과 같다."""
    result = _run(rec)
    assert result.returncode == 0, f"{rec['id']}: 종료 코드 {result.returncode}: {result.stderr}"
    obj = _last_line_object(result.stdout)
    pin(obj, result.stdout)
    return obj


def _json_rows(stdout: str, key: str) -> list[dict]:
    """stdout에서 key를 가진 JSON 객체 행들을 모은다(출력 순서 그대로).

    pytest -s 출력은 파일 경로 접두사가 줄 앞에 붙을 수 있으므로 줄의 첫
    "{"부터 파싱한다(run_ch11_distribution.py의 _chi2_from_pytest_output과 같은 방식).
    """
    rows = []
    for line in stdout.splitlines():
        start = line.find("{")
        if start < 0:
            continue
        try:
            obj = json.loads(line[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and key in obj:
            rows.append(obj)
    return rows


TABLE_IDS = [
    "ch06-peak-mem-naive-cpu",
    "ch06-peak-mem-tiled-cpu",
    "ch07-rss-breakdown-smollm2-135m-cpu",
    "ch09-max-concurrency-smollm2-135m-cpu",
    "ch09-waste-vs-blocksize-cpu",
    "ch12-flags-equivalence-smollm2-135m-cpu",
]


# --- Q1 그룹: 표 파일에서 meta 제외(형제 파일) ---

def test_contract_ch06_peak_mem_naive_cpu(tmp_path):
    _assert_table_record(_records()["ch06-peak-mem-naive-cpu"], tmp_path)


def test_contract_ch06_peak_mem_tiled_cpu(tmp_path):
    _assert_table_record(_records()["ch06-peak-mem-tiled-cpu"], tmp_path)


def test_contract_ch07_rss_breakdown_smollm2_135m_cpu(tmp_path):
    _assert_table_record(_records()["ch07-rss-breakdown-smollm2-135m-cpu"], tmp_path)


def test_contract_ch09_max_concurrency_smollm2_135m_cpu(tmp_path):
    _assert_table_record(_records()["ch09-max-concurrency-smollm2-135m-cpu"], tmp_path)


def test_contract_ch09_waste_vs_blocksize_cpu(tmp_path):
    _assert_table_record(_records()["ch09-waste-vs-blocksize-cpu"], tmp_path)


def test_contract_ch12_flags_equivalence_smollm2_135m_cpu(tmp_path):
    _assert_table_record(_records()["ch12-flags-equivalence-smollm2-135m-cpu"], tmp_path)


# --- Q2~Q7: stdout 주값 ---

def test_contract_ch10_hit_rate_cpu():
    """주값: hit_rate(unit ratio). 같은 줄의 hit_rate와 같아야 한다."""
    def pin(obj, stdout):
        assert obj["value"] == obj["hit_rate"], \
            f"value {obj['value']} 가 hit_rate {obj['hit_rate']} 와 다름"
    _assert_stdout_record(_records()["ch10-hit-rate-cpu"], pin)


def test_contract_ch11_distribution_test_cpu():
    """주값: chi2(unit chi2). 시험이 낸 chi2 줄과 같아야 한다.

    pytest 요약 줄이 마지막에 오므로 래퍼 bench/run_ch11_distribution.py가
    마지막 줄에 value를 낸다(evidence.py 285-299: 마지막 줄만 읽는다).
    """
    def pin(obj, stdout):
        chi2_rows = _json_rows(stdout, "chi2")
        assert len(chi2_rows) == 1, f"chi2 줄이 1개가 아니다: {len(chi2_rows)}"
        assert obj["value"] == chi2_rows[0]["chi2"], \
            f"value {obj['value']} 가 chi2 {chi2_rows[0]['chi2']} 와 다름"
    _assert_stdout_record(_records()["ch11-distribution-test-cpu"], pin)


def test_contract_ch11_acceptance_smollm2_360m_135m_cpu():
    """주값: 첫 행(gamma=1, temperature=0)의 acceptance(unit ratio)."""
    def pin(obj, stdout):
        rows = _json_rows(stdout, "acceptance")
        assert rows, "acceptance 행이 없다"
        first = rows[0]
        assert first["gamma"] == 1 and first["temperature"] == 0, \
            f"첫 행이 (gamma=1, temperature=0)이 아니다: {first}"
        assert obj["value"] == first["acceptance"], \
            f"value {obj['value']} 가 첫 행 acceptance {first['acceptance']} 와 다름"
    _assert_stdout_record(_records()["ch11-acceptance-smollm2-360m-135m-cpu"], pin)


def test_contract_ch11_tokens_per_verify_smollm2_360m_135m_cpu():
    """주값: 첫 행( gamma=1, temperature=0)의 tokens_per_verify(unit token)."""
    def pin(obj, stdout):
        rows = _json_rows(stdout, "tokens_per_verify")
        assert rows, "tokens_per_verify 행이 없다"
        first = rows[0]
        assert first["gamma"] == 1 and first["temperature"] == 0, \
            f"첫 행이 (gamma=1, temperature=0)이 아니다: {first}"
        assert obj["value"] == first["tokens_per_verify"], \
            f"value {obj['value']} 가 첫 행 tokens_per_verify {first['tokens_per_verify']} 와 다름"
    _assert_stdout_record(_records()["ch11-tokens-per-verify-smollm2-360m-135m-cpu"], pin)


def test_contract_ch14_regex_valid_rate_smollm2_135m_cpu():
    """주값: 제약 행(regex 제약이 걸린 행)의 valid_rate(unit ratio).

    unconstrained 행(첫 행)은 대조용이며 주값이 되면 안 된다.
    행 순서는 코드가 정한다(bench/run_ch14_structured.py:
    ("unconstrained", "constrained") 순서). 표 JSON만 출력하면 마지막 줄
    파싱이 실패해야 한다(뮤턴트: 표 JSON만으로 되돌리기).
    """
    def pin(obj, stdout):
        names = [column["name"] for column in obj["columns"]]
        constraint_col = names.index("constraint")
        rate_col = names.index("valid_rate")
        assert obj["rows"][0][constraint_col] == "unconstrained", \
            f"첫 행이 unconstrained가 아니다: {obj['rows'][0]}"
        constrained = [row for row in obj["rows"]
                       if row[constraint_col] == "constrained"]
        assert len(constrained) == 1, \
            f"제약 행이 1개가 아니다: {obj['rows']}"
        assert obj["value"] == constrained[0][rate_col], \
            f"value {obj['value']} 가 제약 행 valid_rate {constrained[0][rate_col]} 와 다름"
    _assert_stdout_record(_records()["ch14-regex-valid-rate-smollm2-135m-cpu"], pin)


def test_contract_ch15_rope_wavelength_smollm2_135m_model():
    """주값: 첫 행의 wavelength(unit token, ch15-rope-wavelength 레코드 표의 wavelength 열)."""
    def pin(obj, stdout):
        assert obj["rows"], "rope 행이 없다"
        assert obj["value"] == obj["rows"][0]["wavelength"], \
            f"value {obj['value']} 가 첫 행 wavelength {obj['rows'][0]['wavelength']} 와 다름"
    _assert_stdout_record(_records()["ch15-rope-wavelength-smollm2-135m-model"], pin)


def test_contract_ch15_passkey_smollm2_135m_cpu():
    """주값: 첫 행(length 64, rope none, policy full)의 accuracy(unit accuracy).

    행 순서는 코드상 length → rope_scaling → policy 루프 순서다. 마지막 줄
    뒤에 요약 줄이 추가되면 마지막 줄 파싱이 실패해야 한다(뮤턴트).
    """
    def pin(obj, stdout):
        rows = obj["rows"]
        assert rows, "passkey 행이 없다"
        assert rows[0]["length"] == 64 and rows[0]["policy"] == "full", \
            f"첫 행이 (length=64, policy=full)이 아니다: {rows[0]}"
        assert obj["value"] == rows[0]["accuracy"], \
            f"value {obj['value']} 가 첫 행 accuracy {rows[0]['accuracy']} 와 다름"
    _assert_stdout_record(_records()["ch15-passkey-smollm2-135m-cpu"], pin)


def test_contract_ch15_passkey_policy_smollm2_135m_cpu():
    """주값: 첫 행(length 64, rope none, policy full)의 accuracy(unit accuracy)."""
    def pin(obj, stdout):
        rows = obj["rows"]
        assert rows, "passkey 행이 없다"
        assert rows[0]["length"] == 64 and rows[0]["policy"] == "full", \
            f"첫 행이 (length=64, policy=full)이 아니다: {rows[0]}"
        assert obj["value"] == rows[0]["accuracy"], \
            f"value {obj['value']} 가 첫 행 accuracy {rows[0]['accuracy']} 와 다름"
    _assert_stdout_record(_records()["ch15-passkey-policy-smollm2-135m-cpu"], pin)


def test_contract_ch15_ppl_vs_length_smollm2_135m_cpu():
    """주값: 첫 행(length 32, policy full)의 ppl(unit ppl)."""
    def pin(obj, stdout):
        rows = obj["rows"]
        assert rows, "ppl 행이 없다"
        assert rows[0]["length"] == 32 and rows[0]["policy"] == "full", \
            f"첫 행이 (length=32, policy=full)이 아니다: {rows[0]}"
        assert obj["value"] == rows[0]["ppl"], \
            f"value {obj['value']} 가 첫 행 ppl {rows[0]['ppl']} 와 다름"
    _assert_stdout_record(_records()["ch15-ppl-vs-length-smollm2-135m-cpu"], pin)


def test_contract_ch15_kv_bytes_policy_smollm2_135m_cpu():
    """주값: 첫 행(policy full)의 nbytes(unit B)."""
    def pin(obj, stdout):
        rows = obj["rows"]
        assert rows, "kv-bytes 행이 없다"
        assert rows[0]["policy"] == "full", f"첫 행이 policy full이 아니다: {rows[0]}"
        assert obj["value"] == rows[0]["nbytes"], \
            f"value {obj['value']} 가 첫 행 nbytes {rows[0]['nbytes']} 와 다름"
    _assert_stdout_record(_records()["ch15-kv-bytes-policy-smollm2-135m-cpu"], pin)