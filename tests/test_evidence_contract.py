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

예외: F170 표 레코드 3개(ch11-speedup-vs-batch-vllm·sglang,
ch12-vs-sglang, 모두 GPU 명령)는 subprocess로 돌릴 수 없어 프로세스 안에서
GPU 확인·측정을 스텁으로 바꾸고 같은 표 계약 검사를 돌린다(파일 끝 부분).
"""

import json
import math
import os
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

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


def _record_argv_with_trials(rec, trials):
    argv = shlex.split(rec["command"])
    index = argv.index("--trials")
    argv[index + 1] = str(trials)
    return argv


def _run(rec, env_extra=None, argv=None):
    assert rec["command"] != "없음", f"{rec['id']}: 명령이 없다"
    if argv is None:
        argv = shlex.split(rec["command"])
    env = {**os.environ, **(env_extra or {})}
    # Record commands invoke the `mie` console script, not `python -m mie.cli`.
    # Keep the current virtualenv's bin directory visible to subprocesses.
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    return subprocess.run(argv, cwd=ROOT, capture_output=True, text=True,
                          timeout=TIMEOUT, env=env)


def _assert_table_record(rec, tmp_path, argv=None):
    """표 모드 계약: 표 파일은 columns·rows만, 형제 meta 파일이 있다."""
    if argv is None:
        argv = shlex.split(rec["command"])
    assert "--table-out" in argv, rec["command"]
    name = argv[argv.index("--table-out") + 1]
    result = _run(rec, env_extra={"EVIDENCE_TABLE_DIR": str(tmp_path)}, argv=argv)
    assert result.returncode == 0, f"{rec['id']}: 종료 코드 {result.returncode}: {result.stderr}"
    return _assert_table_files(tmp_path, name, rec["id"])


def _assert_table_files(table_dir, name, rec_id):
    """쓰어진 표 파일과 형제 meta를 표 모드 계약으로 검사한다.

    subprocess로 돌는 레코드(위)와 GPU 없는 fixture로 돌는 F170 레코드(아래)가
    함께 쓴다.
    """
    path = table_dir / name
    assert path.is_file(), f"{rec_id}: $EVIDENCE_TABLE_DIR에 {name} 이(가) 없다"
    doc = json.loads(path.read_text(encoding="utf-8"))
    # schemas/evidence.schema.json: table은 columns·rows만 허용(additionalProperties false).
    assert set(doc) == {"columns", "rows"}, \
        f"{rec_id}: 표 문서 키가 {{columns, rows}}가 아니다: {sorted(doc)}"
    assert _table_errors(doc) == [], f"{rec_id}: {_table_errors(doc)}"
    # meta는 계약상 자리가 없으므로 표 옆 형제 파일로 쓴다(mie/report.py write_table).
    sibling = table_dir / (name + ".meta.json")
    assert sibling.is_file(), f"{rec_id}: 형제 meta 파일 {name}.meta.json 이(가) 없다"
    meta = json.loads(sibling.read_text(encoding="utf-8"))
    assert isinstance(meta, dict) and meta, f"{rec_id}: 형제 meta가 객체가 아니거나 비어 있다"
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


def test_record_argv_with_trials_changes_only_trial_count():
    rec = _records()["ch09-waste-vs-blocksize-cpu"]
    original = shlex.split(rec["command"])
    index = original.index("--trials")
    assert original[index + 1] == "5"

    argv = _record_argv_with_trials(rec, 2)

    assert argv[index] == "--trials"
    assert argv[index + 1] == "2"
    assert argv[:index] == original[:index]
    assert argv[index + 2:] == original[index + 2:]


def test_run_keeps_symlinked_python_bin_in_path(monkeypatch, tmp_path):
    target = Path(sys.executable).resolve()
    link = tmp_path / "venv" / "bin" / "python"
    link.parent.mkdir(parents=True)
    link.symlink_to(target)
    monkeypatch.setattr(sys, "executable", str(link))
    captured = {}

    def fake_run(argv, **kwargs):
        captured.update(kwargs)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    _run({"id": "symlinked-python", "command": "python -c 'pass'"})

    assert captured["env"]["PATH"].split(os.pathsep)[0] == str(link.parent)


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
    rec = _records()["ch09-waste-vs-blocksize-cpu"]
    original = shlex.split(rec["command"])
    index = original.index("--trials")
    assert original[index + 1] == "5"
    argv = _record_argv_with_trials(rec, 2)

    _assert_table_record(rec, tmp_path, argv=argv)

    name = argv[argv.index("--table-out") + 1]
    sibling = tmp_path / (name + ".meta.json")
    meta = json.loads(sibling.read_text(encoding="utf-8"))
    assert meta["trials"]["n"] == 2


def test_contract_ch12_flags_equivalence_smollm2_135m_cpu(tmp_path):
    _assert_table_record(_records()["ch12-flags-equivalence-smollm2-135m-cpu"], tmp_path)


# --- Q2~Q7: stdout 주값 ---

def test_contract_ch10_hit_rate_cpu():
    """주값: hit_rate(unit ratio). 같은 줄의 hit_rate와 같아야 한다."""
    def pin(obj, stdout):
        assert obj["value"] == obj["hit_rate"], \
            f"value {obj['value']} 가 hit_rate {obj['hit_rate']} 와 다름"
    _assert_stdout_record(_records()["ch10-hit-rate-cpu"], pin)


def test_contract_ch11_distribution_test_cpu(tmp_path):
    """분포 시험은 표와 stdout 주값을 모두 유지한다."""
    record = _records()["ch11-distribution-test-cpu"]
    argv = shlex.split(record["command"])
    name = argv[argv.index("--table-out") + 1]
    result = _run(record, env_extra={"EVIDENCE_TABLE_DIR": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    document = _assert_table_files(tmp_path, name, record["id"])
    assert [column["name"] for column in document["columns"]] == [
        "gamma", "chi2", "p_value", "df", "n", "min_expected",
    ]
    assert len(document["rows"]) == 3
    assert {row[0] for row in document["rows"]} == {1, 2, 3}
    assert {row[3] for row in document["rows"]} == {242}
    assert {row[4] for row in document["rows"]} == {5000}
    assert all(row[5] >= 5 for row in document["rows"])
    output = _last_line_object(result.stdout)
    assert output["value"] in {row[1] for row in document["rows"]}


def test_contract_ch11_acceptance_smollm2_360m_135m_cpu(monkeypatch, tmp_path):
    """주값: 첫 행(gamma=1, temperature=0)의 acceptance(unit ratio)."""
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    def pin(obj, stdout):
        rows = _json_rows(stdout, "acceptance")
        assert rows, "acceptance 행이 없다"
        first = rows[0]
        assert first["gamma"] == 1 and first["temperature"] == 0, \
            f"첫 행이 (gamma=1, temperature=0)이 아니다: {first}"
        assert obj["value"] == first["acceptance"], \
            f"value {obj['value']} 가 첫 행 acceptance {first['acceptance']} 와 다름"
    _assert_stdout_record(_records()["ch11-acceptance-smollm2-360m-135m-cpu"], pin)


def test_contract_ch11_tokens_per_verify_smollm2_360m_135m_cpu(monkeypatch, tmp_path):
    """주값: 첫 행( gamma=1, temperature=0)의 tokens_per_verify(unit token)."""
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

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


def test_contract_ch15_rope_wavelength_smollm2_135m_model(tmp_path):
    """표 모드 계약: rope 레코드의 열과 모든 행을 표 파일로 검사한다."""
    _assert_table_record(_records()["ch15-rope-wavelength-smollm2-135m-model"], tmp_path)


def test_contract_ch15_passkey_smollm2_135m_cpu(tmp_path):
    """표 모드 계약: passkey 레코드의 열과 모든 행을 표 파일로 검사한다."""
    _assert_table_record(_records()["ch15-passkey-smollm2-135m-cpu"], tmp_path)


def test_contract_ch15_passkey_policy_smollm2_135m_cpu(tmp_path):
    """표 모드 계약: passkey-policy 레코드의 열과 모든 행을 표 파일로 검사한다."""
    _assert_table_record(_records()["ch15-passkey-policy-smollm2-135m-cpu"], tmp_path)


def test_contract_ch15_ppl_vs_length_smollm2_135m_cpu(tmp_path):
    """표 모드 계약: ppl-vs-length 레코드의 열과 모든 행을 표 파일로 검사한다."""
    _assert_table_record(_records()["ch15-ppl-vs-length-smollm2-135m-cpu"], tmp_path)


def test_contract_ch15_kv_bytes_policy_smollm2_135m_cpu(tmp_path):
    """표 모드 계약: kv-bytes-policy 레코드의 열과 모든 행을 표 파일로 검사한다."""
    _assert_table_record(_records()["ch15-kv-bytes-policy-smollm2-135m-cpu"], tmp_path)


# --- F170 표 레코드 3개: 같은 계약을 GPU 없는 fixture로 ---
#
# 세 레코드는 GPU 명령(--device cuda --gpu 2)이라 subprocess로 직접 돌릴 수
# 없다. tests/test_f170_records.py와 같은 방식으로 GPU 확인·메타데이터·측정을
# 스텁으로 바꾸고 표를 쓰는 경로는 실제 코드로 돌린 뒤, 위 _assert_table_files로
# 같은 스키마 계약을 검사한다. 다른 시험 파일을 import 하지 않고 스텁 설정을
# 이 파일에 직접 둔다.


def _run_f170_ch11_record(rid, monkeypatch, tmp_path):
    """records.toml의 ch11 일괄 명령을 프로세스 안에서 실행하고 표 이름을 돌려준다."""
    from bench import run_ch11_engine_batch as module

    monkeypatch.chdir(ROOT)
    argv = shlex.split(_records()[rid]["command"])
    parser = module._parser()
    args = parser.parse_args(argv[2:])
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setenv("F170_HF_CACHE_HOST", str(tmp_path))
    plan = module._validate_args(args, parser)
    monkeypatch.setattr(module, "_assert_gpu_empty", lambda _gpu: None)
    monkeypatch.setattr(module, "_gpu_metadata", lambda gpu: {"gpu_index": gpu})

    def measure(_args, _plan, speculative, *_rest, batches=None):
        selected = module.BATCHES if batches is None else batches
        if speculative:
            return {batch: {"tps": 8.0, "acceptance": 0.5, "length_match": True}
                    for batch in selected}
        return {batch: {"tps": 4.0, "length_match": True}
                for batch in selected}

    monkeypatch.setattr(module, "_measure_mode", measure)
    assert module._execute(args, parser, plan) == 0
    return args.table_out


def _run_f170_ch12_record(rid, monkeypatch, tmp_path):
    """records.toml의 ch12 비교 명령을 프로세스 안에서 실행하고 표 이름을 돌려준다."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    import bench.loadgen
    from bench import run_ch12_vs_engine as module

    monkeypatch.chdir(ROOT)
    argv = shlex.split(_records()[rid]["command"])
    parser = module._parser()
    args = parser.parse_args(argv[2:])
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setenv("F170_HF_CACHE_HOST", str(tmp_path))
    plan = module._validate_args(args, parser)
    monkeypatch.setattr(module, "_assert_gpu_empty", lambda _gpu: None)
    monkeypatch.setattr(module, "_gpu_metadata", lambda gpu: {"gpu_index": gpu})
    monkeypatch.setattr(module, "_free_port", lambda: 8000)
    monkeypatch.setattr(bench.loadgen, "load_trace", lambda _path: ({}, []))
    monkeypatch.setattr(module, "pinned_threads", lambda _threads: nullcontext())
    monkeypatch.setattr(
        module.subprocess, "Popen", lambda *_a, **_k: SimpleNamespace(pid=12345),
    )
    monkeypatch.setattr(module, "_wait_for_port", lambda *_a: None)
    monkeypatch.setattr(module, "_stop_mie", lambda _process: None)
    monkeypatch.setattr(module, "replay", lambda *_a: ([], 1.0))
    summary = {
        "n": 1, "completed": 1, "errors": 0, "throughput_req_s": 2.0,
        "ttft_p50_s": 0.1, "ttft_p95_s": 0.1, "tpot_p50_s": 0.01,
        "tpot_p95_s": 0.01, "generated_tokens": 2, "client_max_inflight": 1,
    }
    monkeypatch.setattr(module, "summarize_results", lambda *_a: dict(summary))

    def start_external(_args, _plan, _external_args, _port, _run_dir, active, _meta):
        active.append("external")
        return "external"

    monkeypatch.setattr(module, "_start_external", start_external)
    monkeypatch.setattr(module, "_stop_container", lambda _name: None)
    monkeypatch.setattr(module, "thread_metadata", lambda _threads: {"threads": 1})
    assert module._execute(args, parser, plan) == 0
    return args.table_out


@pytest.mark.parametrize(
    "rid",
    [
        "ch11-speedup-vs-batch-vllm-qwen3-8b-gpu",
        "ch11-speedup-vs-batch-sglang-qwen3-8b-gpu",
    ],
)
def test_contract_f170_ch11_table_record(rid, monkeypatch, tmp_path):
    """주 검사: 표 문서는 columns·rows만, 형제 meta 파일이 차 있지 않다."""
    name = _run_f170_ch11_record(rid, monkeypatch, tmp_path)
    _assert_table_files(tmp_path, name, rid)


def test_contract_f170_ch12_table_record(monkeypatch, tmp_path):
    """주 검사: ch12 비교 표도 같은 계약(표 columns·rows만 + 형제 meta)."""
    rid = "ch12-vs-sglang-qwen3-8b-gpu"
    name = _run_f170_ch12_record(rid, monkeypatch, tmp_path)
    _assert_table_files(tmp_path, name, rid)