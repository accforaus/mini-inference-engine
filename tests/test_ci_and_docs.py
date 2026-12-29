import re
from pathlib import Path

REC_PYTEST = re.compile(r"python3 -m pytest\b.*\brecordings\b")

ROOT = Path(__file__).resolve().parent.parent


def test_ci_runs_recording_tests_and_meta_check():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "fetch-depth: 0" in ci  # check_meta_commit.py는 모든 ref의 이력을 읽는다.
    assert "scripts/build-rec-image.sh mie-rec:ci" in ci
    assert REC_PYTEST.search(ci)
    assert "python3 -I recordings/check_meta_commit.py" in ci


def test_readme_documents_mount_rule_and_apt_record():
    readme = (ROOT / "README.md").read_text()
    # safe.directory는 /app, /workspace만 연다. 다른 경로에 root로 마운트하면 git이 거부한다.
    # root 서식은 읽기 전용으로 마운트한다(호스트 저장소에 root 소유 파일을 남기지 않는다).
    assert '-v "$PWD:/workspace:ro" -w /workspace mie:dev git status' in readme
    assert "apt_manifest_sha256" in readme.split("## 녹화")[0]


def test_readme_meta_check_runs_in_container():
    readme = (ROOT / "README.md").read_text()
    for line in readme.splitlines():
        if "check_meta_commit.py" in line and line.lstrip().startswith("python3"):
            raise AssertionError(f"호스트 실행 서식이 남아 있다: {line}")


def test_pyproject_has_no_pytest_cache_dir():
    assert "cache_dir" not in (ROOT / "pyproject.toml").read_text()


def test_recording_pytest_overrides_cache_dir():
    # 녹화 이미지의 pytest는 README와 ci.yml의 /tmp/pytest-cache override를 사용한다.
    for path in (ROOT / ".github" / "workflows" / "ci.yml", ROOT / "README.md"):
        lines = [ln for ln in path.read_text().splitlines() if REC_PYTEST.search(ln)]
        assert lines, path
        for ln in lines:
            # 같은 줄 주석(# ...) 안에 둔 옵션은 인정하지 않는다. 주석 속 옵션은 실행되지 않는다.
            code = ln.split(" #", 1)[0]
            assert "-o cache_dir=/tmp/pytest-cache" in code, (path, ln)


def _ci_step4_section():
    """ci.yml의 '4. 실습 명령' 단계(마지막 단계)만 끊어 돌려준다."""
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    lines = ci.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if "- name:" in ln and "4. 실습 명령" in ln:
            start = i
            break
    assert start is not None, "ci.yml에 '4. 실습 명령' 단계가 없다"
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].lstrip().startswith("- name:"):
            end = j
            break
    return lines[start:end]


def test_ci_step4_runs_ch01_exercises():
    # 메모 3.6절: ch01 실습 3단계가 CI 4단계에서 exit 0으로 돈다.
    # 1단계 generate(--temperature 0 --seed 0 --show-ids), 2단계 온도 0 두 번 동일 확인, 3단계 pytest 두 파일.
    lines = _ci_step4_section()
    gens = [ln for ln in lines
            if "mie generate" in ln and "--temperature 0" in ln
            and "--seed 0" in ln and "--show-ids" in ln]
    # 1단계 한 번 + 2단계(동일 확인용) 두 번 = 최소 세 번.
    assert len(gens) >= 3, gens
    # 2단계는 두 실행의 stdout을 받아 비교해야 한다(진행 바 stderr는 비교에서 제외).
    assert any("diff" in ln for ln in lines), "온도 0 두 실행의 비교(diff)가 없다"
    pytest_lines = [ln for ln in lines
                    if "pytest" in ln and "test_ch01_sampling.py" in ln
                    and "test_ch01_generate.py" in ln]
    assert len(pytest_lines) == 1, pytest_lines
    # ch02 실습 2·3단계는 이제 4단계에 있다(티켓 F71). 부재 단언은 test_ci_step4_runs_ch02_exercises가 대체한다.


def test_ci_step4_runs_ch01_tokenize():
    # 메모 3.6절(티켓 F82): ch01 실습 명령에는 책 확장안의 `mie tokenize`가 포함되고
    # CI 4단계도 이를 실행한다. README ch01 행의 `mie tokenize --text "<예문>"`와 같은 서식.
    lines = _ci_step4_section()
    tok = [ln for ln in lines if "mie tokenize" in ln and not ln.lstrip().startswith("#")]
    assert len(tok) == 1, tok
    assert "--text" in tok[0], tok[0]


def test_ci_step4_runs_ch02_exercises():
    # 실습 표(series 01-llm-inference.md, ch02 실습 절차): 2단계 mie generate --engine mie, 3단계 mie attn-dump.
    # 1단계(ch02 HF 대조 pytest)는 2단계 pytest -m "not gpu"가 이미 돌린다(tests/test_ch02_model_vs_hf.py는 gpu 아님).
    # --model·--prompt는 CLI 기본값으로 둔다(F61 보고서의 해석: 모델 키 smollm2-135m은 실습 표의 repo와 같고,
    # 프롬프트는 고정 프롬프트를 쓴다).
    lines = _ci_step4_section()
    gen = [ln for ln in lines if "mie generate" in ln and "--engine" in ln]
    assert len(gen) == 1, gen
    assert "mie" in gen[0].split("--engine", 1)[1], gen
    assert "--temperature 0" in gen[0], gen
    dump = [ln for ln in lines if "mie attn-dump" in ln]
    assert len(dump) == 1, dump
    assert "--layer 0" in dump[0] and "--head 0" in dump[0], dump


def test_ci_step4_runs_ch03_exercises():
    # 메모 5.6절(결정 Q7): ch03 실습은 mie env, bench bandwidth, bench gemm --sweep --size-mode llc.
    # CI 러너 시간을 위해 CI는 --quick만 돌린다.
    lines = _ci_step4_section()
    assert any("mie env" in ln for ln in lines)
    bandwidth = [ln for ln in lines if "mie bench bandwidth" in ln]
    assert len(bandwidth) == 1 and "--quick" in bandwidth[0], bandwidth
    gemm = [ln for ln in lines if "mie bench gemm" in ln]
    assert len(gemm) == 1, gemm
    assert "--sweep" in gemm[0] and "--size-mode llc" in gemm[0] and "--quick" in gemm[0], gemm
    # --quick 없는 bench는 CI에 없다. ch07 memory와 ch06 attn-memory는 별도 명령이라 예외 목록에 둔다.
    bench_exceptions = ["mie bench memory", "mie bench attn-memory"]
    bench = [
        ln for ln in lines
        if "mie bench" in ln and not any(exc in ln for exc in bench_exceptions)
    ]
    assert all("--quick" in ln for ln in bench), bench


def test_ci_step4_runs_ch04_exercises():
    # 메모 6.7절: ch04 실습 4단계(kv-bytes --model, generate --cache --report-kv,
    # generate --no-cache --timing, pytest)가 CI 4단계에서 exit 0으로 돈다(티켓 F78).
    # 명령은 README 챕터 태그 표의 ch04 행과 같은 실행 서식을 쓴다.
    lines = _ci_step4_section()
    kvb = [ln for ln in lines if "mie kv-bytes" in ln and "--model" in ln]
    assert len(kvb) == 1, kvb
    assert "--seq 2048" in kvb[0] and "--dtype bf16" in kvb[0], kvb
    gen_cache = [ln for ln in lines
                 if "mie generate" in ln and "--report-kv" in ln and " --cache" in ln]
    assert len(gen_cache) == 1, gen_cache
    timing = [ln for ln in lines
              if "mie generate" in ln and "--timing" in ln and "--table-out" in ln]
    assert len(timing) == 1 and "EVIDENCE_TABLE_DIR" in timing[0], timing
    ch04_pytest = [ln for ln in lines if "pytest" in ln and "-k ch04" in ln]
    assert len(ch04_pytest) == 1, ch04_pytest


def test_ci_checks_executed_recording_test_floor():
    # 수집 수가 아니라 실제로 돈 시험 수를 junitxml로 세어 하한과 비교한다(-k로 일부만 돌려 하한을 피하는 것을 막는다).
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert not re.search(r"--co\b", ci)  # GPU 집계의 --collect-only는 대상이 아니다
    run_lines = [ln for ln in ci.splitlines() if REC_PYTEST.search(ln)]
    assert len(run_lines) == 1, run_lines
    assert "--junitxml=/out/rec-junit.xml" in run_lines[0]
    assert re.search(r"scripts/check_junit_count\.py /out/rec-junit\.xml 82\b", ci)
