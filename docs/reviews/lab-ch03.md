# lab-ch03 작업 보고서

브랜치: lab-ch03(시작 528fcb7) · 날짜: 2026-12-15

## 저자 절

ch03의 나머지(측정 하네스, 행렬곱 비용, bench CLI, 실험 진입점)을 구현했다.
저자: 메인 에이전트(구현과 저자 확인까지만 하고, 판정은 다른 창에 맡긴다).

커밋(모두 새 커밋, 경로 지정 `git add`만 사용):

- `b5db751` merge: F42 lab-a(03732c1) — 충돌 없음
- `6c9266c` merge: F45 lab-roofline(d304213) — 충돌 없음
- `f9c14fb` test: ch03 행렬곱 비용·측정 하네스·bench CLI·rotate 버퍼 시험 (RED)
- `1d3b003` feat: ch03 측정 하네스·행렬곱 비용·bench CLI(bandwidth·gemm·warmup)와 실험 진입점 (GREEN)
- (이 보고서 커밋)

만든 것과 고친 것:

- `bench/harness.py`(신규): `measure(fn, *, warmup=3, repeat=30, sync=None)`는 fn을
  warmup회(측정 제외) 부른 뒤 repeat회 측정하고 표본(ns)을 `mie.stats.summarize`에 넘겨
  `Stats`를 돌려준다. sync가 있으면 측정 표본마다 앞뒤로 한 번씩 부른다(워밍업은 감싸지 않는다).
  `collect_env()`는 `bench.sysinfo.collect` 결과에 `torch_threads`(torch가 없으면 None)와
  `OMP_NUM_THREADS`(환경 변수, 없으면 None)를 더한다. LLC를 못 읽으면 cpu.llc가 None이고
  notes에 이유가 적힌 채로 오류가 아니다(collect가 이미 그렇게 만든다).
- `bench/sysinfo.py`: 고치지 않았다. `collect()`가 이미 `read_llc`를 부르고
  `collect_env()`가 그 결과를 그대로 쓰므로 "연결" 목표는 harness 쪽에서 충족된다.
- `mie/cost/flops.py`: `matmul_flops(m, n, k)`(2MNK)와 `matmul_bytes(m, n, k, elem_bytes)`
  ((MK+KN+MN)·b)만 더했다. `model_forward_flops`와 그 시험은 그대로다. 입력 검증은
  기존 `sim/roofline.py` 방식(int는 종류와 최솟값 확인, bool 거부)을 따랐다.
- `mie/cli.py`: `mie bench bandwidth`, `mie bench gemm --sweep --size-mode llc|rotate|resident`,
  `mie bench warmup`을 추가했다. 기존 줄은 옮기지 않고 임포트 줄과 `build_parser`의
  kv-bytes 등록 뒤에만 추가했다(F46이 같은 파일에 명령을 더하므로 병합 충돌 대상이다).
  `QUICK_REPEAT = 10`은 `mie.stats.MEDIAN_MIN_N`과 같다(중앙값 최소 표본 수).
- `bench/run_ch03_bandwidth.py`(신규): `copy_callable`(nbytes 복사 클로저),
  `bandwidth_table`(열 bytes·n·median·GB/s), `warmup_table`(열 iteration·ns, 행 수 = 반복 수).
- `bench/run_ch03_gemm.py`: F45의 `gemm_shape_for_llc`는 그대로 두고 `rotate_sets_for_llc`
  (버퍼 합계 ≥ factor×LLC인 최소 세트 수), `gemm_callable`(fp32, n_sets이면 세트 회전),
  `sweep_sides`(모드별 변 목록), `gemm_sweep_table`(열 M·GFLOP/s·GB/s·workset/llc)를 더했다.
- 시험: `tests/test_ch03_cost.py`(10), `tests/test_ch03_harness.py`(5),
  `tests/test_ch03_cli.py`(4), `tests/test_ch03_gemm.py`(10), `tests/test_ch03_gpu.py`(1,
  `@pytest.mark.gpu`, 돌리지 않음). 메모 5.3의 F45 몫(`test_attainable_is_min`,
  `test_ridge_point`, `test_roofline_vectors_match`, `test_llc_mode_working_set_exceeds_llc`)은
  F45 시험을 그대로 쓴다. `tests/test_roofline.py`의 `test_sim_roofline_matches_mie_cost`에
  flops 대조 부분(matmul_flops·matmul_bytes 입력 묶음 3개)을 더했다 — F45 보고서의 넘길 항목이다.

결정(요건이 명확하지 않은 곳은 가장 보수적인 쪽으로 진행):

- 메모와 설치본 차이: 메모 5.2절은 `mie/cost/roofline.py`에 `arithmetic_intensity(flops, bytes_)`를
  적었지만 설치본(F45)은 `operational_intensity`다(`sim/roofline.py:26`, 재수출 `mie/cost/roofline.py:3`).
  2026-12-15 용어 결정(F45 보고서)대로 설치본 이름을 따랐다.
- 메모에 이름이 없는 것들을 이렇게 정했다: rotate 모드 함수 `rotate_sets_for_llc`(세트 = A·B·C
  정사각 버퍼 셋), 스윕 `sweep_sides`·`gemm_sweep_table`, gemm 표의 네 번째 열 이름 `workset/llc`
  (비), bandwidth 표 median 단위는 ms(레코드 계약의 ns→ms scale과 같다), warmup 표는 ns.
- GEMM 스윕은 fp32로 고정했다(numpy에 bf16이 없다). workset은 A·B·C 버퍼 합계 3·M²·b다.
  llc·rotate 모드의 못은 `gemm_shape_for_llc(llc, factor=2)`(가중치 ≥ 2×LLC)이고 그 변의
  1/8·1/4·1/2를 함께 준다. resident는 workset < LLC인 변만 준다.
- `--quick`: 반복 10회(최소 표본 수), gemm은 변을 512로 잘라 최대 두 개, bandwidth는 4MiB 복사.
  시험 하나 10초 이내로 맞췄다(전 시험 합 14~16초).
- `mie bench warmup`은 워밍업 호출을 표본에 섞지 않는다(warmup=0): 첫 반복의 느림이 그대로
  보여야 하기 때문이다(책 확장안 ch03-warmup-effect-cpu).
- 메모 5.5의 하네스 대조는 `test_harness_median_order_matches_torch_timer`로 지켰다:
  같은 두 함수에서 `torch.utils.benchmark.Timer`와 하네스의 중앙값 순서만 비교하고 값 일치는
  단언하지 않는다.

하지 않은 것(지시서 범위):

- 측정 레코드를 만들지 않았다. CLI 시험은 `--quick`으로 열과 행 수만 본다.
- GPU 시험(`tests/test_ch03_gpu.py`)은 `@pytest.mark.gpu`로 두었고 돌리지 않았다.
- CI에 ch03 단계를 붙이지 않았다(메모 5.6, 이 티켓 목표 밖).
- 다른 브랜치가 만든 파일(`mie/stats.py`, `mie/models.py`, `mie/report.py`, `mie/cost/roofline.py`,
  `sim/roofline.py`, `pyproject.toml`)은 고치지 않았다. `bench/sysinfo.py`도 고칠 필요가 없었다.
- 최종 판정은 내리지 않았다(판정은 PL이 다른 창에 맡긴다).

## 시험 출력 줄

모두 컨테이너 안에서 돌렸다. 이미지: `docker build -t mie:lab-ch03 -f Dockerfile .`.

RED 확인(커밋 `f9c14fb`, 구현 전):

- exit=2, 수집 오류 4개(`test_ch03_cost.py`, `test_ch03_gemm.py`, `test_ch03_harness.py`,
  `test_roofline.py` — `harness`·`matmul_flops`·`matmul_bytes`·`rotate_sets_for_llc` ImportError),
  gpu 표시 1개 deselected.

구현 직후 첫 실행(커밋 전 트리):

- exit=1, `1 failed, 310 passed, 1 deselected`. 실패한 하나는
  `test_measure_calls_sync_around_each_sample`의 repeat=4가 `mie.stats.MEDIAN_MIN_N`(10)보다
  작아서 `summarize`가 ValueError를 낸 것이다. 하네스가 아니라 시험 쪽을 repeat=10으로
  고쳤다(GREEN 커밋에 포함).

공식 2회(커밋 `1d3b003`):

- run1: `uv run pytest -m "not gpu"` → exit=0, `311 passed, 1 deselected in 14.33s`
- run2: `uv run pytest -m "not gpu"` → exit=0, `311 passed, 1 deselected in 16.07s`
- run1: `uv run python sim/make_vectors.py --check` → exit=0(출력 없음)
- run2: `uv run python sim/make_vectors.py --check` → exit=0(출력 없음)

새 시험은 30개다(`--collect-only` 실측: ch03 파일 31개 수집, gpu 1개 deselected).
새 시험 전 기준은 281개였다(311 - 30).

보고서 커밋(`17b9745`) 뒤 확인:

- exit=1, `1 failed, 310 passed, 1 deselected`. 실패한 하나는
  `test_public_docs.py::test_no_private_document_references`였다. 원인은 보고서 자신이
  공개 저장소 금지 표기 목록(`tests/test_public_docs.py`의 PRIVATE_REFS)에 들어간 낱말을
  쓴 것이었다(기존 lab-a·lab-roofline 보고서에도 그 낱말은 한 번도 없다). `74c230b`에서
  두 줄을 바꿔 고쳤다.

고침 뒤(`74c230b`) 최종 확인:

- `uv run pytest -m "not gpu"` → exit=0, `311 passed, 1 deselected in 15.81s`
- `uv run python sim/make_vectors.py --check` → exit=0(출력 없음)

## 넘길 것

- `test_sim_roofline_matches_mie_cost`의 flops 대조는 이 창에서 더했다(F45 보고서의 넘길 항목).
- 사이트 `roofline.ts`의 `gemmCost`용 case는 flops 모듈이 이제 있으므로 `vectors/roofline.json`에
  더할 수 있다(메모 5.7, 사이트 쪽 작업이라 이 창에서 하지 않았다).
- 메모 5.6의 CI ch03 단계(`mie env`, `mie bench bandwidth`, `mie bench gemm --sweep --size-mode llc`,
  pytest, 모두 `--quick`)는 CI를 건드리는 별도 작업이다.
- 메모 5.4의 측정 레코드(ch03-llc-size-cpu 등)는 run-experiment 절차에서 만든다. 이 창은
  지시서대로 레코드를 만들지 않았다.
- `mie bench gemm`은 `--sweep`이 없으면 그 모드의 가장 큰 변 한 개를 돌린다. 단일 때의 모양은
  메모에 없어 이렇게 정했다.

## 질문

- gemm 표의 네 번째 열 이름(`workset/llc`)과 bandwidth 표 median 단위(ms)는 메모에 이름이
  없어 이렇게 진행했다. 다른 이름·단위가 의도라면 표를 만드는 함수(`gemm_sweep_table`,
  `bandwidth_table`)와 그 시험의 열 이름만 고치면 된다.
- rotate 모드의 factor(버퍼 합계 ≥ 2×LLC)는 메모에 숫자가 없어 `ROTATE_FACTOR = 2`로 정했다.
  책에서 다른 값이 의도면 상수 하나만 고치면 된다.

## 속도 기록

- 시작: 2026-12-15 02:50 UTC
- 끝: 2026-12-15 02:59 UTC
- 끊긴 턴 수: 0회(백그라운드로 띄운 첫 빌드는 pid 파일을 남기고 같은 턴에서 폴링해 기다렸다)
- 긴 로그는 저장소 밖 임시 디렉터리 파일로 받아 확인했다(홈 경로는 공개 저장소에 적지 않는다).

## merge 때 겹칠 파일

- `mie/cli.py`: F46(lab-ch01-rest)이 `mie generate`·`tokenize`·`flops`를 같은 파일에 더한다.
  양쪽 다 임포트 블록과 `build_parser` 뒤에 줄을 추가하는 방식이라 임포트 줄과 등록 끝부분에서
  충돌할 수 있다. 기존 줄은 옮기지 않았으니 충돌은 추가 블록 사이다.
- `bench/run_ch03_gemm.py`: F45가 만든 파일이다. 이 변경은 기존 줄을 옮기지 않고 함수를 더한
  것(머리말 독스트링 한 줄과 임포트 두 줄 제외)이라 F45 쪽에서 고치면 겹칠 수 있다.
- `tests/test_roofline.py`: F45 파일이다. 임포트 한 줄과 `test_sim_roofline_matches_mie_cost`
  함수 끝에 대조 블록을 더했다.
- `mie/cost/flops.py`: 독스트링 첫 줄, `__all__`, 파일 끝 함수 추가만 있다.

## 독립 확인 r1

확인자: 메인 에이전트. 확인 시각: 2026-12-15. 대상 트리는 읽기만 했고 새 사본은
`$HOME/tmp/ 아래 사본`에 만들었다. 아래 명령은 모두 그 사본과 컨테이너에서 실측했다.

### 1. 메모 대조

- 메모 5.2절 시그니처와 실제가 같다: `bench.harness.measure(fn, *, warmup=3, repeat=30, sync=None) -> Stats`,
  `collect_env() -> dict`, `matmul_flops(m, n, k) -> int`, `matmul_bytes(m, n, k, elem_bytes) -> int`,
  `gemm_shape_for_llc(llc_bytes, *, factor, elem_bytes) -> tuple[int, int]`.
- 메모 5.3절 시험 이름이 모두 있다. F45 몫(`test_attainable_is_min`, `test_ridge_point`,
  `test_roofline_vectors_match`, `test_llc_mode_working_set_exceeds_llc`)과 ch03 신규 시험 17개,
  확장한 `test_sim_roofline_matches_mie_cost`(flops 입력 묶음 3개), gpu 1개를 수집했다.
- 단언도 메모와 같다: 행렬곱 손계산(48, 104), GEMV 강도 \(2/b\), 하네스 호출 수 warmup+repeat,
  sync 앞뒤 호출 순서, `collect_env` 키 집합, CLI 표 열과 행 수, rotate 버퍼 합계와 최소 세트 수,
  roofline 경계(\(I=0\), \(I=I^*\), \(M=1\)).
- 메모와 설치본 차이 하나: 메모는 `arithmetic_intensity`로 적었고 설치본(F45)은
  `operational_intensity`다. 저자 보고서의 기록대로 설치본 이름을 썼고 시험도 그 이름을 부른다.
- 메모에 없는 이름·열은 저자 보고서 「질문」에 이미 적혀 있다: rotate 상수 `ROTATE_FACTOR = 2`,
  gemm 표 넷째 열 `workset/llc`, bandwidth 표 median 단위 ms.

### 2. 뮤턴트 8개 (핵심 함수마다 하나씩, 전부 시험이 죽는다)

| 뮤턴트 | 바꾼 곳 | 사망한 시험 | 종료 코드 |
|---|---|---|---|
| M1 | `bench/harness.py` `measure`에서 fn 뒤 sync 호출 제거 | `test_measure_calls_sync_around_each_sample` | 1 |
| M2 | `bench/harness.py` `collect_env`에서 `OMP_NUM_THREADS` 키 제거 | `test_collect_env_keys` | 1 |
| M3 | `mie/cost/flops.py` `matmul_flops`에서 2배 제거 | `test_matmul_flops_by_hand` (`assert 24 == 48`) | 1 |
| M4 | `mie/cost/flops.py` `matmul_bytes`에서 MN 항 제거 | `test_matmul_bytes_by_hand` (`assert 80 == 104`) | 1 |
| M5 | `bench/run_ch03_gemm.py` `rotate_sets_for_llc`에서 3 제거 | `test_rotate_mode_total_exceeds_llc` (4 failed, 1 passed) | 1 |
| M6 | `bench/run_ch03_gemm.py` `gemm_sweep_table`의 `GFLOP/s` 열 이름 변경 | `test_cli_bench_gemm_columns` (3 failed) | 1 |
| M7 | `mie/cli.py` `QUICK_REPEAT = 10`을 9로 | `test_cli_bench_bandwidth_quick_columns` | 1 |
| M8 | `bench/run_ch03_bandwidth.py` `warmup_table` iteration을 1부터 | `test_cli_bench_warmup_quick_columns` | 1 |

뮤턴트는 새 사본에서만 넣었고 매번 `git show HEAD:<path>`로 원복했다(원복 뒤 `git status --porcelain` 출력 없음).

### 3. 허용 경로 밖 변경

ch03 자체 커밋(`f9c14fb`, `1d3b003`, `17b9745`, `74c230b`, `1cfb803`)이 건드린 경로는
`tests/test_ch03_*.py`, `tests/test_roofline.py`, `bench/harness.py`, `bench/run_ch03_bandwidth.py`,
`bench/run_ch03_gemm.py`, `mie/cli.py`, `mie/cost/flops.py`, `docs/reviews/lab-ch03.md`뿐이다.
F45가 만든 `mie/cost/roofline.py`·`sim/roofline.py`·`pyproject.toml`과 `mie/stats.py`·`mie/models.py`·
`mie/report.py`·`bench/sysinfo.py`는 바뀌지 않았다. 병합 커밋 두 개는 지시서가 지정한 부모 그대로다.

### 4. 컨테이너 시험

이미지: 새 사본에서 `docker build -t mie:lab-ch03 -f Dockerfile .`(exit=0).

- `uv run pytest -m "not gpu"` 1회: exit=0, `311 passed, 1 deselected in 13.56s`
- `uv run pytest -m "not gpu"` 2회: exit=0, `311 passed, 1 deselected in 14.75s`
- `uv run python sim/make_vectors.py --check`: exit=0

### 5. 병합 커밋과 `--quick`

- `b5db751`의 부모는 `528fcb7`(lab-ch01-pure)과 `03732c1`(lab-a)다. `03732c1..b5db751` 차이는 추가만 있고
  삭제가 없다. `6c9266c`의 부모는 `b5db751`과 `d304213`(lab-roofline)다. `d304213..6c9266c` 차이도 삭제가 없다.
  두 부모 쪽 시험 파일(`tests/test_models.py`, `tests/test_report.py`, `tests/test_roofline.py`,
  `tests/test_ch01_stats.py`, `tests/test_ch01_flops.py`)이 모두 트리에 있고 전체 시험 311개에 들어가 통과했다.
- 관련 시험 파일 7개 수집: `61 tests collected`(gpu 표시 없음).
- CLI `--quick` 시험 `tests/test_ch03_cli.py`: exit=0, `5 passed in 1.97s`. 가장 느린 하나가
  `test_cli_bench_gemm_columns[rotate]` 0.64s, llc 0.63s, resident 0.53s였다. 측정 레코드 파일을
  저장소에 남기지 않고 표는 `tmp_path`에만 썼다.

### 지적

높음·중간·낮음 0.