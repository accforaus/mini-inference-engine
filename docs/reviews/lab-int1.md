# lab-int1 작업 보고서

브랜치: lab-int1(시작 6165d9c, lab main) · 날짜: 2026-12-15

## 저자 절

lab main(6165d9c)에 lab-roofline(6999e78)을 `git merge --no-ff`로 합쳤다. 충돌은 `sim/make_vectors.py` 하나였고, 양쪽 case와 import를 모두 살려 해결했다. 벡터 파일은 양쪽 커밋된 것을 그대로 두었으며 재생성 커밋은 필요 없었다(`--check`가 두 번째 실행에서도 통과했다). 저자: 메인 에이전트(구현과 저자 확인까지만 하고, 판정은 다른 창에 맡긴다).

커밋(새 커밋만, 경로 지정 `git add`만 사용):

- `edf16af` merge: lab-roofline 병합(F45 APPROVE) - make_vectors 충돌을 양쪽 case와 import를 모두 살려 해결
- (이 보고서 커밋)

## 충돌 해결 (파일·줄 단위)

병합 중 충돌이 난 곳은 `sim/make_vectors.py`의 `build()` 함수 안 한 곳이다. 충돌 영역은 병합 전 기준 HEAD 측 60~70행 부근(기저 d010423 대비 추가분이 같은 자리에 양쪽 모두 들어간 자리)이다.

1. `sim/make_vectors.py` import 줄(병합 후 8행, 10행): 자동 병합으로 양쪽이 다 살았다. main 측 `from sim.kv_cache import kv_breakdown, kv_bytes_per_token, max_context_for_budget`와 roofline 측 `from sim.roofline import attainable_flops, operational_intensity, ridge_point`가 함께 남아 있다.
2. `sim/make_vectors.py` case 정의 블록: 자동 병합으로 양쪽이 다 살았다. main 측 `PER_TOKEN_CASES`(병합 후 47행), `MAX_CONTEXT_CASES`(56행)와 roofline 측 `ROOFLINE_CASES`(71행)가 각각 정의되어 있다.
3. `sim/make_vectors.py` `build()` 내부(충돌 영역, 병합 후 111~134행): HEAD 측 main의 `kv_cases += [...]` 두 블록(`kv_bytes_per_token`, `max_context_for_budget` case 조립)과 6999e78 측 `roofline_cases` 조립 루프가 같은 자리에 들어와 충돌했다. 해결은 두 블록을 순서대로 다 살린 것이다. main 측 `kv_cases +=` 블록을 먼저 두고 그 뒤에 roofline 측 `roofline_cases = []` 루프를 두었다. `return` 사전은 이미 자동 병합으로 `kv_cache.json`과 `roofline.json` 두 줄이 모두 있었다.
4. `tests/test_vectors.py`: 충돌 없이 자동 병합됐다. main 측 변경(`func` 키 허용과 허용 함수 집합 60~64행, `kv_breakdown` case만 거르는 필터 112~135행, `test_kv_vectors_expected_new_funcs` 138~151행)과 roofline 측 변경(tmp_path 사본 목록에 `roofline.json` 추가 17행·105행)이 함께 남아 있다.
5. `vectors/`: main 측이 고친 `kv_cache.json`과 roofline 측이 추가한 `roofline.json`, 공동 기저의 `prng.json`이 모두 제자리에 있다. 세 파일 모두 병합된 생성기 출력과 바이트 단위로 일치함을 `sim/make_vectors.py --check` 2회 exit 0로 확인했다. 벡터 값은 생성기 출력 그대로 둔다.
6. 그 외 roofline 측 추가 파일(`sim/roofline.py`, `mie/cost/roofline.py`, `tests/test_roofline.py`, `bench/run_ch03_gemm.py`, `docs/reviews/lab-roofline.md`)은 충돌 없이 들어왔다. main 측에 있던 kv 계산 관련 파일(`sim/kv_cache.py`의 `kv_bytes_per_token`·`max_context_for_budget`, `tests/test_ch04_kv_bytes.py` 등)은 roofline 측이 건드리지 않아 그대로 남아 있다.

두 쪽에 없던 새 기능·case는 더하지 않았다. 한쪽 시험을 지우거나 느슨하게 하지 않았다.

## 시험 출력

이미지: `docker build -t mie:lab-int1 -f Dockerfile .`(빌드 로그는 로컬 임시 폴더에 받음). 컨테이너 실행은 lab README의 명령(`--user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf`, HF 캐시 마운트)을 따랐고 컨테이너 이름에 브랜치 이름을 넣었다.

`uv run pytest -m "not gpu"` 2회:

```
1회차(컨테이너 mie-lab-int1-test1): ============================= 313 passed in 14.46s =============================  exit=0
2회차(컨테이너 mie-lab-int1-test2): ============================= 313 passed in 13.69s =============================  exit=0
```

`uv run python sim/make_vectors.py --check` 2회:

```
1회차(컨테이너 mie-lab-int1-vec1): exit=0
2회차(컨테이너 mie-lab-int1-vec2): exit=0
```

시험 수: 313 = main의 289에 roofline 측 추가분이다. roofline 측이 새 파일 `tests/test_roofline.py`에 시험 정의 8개를 넣었고, 그중 3개가 parametrize라 수집된 개수는 24로 늘었다(289 + 24 = 313). 시험 정의 개수는 `grep -c '^def test_'`로 main 154, 병합 후 162로 확인했다. 줄어든 시험은 없다.

참고(실패 기록, 최종 결과와 무관): 첫 pytest 실행 두 번은 내가 README 명령에서 `--user "$(id -u):$(id -g)"` 플래그를 빼먹고 root로 돌려서 `tests/test_runtime_user.py`의 시험 2개가 실패했다(2 failed, 311 passed, exit=1, 로그 `pytest1.nouser.log`·`pytest2.nouser.log`). 원인은 시험 코드가 아니라 실행 방법이었다. README 명령대로 다시 돌린 위 2회가 최종 결과다. `--check` 2회는 uid와 무관한 읽기 대조라 같은 배치에서 이미 exit=0이었다.

## 넘길 것

없음. 지시서 범위(병합, 충돌 해결, 시험 2회, `--check` 2회)를 전부 채웠다.

## 질문

없음. 멈출 조건(한쪽 시험을 지우거나 느슨하게 해야만 녹색이 되는 경우)에 걸리지 않았다.

## 속도 기록

- 시작: 2026-12-15 03:08 UTC(첫 저장소 확인 명령)
- 끝: 2026-12-15 03:13 UTC(보고서가 포함된 이미지로 최종 시험 313 통과 확인)
- 끊긴 턴 수: 0

## 병합 2 (F51: lab-ch03 병합)

브랜치: lab-int1(시작 0488b8c, 병합 1 끝) · 날짜: 2026-12-15

### 저자 절

0488b8c에 lab-ch03(cc71d5a, F48 APPROVE)을 `git merge --no-ff`로 합쳤다. lab-ch03은 lab-ch01-pure·lab-a·lab-roofline을 이미 품고 있어 같은 변경이 두 번 들어오지 않았다. 충돌은 `mie/cli.py` 하나였고, kv-bytes `--config` 방식과 bench 명령(bandwidth·gemm·warmup) 양쪽 기능과 시험을 모두 살려 해결했다. 벡터 파일은 병합 전과 같았고(`sim/make_vectors.py`·`vectors/`는 충돌도 변경도 없다), 재생성 커밋은 필요 없었다(`--check`가 두 번째 실행에서도 통과했다). 저자: 메인 에이전트(구현과 저자 확인까지만 하고, 판정은 다른 창에 맡긴다).

커밋(새 커밋만, 경로 지정 `git add`만 사용):

- `00fce42` merge: lab-ch03 병합(F48 APPROVE, cc71d5a) - cli.py 충돌을 kv-bytes --config와 bench 명령 양쪽 모두 살려 해결
- (이 보고서 커밋)

### 충돌 해결 (파일·줄 단위)

충돌이 난 곳은 `mie/cli.py`의 두 영역이다. 병합 중(해결 전) 기준 줄 번호다.

1. import 블록(병합 중 9~26행): HEAD 측 `from mie.config import ModelConfig`, `from mie.cost.memory import DTYPE_BYTES, kv_bytes, max_context_for_budget`, `from sim.kv_cache import kv_bytes_per_token`과 ch03 측 `bench.run_ch03_bandwidth`의 상수·함수 네 개, `bench.run_ch03_gemm`의 두 함수, `from mie import report`, `from mie.stats import MEDIAN_MIN_N`, `QUICK_REPEAT = 10`이 같은 자리에 들어와 충돌했다. 해결은 양쪽 import를 합쳐 가나다순으로 정렬한 것이다(해결 후 8~22행). `mie.cost.memory` import는 양쪽 공통분모(`DTYPE_BYTES, kv_bytes`)에 HEAD 측 `max_context_for_budget`을 더해 하나로 합쳤다.
2. 함수 블록(병합 중 120~187행): HEAD 측 `_kv`·`_parse_seq_list`(kv-bytes의 정수 인자 방식과 `--seq-list` 표 조립)과 ch03 측 `_emit_table`·`_repeat_or_error`·`_cmd_bench_bandwidth`·`_cmd_bench_gemm`·`_cmd_bench_warmup`이 같은 자리에 들어와 충돌했다. 해결은 두 그룹을 순서대로 다 살린 것이다(해결 후 HEAD 측 116~128행, ch03 측 130~182행).
3. `mie/cli.py`의 `build_parser`(병합 중 충돌 영역 밖): 자동 병합으로 kv-bytes의 `--config`·`--mha-ratio`·`--budget-gib`·`--head-dim-check`·`--seq-list` 인자와 bench 하위 명령 세 개가 모두 들어 있었다. ch03 측 함수들이 이 인자들을 쓰므로 두 충돌 해결이 모두 필수였다.
4. `mie/cost/flops.py`: 충돌 없이 자동 병합됐다. ch01 측 `model_forward_flops`(병합 후 14행)와 ch03 측 `matmul_flops`·`matmul_bytes`·`_check_dim`(54~70행)이 함께 남아 있다.
5. `tests/test_roofline.py`·`bench/run_ch03_gemm.py`: ch03 측 변경(입력 검증과 비용 계산 확장)이 자동 병합됐다. `tests/test_ch03_*.py` 다섯 파일은 ch03 측 신규 추가라 충돌이 없었다.
6. `sim/make_vectors.py`·`vectors/`·`tests/test_vectors.py`: 병합 기저(d304213)가 이미 lab-roofline 병합을 품고 있어 양쪽 모두 변경이 없거나 동일했다. 지시서가 예상한 이 파일들의 충돌은 나지 않았다.

두 쪽에 없던 새 기능·case는 더하지 않았다. 한쪽 시험을 지우거나 느슨하게 하지 않았다.

### 시험 출력 (병합 2)

이미지: `docker build -t mie:lab-int1 -f Dockerfile .`(빌드 로그는 로컬 임시 폴더에 받음, 전 단계 캐시 활용으로 2.4초). 컨테이너 실행은 lab README의 명령(`--user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf`, HF 캐시 마운트)을 따랐고 컨테이너 이름에 브랜치 이름을 넣었다.

`uv run pytest -m "not gpu"` 2회:

```
1회차(컨테이너 lab-int1-f51-pytest1, 공통 접두사를 앞에 붙인 전체 이름은 로컬 실행 로그에 있음): ====================== 343 passed, 1 deselected in 17.55s ======================  exit=0
2회차(컨테이너 lab-int1-f51-pytest2, 접두사 동일): ====================== 343 passed, 1 deselected in 17.57s ======================  exit=0
```

`uv run python sim/make_vectors.py --check` 2회:

```
1회차(컨테이너 lab-int1-f51-vec1, 접두사 동일): exit=0
2회차(컨테이너 lab-int1-f51-vec2, 접두사 동일): exit=0
```

시험 수: 343 = 병합 1의 313에 ch03 추가분 30이다. ch03 측 새 파일의 수집 건수는 `--collect-only`로 셉니다: test_ch03_cli 5(`test_cli_bench_gemm_columns`가 세 모드에서 Parametrize), test_ch03_cost 10(`test_matmul_rejects_bad_input` 일곱 건 포함), test_ch03_gemm 10, test_ch03_harness 5. 합이 30이다(313 + 30 = 343). `tests/test_ch03_gpu.py`의 시험 한 개는 `@pytest.mark.gpu`라 `-m "not gpu"`에서 제외되어 `1 deselected`로 잡혔다. 기존 시험 중 줄어든 것은 없다.

참고(실패 기록, 최종 결과와 무관): 첫 pytest 시도는 저장소를 `/work`에 마운트해서 돌렸다가 이미지의 작업 디렉터리(`/app`) 밖에서 새 가상 환경이 만들어지고 pytest를 찾지 못해 exit=2가 났다. 실행 방법의 문제였다. 그 가상 환경 디렉터리는 삭제 절차대로 임시 치움 폴더로 옮겼고, 이미지 그대로(저장소 마운트 없이) 돌린 위 2회가 최종 결과다.

### 넘길 것 (병합 2)

없음. 지시서 범위(병합 커밋 하나, 충돌 해결 보고서, 시험 2회, `--check` 2회)를 전부 채웠다. 벡터 재생성 커밋은 필요 없었다.

### 질문 (병합 2)

없음. 멈출 조건(한쪽 시험을 지우거나 느슨하게 해야만 녹색이 되는 경우)에 걸리지 않았다.

### 속도 기록 (병합 2)

- 시작: 2026-12-15 03:14 UTC(지시서 읽기, 첫 저장소 확인 명령)
- 끝: 2026-12-15 03:18 UTC(보고서가 포함된 이미지로 확인 시험 재실행: 343 passed, `--check` exit 0)
- 끊긴 턴 수: 1(시스템 알림 주입 1회)