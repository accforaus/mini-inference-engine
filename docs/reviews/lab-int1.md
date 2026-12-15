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
## 병합 3 (F52: lab-ch01-rest·lab-ch02·lab-publish 병합)

브랜치: lab-int1(시작 edf51d5, 병합 2 끝) · 날짜: 2026-12-15

### 저자 절

세 갈래를 차례로 `git merge --no-ff`로 합쳤다. 각 병합은 커밋 하나다.

- `4f8e11f` merge: lab-ch01-rest 병합(F46 APPROVE, 0c297e6)
- `9517fdc` merge: lab-ch02 병합(F47 APPROVE, 9107d71)
- `5bbfa2f` merge: lab-publish 병합(F49, f6e1cdb) — 충돌 없이 자동 병합됐다
- (이 보고서 커밋)

저자: 메인 에이전트(구현과 저자 확인까지만 하고, 판정은 다른 창에 맡긴다).

### 충돌 해결 (파일·줄 단위, 병합 중 기준 줄 번호)

병합 1(lab-ch01-rest)에서 충돌이 난 곳은 세 파일이다.

1. `mie/cli.py` import 블록(병합 중 9~27행): HEAD 측 ch03/import·상수(`bench.run_ch03_bandwidth`·`bench.run_ch03_gemm` 네 import, `mie.report`, `ModelConfig`, `mie.cost.memory`의 `max_context_for_budget` 포함 세 이름, `MEDIAN_MIN_N`, `kv_bytes_per_token`, `QUICK_REPEAT`)과 ch01-rest 측 `from mie.cost.memory import DTYPE_BYTES, kv_bytes`·`from mie.prompts import FIXED_PROMPT`이 같은 자리에 들어왔다. 해결은 양쪽을 다 살린 것이다: `mie.cost.memory` import는 공통분모에 `max_context_for_budget`을 더해 하나로 합치고, `mie.prompts` import를 가나다순 자리에 추가했다(해결 후 8~24행).
2. `mie/cli.py` 함수 블록(병합 중 121~329행): HEAD 측 `_kv`·`_parse_seq_list`·`_emit_table`·`_repeat_or_error`·`_cmd_bench_bandwidth`·`_cmd_bench_gemm`·`_cmd_bench_warmup`과 ch01-rest 측 `_load_model_and_tokenizer`·`_cmd_tokenize`·`_cmd_generate`·`_cmd_flops`이 충돌했다. 두 그룹을 순서대로 다 살렸고, `_cmd_bench_warmup` 끝에 충돌 밖에 있던 공유 `return 0` 대신 이쪽 `return 0`을 더했다(`_cmd_flops`는 공유 `return 0`을 그대로 쓴다).
3. `mie/cli.py` `build_parser`(병합 중 355~415행): HEAD 측 `bench` 하위 명령 세 개와 ch01-rest 측 `tokenize`·`generate`·`flops` 하위 명령이 충돌했다. 양쪽 등록을 순서대로 다 살렸다.
4. `sim/make_vectors.py` import 블록(병합 중 8~22행): HEAD 측 `sim.kv_cache`의 세 이름 import와 ch01-rest 측 `import torch`·`mie.sampling` 여섯 이름·`kv_breakdown`이 충돌했다. 해결은 `torch`·`mie.sampling` 블록을 살리고 `sim.kv_cache` import는 세 이름 하나로 합친 것이다.
5. `sim/make_vectors.py` 함수 블록(병합 중 109~190행): HEAD 측 `_roofline_doc`과 ch01-rest 측 `_t64`·`_json_logits`·`_sampling_cases`이 충돌했다. 두쪽을 순서대로 다 살렸다.
6. `sim/make_vectors.py` `build()` return 블록(병합 중 208~246행): HEAD 측 `kv_cases +=` 두 블록·roofline 조립 루프·`return` 사전(prng·kv_cache·roofline)과 ch01-rest 측 `sampling_doc` 조립·`return` 사전(prng·kv_cache·sampling)이 충돌했다. 조립 코드를 순서대로 다 살리고 `return` 사전을 네 파일(prng·kv_cache·sampling·roofline)로 합쳤다.
7. `tests/test_vectors.py` 두 곳(병합 중 17~21행, 109~113행): 사본 목록 튜플이 HEAD 측 `("prng.json", "kv_cache.json", "roofline.json")`과 ch01-rest 측 `("prng.json", "kv_cache.json", "sampling.json")`으로 갈렸다. 네 파일이 다 든 튜플 하나로 합쳤다.

병합 2(lab-ch02)에서 충돌이 난 곳은 두 파일이다.

1. `sim/make_vectors.py` import 블록(병합 중 8~23행): HEAD 측 `torch`·`mie.sampling` 블록과 ch02 측 `import numpy`·`sim.attention_matrix` 다섯 함수 import가 충돌했다. 네 블록을 순서대로 다 살렸다(`sim.kv_cache` 줄은 충돌 밖에 이미 합쳐진 상태였다).
2. `sim/make_vectors.py` 상수 블록(병합 중 40~56행): HEAD 측 `FLOAT_TOLERANCE`와 ch02 측 `ATTN_TOL`·`ATTN_SEED`·`ATTN_CASES`가 충돌했다. 두쪽을 다 살렸다.
3. `sim/make_vectors.py` `build()` return 블록(병합 중 279~287행): HEAD 측 `sampling.json`·`roofline.json` 항목과 ch02 측 `attention_matrix.json` 항목이 충돌했다. 세 항목을 다 살려 다섯 파일(prng·kv_cache·roofline·sampling·attention_matrix) 사전을 만들었다.
4. `tests/test_vectors.py` 두 곳(병합 중 17~21행, 109~113행): 사본 목록 튜플을 다섯 파일이 다 든 튜플 하나로 합쳤다.

병합 3(lab-publish)은 충돌이 없었다. `tests/test_public_docs.py`·`tests/private_name_hashes.txt`(신규)·`docs/reviews/lab-publish.md` 등이 자동 병합됐다.

두 쪽에 없던 새 기능·case는 더하지 않았다. 한쪽 시험을 지우거나 느슨하게 하지 않았다.

### 이름 해시 다시 쓰기

세 병합 뒤 비공개 트리에 있는 이름 해시 생성 스크립트(`write` 모드에 이 worktree와 비공개 트리 경로를 인자로 줌)를 개발 컨테이너(tools 가상환경 파이썬)에서 돌렸다. 출력: `count=784`, sha256 `fafdd8c87384029a594e740166bdb0004cd7415e08a6c7b74617ca13c6806e3f`. 다시 쓴 `tests/private_name_hashes.txt`는 lab-publish가 이미 커밋한 파일과 바이트 단위로 같았다(`git status` 비어 있음). 따라서 `tests/test_public_docs.py:476-477`의 `EXPECTED_NAME_HASH_COUNT = 784`·`EXPECTED_NAME_HASH_DIGEST`(위 sha256) 두 줄은 이미 맞는 값이라 고칠 것이 없었다. 평문 이름은 확인하지 않았다(필요 없었음).

### 이름 검사 (docs/reviews/*.md)

이름 해시 검사기(`tests/test_public_docs.py`)는 저장소 전체 텍스트 파일을 훑는다. 컨테이너에서 `uv run pytest tests/test_public_docs.py -q`를 돌려 197 passed, exit 0을 실측했고, 그 안에 `docs/reviews/*.md`(병합으로 들어온 lab-ch01-rest·lab-ch02·lab-publish 보고서 포함)를 검사하는 `test_no_private_document_references`가 들어 있다. 기존 보고서에서 잡힌 줄은 없었다.

이번 절을 처음 커밋한 보고서 초안에서는 검사기가 한 줄을 잡았다. `docs/reviews/lab-int1.md:164`, 규칙 종류는 이름 해시(비공개 이름 낱말)다. 잡힌 낱말의 앞 부분은 비공개 트리 스크립트 이름이었고, 그 줄의 낱말만 바꿔(스크립트 이름과 컨테이너 이미지 이름 대신 "비공개 트리의 이름 해시 생성 스크립트", "개발 컨테이너"라는 일반 표기로) 새 커밋으로 고쳤다. 고친 뒤 컨테이너에서 같은 검사를 다시 돌려 통과를 실측했다(아래 시험 출력).

### 시험 출력 (병합 3)

이미지: `docker build -t mie:lab-int1 -f Dockerfile .`(빌드 로그는 로컬 임시 폴더에 받음, exit 0). 컨테이너 실행은 lab README의 명령(`--user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf`, HF 캐시 마운트)을 따랐고 컨테이너 이름에 브랜치 이름을 넣었다.

`uv run pytest -m "not gpu"` 2회(병합 직후 트리):

```
1회차(컨테이너 lab-int1-f52-pytest1): ================= 548 passed, 1 deselected in 61.19s =================  exit=0
2회차(컨테이너 lab-int1-f52-pytest2): ================= 548 passed, 1 deselected in 62.37s =================  exit=0
```

`uv run python sim/make_vectors.py --check` 2회(병합 직후 트리, 컨테이너 lab-int1-f52-vec1, lab-int1-f52-vec2):

```
1회차: exit=0
2회차: exit=0
```

보고서 커밋과 이름 검사 수정 커밋을 반영한 최종 이미지(같은 태그 `mie:lab-int1`, 캐시 재빌드)로 확인 시험을 다시 2회씩 돌렸다:

```
pytest -m "not gpu"(컨테이너 lab-int1-f52-final1, lab-int1-f52-final2):
  final1: ====================== 548 passed, 1 deselected in 54.51s ======================  exit=0
  final2: ====================== 548 passed, 1 deselected in 58.77s ======================  exit=0
sim/make_vectors.py --check(컨테이너 lab-int1-f52-fvec1, lab-int1-f52-fvec2):
  fvec1: exit=0
  fvec2: exit=0
```

시험 수: 548 collected(549에서 gpu 1건 deselected). 병합 2 끝의 344(343 passed + 1 deselected)에서 ch01-rest·ch02·publish 추가분이 합쳐진 수다. 갈래별 끝 값은 lab-ch01-rest 286 passed, lab-ch02 287 passed, lab-publish 448 passed(각 갈래 보고서)이고, 시험 정의 개수는 `git grep`로 세어 HEAD 244, 각 갈래 끝 148·158·178이라 HEAD가 합보다 적지 않다. 줄어든 것은 없다. 다만 갈래별 끝 이름 비교에서 하나만 확인했다: `test_readme_records_history_cleanup`(tests/test_public_docs.py)은 lab-ch01-rest·lab-ch02 끝에 있던 시험인데 HEAD에 없다. 없앤 것은 병합이 아니라 lab-publish 갈래다. lab-publish는 이 시험(README에 이력 정리 사실을 적게 하는 방향)을 정반대 방향의 `test_readme_has_no_history_justification`(이력 정리 해명을 README에 쓰지 않는 것을 검사하는 시험)로 의도적으로 대체했고, 그 갈래의 승인된 설계 일부다. 대체 관계이므로 유실로 보지 않는다.

### 넘길 것 (병합 3)

없음. 지시서 범위(병합 커밋 세 개, 이름 해시 다시 쓰기, 시험 2회, `--check` 2회, 이름 검사)를 전부 채웠다. 해시 파일과 기대값은 이미 같아 추가 커밋이 필요 없었고, 보고서 초안의 이름 검사 적발 한 줄(위 「이름 검사」 절)만 낱말을 바꿔 고쳤다.

### 질문 (병합 3)

없음. 멈출 조건(한쪽 시험을 지우거나 느슨하게 해야만 녹색이 되는 경우)에 걸리지 않았다. 위 `test_readme_records_history_cleanup` 대체는 병합 결과가 아니라 lab-publish 갈래의 이미 승인된 변경이다.

### 속도 기록 (병합 3)

- 시작: 2026-12-15 03:39 UTC(지시서 읽기, 첫 저장소 확인 명령)
- 끝: 2026-12-15 03:50 UTC(최종 이미지로 확인 시험 재실행: 548 passed 2회, `--check` exit 0 2회)
- 끊긴 턴 수: 0

## 독립 확인 r1

브랜치: lab-int1(끝 `4de1327`, 기준 `6165d9c`) · 날짜: 2026-12-15 · 확인: 다른 모델이 새 사본에서 실측

이 절은 저자 트리를 고치지 않고 `$HOME/tmp/` 아래 사본을 새로 만들어 실측으로 확인한 결과다. 대상 저장소는 읽기만 하고, 확인은 그 사본을 담은 이미지에서 돌렸다.

### 시그니처·시험 이름·단언 대조

설계 메모의 공개 API 시그니처와 상수값을 지금 설치본과 대조했다. `model_forward_flops(cfg_like, *, n_ctx)`와 `mie/cost/memory.py`의 `kv_bytes_for`·`kv_bytes_per_token`·`weight_bytes`·`max_context_for_budget` 시그니처가 메모와 같다. 상수 `KV_REPORT_SEQS = (16, 32, 48, 64)`, `SEQ_QWEN3_8B = (1024, 2048, 4096, 8192, 16384, 32768, 40960)`도 메모 값 그대로다. 메모가 밝힌 시험 이름 중 이 갈래(ch01-rest·ch02·ch03·publish)에 속하는 것은 전부 들어 있고 통과했다. 메모에 ch04 파일에 있는 시험 이름 세 개(`test_kv_report_seqs_reachable`, `test_cached_matches_hf_use_cache`, `test_qwen3_tiny_random_matches_hf`)는 이 갈래에 없는데, ch04는 아직 합쳐지지 않아서다. 범위 밖이므로 보고 하지 않는다.

### 뮤턴트(모두 시험이 잡음)

병합 충돌이 났던 파일과 그 파일이 몰고 드는 핵심 함수에 뮤턴트를 하나씩 넣어 컨테이너 시험이 죽는지 보였다. 넣은 일곱 개 모두 시험이 잡았다.

| 함수(파일) | 바꾼 것 | 죽은 시험 수 |
|---|---|---|
| `kv_bytes_per_token`(sim/kv_cache.py) | 앞의 2를 곱하는 것을 빼감 | 9 |
| `attainable_flops`(sim/roofline.py) | min을 max로 바꿈 | 6 |
| `top_k_filter`(mie/sampling.py) | 지울 자리에 +inf를 채움 | 7 |
| `scaled_dot_scores`(sim/attention_matrix.py) | 나누기가 아니라 곱셈으로 스케일 | 7 |
| `Mulberry32.next_u32`(sim/prng.py) | 첫 갱신 증분 상수를 1 바꾸음 | 11 |
| kv-bytes 예산 환산(mie/cli.py) | 2^30을 10^9로 바꿈 | 1 |
| `FLOAT_TOLERANCE`(sim/make_vectors.py) | 1e-12를 1e-6으로 바꿈 | 4 |

### 병합 충돌 해결 검사

세 병합 커밋(`4f8e11f`·`9517fdc`·`5bbfa2f`)의 결합 diff를 두 부모와 대조했다. 시험 파일에서 삭제된 단언이나 명령 줄은 없었고, `mie/cli.py`에서는 양쪽 하위 명령(kv-bytes `--config`·`--seq-list`·`--mha-ratio`·`--budget-gib`·`--head-dim-check`와 bench bandwidth·gemm·warmup, tokenize·generate·flops)이 모두 살아 있다. `tests/test_vectors.py`의 벡터 파일 목록은 양쪽을 합친 다섯 파일(prng·kv_cache·roofline·sampling·attention_matrix)로 벌어졌고 좁혀지지 않았다.

병합 전 부모들이 가진 시험 이름 집합을 최종 HEAD와 대조하니, 빠진 이름은 `test_readme_records_history_cleanup` 하나였다. 이 시험은 publish 갈래(F49 승인)가 의도적으로 `test_readme_has_no_history_justification`으로 바꾼 것이고, 병합이 아니라 그 갈래의 승인된 변경이라 유실로 보지 않는다.

### 시험 수·이름 해시·공개 문서

- 컨테이너에서 `pytest -m "not gpu"`를 2회 돌렸다: 548 passed, 1 deselected, exit 0. 제외된 1 개는 `tests/test_ch03_gpu.py::test_gemm_measure_with_cuda_sync`(gpu 표식)이다. `sim/make_vectors.py --check`도 2회 exit 0.
- 시험 수 548은 모인 개수(전체 549, gpu 1 제외)다. 갈래별 끝 값(각 보고서의 286·287·448)을 더하면 겹쳐서 의미가 없지만, 이름 집합 대조로 빠진 시험이 위 하나뿐임을 확인했다.
- 이름 해시 목록(`tests/private_name_hashes.txt`)을 다른(비공개) 설계 저장소의 지금 main으로 다시 써 대조했다: 개수 784, sha256 `fafdd8c87384029a594e740166bdb0004cd7415e08a6c7b74617ca13c6806e3f`, 지금 커밋된 파일과 바이트 단위로 같다. 평문 이름은 확인하지 않았다.
- 공개 문서 검사(`tests/test_public_docs.py`): 197 passed, exit 0.

### 넘길 것

없음. 지시서 범위(시그니처·시험 이름·단언 대조, 뮤턴트 7개, 병합 충돌 해결 검사, 시험 2회, `--check` 2회, 이름 해시, 공개 문서 검사)를 전부 채웠다.

### 질문

없음. 멈출 조건(한쪽 시험을 지우거나 느슨하게 해야만 녹색이 되는 경우)에 걸리지 않았다.

### 속도 기록 (독립 확인 r1)

- 시작: 2026-12-15(첫 사본 생성)
- 끝: 2026-12-15(뮤턴트 7개 실측 + 최종 pytest 재확인)
- 끊긴 턴 수: 1(서버 재시작 1회)
