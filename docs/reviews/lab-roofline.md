# lab-roofline 작업 보고서

브랜치: lab-roofline(시작 d010423) · 날짜: 2026-12-15

## 저자 절

ch03의 roofline 모델, 사이트 시험 벡터, LLC 크기에 따른 GEMM 모양 고르기를 구현했다.
저자: 메인 에이전트(구현과 저자 확인까지만 하고, 판정은 다른 창에 맡긴다).

커밋(모두 새 커밋, 경로 지정 `git add`만 사용):

- `b46856c` test: roofline 모델·LLC GEMM 모양 시험 추가(구현 전, RED)
- `6d2c175` feat: roofline 모델 기준 구현·사이트 벡터·LLC GEMM 모양 고르기 추가(GREEN)
- `98cb28d` test: tmp_path 사본 목록에 roofline.json을 포함한다(벡터 추가에 따른 기존 시험 정비)
- (이 보고서 커밋)

만든 것과 고친 것:

- `sim/roofline.py`(신규): `operational_intensity`, `attainable_flops`, `ridge_point` 세 함수의 기준 구현.
  이름은 2026-12-15 용어 결정대로 `operational_intensity`이고, 독스트링에 정의를 한 줄로 적었다:
  "작업 강도: 주 메모리와 오가는 바이트 수 대비 수행한 부동소수점 연산 수(FLOP/byte)".
- `mie/cost/roofline.py`(신규): 세 함수를 재수출한다. 기존 `mie/cost/memory.py`("계산식은 sim 기준
  구현을 그대로 쓴다")와 같은 방식으로, 두 구현이 어긋날 자리를 막는다.
- `bench/run_ch03_gemm.py`(신규): `gemm_shape_for_llc`만 만들었다. 실험 진입점의 나머지는 지시서대로 만들지 않았다.
- `sim/make_vectors.py`: 등록만 더했다(임포트 한 줄, `ROOFLINE_TOL`·`ROOFLINE_CASES` 상수, `build()` 안의
  case 생성과 `"roofline.json"` 출력 줄 한 줄). 기존 줄은 옮기지 않고 고치지 않았다.
- `vectors/roofline.json`(신규): case 7개. 경계 I=0, 능선점 아래, I=I*(능선점), 능선점 위,
  M=1(GEMV) 두 개(bf16·fp32, 강도가 2/elem_bytes에 가까움), 2의 거듭제곱 큰 값 case를 담았다.
  case마다 입력 하나(flops, bytes, peak_flops, bandwidth)에서 기대값 세 개(intensity,
  attainable_flops, ridge_point)를 낸다. 기존 kv_cache.json의 "입력 하나 → 출력 여러 개" 형태와 같다.
  tolerance는 `{"abs": 0, "rel": 1e-12}`이다(float 결과라 언어 간 정확 일치를 전제하지 않는다).
- `tests/test_roofline.py`(신규): 파라미터를 포함해 24개 시험. 지시에서 지정한 다섯 개
  (`test_attainable_is_min`, `test_ridge_point`, `test_roofline_vectors_match`,
  `test_llc_mode_working_set_exceeds_llc`, `test_sim_roofline_matches_mie_cost`)에 더해
  정의 확인과 잘못된 입력 거부를 지킨다.
- `tests/test_vectors.py`: tmp_path 사본 목록에 `roofline.json`을 더한 시험 두 개를 고쳤다.
  이 정비가 없으면 새 벡터가 빠져 `--check`가 실패한다(아래 시험 출력 줄 참고).

결정(요건이 명확하지 않은 곳은 가장 보수적인 쪽으로 진행):

- `gemm_shape_for_llc`는 가중치 바이트 K*N*elem_bytes가 factor*llc_bytes 이상인
  가장 작은 정사각 모양(K == N)을 돌려준다. 요구 조건이 시그니처와 단언(가중치 바이트 ≥ factor × LLC)
  뿐이고 모양 고르는 방식이 정해지지 않아, 가장 결정적인 정사각 모양을 골랐다. 최소성도 시험에 넣었다.
- 입력 검증은 기존 `sim/kv_cache.py` 방식을 따랐다. int 파라미터는 종류와 최솟값을 확인하고,
  float 파라미터는 bool·유한하지 않은 값(NaN·inf)·음수를 거부한다. bytes_=0과 bandwidth ≤ 0은 오류다.

하지 않은 것(지시서 범위):

- `mie/cost/flops.py`, `bench/harness.py`, CLI, torch를 쓰는 파일은 만들지 않았다.
  `pyproject.toml`은 고치지 않았다. 판정 내리지 않았다.

## 시험 출력 줄

모두 컨테이너 안에서 돌렸다. 이미지: `docker build -t mie:lab-roofline -f Dockerfile .`,
실행: README의 `docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf ...` 방식.

RED 확인(커밋 `b46856c`, 구현 전):

- exit=2, `ERROR tests/test_roofline.py`, `ModuleNotFoundError: No module named 'bench.run_ch03_gemm'`

구현 직후 첫 실행(커밋 `6d2c175`, test_vectors 정비 전):

- exit=1, `2 failed, 253 passed`. 실패한 두 개는 `tests/test_vectors.py`의 tmp_path 사본 목록에
  `roofline.json`이 없기 때문이었고, `98cb28d`에서 고쳤다.

공식 2회(커밋 `98cb28d`):

- run1: `uv run pytest -m "not gpu"` → exit=0, `============================= 255 passed in 7.83s ==============================`
- run2: `uv run pytest -m "not gpu"` → exit=0, `============================= 255 passed in 7.73s ==============================`
- run1: `uv run python sim/make_vectors.py --check` → exit=0(출력 없음)
- run2: `uv run python sim/make_vectors.py --check` → exit=0(출력 없음)
- `tests/test_roofline.py`를 단독으로 verbose 실행: `24 passed in 0.05s`

보고서 커밋(`a183682`) 뒤 최종 확인:

- `uv run pytest -m "not gpu"` → exit=0, `============================= 255 passed in 7.76s ==============================`
- `uv run python sim/make_vectors.py --check` → exit=0

새 시험 전 기준은 231개였다(255 - 24).

## 넘길 것

- `test_sim_roofline_matches_mie_cost`의 flops 대조 부분: `mie/cost/flops.py`가 들어온 뒤 더한다
  (시험 주석에 적어 두었다).
- 사이트 `roofline.ts`의 `gemmCost`용 case: flops 모듈이 필요하므로 `vectors/roofline.json`에 넣지 않았다.
- `tests/test_vectors.py`의 `test_vector_file_format`, `test_integer_vectors_have_exact_tolerance` 루프는
  prng.json·kv_cache.json만 덮는다. roofline.json 형식은 `test_roofline_vectors_match`가 간접적으로 지킨다.
- `bench/run_ch03_gemm.py`의 나머지 실험 진입점과 `bench/harness.py`(다른 티켓).
- `gemm_shape_for_llc`의 모양 고르는 방식(정사각 대 K 고정)은 질문 절 항목이고, 지금은 정사각이다.

## 질문

- `gemm_shape_for_llc`의 정사각 모양(K == N)이 의도한 모양인가? 요구 조건은 "가중치 바이트 ≥ factor × LLC"뿐이어서
  조건을 채우는 가장 작은 정사각 모양으로 진행했다. 다른 모양이 의도라면 이 함수와 그 시험만 고치면 된다.

## 속도 기록

- 시작: 2026-12-15 02:41 UTC
- 끝: 2026-12-15 02:53 UTC
- 끊긴 턴 수: 2회(백그라운드로 띄운 이미지 빌드 두 개의 완료 알림에서 재개)
- 긴 로그는 저장소 밖 임시 디렉터리 파일로 받아 grep으로 확인했다(홈 경로는 공개 저장소에 적지 않는다).

## merge 때 겹칠 파일

- `sim/make_vectors.py`: 다른 창도 case를 더할 수 있다. 이 창의 변경은 추가만 있다
  (임포트 한 줄, 상수 블록, `build()` 안, 반환 dict의 `"roofline.json"` 줄).
- `vectors/roofline.json`: 신규 파일뿐이라 겹치지 않는다.
- `tests/test_vectors.py`: 다른 창이 사본 목록을 고치면 충돌할 수 있다.