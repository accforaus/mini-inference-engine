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