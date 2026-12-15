# F71 보고서: lab CI 4단계에 ch02 실습 2·3단계 명령을 넣는다

- 근거: 티켓 F71, F61 보고서(`docs/reviews/lab-ci-practice.md`)의 넘길 것 1, F63 보고서(`docs/reviews/lab-ch02-cli.md`)의 넘길 것 1.
- 기준: lab main `d2c9d53`. 브랜치 `lab-ci-ch02`.
- 커밋: RED `b649a4e`(시험만) → GREEN `c96ebb2`(ci.yml) → 보고서 커밋.
- 실습 명령의 출처: 「01-llm-inference」 글의 ch02 실습 절차 표(비공개 저장소의 문서라 여기에는 경로를 적지 않는다). 2단계 `mie generate --engine mie … --temperature 0`, 3단계 `mie attn-dump … --layer 0 --head 0`. 설치본 CLI에 두 명령이 모두 있고(`mie/cli.py`의 generate 서브파서 `--engine`, `attn-dump` 하위 명령) 메모와 다르지 않았다.

## 저자 절

수정한 파일은 두 개다.

1. `tests/test_ci_and_docs.py`:
   - 새 시험 `test_ci_step4_runs_ch02_exercises`를 더했다. 4단계에 `mie generate --engine mie` 줄이 정확히 한 개 있고 `--temperature 0`을 단다, `mie attn-dump` 줄이 정확히 한 개 있고 `--layer 0`·`--head 0`을 단다를 고정한다.
   - `test_ci_step4_runs_ch01_exercises`의 「ch02 CLI가 없으므로 `--engine`·`attn-dump`이 4단계에 없다」 단언 두 줄을 지우고 그 자리에 주석 한 줄을 두었다. 이 단언은 F61 보고서의 넘길 것 1이 「ch02 CLI가 추가되면 함께 고쳐야 한다」고 적은 것이다. 새 단언은 위 새 시험이 대체한다.
2. `.github/workflows/ci.yml` 4단계: ch01 pytest 줄 뒤에 ch02 실습 2·3단계 두 줄을 추가했다.
   - `run uv run mie generate --engine mie --temperature 0`
   - `run uv run mie attn-dump --layer 0 --head 0`
   - ch03 줄과 기존 줄은 손대지 않았다.

해석과 결정:

- 실습 표의 `--model HuggingFaceTB/SmolLM2-135M`과 `--prompt "<예문>"`은 CLI 기본값으로 둔다. F61 보고서의 질문 1에서 쓴 해석(모델 키 `smollm2-135m`이 같은 repo·revision을 가리키고, 프롬프트는 고정 프롬프트 `FIXED_PROMPT`)을 그대로 따른다.
- 실습 2단계의 `--temperature 0`은 표에 있으므로 명시했다. 표에 없는 `--seed`·`--show-ids`는 넣지 않았다(ch01 줄의 옵션과 섞이지 않게 ch02 줄은 표에 적힌 것만 둔다).
- 실습 1단계(ch02 HF 대조 pytest)는 ci.yml에 새 줄을 넣지 않고 2단계 pytest가 이미 돌리는지 확인만 했다. 확인 명령: 컨테이너에서 `uv run pytest -m "not gpu" tests/test_ch02_model_vs_hf.py --collect-only -q` → exit 0, `2 tests collected in 1.71s`(`test_model_vs_hf_hidden_per_layer_fp32`, `test_model_vs_hf_logits_fp32`). 이 파일에 gpu 마크가 없으므로 2단계에서 선택된다.
- 「한 명령이 2분을 넘으면 넣지 않는다」 조건은 실측 결과(아래) 8초·4초로 발동하지 않았다.

## 시험 출력 줄

컨테이너에서만 돌렸다. 이미지는 `docker build -t mie:lab-ci-ch02 -f Dockerfile .`(RED 시점·GREEN 시점 모두 exit 0, GREEN 빌드는 의존성 레이어 캐시 히트).

- RED(새 시험 + 이전 ci.yml): `uv run pytest tests/test_ci_and_docs.py -v` → exit 1, `========================= 1 failed, 7 passed in 0.06s ==========================`. FAILED는 `test_ci_step4_runs_ch02_exercises` 하나고, ch01 시험(부재 단언을 지운 버전)은 PASSED.
- GREEN(새 시험 + 새 ci.yml): 같은 명령 → exit 0, `============================== 8 passed in 0.04s ==============================`.
- ci.yml YAML 파싱(호스트 python3, 문법 검사만): `yaml ok, steps: 10`, exit 0.
- 전체 시험 1회차: `uv run pytest -m "not gpu"` → exit 0, `================ 589 passed, 2 deselected in 104.54s (0:01:44) =================`.
- 전체 시험 2회차: 같은 명령 → exit 0, `================ 589 passed, 2 deselected in 144.21s (0:02:24) ================`. 589는 F68 보고서의 588에 새 시험 1개를 더한 수다.
- `uv run python sim/make_vectors.py --check` 1회차·2회차: 둘 다 exit 0, 출력 없음(불일치 없음).
- 보고서 추가본 공개 문서 검사: `uv run pytest tests/test_public_docs.py tests/test_ci_and_docs.py tests/test_repo_layout.py` → exit 0, `============================= 207 passed in 11.54s =============================`. 1차 시도는 exit 1로 이 보고서의 6행이 비공개 저장소 경로(`kb/...`)를 적었다가 적발했고, 경로를 빼고 다시 만들어 통과했다.

## 실측 (CI 4단계와 같은 실행 서식)

CI의 `run()`과 같은 서식(`--user`, `HOME=/tmp`, `HF_HOME=/hf`, HF 캐시 마운트, 컨테이너 이름에 브랜치명)으로 돌렸다. 시간은 컨테이너 실행 전체(컨테이너 시작 포함)의 `date +%s` 차이다.

| 명령 | exit | 걸린 초 | 출력 요약 |
|---|---|---|---|
| `mie generate --engine mie --temperature 0`(신규) | 0 | 8 | 생성 텍스트(고정 프롬프트에 이어지는 문장 반복) |
| `mie attn-dump --layer 0 --head 0`(신규) | 0 | 4 | 헤더 `layer 0 head 0`, 10행 토큰×토큰 표, 첫 행 `1.0 0.0 …`(행 합 1) |

4단계 전체 시간: F61 보고서의 같은 기계 기준 4단계 합 약 75초에 신규 두 명령의 12초를 더하면 약 90초다. GitHub Actions 잡의 기본 시간 제한은 6시간이므로 제한 안에 여유 있게 들어온다. 메모에 4단계용 수치 시간 제한은 없다(F61 보고서의 질문 2와 같은 해석).

## 넘길 것

1. 실습 표 2단계의 기대 출력은 「ch01과 같은 토큰열」이다. ci.yml은 명령의 exit 0만 확인하고 `--engine hf` 실행과의 토큰열 비교는 하지 않는다. 비교는 `tests/test_ch02_model_vs_hf.py`의 `test_generate_engine_mie_matches_ch01`(2단계 pytest)이 이미 한다. 4단계에 두 엔진 비교 줄을 넣을지는 별도 티켓에서 정하면 좋겠다.
2. 태그·README 표는 이 티켓 범위가 아니라 손대지 않았다.
3. 임시 로그는 `$HOME/tmp/` 아래에만 두었다. 저장소에 넣지 않았다.

## 질문

1. 「4단계 전체 시간이 CI 제한 안인지」를 잡 기본 시간 제한(6시간)으로 해석했다. 메모나 다른 문서에 별도 수치가 있으면 알려 달라.

## 속도 기록

- 시작: 2026-12-15 08:17 UTC(이 세션의 첫 명령, 로그 `start.txt`). 끝: 보고서 커밋 시각.
- 끊긴 턴 수: 0.

## merge 때 겹칠 파일

- `.github/workflows/ci.yml`(4단계 영역): 4단계에 명령을 더하는 다른 lab 브랜치와 겹칠 수 있다.
- `tests/test_ci_and_docs.py`(ch01 시험 끝과 ch03 시험 사이 영역).
- `docs/reviews/lab-ci-ch02.md`(신규): 다른 브랜치가 이 경로를 건드리지 않는 한 겹치지 않는다.

## 독립 확인 r1

- 대상: 브랜치 `lab-ci-ch02`, 끝 커밋 `6580e01`, 기준 `d2c9d53`. 새 사본을 「$HOME/tmp/ 아래 사본」에 만들어 검사했고 저자 작업 트리는 읽기만 했다.
- 메모 대조: 글의 ch02 실습 표 2단계(`mie generate --engine mie --model HuggingFaceTB/SmolLM2-135M --prompt "<예문>" --temperature 0`)와 3단계(`mie attn-dump --model HuggingFaceTB/SmolLM2-135M --prompt "<짧은 예문>" --layer 0 --head 0`)가 ci.yml 4단계 두 줄과 같다. `--model`·`--prompt`는 F61 보고서와 같은 해석으로 CLI 기본값을 쓰고, 나머지 옵션은 표와 같다. 새 시험 이름 `test_ci_step4_runs_ch02_exercises`와 단언(`--engine` 줄 1개, 그 값 `mie`, `--temperature 0`, `attn-dump` 줄 1개, `--layer 0`·`--head 0`)이 실제 ci.yml과 일치한다. 1단계 ch02 HF 대조 pytest는 2단계에 포함된다: 컨테이너에서 `uv run pytest -m "not gpu" tests/test_ch02_model_vs_hf.py --collect-only -q` → exit 0, 2 tests collected, gpu 선택 없음.
- 허용 경로: `d2c9d53..6580e01` 변경 파일은 `.github/workflows/ci.yml`, `tests/test_ci_and_docs.py`, `docs/reviews/lab-ci-ch02.md` 3개뿐이다. RED `b649a4e`는 시험 파일만, GREEN `c96ebb2`는 ci.yml만 바꾼다. `mie/`·`sim/`·README 변경은 0이다.
- 컨테이너 전체 시험(이미지 `mie:lab-ci-ch02-review`, README와 CI 서식 `--user`, `HOME=/tmp`, `HF_HOME=/hf`, 캐시 마운트):
  - 1회차 `uv run pytest -m "not gpu"` exit 0, `589 passed, 2 deselected in 88.92s (0:01:28)`
  - 2회차 같은 명령 exit 0, `589 passed, 2 deselected in 87.47s (0:01:27)`
  - `uv run python sim/make_vectors.py --check` exit 0, 출력 없음
  - ci.yml YAML 파싱: `yaml ok, steps: 10`, exit 0
- CI 4단계 ch02 명령 실측(컨테이너 실행 전체 시간): `mie generate --engine mie --temperature 0` exit 0, 9초. `mie attn-dump --layer 0 --head 0` exit 0, 5초. 두 명령 모두 2분 아래다.
- 뮤턴트: 새 사본의 ci.yml 사본을 만든 파일을 이미지 안 `/app/.github/workflows/ci.yml`에 읽기 전용으로 마운트하고 `uv run pytest tests/test_ci_and_docs.py -q`를 돌렸다. 8개 모두 시험을 죽였다.

| 뮤턴트 | 결과 | exit |
|---|---|---|
| m01 ch02 generate 줄 제거 | 죽음 | 1 |
| m02 ch02 attn-dump 줄 제거 | 죽음 | 1 |
| m03 generate `--temperature 0`을 `1`로 | 죽음 | 1 |
| m04 generate `--engine mie`를 `--engine hf`로 | 죽음 | 1 |
| m05 attn-dump `--layer 0`을 `--layer 1`로 | 죽음 | 1 |
| m06 attn-dump `--head 0`을 `--head 1`로 | 죽음 | 1 |
| m07 attn-dump 줄 복제 | 죽음 | 1 |
| m08 generate `--temperature 0` 제거 | 죽음 | 1 |

  명령 하나 빼기(m01, m02)와 인자 바꾸기(m03~m06) 모두 시험이 죽였다. 스스로 고른 m07, m08도 죽었다. 생존 0.
- 판정: 통과. 높음·중간 지적 0건.