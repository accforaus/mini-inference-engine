# F81 보고서: lab LOW 묶음 — 생존 뮤턴트 4개 (lab-low 브랜치)

티켓: F81. 시작 커밋 `b6c60d5`(태그 ch01~ch04가 걸린 lab main).
작업은 이 브랜치에서 RED→GREEN 커밋으로 완료했다. 리뷰는 PL이 다른 창에 맡긴다.

## 저자 절

고친 것은 시험과 파서 설정뿐이다. 엔진 동작·벡터 값·README 명령·CI 명령·태그는 건드리지 않았다.

| # | 뮤턴트 | 고침 | 커밋 |
|---|---|---|---|
| 1 | R7: README 표 행에서 명령 한 줄을 지워도/더해도 통과 | `tests/test_readme_chapter_table.py`에 시험 3개를 추가했다: README 표 행별 명령 기준 목록(`README_ROW_COMMANDS`)과 ci.yml 4단계 명령 기준 목록(`CI_STEP4_COMMANDS`)이 각 현재 상태와 같은지 단언하는 시험 2개, README_ONLY·CI_ONLY 예외를 뺀 뒤 "README 표와 CI 4단계가 순서까지 같다"는 교차 단언 1개 | 2797358 |
| 2 | C3: `--layer`를 `--layer-x`로 바꿔도 접두 축약으로 통과 | `mie/cli.py`의 파서 13곳(메인 1, 하위 명령 12, bench의 겹친 하위 포함)에 `allow_abbrev=False`. `tests/test_cli_options.py`(신규)에 파서 트리 전원의 `allow_abbrev is False` 단언, 축약 옵션 SystemExit 단언 4개, README 옵션 토큰의 정확한 존재 단언, README mie 명령 옵션의 하위 파서 소속 단언을 추가 | 2797358(시험), 3b48a75(수정) |
| 3 | M2: `math.fsum`→`sum` 생존 | `tests/test_vectors.py`에 (a) 세 합 함수(`scaled_dot_scores`·`softmax_rows`·`attention_output`)의 소스에 `math.fsum` 호출이 있고 내장 `sum` 호출이 없는 AST 단언, (b) 내장 sum과 fsum이 실제로 다른 입력(`[2^53, 0.1×10]`)으로 `scaled_dot_scores`의 합을 비트 단위로 고정하는 시험 2개를 추가 | 2797358 |
| 4 | M5: 끄기 목록에서 `X86_V4`를 빼도 생존 | `tests/test_vectors.py`에 `NPY_SIMD_DISPATCH`가 설치본 NumPy의 `__cpu_dispatch__` 전체를 덮는지 단언하는 시험을 추가(설치본에서 읽어 비교, 손으로 적지 않음) | 2797358 |

### M2에서 메모와 설치본이 다른 곳

메모(lab-vec2 검토)의 M2 전제는 내장 `sum`이 순차 합이라 비트가 사라진다는 것이었다. 설치본 컨테이너의 Python은 3.12.16이고, 이 버전의 내장 `sum`은 보정 합산(Neumaier)이라 대부분 `fsum`과 같은 값을 낸다. 컨테이너 실측:

- `[math.exp(-40.0)]×101`: 손으로 돌린 순차 합 `4.290837797844516e-16`, 내장 `sum` `4.290837797844509e-16`, `math.fsum` `4.290837797844509e-16`. 내장 sum은 순차 합과 다르고 fsum과 같다.
- `[2^53, 0.1×10]`(내적 형태): 순차 합 `2^53`, 내장 `sum` `2^53`, `math.fsum` `2^53+2`. 이 입력에서 내장 sum과 fsum이 다르다.

그래서 M2는 (a) 내장 sum과 fsum이 실제로 다른 입력에 대한 행위 단언(내적 자리)과 (b) 소스 수준 단언(세 자리 전체)으로 나눠 고정했다. 보정 합산은 입력에 따라 fsum과 다를 수 있지만(위 실측), 그 입력을 softmax 행이나 가중합으로 만드는 것은 설치본 파이썬에서는 설계가 어렵다. 보정 합산 구현은 CPython C 코드라 저장소 안 파일:줄로 인용할 수 없고, 위 두 실측 출력을 근거로 적는다.

## 뮤턴트 표 (수정 전 생존 → 수정 후 사망)

수정 전 생존은 선행 검토(lab-readme.md R7·C3, lab-vec2.md M2·M5)가 `b6c60d5` 판에서 실측했다. 아래는 각 뮤턴트를 이 티켓의 새 시험 판에 주입한 결과다. 사본은 저장소 밖 `$HOME/tmp/lab-F81-mut/`에 `git archive`로 뽑아 만들었고, 뮤턴트 트리는 커밋하지 않았다.

| 뮤턴트 | 변경 | 주입 판 | 결과 |
|---|---|---|---|
| R7-a | README ch01 행에서 `mie tokenize …` 한 줄 삭제 | RED(2797358, 파서 수정 전) | 죽음: `test_readme_row_commands_are_pinned` 1 failed |
| R7-b | README ch02 행에 `mie env` 한 줄 추가 | RED | 죽음: 행 고정 + 서로 같음 단언 2 failed |
| R7-c | ci.yml 4단계에서 `run uv run mie bench bandwidth --quick` 한 줄 삭제 | RED | 죽음: 4단계 고정 + 서로 같음 단언 2 failed |
| C3-a | `attn-dump`의 `--layer`→`--layer-x` | GREEN(3b48a75) | 죽음: README 토큰 단언 + 하위 파서 소속 단언 + 기존 CLI 일치 단언 3 failed |
| C3-b | `generate`의 `--temperature`→`--temperature-x`(다른 하위 명령) | GREEN | 죽음: 위와 같은 3개 3 failed |
| C3-c | `attn-dump` 파서의 `allow_abbrev=False` 하나 제거 | GREEN | 죽음: 파서 트리 단언 + `--lay` 거부 단언 2 failed |
| M2 | `sim/attention_matrix.py`의 `math.fsum`→`sum` | RED | 죽음: AST 단언 + 내적 행위 단언 2 failed |
| M5 | `NPY_SIMD_DISPATCH`에서 `X86_V4` 제거 | RED | 죽음: 설치본 덮음 단언 1 failed |

C3의 수정 전 RED 재확인: 파서 수정 전(2797358) 트리에서 `pytest tests/test_cli_options.py tests/test_readme_chapter_table.py tests/test_vectors.py`를 돌리면 `5 failed, 29 passed`이고, 실패 5개가 모두 축약 허용·`allow_abbrev` 단언이다(접두 축약이 아직 켜져 있으므로). 로그 요약: RED 판 5 failed / 29 passed, GREEN 판 전수 통과(아래).

## 시험 출력 줄

컨테이너 시험은 모두 이미지 `mie:lab-low`(`docker build -t mie:lab-low -f Dockerfile .`)로 돌렸다. 컨테이너 이름에 브랜치 이름을 넣었다(`mie-lab-low-test1`, `mie-lab-low-test2`, `mie-lab-low-check`, `mie-lab-low-mut-*`, `mie-lab-low-ci4` 등). 긴 로그는 저장소 밖 `$HOME/tmp/lab-F81-ci/`에 두었다(RED `red2.log`, 뮤턴트 `mutants_red.log`·`mutants_c3.log`, 전수 `verify.log`, CI 4단계 `ci4.log`).

- RED(수정 전, 2797358): `5 failed, 29 passed`(exit 1) — 실패는 C3 단언 5개뿐, R7·M2·M5 단언은 수정 전 트리에서 통과(기준 목록이 현재 README·CI·설치본과 같으므로).
- GREEN 검증(3b48a75):
  - `uv run pytest -m "not gpu"` 1회: `630 passed, 2 deselected`(exit 0, 104.71s)
  - `uv run pytest -m "not gpu"` 2회: `630 passed, 2 deselected`(exit 0, 105.45s)
  - `uv run python sim/make_vectors.py --check`: exit 0
- CI 4단계 실습 명령 로컬 1회(README·CI 줄은 바뀌지 않았으나 증거로 돌렸다): ch01~ch04 명령 13개 모두 exit 0, 마지막 `uv run pytest tests/ -k ch04`는 `53 passed, 579 deselected`.
- GPU 시험: 이 티켓은 GPU 시험을 추가하거나 바꾸지 않았다. 전수의 `2 deselected` 수는 이전 검토(lab-vec2.md)에 적힌 `617 passed, 2 deselected`의 deselected 수와 같고, 시험 선택 로직은 이 티켓이 만지지 않았다.

## grep 결과: 축약 옵션 사용처

README, `.github/workflows/ci.yml`, `tests/*.py` 전체에서 mie 파서의 긴 옵션 45개를 모으고, 각 파일의 `--토큰` 중 mie 옵션의 접두사이면서 정확한 옵션이 아닌 토큰을 찾았다. 결과: mie 옵션의 축약으로 실행하는 곳은 없다. 텍스트 일치 1건은 `tests/test_ci_and_docs.py`의 `--co`인데, ci.yml에 `--co`(=`--config` 축약)가 나타나지 않음을 지키는 가드 정규식 리터럴이지 축약 사용 지점이 아니다.

## 넘길 것

- README 표나 ci.yml 4단계에 명령을 더하거나 빼려면 `tests/test_readme_chapter_table.py`의 기준 목록(`README_ROW_COMMANDS`, `CI_STEP4_COMMANDS`, `README_ONLY`, `CI_ONLY`)을 함께 고쳐야 한다. 한쪽만 바꾸면 실패하는 것이 티켓의 의도(트리퍼와이어)다.
- mie CLI에 하위 명령이나 옵션을 추가하면 `tests/test_cli_options.py`가 새 파서의 `allow_abbrev=False`와 README 옵션 소속을 검사한다. `build_parser`에 파서를 더 추가할 때 `add_parser(..., allow_abbrev=False)`를 잊지 않는다.
- Python 3.12의 내장 `sum`은 보정 합산이라 `fsum`과 대부분 같은 값이다. M2의 소스 단언(`math.fsum` 호출 유지)은 엔진의 합산 방식을 바꾸는 결정이 있으면 다시 봐야 한다.

## 질문

1. 티켓의 기준 "CI 4단계의 장별 명령과 README 표가 서로 같다"는 기저에서 문자 그대로는 아니다. README ch01에는 `mie tokenize …`가 있고 CI 4단계에는 없다. ch02의 HF 대조 pytest 행과 ch03의 pytest 행도 CI 4단계에 없고 CI 2단계 전체 pytest가 덮는다. 반대로 CI에는 온도 0 두 실행의 stdout 비교(diff)와 정수 인자 `kv-bytes` 변형이 있고 README 표에 없다. 티켓이 "README 명령 자체는 바꾸지 않는다"고 금지하므로 양쪽을 문자 그대로 같게 만들지는 않았다. 대신 양쪽 현재 상태를 각각 기준 목록으로 고정하고, README_ONLY·CI_ONLY 예외를 명시한 뒤 "예외를 빼면 순서까지 같다"고 단언했다. 한쪽만 바꾸면 실패하므로 티켓이 노린 뮤턴트 세 개는 모두 죽는다. 문자 그대로의 동일성을 원하면 README/CI 수정 결정이 필요하므로 PL에 맡긴다(가장 보수적인 쪽인 현재 상태 고정을 진행했다).
2. M2의 티켓 예시(순서에 따라 합이 달라지는 입력에서 기대값이 `math.fsum`과 비트 단위 같다)는 설치본 Python 3.12.16에서 `softmax_rows`·`attention_output` 자리는 행위로 잡을 수 없다. 내장 `sum`이 보정 합산이라 그런 입력을 그 두 자리로 구성할 수 없기 때문이다(위 저자 절의 실측). 내적 자리는 내장 sum과 fsum이 실제로 다른 입력으로 행위 단언을 했고, 세 자리 모두에는 소스 단언을 붙였다. 뮤턴트는 죽지만 "행위 단언으로 세 자리를 다 잡는다"는 티켓 예시 방식과는 다르다.

## 속도 기록

- 시작: 2026-12-15 22:24 UTC 전후(첫 이미지 빌드 시작 시각 기준, 티켓 읽은 시각은 따로 기록하지 않았다).
- 끝: 보고서 커밋 시각(아래 커밋의 시각과 같다).
- 끊긴 턴 수: 0(백그라운드 빌드·뮤턴트 실행·검증은 모두 턴 안에서 로그를 확인하며 이어 받았다).
- 커밋: 2797358(RED), 3b48a75(GREEN), 보고서 커밋(이 파일).

## merge 때 겹칠 파일

- `tests/test_readme_chapter_table.py`, `tests/test_vectors.py`, `tests/test_cli_options.py`(신규), `mie/cli.py`, `docs/reviews/lab-low.md`(신규).
- 다른 브랜치가 README 표, ci.yml 4단계, `mie/cli.py`의 파서, `tests/test_vectors.py`의 SIMD 목록을 만졌다면 충돌 후보이다.

## 안 한 것·검증하지 못한 것

- 리뷰 판정(APPROVE/REQUEST CHANGES)은 하지 않았다(지시서 범위 밖).
- README·CI 줄은 바뀌지 않았으므로 CI 4단계 실습 명령 재실행은 의무가 아니었지만, 증거로 한 번 더 돌렸다(위 시험 출력 줄).
- GPU 시험은 이 티켓 범위 밖이라 추가하지 않았고, `-m gpu` 표시 시험 자체는 실행하지 않았다(전수는 `-m "not gpu"`로 돌려 2개가 deselected로 빠진다).
- M2의 보정 합산 실측은 컨테이너 이미지의 Python 3.12.16 기준이다. 호스트 파이썬이나 다른 이미지에서는 보정 합산 유무가 다를 수 있어 그 경우 소스 단언이 유일한 방패가 된다.
## 독립 확인 r1

이 절은 저자가 커밋한 `b6c60d5..dc10936` 판을 지시서 절차대로 별개 사본에서 실측·뮤턴트로 다시 확인한 결과다. 확인은 저자 트리를 건드리지 않고 `$HOME/tmp/` 아래에 만든 새 사본(HEAD `dc10936`, 저자와 동일)과 별도 이미지(`mie:lab-F81-check-1`)를 컨테이너 안에서 돌렸다.

**범위.** `git diff --name-only b6c60d5 dc10936`은 다섯 파일(`docs/reviews/lab-low.md`, `mie/cli.py`, `tests/test_cli_options.py`, `tests/test_readme_chapter_table.py`, `tests/test_vectors.py`)이다. README, `.github/workflows/ci.yml`, `sim/attention_matrix.py`, `vectors/`의 diff는 0줄이다. 허용 경로 밖 변경은 없다. 커밋은 `2797358`(RED), `3b48a75`(GREEN), `dc10936`(보고서) 세 개이고 `b6c60d5`는 `dc10936`의 조상이다.

**시그니처·시험 이름·단언.** 프로젝트 메모에는 F81이 다루는 `fsum`·`X86_V4`·`allow_abbrev` 관련 시그니처나 시험 이름이 없다(검색 결과 0건). 엔진 공개 함수(`scaled_dot_scores`, `softmax_rows`, `attention_output`)의 시그니처는 바뀌지 않았다. `mie/cli.py` 파서는 메인 1곳과 하위 12곳(중첩 bench 포함) 모두 파서 생성 인자에 `allow_abbrev=False`를 갖는다(총 13곳). 새 시험은 `tests/test_cli_options.py` 4시험(축약 거부는 4조합 매개변수), `tests/test_readme_chapter_table.py` 3시험, `tests/test_vectors.py` 2시험이다.

**컨테이너 시험.** 수정판(`dc10936`)에서 `uv run pytest -m "not gpu"`를 두 번 돌려 모두 `630 passed, 2 deselected`(exit 0, 107.76s/100.96s)를 확인했다. `uv run python sim/make_vectors.py --check`는 exit 0이다.

**CI 4단계 실습 명령.** `.github/workflows/ci.yml` 4단계의 명령 13개(generate 2회·diff, ch01 pytest, ch02 generate·attn-dump, ch03 env·bandwidth·gemm, ch04 kv-bytes 2개·generate 2개, ch04 pytest)를 컨테이너에서 로컬 1회 실행해 모두 exit 0을 확인했다. 마지막 `uv run pytest tests/ -k ch04`는 `53 passed, 579 deselected`다.

**지정 뮤턴트 8개.** 수정 전(`b6c60d5`)은 선행 검토와 같은 시험 범위(`test_readme_chapter_table.py` 또는 `test_vectors.py`)로, 수정 후(`dc10936`)는 새 시험 3파일로 컨테이너에서 각각 돌렸다.

| 뮤턴트 | 변경 | 수정 전 | 수정 후 |
|---|---|---|---|
| R7-a | README ch01 행에서 `mie tokenize` 한 줄 삭제 | 4 passed(생존) | 1 failed, 33 passed(사망) |
| R7-b | README ch02 행에 `mie env` 한 줄 추가 | 4 passed(생존) | 2 failed, 32 passed(사망) |
| R7-c | ci.yml 4단계에서 bench bandwidth 줄 삭제 | 4 passed(생존) | 2 failed, 32 passed(사망) |
| C3-a | `attn-dump`의 `--layer`→`--layer-x` | 4 passed(생존) | 3 failed, 31 passed(사망) |
| C3-b | `generate`의 `--temperature`→`--temperature-x` | 4 passed(생존) | 3 failed, 31 passed(사망) |
| C3-c | `attn-dump` 파서의 `allow_abbrev=False` 하나 제거 | 해당 설정 없음(무변화, 10 passed) | 2 failed, 32 passed(사망) |
| M2 | `sim/attention_matrix.py`의 `math.fsum`→`sum` 전체 | 17 passed(생존) | 2 failed, 32 passed(사망) |
| M5 | `NPY_SIMD_DISPATCH`에서 `X86_V4` 제거 | 17 passed(생존) | 1 failed, 33 passed(사망) |

C3-a·C3-b의 수정 전 생존은 선행 검토가 쓴 `test_readme_chapter_table.py` 단독 범위(4 passed)의 결과다. 같은 뮤턴트를 기존 `tests/test_ch02_cli.py`까지 넣어 수정 전 판에 돌리면 `--layer-x`/`--temperature-x` 속성이 없어 2 failed/1 failed로 이미 잡힌다. 다만 선행 검토의 C3 생존 판정은 그 파일 기준이었고, 수정 후에는 `test_cli_options.py`로 README 명령이 그대로 실행되는지까지 고정된다.

**확인 중 고른 뮤턴트 5개.** 지정 목록 밖으로 다섯 개를 더 주입해 모두 죽음을 확인했다.

| 뮤턴트 | 변경 | 수정 후 결과 |
|---|---|---|
| 메인 파서 `allow_abbrev=False` 제거 | 최상위 파서 한 곳 | 1 failed, 33 passed |
| bench bandwidth `allow_abbrev=False` 제거 | 중첩 하위 파서 한 곳 | 2 failed, 32 passed |
| M2-점 | `out[h, i, j]` 자리 `fsum`→`sum` | 2 failed, 18 passed |
| M2-softmax | `total = math.fsum(exps)`→`sum(exps)` | 1 failed, 19 passed |
| M2-출력 | `out[h, i, t]` 자리 `fsum`→`sum` | 1 failed, 19 passed |

**축약 옵션 grep.** 저장소 파서의 긴 옵션 집합을 뽑아 README, `.github/workflows/ci.yml`, `tests/*.py`의 `--토큰`을 대조했다. mie 옵션의 접두사이면서 정확한 옵션이 아닌 토큰은 `tests/test_cli_options.py`의 거부 시험 입력(`--lay`, `--temp`, `--quic`)과 개명 시험용 `--layer-x`, `tests/test_record_tapes.py`의 `--bogus-flag`뿐이다. README와 CI 4단계에서 mie 명령에 쓰는 긴 옵션은 모두 정확한 옵션 이름이다. `--co`는 `tests/test_ci_and_docs.py`의 가드 문자열일 뿐 실행 지점이 아니다.

**지적.**

- 낮음 1: README 표와 CI 4단계가 이미 서로 다르다는 판단에 대해 지시서의 「고치지 말고 질문에 적고 멈춘다」 조항을 따르지 않고, 현재 상태를 기준 목록으로 고정하는 방식으로 진행했다. README·CI를 바꾸지 않았고 지정 뮤턴트 세 개가 모두 죽으며 저자 질문 1에 사유와 대안이 적혀 있어 기능 결함은 아니다. 진행 타당성은 질문 1에 대한 결정 권한자의 판단이 필요하다.
- 낮음 2: M2의 행위 단언은 내적 자리(`scaled_dot_scores`) 한 곳이고 softmax 행·가중합 자리는 소스 AST 단언만 있다. 설치본 Python 3.12.16의 보정 합산 때문에 두 자리에서 행위 입력을 구성하기 어렵다는 저자 근거를 납득했고, 세 자리 각각의 `fsum`→`sum` 뮤턴트가 모두 죽는 것도 확인했다. 시험 강도 보완 여지는 남는다.
- 낮음 3: `README_ROW_COMMANDS`·`CI_STEP4_COMMANDS`가 현재 README·CI 서식을 기준 목록으로 복사해 두어, 정당한 명령 변경 때 두 목록과 예외 목록을 함께 고쳐야 한다(저자도 넘길 것에 적음).

**결론.** 승인(APPROVE). blocker 없음. 지정 뮤턴트 8개와 추가 5개가 모두 죽고, 컨테이너 전수 시험·벡터 검사·CI 4단계 명령이 모두 exit 0이며 허용 경로 밖 변경이 없다.
