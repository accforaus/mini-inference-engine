# F82 보고서: lab CI 4단계에 ch01 `mie tokenize` 실습 명령 추가 (lab-tok 브랜치)

티켓: F82. 시작 커밋 `04a2464`(lab main, F81 병합). 이 브랜치에서 RED→GREEN 커밋으로 완료했다. 리뷰는 별도 리뷰 창에서 맡긴다.

## 저자 절

고친 것은 ci.yml 4단계와 시험 기준 목록뿐이다. README 명령·엔진·태그는 건드리지 않았다.

| # | 할 일 | 내용 | 커밋 |
|---|---|---|---|
| 1 | CI 4단계에 tokenize 추가 | `.github/workflows/ci.yml` 4단계의 ch01 블록 안, 2단계(diff)와 3단계(pytest) 사이에 `run uv run mie tokenize --text "<예문>"`를 넣었다. 주석은 「ch01 실습 3단계(책 확장안, 메모 3.6절)」로 적었다. 근거: 메모 3.6절 「실습 명령 3단계(설계 메모 ch01 실습 표 + 책 확장안의 `mie tokenize`)가 CI 4단계에서 종료 코드 0」, README ch01 행의 명령 순서(generate→tokenize→pytest)와 같은 위치 | 9d56e0f |
| 2 | RED 시험 | `tests/test_ci_and_docs.py`에 `test_ci_step4_runs_ch01_tokenize`를 추가했다: 4단계 섹션에서 주석이 아닌 `mie tokenize` run 줄이 정확히 한 개 있고 `--text`를 포함하는지 단언 | 3e74d2a(시험), 9d56e0f(GREEN에서 통과) |
| 3 | F81 기준 목록 갱신 | `tests/test_readme_chapter_table.py`의 `CI_STEP4_COMMANDS`에 `'mie tokenize --text "<예문>"'`(diff 뒤, pytest 앞)을 추가하고, `README_ONLY`에서 tokenize 항목을 뺐다. 예외 목록의 나머지 두 pytest 행(ch02 HF 대조, ch03 pytest)은 CI 2단계 전체 pytest가 덮으므로 그대로 둔다 | 9d56e0f |

### 단계 번호 해석

주석 번호를 「3단계」로 적은 이유: 메모 3.6절이 tokenize를 「실습 명령 3단계(설계 메모 ch01 실습 표 + 책 확장안의 `mie tokenize`)」에 묶었고, 설계 메모(series/01-llm-inference.md) ch01 실습 절차 표에는 tokenize가 없는 별개 명령(책 확장안 01-1 행)이라 기존 1·2단계 번호와 겹치지 않는 3단계로 두었다. 기존 pytest 줄의 「ch01 실습 3단계」 주석은 그대로 두어, 3단계 주석이 둘로 보인다. 이 번호 선택은 티켓의 「주석으로 「ch01 실습 N단계」」 조항 안에서의 해석이며, 다른 번호를 원하면 주석만 고치면 된다(명령과 기준 목록은 바뀌지 않는다).

### 메모와 설치본이 다른 곳

없다. tokenize의 CLI 서식(`mie/cli.py:675-679`, `--text` 필수·`--model` 기본 smollm2-135m·`--show-ids`)과 메모의 시그니처가 일치하고, 새 기호·함수를 만들지 않았다.

## 뮤턴트 표 (지정 뮤턴트 2개)

사본은 `$HOME/tmp/` 아래 임시 디렉터리에 두었다. 시험 범위는 `tests/test_ci_and_docs.py` + `tests/test_readme_chapter_table.py`(17시험)이고, 컨테이너 `mie-lab-tok-mutA`·`mie-lab-tok-mutB`에서 돌렸다.

| 뮤턴트 | 변경 | 결과 |
|---|---|---|
| A | ci.yml 4단계에서 `run uv run mie tokenize --text "<예문>"` 줄 삭제 | 죽음: 3 failed(`test_ci_step4_runs_ch01_tokenize`, `test_ci_step4_commands_are_pinned`, `test_readme_and_ci_share_the_same_exercise_sequence`), 14 passed, exit 1 |
| B | README ch01 행에서 `mie tokenize --text` → `--sentence` | 죽음: 3 failed(`test_exercise_commands_match_the_cli`, `test_readme_row_commands_are_pinned`, `test_readme_and_ci_share_the_same_exercise_sequence`), 14 passed, exit 1 |

뮤턴트 B에서 `--sentence`가 잡히는 경로 두 가지: README 행 고정 목록과 실제 CLI 파서 대조(`allow_abbrev=False`라 `--sentence`는 SystemExit). 로그: 뮤턴트 사본의 `mutA.log`·`mutB.log`(저장소 밖, `$HOME/tmp/` 아래).

## 시험 출력 줄

컨테이너 이미지는 `docker build -t mie:lab-tok -f Dockerfile .`(rc=0)으로 만들었고, 시험은 컨테이너 안에서 돌렸다. 긴 로그는 `$HOME/tmp/` 아래에 두었다(`build.log`·`red.log`·`green_scope.log`·`verify.log`·`ci4.log`).

- RED(3e74d2a, ci.yml 수정 전): `1 failed, 9 deselected`(exit 1) — 실패는 `test_ci_step4_runs_ch01_tokenize`뿐(`AssertionError: []`).
- GREEN 범위(`tests/test_ci_and_docs.py` + `tests/test_readme_chapter_table.py`): `17 passed`(exit 0).
- 전수 1회(컨테이너 `mie-lab-tok-test1`): `uv run pytest -m "not gpu" -q` → `631 passed, 2 deselected in 104.37s`(exit 0).
- 전수 2회(컨테이너 `mie-lab-tok-test2`): `631 passed, 2 deselected in 111.10s`(exit 0). F81의 `630 passed`에서 +1은 이 티켓의 새 시험이다.
- 위 두 전수 값(`631 passed`)은 보고서 커밋 전에 잰 값이다. 보고서 커밋 `542b59a`가 이 파일을 더하면서 `tests/test_public_docs.py`의 공개 문서 금지 표기에 걸려, 커밋 뒤 전수는 `1 failed, 630 passed`(독립 확인 r1에서 확인)가 되었다. F82-fix1에서 해당 표기를 허용 표현으로 고친 뒤 전수 시험을 다시 잰다.
- 벡터 대조: `uv run python sim/make_vectors.py --check` → exit 0.
- CI 4단계 명령 전체 로컬 실행(CI와 같은 서식: `--user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf` + HF 캐시 마운트, 컨테이너 `mie-lab-tok`): ch01~ch04 명령 14개(새 tokenize 포함) 모두 exit 0, 스크립트 전체 exit 0(`ci4 exit=0`, `CI4 ALL OK`). 주요 출력: tokenize `n_tokens: 8`, ch01 pytest `29 passed in 28.10s`, ch04 pytest `53 passed, 580 deselected in 23.61s`.

## 넘길 것

- F81이 적힌 규례가 그대로 유효하다: README 표나 ci.yml 4단계에 명령을 더하거나 빼면 `tests/test_readme_chapter_table.py`의 기준 목록(`README_ROW_COMMANDS`, `CI_STEP4_COMMANDS`, `README_ONLY`, `CI_ONLY`)을 함께 고쳐야 한다.이번에 tokenize를 CI에 넣으면서 `CI_STEP4_COMMANDS`에 더하고 `README_ONLY`에서 뺐다.
- ch02 HF 대조 pytest 행과 ch03 pytest 행은 여전히 `README_ONLY`에 있다(CI 2단계 전체 pytest가 덮으므로 F82 범위 밖으로 두었다). 문자 그대로의 README·CI 동일성을 원하면 별개 결정이 필요하다(lab-low 보고서 질문 1의 남은 부분).
- `tests/test_ci_and_docs.py::test_ci_step4_runs_ch01_exercises`의 「ch01 실습 3단계 = generate×3 + diff + pytest」 해석 주석은 이번 변경 후에도 성립한다(tokenize 줄은 generate·pytest 카운트에 섞이지 않는다).

## 질문

없다. tokenize는 CI 환경(모델 캐시, 토큰 없음)에서 돌 수 있음을 컨테이너에서 확인했다: 토크나이저만 쓰고(`mie/cli.py:314-325`의 `_cmd_tokenize`는 `Tokenizer.from_pretrained(snapshot(...))`만 호출) 모델 가중치를 로드하지 않으며, 로컬 CI 4단계 재실행에서 HF 캐시 마운트 상태로 exit 0을 냈다.

## 속도 기록

- 시작: 2026-12-15 23:10 UTC 전후(지시서 읽은 뒤 첫 이미지 빌드 시작 시각 기준, 정확한 시작 시각은 따로 기록하지 않았다).
- 끝: 보고서 커밋 시각(아래 커밋의 시각과 같다).
- 끊긴 턴 수: 0(백그라운드 빌드·전수 시험·CI 4단계 실행은 모두 턴 안에서 로그를 확인하며 이어 받았다).
- 커밋: 3e74d2a(RED), 9d56e0f(GREEN), 보고서 커밋(이 파일).

## merge 때 겹칠 파일

- `.github/workflows/ci.yml`(4단계 ch01 블록), `tests/test_ci_and_docs.py`, `tests/test_readme_chapter_table.py`, `docs/reviews/lab-tok.md`(신규).
- 다른 브랜치가 ci.yml 4단계, README 챕터 태그 표, `tests/test_readme_chapter_table.py`의 기준 목록을 만졌다면 충돌 후보이다.

## 안 한 것·검증하지 못한 것

- 리뷰 판정(APPROVE/REQUEST CHANGES)은 하지 않았다(지시서 범위 밖).
- GitHub Actions 실제 실행은 못 돌렸다(로컬 컨테이너에서 같은 서식으로 대체). 4단계는 태그 push에서만 도므로 태그 검증은 태그 때다.
- GPU 시험은 추가·변경하지 않았고 `-m gpu` 시험은 실행하지 않았다(전수는 `-m "not gpu"`로 돌려 2개가 deselected로 빠진다).
- 뮤턴트는 티켓이 지정한 두 개만 돌렸다.

## 독립 확인 r1

이 절은 지시서 F82에 따라 별개 사본에서 실측과 뮤턴트로 확인한 결과다. 확인은 `$HOME/tmp/` 아래 새 사본(끝 커밋 `542b59a`)과 새로 빌드한 컨테이너 이미지에서 했고, 저자 트리는 이 절을 더하기 전까지 읽기만 했다.

**범위.** `git diff --name-only 04a2464 542b59a`는 네 파일(`.github/workflows/ci.yml`, `docs/reviews/lab-tok.md`, `tests/test_ci_and_docs.py`, `tests/test_readme_chapter_table.py`)이다. 허용 경로 밖 변경은 없다. 커밋은 `3e74d2a`(RED), `9d56e0f`(GREEN), `542b59a`(보고서) 세 개다.

**메모 대조.** 메모 3.6절의 「실습 명령 3단계(책 확장안의 `mie tokenize`)가 CI 4단계에서 종료 코드 0」과 설치본 `mie/cli.py`의 파서(`tokenize`, `--text` 필수, `--model` 기본 `smollm2-135m`, `--show-ids`)가 일치한다. F82는 새 Python 함수나 시그니처를 만들지 않는다. CI 4단계의 tokenize 줄을 정규화한 값 `mie tokenize --text "<예문>"`은 README ch01 행의 같은 명령과 같고 `README_ONLY`에는 tokenize가 없다. 새 시험 `test_ci_step4_runs_ch01_tokenize`는 주석이 아닌 tokenize 줄이 하나이며 `--text`를 포함하는지 단언한다.

**컨테이너 전수.** 끝 커밋 `542b59a`에서 `uv run pytest -m "not gpu" -q`를 두 번 돌렸다. 두 번 모두 `1 failed, 630 passed, 2 deselected`(exit 1, 107.93s/102.72s)였다. 실패는 `tests/test_public_docs.py::test_no_private_document_references` 하나이고, 이 보고서 11행과 17행의 비공개 문서 표기가 공개 문서 금지 표기에 걸린다. `uv run python sim/make_vectors.py --check`는 exit 0이다.

**CI 4단계.** 4단계 명령 14개(새 tokenize 포함)를 CI와 같은 서식(`--user`, `HOME=/tmp`, `HF_HOME=/hf`, HF 캐시 마운트)으로 컨테이너 이미지에서 처음부터 끝까지 한 번 돌려 전체 exit 0을 확인했다. tokenize는 `n_tokens: 8`을 출력했고, ch01 pytest는 `29 passed`, ch04 pytest는 `53 passed, 580 deselected`였다.

**뮤턴트.** 새 사본에서 뮤턴트 8개(지정 2개와 확인 중 고른 6개)를 넣고 `tests/test_ci_and_docs.py`와 `tests/test_readme_chapter_table.py`(17시험)로 각각 돌렸다. 8개 모두 죽었다.

| 뮤턴트 | 변경 | 결과 |
|---|---|---|
| A(지정) | ci.yml 4단계 tokenize run 줄 삭제 | 3 failed, 14 passed |
| B(지정) | README ch01 행 `--text` → `--sentence` | 3 failed, 14 passed |
| C | ci.yml tokenize `--text` → `--sentence` | 3 failed, 14 passed |
| D | ci.yml tokenize 줄을 ch01 pytest 뒤로 이동 | 2 failed, 15 passed |
| E | ci.yml tokenize 줄 중복 | 3 failed, 14 passed |
| F | ci.yml tokenize run 줄 주석 처리 | 3 failed, 14 passed |
| G | README ch01 행 tokenize 명령 삭제 | 2 failed, 15 passed |
| H | ci.yml tokenize 예문 자리표시자 변경 | 2 failed, 15 passed |

**지적.**

- 높음 1: 끝 커밋에서 전수 시험이 실패한다(`1 failed, 630 passed`, exit 1). `docs/reviews/lab-tok.md` 11행과 17행의 비공개 문서 표기가 `tests/test_public_docs.py`의 공개 문서 금지 표기에 걸린다. 저자 보고서의 「631 passed」는 보고서 커밋 전에 잰 값이라 끝 커밋 상태와 다르다. 해당 두 줄을 허용 표현으로 고치고 보고서 커밋 뒤 전수 시험을 다시 잰다.
- 낮음 1: 이 보고서 3행과 25행 등에 내부 절차 낱말과 저장소 밖 임시 경로가 남아 있다. 자동 시험은 잡지 않지만 공개 문서에 사내 절차와 도구 이름을 남기지 않는 규율에 맞춰, 새로 쓸 때는 `$HOME/tmp/ 아래 사본`처럼 적는다.

**결론.** CHANGES. 지정 뮤턴트 2개와 추가 6개는 모두 죽고, CI 4단계 전체 실행과 벡터 대조는 exit 0이며 허용 경로 밖 변경은 없지만, 끝 커밋의 전수 시험이 공개 문서 금지 표기 때문에 실패한다. 이 절을 더한 뒤 커밋에서도 같은 실패가 유지되는지 확인한다.