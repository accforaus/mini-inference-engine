# F43 보고서 — ch01 순수 함수: stats·flops

브랜치 `lab-ch01-pure`, 기준 `d010423`(lab main). 지시서: 티켓 F43.

## 저자 절

커밋(새 커밋만, 경로 지정 add):

- `a300dc4` test: ch01 통계 요약·위치별 표·순전파 FLOPs 순수 함수 시험 (RED)
- `ec3c9cd` feat: ch01 통계 요약·위치별 표(mie/stats.py)와 decode 순전파 FLOPs(mie/cost/flops.py), 시험 단언 세 곳 수정 (GREEN)
- `0382aac` test: SmolLM2-135M fixture의 intermediate_size를 공개 config 값 1536으로 바로꿈(revision 93efa2f)

파일:

- 신규 `mie/stats.py`: `MEDIAN_MIN_N`, `P95_MIN_N`, `Stats`, `summarize`, `EVIDENCE_STATS_KEYS`, `to_evidence_stats`, `position_table`. 표준 라이브러리만 사용(math, statistics, dataclasses). p95는 nearest-rank 정수식 `r = -(-95·n // 100)`만 쓴다(부동소수점 곱 없음).
- 신규 `mie/cost/flops.py`: `model_forward_flops`. 독스트링의 식은 설계 메모를 그대로 따랐다(어텐션 항 4·L·n_ctx·H_q·d, N은 norm·임베딩·LM head 제외 레이어 행렬곱 가중치 수, n_ctx는 현재 토큰을 포함하는 키 수).
- 신규 `tests/test_ch01_stats.py`(19개 중 13), `tests/test_ch01_flops.py`(19개 중 6). p95 경계 사례 n=31 → 30, n=40 → 38 포함(두 정의의 통계를 가르는 사례).

수정 중 스스로 발견한 오타: 시험 파일 주석의 한자 혼입 2곳, 에러 메시지 어색한 띄어쓰기 1곳. 커밋 전에 모두 고쳤다.

보수적으로 진행한 결정(「질문」 절에도 적음):

1. `position_table`은 모드 안 반복 사이 단계 수 불일치뿐 아니라 모드 사이의 단계 수 불일치에도 ValueError를 낸다. 메모는 전자의 경우만 명시한다.
2. `to_evidence_stats`는 결과 값 중 유한한 수가 아니면 ValueError를 낸다.
3. `model_forward_flops`는 `n_ctx < 1`이면 ValueError를 낸다.
4. 설계 메모 독스트링의 사내 개정 번호 표기는 빼고 식은 그대로 두었다(공개 저장소라 외부 독자에게 의미 없는 표기).

fixture 검증(토큰 없이 공개 config.json을 HTTP로 받아 대조):

- SmolLM2-135M, revision `93efa2f`(models.toml 고정값): L=30, h=576, H_q=9, H_kv=3, I=1536, V=49152, tie_word_embeddings=true. config.json에 `head_dim` 필드가 없어 파생값 576/9=64를 fixture에 적었다. 최초 fixture는 intermediate_size를 2176으로 잘못 적었고, 실측 대조 후 `0382aac`에서 1536으로 고쳤다.
- Qwen3-0.6B: L=28, h=1024, H_q=16, H_kv=8, head_dim=128, I=3072, V=151936, tie=true. 공개 config.json과 일치(H_q·d = 2048 ≠ h = 1024 사례).

하지 않은 것(티켓 범위 밖):

- `mie flops` CLI, `--table-out`, `mie/config.py`, torch를 쓰는 파일은 만들지 않았다.
- `pyproject.toml`은 고치지 않았다.
- 모델을 받는 대조 시험(HF transformers)은 이 티켓의 순수 함수 범위 밖이라 하지 않았다.
- `EVIDENCE_STATS_KEYS`와 증거 스키마의 자동 대조는 하지 않았다(손으로 옮긴 값).

## 시험 출력

컨테이너: `docker build -t mie:lab-ch01-pure -f Dockerfile .` → exit 0. 시험은 컨테이너에서만 돌렸다.

- RED 확인(`a300dc4` 트리): `uv run pytest -m "not gpu"` → exit 2, `2 errors during collection`(ModuleNotFoundError: mie.stats, mie.cost.flops).
- 최종(`0382aac` 트리) 2회:
  - run1: `============================= 250 passed in 8.39s =============================`, exit 0
  - run2: `============================= 250 passed in 7.74s ==============================`, exit 0
  - skip 0건. 기존 231건 + 신규 19건.
- `uv run python sim/make_vectors.py --check` → 2회 모두 exit 0.
- GREEN 과정에서 시험 쪽 단언 수정 세 곳(짝수 n 중앙값 사례, p95/max 열 조건에서 한 모드의 n=12가 섞인 사례, 행 순서는 position 오름차순 우선). 셋 모두 기대값 계산의 시험 쪽 오류였고, 구현은 메모 규칙을 따랐다.

## 넘길 것

- 뮤턴트 후보: p95 정수식 `r = -(-95·n // 100)`, 짝수 n 중앙값, `position_table`의 p95/max 열 조건(모든 행의 n이 P95_MIN_N 이상인지), N 식의 네 항, attention 항의 QKᵀ 대비 2배 관계, lm_head가 tie와 무관하게 0이 아닌 점.
- `cfg_like`의 필드 이름(n_layers, hidden_size, num_attention_heads, num_key_value_heads, head_dim, intermediate_size, vocab_size)은 구현자가 정한 것이다. 메모에 이름이 명시돼 있지 않다.
- `position_table`은 모드별 반복 수를 각 행의 n으로 쓰고, p95 열 조건은 전모드 공통 하한으로 판정한다.

## 질문

- 저자 절의 보수적 결정 1~3(모드 간 단계 수 불일치 ValueError, 비유한 값 ValueError, n_ctx < 1 ValueError)이 수용 기준 밖이라고 판단되면 후속 티켓에서 제거할 수 있다. 지금은 가장 보수적인 쪽으로 진행했다.

## merge 때 겹칠 파일

- `mie/stats.py`, `mie/cost/flops.py`, `tests/test_ch01_stats.py`, `tests/test_ch01_flops.py`, `docs/reviews/lab-ch01-pure.md` — 전부 신규 파일이다. 다른 티켓이 같은 경로를 만들면 충돌이 확실하다.

## 속도 기록

- 시작: 2026-12-15 02:37:59 UTC
- 끝: 2026-12-15 02:44 UTC(보고서 커밋 직전)
- 끊긴 턴 수: 0
- 임시 로그: 저장소 밖 개인 임시 디렉터리(F43 접두)에 빌드·시험 로그만 두었다.

## 리뷰 r1

- 대상: `528fcb7`(기준 `d010423`), 새 clone `$HOME/tmp/kb-F43-review-1`. 저자 worktree는 보고서 커밋 외에는 건드리지 않았다.
- 판정: **APPROVE** (HIGH 0, MEDIUM 0, LOW 1)

### (1) 메모 대조

메모 3.2절 공개 API와 시그니처가 같다.

- `mie/stats.py`: `MEDIAN_MIN_N=10`, `P95_MIN_N=30`, `Stats(n, median, p95, min, max, samples)`, `summarize(samples)`, `EVIDENCE_STATS_KEYS`, `to_evidence_stats(s, *, scale=1.0)`, `position_table(samples, *, first_position)`. 표준 라이브러리(math, statistics, dataclasses)만 쓴다.
- `mie/cost/flops.py`: `model_forward_flops(cfg_like, *, n_ctx)`. `2N`의 N 식, 어텐션 `4·L·n_ctx·H_q·d`, `lm_head 2·h·V`, `total` 합이 메모 독스트링과 같다.
- 메모 3.3절의 통계·FLOPs 시험 15개 이름(사례 포함 19개)이 모두 있다. `test_p95_nearest_rank`에 n=30→29, n=31→30, n=38→37, n=40→38, n=60→57, n=100→95가 있다. `test_cli_flops_table_columns`는 티켓의 「만들지 않는 것」(`mie flops` CLI)이라 범위 밖이다.
- 추가한 보수적 검사(모드 사이 단계 수 불일치 ValueError, 비유한 stats 값 ValueError, `n_ctx < 1` ValueError)는 메모에 없는 확장이며 저자 보고서 「질문」에 적혀 있다. 지금 시험 범위와 충돌하지 않는다.

### (2) 뮤턴트 (8개, 모두 죽음)

clone에서 파일을 고쳐 `docker run ... /app/.venv/bin/python -m pytest -q <시험파일>`로 돌리고 `git show HEAD:<path>`로 되돌렸다.

| 뮤턴트 | 바꾼 곳 | 결과 |
|---|---|---|
| M1 | `_p95_nearest_rank`: `r = -(-95*n // 100)` → `r = 95*n // 100` | EXIT 1, 6 failed / 7 passed |
| M2 | `summarize`: `statistics.median` → `statistics.median_low` | EXIT 1, 4 failed / 9 passed |
| M3 | `position_table`: p95 열 조건 `all(...)` → `any(...)` | EXIT 1, 1 failed / 12 passed |
| M4 | `position_table`: 행 루프를 mode 바깥·step 안쪽으로 뒤집음 | EXIT 1, 1 failed / 12 passed |
| M5 | `model_forward_flops`: k·v 항의 `2 *` 제거 | EXIT 1, 3 failed / 3 passed |
| M6 | `model_forward_flops`: attention 계수 `4 *` → `2 *` | EXIT 1, 4 failed / 2 passed |
| M7 | `model_forward_flops`: tie일 때 `lm_head = 0` | EXIT 1, 3 failed / 3 passed |
| M8 | `to_evidence_stats`: `p50`에 `scale` 곱 제거 | EXIT 1, 1 failed / 12 passed |

### (3) 허용 경로

기준 `d010423..528fcb7`의 변경 파일은 `mie/stats.py`, `mie/cost/flops.py`, `tests/test_ch01_stats.py`, `tests/test_ch01_flops.py`, `docs/reviews/lab-ch01-pure.md` 다섯 개뿐이다. 모두 신규 파일이고 `pyproject.toml`·CLI·config 변경은 0이다. 커밋 diff에서 홈 경로·사내 주소·URL·AI 공동 저자 표기는 검색 결과 없음.

### (4) 컨테이너 실측

- `docker build -t mie:lab-ch01-pure-review -f Dockerfile .` → exit 0.
- `uv run pytest -m "not gpu"` 2회:
  - run1: `250 passed in 8.31s`, exit 0
  - run2: `250 passed in 7.92s`, exit 0
  - skip 0건(출력에 skipped 없음).
- `uv run python sim/make_vectors.py --check` → exit 0.
- 참고: 호스트 uid로 `/workspace`에 마운트해 `/app/.venv/bin/python -m pytest`로 돌린 비표준 실행에서는 `tests/test_runtime_user.py` 2건이 환경 차이로 실패했다(248 passed). 이미지 기본 실행에서는 모두 통과하므로 저자 보고의 250건과 같다.

### (5) GREEN 커밋 `ec3c9cd`의 시험 단언 3곳

느슨하게 만든 것이 아니고, 시험 쪽 기대값 오류를 메모에 맞춘 것이다. `a300dc4`의 옛 시험 파일을 현재 구현에 돌리면 `test_median_even_n`과 `test_position_table_columns_and_order`가 실패한다(2 failed, 11 passed).

1. `test_median_even_n`: 옛 입력 `list(range(1,16)) + [100]`의 중앙값은 8.5라 `15.5` 단언이 틀렸다. 새 입력은 정렬 뒤 8·9번째가 15·16이라 `15.5`가 맞다. 짝수 n 중앙값 단언은 그대로다.
2. `test_position_table_columns_and_order`의 p95 열: 옛 시험은 n=30과 n=12를 섞고 p95 열을 기대해 메모의 "모든 행의 n이 30 이상이면 p95, 아니면 max"와 반대였다. 새 시험은 둘 다 n=30일 때 p95를 확인하고, n=30과 n=12가 섞인 새 사례에서 `max` 열과 max 값을 추가로 확인한다. 단언이 느슨해지지 않고 오히려 늘었다.
3. 행 순서: 옛 기대 `[10, 11, 12, 10, 11, 12]`는 메모의 "position 오름차순, 그 안에서 mode를 준 순서"와 어긋났다. 새 기대 `[10, 10, 11, 11, 12, 12]`와 mode 순서 `a, b, a, b, a, b`가 메모와 맞다.

### 지적

- LOW-1: `mie/cost/flops.py` 26행 오류 메시지 "n_ctx는 1 이상이어야 하다" → "한다" 오타. 동작과 시험에는 영향이 없다.
- 범위 밖 참고: 추가한 보수적 ValueError 세 가지(`position_table` 모드 간 불일치, 비유한 stats 값, `n_ctx < 1`)는 시험이 없다. 메모 범위 밖 확장이라 고치지 않아도 된다.

### merge 때 겹칠 파일

저자 절과 같다. 신규 5개 파일(`mie/stats.py`, `mie/cost/flops.py`, `tests/test_ch01_stats.py`, `tests/test_ch01_flops.py`, `docs/reviews/lab-ch01-pure.md`)이 다른 티켓과 같은 경로면 충돌한다.
