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