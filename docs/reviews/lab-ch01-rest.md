# F46 보고서 — ch01 나머지: 토크나이저·표본 추출기·생성 루프·CLI

브랜치 `lab-ch01-rest`, 기준 `03732c1`(lab-a). 지시서: 티켓 F46, 설계 메모 3절.

## 저자 절

커밋(새 커밋만, 경로 지정 add):

- `d0e0585` merge: 528fcb7 (F43 lab-ch01-pure: stats·flops) — 충돌 없음
- `4e0daf0` test: ch01 표본 추출기·생성 루프·CLI·토크나이저 RED 시험, 벡터 복사 목록에 sampling.json 추가 (RED)
- `6fd228f` build: transformers를 본 의존성으로 이동(PL 승인, 버전 5.25.0 유지, uv.lock 갱신)
- `d96f861` feat: ch01 표본 추출기·생성 루프·CLI·토크나이저·프롬프트 구현, sampling 벡터, 토큰 수 bench (GREEN)

파일:

- 신규 `mie/tokenizer.py`: tokenizers 래퍼. encode는 BOS를 붙이지 않는다(tokenizer.json 그대로, HF AutoTokenizer와 대조 확인). bos_id·eos_id는 tokenizer_config.json에서 어휘로 찾는다. tokenizers 0.23.3의 `from_file`은 str만 받으므로 경로를 str으로 바꿔 넘긴다.
- 신규 `mie/sampling.py`: `SamplingConfig`, `greedy`, `apply_temperature`, `top_k_filter`, `top_p_filter`, `sample_index`, `sample`. 필터 순서는 온도 → top-k → top-p → 역누적분포다. top-k·top-p 규칙은 설치본 transformers 5.25.0의 `TopKLogitsWarper`·`TopPLogitsWarper`(`transformers/generation/logits_process.py`)를 그대로 따랐다(메모 기술과 설치본이 일치 확인됨). 난수는 `sim/prng.py`의 Mulberry32에서 받는다.
- 신규 `mie/generate.py`: 캐시 없는 생성 루프. 매 decode 단계에서 전체 문맥(프롬프트 + 지금까지 뽑은 토큰)을 다시 순전파한다. `CPU_THREADS = 4`. 시계는 `time.perf_counter_ns()`다. `eos_id`를 주면 eos를 뽑을 때 멈추고(eos는 new_ids에 포함), `None`이면 항상 max_new_tokens개를 만든다.
- 신규 `mie/prompts.py`: `FIXED_PROMPT`(10토큰)·`FIXED_PROMPT_TOKENS`.
- 수정 `mie/cli.py`: `mie generate`(`--show-ids`, `--timing`, `--warmup`, `--repeat`, `--table-out`), `mie tokenize`, `mie flops`(`--model` 기본값 smollm2-135m, `--n-ctx-list`, `--table-out`). 표는 `mie.report.write_table` 계약(`{"name", "unit"}` dict 목록)에 맞춰 `mie.stats.position_table`의 문자열 열을 변환해 쓴다.
- 수정 `sim/make_vectors.py`: `vectors/sampling.json` 생성 추가(14 case: apply_temperature·top_k_filter·top_p_filter·sample_index·sample). top-level tolerance는 `{"abs": 1e-12, "rel": 1e-12}`, 정수 case는 per-case `{"abs": 0, "rel": 0}`, -inf는 null, `"case"` 키로 종류를 구분한다. prng·kv 벡터는 바이트 동일을 확인했다.
- 신규 `bench/run_ch01_tokens.py`: 토큰 수 bench 스크립트.
- 신규 `tests/test_ch01_sampling.py`(13개), `tests/test_ch01_generate.py`(16개). 수정 `tests/test_vectors.py`(tmp 복사 목록에 sampling.json 추가, 기존 시험 정비).

작업 중 스스로 발견해 고친 것:

1. `mie/tokenizer.py`의 `from_file`에 Path를 넘겨 TypeError(tokenizers 0.23.3는 str 요구) → str로 수정.
2. `mie/generate.py` decode 단계 입력: 처음에는 마지막 토큰만, 다음판에는 뽑은 토큰만(프롬프트 누락) 넣고 있었다. HF 대조 시험이 두 번째 토큰부터 어긋나는 것으로 잡아냈고, 전체 문맥(프롬프트 + 생성분)으로 고쳤다.
3. 시험 버그: `FakeForward`가 평탄한 행을 기록하는데 대조 시험이 `call[0][-1]`로 인덱싱 → `call[-1]`로 수정.
4. HF warper는 (배치, 어휘) 2D 입력을 요구한다 → 시험 쪽에서 `unsqueeze(0)`로 감쌌다(구현은 1차 입력 유지).
5. 내부 개정 표기 8곳을 `test_public_docs`가 걸림 → 전부 공개 문서에 맞는 자체 서술로 바꿨다.

보수적으로 진행한 결정(「질문」 절에도 적음):

1. top-p는 설치본 5.25.0 규칙 그대로: 오름차순 정렬, 누적 확률이 1-p 이하인 토큰 제거, 가장 큰 토큰 최소 1개 유지.
2. `vectors/sampling.json`에서 softmax case는 제외했다(메모 3.2 API에 softmax가 없고 3.7 범위 밖).
3. `--timing`의 eos 무시는 `generate(..., eos_id=None)` 방식이다. 뽑은 eos를 그대로 다음 입력에 넣고 로짓은 바꾸지 않는다.
4. `mie flops --model` 기본값은 smollm2-135m이다.
5. CLI 출력 형식은 `n_tokens: N` / `ids: [...]` / `new_tokens: N`, `--show-ids`는 토큰별 `id<TAB>문자열` 한 줄 + 끝에 `new_tokens: N`이다.
6. `pyproject.toml`의 transformers 본 의존성 이동은 지시서의 pyproject 수정 금지 조항에 대한 PL 승인 예외다(버전 5.25.0 유지, uv.lock만 갱신).

## 시험 출력

컨테이너: `docker build -t mie:lab-ch01-rest -f Dockerfile .` → exit 0. 시험은 컨테이너에서만 돌렸다.

- RED 확인(`4e0daf0` 트리의 별도 사본, 이미지 `mie:lab-ch01-red`): `uv run pytest -m "not gpu"` → exit 2, `collected 257 items / 2 errors`, `Interrupted: 2 errors during collection`(ModuleNotFoundError: mie.generate, mie.sampling).
- 최종(`d96f861` 트리) 2회:
  - run1: `============================= 286 passed in 49.91s =============================`, exit 0
  - run2: `============================= 286 passed in 45.11s =============================`, exit 0
  - skip 0건. 기존 257건 + 신규 29건(표본 추출기 13, 생성 루프·CLI·토크나이저 16).
- `uv run python sim/make_vectors.py --check` → 2회 모두 exit 0(prng·kv·sampling 세 파일 바이트 동일, 낡은 파일 없음).
- HF 대조 조건: SmolLM2-135M, models.toml 고정 revision `93efa2f`, 토큰 없이 내려받음, 캐시를 `/hf`로 마운트(공유 캐시, 지우지 않음). CPU: 스레드 4, fp32 대조, bf16은 eos 부재 확인에만 사용.
- 중간 실패와 수정: 최초 전체 실행에서 5 failed·8 errors(tokenizer Path TypeError, 시험 인덱싱, 비공개 표기) → 수정 후 2 failed(HF 대조, decode 입력 누락) → 수정 후 전부 통과.

## 넘길 것

- 뮤턴트 후보: top-p 경계(누적이 1-p와 같은 원소의 제거 여부), `sample_index` 경계(u=0, 누적값이 1보다 작게 끝나는 경우), greedy 동점 처리(가장 작은 id), temperature 0 분기, generate의 eos 멈춤 조건(뽑은 후 멈춤, eos 포함), prefill/step 시간 경계.
- `vectors/sampling.json`의 `"case"` 키와 per-case tolerance 형식 — 사이트 대조 도구가 이 형식을 읽어야 한다.
- `bench/run_ch01_tokens.py`의 출력 형식과 `mie flops` 표의 열 이름(`n_ctx`, `2N`, `lm_head`, `attention`, `total`, `lm_head_over_2N`).

## 질문

1. softmax case를 `vectors/sampling.json`에서 뺐다(메모 3.2에 softmax가 없음). 사이트 대조 도구가 softmax 벡터를 기대하면 후속에서 추가한다.
2. 벡터의 `"case"` 키·tolerance 형식이 사이트(TypeScript) 대조 도구의 기대와 맞는지 확인이 필요하다.
3. CLI 출력 형식(`n_tokens`/`ids`/`new_tokens`, 토큰별 한 줄)에 별도 명세가 있으면 알려 달라. 지금은 메모의 CLI 예시와 시험 단언에 맞춰 정했다.
4. `FakeForward`(정해진 토큰 열을 내는 가짜 순전파) 방식이 메모 3.3의 시험 표와 맞는지 확인이 필요하다.
5. transformers 본 의존성 이동(`6fd228f`)이 lab main 병합 때 다른 티켓의 pyproject 변경과 겹치지 않는지 확인이 필요하다.

## merge 때 겹칠 파일

- 신규: `mie/tokenizer.py`, `mie/sampling.py`, `mie/generate.py`, `mie/prompts.py`, `bench/run_ch01_tokens.py`, `vectors/sampling.json`, `tests/test_ch01_sampling.py`, `tests/test_ch01_generate.py`, `docs/reviews/lab-ch01-rest.md`.
- 수정: `mie/cli.py`, `sim/make_vectors.py`, `tests/test_vectors.py`, `pyproject.toml`, `uv.lock`.

## 하지 않은 것(티켓 범위 밖)

- ch02 이후(엔진 순전파, `config.py`, `weights.py`, KV 캐시)는 만들지 않았다. ch01 순전파는 메모대로 HF 모델로 대신한다.
- 장 태그(`ch01`)는 걸지 않았다. 태그는 PL·대표가 건다.
- README 태그 표, CI 4단계, 사이트 test-vectors 복사(메모 3.7), 증거 레코드는 하지 않았다.
- `mie/models.py`, `mie/report.py`, `mie/stats.py`, `mie/cost/flops.py`는 고치지 않았다.

## 속도 기록

- 시작: 2026-12-15 02:47 UTC
- 끝: 2026-12-15 03:09 UTC(보고서 커밋 직전)
- 끊긴 턴 수: 2(PL 알림 2건: transformers 의존성 이동 승인, 공개 문서 규칙)
- 임시 로그: `$HOME/tmp/` 아래 사본에 빌드·시험 로그만 두었다.

## 독립 확인 r1

- 확인자: 적대적 확인 창(모델 DeepSeek V4.1 Flash). 대상: `lab-ch01-rest` 끝 `9959dde`, 기준 `03732c1`. 새 사본은 `$HOME/tmp/` 아래에 만들었고 대상 작업 트리는 이 절 추가 전까지 읽기만 했다.
- 시그니처·시험 이름·단언: 메모 3.1~3.3절과 실제 코드·시험을 대조했다. 공개 함수 이름·인자·반환 필드와 시험 이름이 표와 같고, 단언도 같은 조건이다. `mie flops` 표의 열과 `--timing` 표의 첫 position(11)·행 수(max_new_tokens-1)도 같다.
- 빌드·시험(컨테이너):
  - `docker build -t mie:lab-ch01-rest-r1 -f Dockerfile .` → exit 0
  - `uv run pytest -m "not gpu" -q` run1: `286 passed in 45.90s`, exit 0. run2: `286 passed in 45.83s`, exit 0. 건너뜀 0.
  - `uv run python sim/make_vectors.py --check` → exit 0.
- 뮤턴트 7개(하나씩 넣고 해당 시험만 돌린 뒤 원상 복구). 지시서에 따로 지정된 뮤턴트가 없어 핵심 함수마다 스스로 골랐다.

| 번호 | 넣은 변형 | 걸린 시험 | 결과 |
|---|---|---|---|
| 1 | `top_p_filter` 누적 제거 조건 `<=` → `<` | `test_top_p_boundary_matches_hf_rule`, `test_sampling_vectors_match` | 죽음(2 failed) |
| 2 | `sample_index` `cumulative > u` → `>=` | `test_sampling_vectors_match` | 죽음(1 failed) |
| 3 | `apply_temperature` `/` → `*` | `test_apply_temperature_divides_logits` 2건, `test_sampling_vectors_match` | 죽음(3 failed) |
| 4 | `top_k_filter` `<` → `<=` | `test_top_k_1_equals_greedy`, `test_sampling_vectors_match` | 죽음(2 failed) |
| 5 | `generate` eos에서 멈춤 분기 끔 | `test_step_ns_length`, `test_timing_ignores_eos` | 죽음(2 failed) |
| 6 | `generate` `step_ns` 값 +1 | `test_timing_uses_perf_counter_ns` | 죽음(1 failed) |
| 7 | `Tokenizer.encode` bos_id를 앞에 붙임 | `test_fixed_prompt_token_count`, `test_encode_adds_no_bos` | 죽음(2 failed) |

  각 뮤턴트 실행은 1~3 failed, 건너뜀 0이었고 원상 복구 뒤 파일이 원래 바이트와 같음을 확인했다.

- 추가 실측:
  - 고정 seed 결정성: SmolLM2-135M fp32, `FIXED_PROMPT`, `temperature=1.0, top_k=5, top_p=0.9, seed=42`, 16토큰을 두 번 생성해 토큰열이 같았고, seed 43과는 달랐다.
  - 벡터 일치: `vectors/sampling.json` 14개 case를 `mie.sampling`으로 직접 다시 계산해 14/14 같았다. `sim/make_vectors.py --check`도 exit 0이고 `vectors/prng.json`·`vectors/kv_cache.json`은 기준 대비 변경이 없다.
  - F43 병합: `d0e0585`의 부모는 `03732c1`과 `528fcb7`이고 병합에 충돌 표시나 파일별 수정은 없었다(바뀐 파일은 F43 몫 5개뿐). 병합 뒤 `mie/models.py`·`mie/report.py`·`mie/stats.py`·`mie/cost/flops.py`·`tests/test_ch01_stats.py`·`tests/test_ch01_flops.py`의 변경은 0이다.
  - `pyproject.toml`은 `transformers==5.25.0`을 dev 그룹에서 본 의존성으로 옮긴 변경뿐이고 `uv.lock`의 짝 변경 외 다른 변경은 없다. 허용 경로 밖 변경은 0이다.
- 판정: 막는 지적 없음. 남긴 지적 없음.