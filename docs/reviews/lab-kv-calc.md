# lab-kv-calc 작업 보고서 (티켓 F44: lab 모델 구성과 ch04 계산 함수)

브랜치 `lab-kv-calc`, 기준 `d010423`에서 시작. 이 문서는 구현과 저자 확인까지의 기록이다.
교차 검증 판정은 PL이 다른 창에 맡는다.

## 저자 절

- 범위: 티켓 F44의 목표 7항목 전부.
  1. `mie/config.py`(신규): `ModelConfig.from_hf`(표준 라이브러리 json만 사용). 디렉터리 또는 config.json 경로를 받는다. `rope_theta`는 최상위 형식과 `rope_parameters` 형식을 모두 읽고, 둘 다 있으면 값이 같아야 하며, 둘 다 없으면 오류다(기본값 10000으로 채우지 않는다). `rope_type`이 `default`가 아니거나 층별로 나뉜 dict이면 오류다. `head_dim`은 명시값 우선, 없으면 `hidden_size // num_attention_heads`. `qk_norm`은 `model_type == "qwen3"`일 때 참, `attention_bias`는 config 값(없으면 false).
  2. `sim/kv_cache.py`: `kv_bytes_per_token`(2·L·H_kv·d·b, 배치 없음), `max_context_for_budget`(floor((budget - weight) / (per_token · batch)), 가중치가 예산 이상이면 0). `mie/cost/memory.py`: `kv_bytes_for`, `kv_bytes_per_token`, `weight_bytes`, `max_context_for_budget`가 `ModelConfig`를 받고 계산식은 `sim.kv_cache`를 부른다. 상수 `KV_REPORT_SEQS = (16, 32, 48, 64)`, `SEQ_QWEN3_8B = (1024, 2048, 4096, 8192, 16384, 32768, 40960)`.
  3. `models.toml`: `qwen3-8b`(revision `b968826d9c46dd6066d109eabc6255188de91218`, `config_only` 없음), `qwen3-0.6b`(revision `c1899de289a04d12100db370d81485cdf75e47ca`, `config_only = true`). 둘 다 apache-2.0, gated false. 토크림 헤더의 점 때문에 `qwen3-0.6b`는 따옴표로 감쌌다(`[models."qwen3-0.6b"]`).
  4. fixture(아래 sha256 표): Qwen3-8B config.json·model.safetensors.index.json, SmolLM2-135M config.json, Qwen3-0.6B config.json. 모두 고정 revision에서 토큰 없이 `https://huggingface.co/<repo>/resolve/<revision>/<파일>`로 받은 원본 그대로다.
  5. `mie kv-bytes`에 `--config`, `--seq-list`, `--mha-ratio`, `--budget-gib`, `--head-dim-check`를 추가했다. 기존 정수 인자 방식의 출력은 그대로다. `--budget-gib G`는 budget = G·2^30 바이트다. `--json`은 한 값 출력(단일 seq, `--mha-ratio`, `--budget-gib`)에서만 허용하고 표 출력과는 함께 쓰면 오류로 끝낸다.
  6. `sim/make_vectors.py`·`vectors/kv_cache.json`: case 22개(기존 10개 + 새 12개). 새 case는 SmolLM2-135M(bf16·fp32), Qwen3-8B(bf16, seq 40960·0·1), Qwen3-0.6B(명시 head_dim 128), 토큰당 바이트 4건, 예산 경계 3건(가중치보다 작은 예산, 정확히 경계인 예산, 1 부족한 예산). `func` 키가 없는 옛 case는 그대로 두어 파일 하위 호환을 지켰다. `tests/test_vectors.py`는 `func` 키와 새 함수 재계산을 인식하도록 고쳤다.
  7. 시험: `tests/test_ch04_kv_bytes.py`(신규), `tests/test_config.py`(신규), `tests/test_models_toml.py`(Qwen3 revision 고정 2건 추가).

- `weight_bytes` 항: 레이어마다 q/k/v/o 투영(`attention_bias`면 바이어스), `q_norm`·`k_norm`(`qk_norm`이면, 크기 head_dim), 레이어 norm 2개, MLP 3개. 그리고 임베딩, 최종 norm, 묶이지 않았을 때의 LM head. 묶인 임베딩은 한 번만 센다. 이 항으로 센 Qwen3-8B의 bf16 바이트는 fixture index의 `metadata.total_size`와 정수로 같다(16,381,470,720, 시험 `test_weight_bytes_matches_index_total`).
- 커밋(모두 새 커밋, 경로 지정 add):
  - `593da02` RED: 시험 3종과 fixture. 컨테이너에서 exit=2, 수집 오류 2건(`mie.config` 없음).
  - `eda5ef3` GREEN: 구현 전부.
  - `7b46003` fix: 토크림 헤더 따옴표, tmp 설정 디렉터리 생성, 예산 역전 단정은 예산이 가중치 이상인 예산만.
  - `82ec77f` fix: rope_theta 형식 시험의 최소 config에 필수 필드를 채움.
- 멈춘 조건·범위 밖: 지시서「만들지 않는 것」대로 `--table-out`, `--model <repo>` 내려받기, torch를 쓰는 파일(`mie/kv/`, `mie/model/`, `mie/weights.py`, `mie/generate.py`, `bench/run_ch04_*.py`)은 만들지 않았다. `pyproject.toml`은 고치지 않았다.

## fixture sha256

| 파일 | sha256 |
|---|---|
| tests/fixtures/configs/qwen3-8b/config.json | f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30 |
| tests/fixtures/configs/qwen3-8b/model.safetensors.index.json | f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc |
| tests/fixtures/configs/smollm2-135m/config.json | 1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843 |
| tests/fixtures/configs/qwen3-0.6b/config.json | 660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd |

## 시험 출력

컨테이너만 사용했다. 이미지 `mie:lab-kv-calc`(`docker build -t mie:lab-kv-calc -f Dockerfile .`), 컨테이너 이름에 브랜치명을 넣었다(`mie-lab-kv-calc-pytest-5`, `-pytest-6`, `-vectors-5`, `-vectors-6` 등). RED 증가는 RED 커밋 사본으로 만든 `mie:lab-kv-calc-red`에서 돌렸다(컨테이너 `mie-lab-kv-calc-red-pytest-2`).

- RED: `uv run pytest -m "not gpu"` → exit=2, `2 errors during collection`(tests/test_ch04_kv_bytes.py, tests/test_config.py에서 `ModuleNotFoundError: No module named 'mie.config'`).
- GREEN 1회차: `============================= 263 passed in 10.30s =============================`, exit=0.
- GREEN 2회차: `============================= 263 passed in 10.05s =============================`, exit=0.
- `uv run python sim/make_vectors.py --check` → exit=0, 2회 반복.
- CLI 스모크(같은 이미지, 컨테이너 `mie-lab-kv-calc-cli-1`):
  - 정수 인자 방식: `47185920`(기존 출력과 동일)
  - `--config tests/fixtures/configs/smollm2-135m --seq-list 16,32,48,64 --batch 1 --dtype bf16`: 열 `seq`·`bytes`, 행 16→368640, 32→737280, 48→1105920, 64→1474560
  - `--config tests/fixtures/configs/qwen3-0.6b --head-dim-check --dtype bf16`: explicit 128→114688, derived 64→57344
  - `--mha-ratio --json` 마지막 줄: `{"value": 3, "unit": "배"}`
  - `--budget-gib 24 --json` 마지막 줄: `{"value": 63668, "unit": "token"}`

수동 점검 중 스스로 고친 것: (1) `[models.qwen3-0.6b]` 헤더의 점이 중첩 테이블로 해석되어 `tomllib`가 못 찾음 → 따옴표. (2) 시험의 tmp 설정 파일에 필수 필드 없음 → 최소 구성 상수 추가. (3) 예산이 가중치보다 작은 예산으로 역전 단정을 걸어 잘못된 단언이 됨 → 예산이 가중치 이상인 예산만 역전 단정, 0 반환은 별도 시험이 담당.

## 넘길 것

- `--table-out`(A의 `report.py` 필요): 현재 `--seq-list`와 `--head-dim-check`는 stdout에 열 이름 있는 탭 구분 표를 낸다. 표 파일 시험(`test_cli_kv_bytes_seq_list_table`, `test_cli_head_dim_table_two_rows`)은 stdout 버전으로 대체해 두었고, 표 파일을 쓰는 시험은 `report.py` 이후에 추가한다.
- `--model <repo>`(A의 `models.py` 필요): `test_cli_kv_bytes_model_matches_ints`는 `--config` 방식과 정수 인자 방식의 출력 일치가 되도록 줄였다. `--model HuggingFaceTB/SmolLM2-135M` 대조는 `models.py` 이후에 추가한다.
- torch·transformers가 필요한 시험(설치본 의존성은 numpy와 pytest뿐이라 이번 범위에서 뺐다): `test_cache_nbytes_equals_formula`, `test_prealloc_allocated_vs_used`, `test_config_reads_hf_saved_config`(transformers `save_pretrained`), `tests/test_ch04_kv_equivalence.py`·`test_ch04_cache_impl.py`·`test_ch04_qwen3_min.py` 전체. `mie/kv/`, `mie/model/`, `mie/weights.py`, `mie/generate.py`, `bench/run_ch04_alloc_delta.py`, `bench/run_ch04_equivalence.py`, `Dockerfile.gpu`도 그 단계에 붙일 자리다.
- `qk_norm` 판정은 `model_type == "qwen3"` 하나만 본다. `qwen3_moe`·`qwen3_next`는 ch05 `variants.py`에서 다룬다.
- 사이트 벡터 복사(`vectors/kv_cache.json` → site, `SOURCE.json`)는 별 티켓이다. `func` 키가 있는 새 case는 사이트 쪽 대조 코드(`kvBytesPerToken`, `maxContextForBudget`)가 필요로 한다.
- `KV_REPORT_SEQS`·`SEQ_QWEN3_8B` 상수는 추가했고 마지막 seq와 `max_position_embeddings`의 일치는 시험으로 고정했지만, `test_kv_formula_and_actual_tables_agree` 같은 생성 대조 시험은 `mie generate`가 필요하므로 그 단계로 넘긴다.

## 질문

- 없음. 진행하면서 가장 보수적인 쪽으로 결정한 것은 `qk_norm` 판정 범위(위)와 표 출력 대체 형식(위)뿐이다.

## 속도 기록

- 시작: 2026-12-15 02:36 UTC 무렵(티켓·메모 읽고 fixture 내려받기).
- 끝: 2026-12-15 02:45 UTC 무렵(보고서 커밋·하트비트).
- 끊긴 턴 수: 0. 백그라운드 셸을 돌린 뒤에는 1분 간격 로그 확인으로 이어 갔다.

## 독립 확인 r1 (적대적 확인, 모델 Ornith 1.5 122B)

- 대상: 브랜치 `lab-kv-calc`, 끝 SHA `2a9ef47`, 기준 `d010423`. 새 clone `$HOME/tmp/lab-F44-check-1`에서 실측. 대상 트리는 읽기만 하고 코드는 고치지 않음. 이미지 `docker build -t mie:lab-kv-calc -f Dockerfile .`(clone에서 빌드). 모든 시험은 컨테이너 안에서 돌림.
- 판정 근거는 아래 실측 명령·출력·뮤턴트 표·시험 수로 남겼다. 건너뜀은 없음.

### (1) 메모 시그니처·시험 이름·단언 대조

- 메모 6.2절 시그니처 6종(`kv_bytes_for`, `kv_bytes_per_token`, `weight_bytes`, `max_context_for_budget`, `KV_REPORT_SEQS=(16,32,48,64)`, `SEQ_QWEN3_8B`)·4.2절 `ModelConfig` 필드 13개와 `from_hf`·6.2절 sim 함수 2종(`kv_bytes_per_token`, `max_context_for_budget`): 설치본과 동일. 위치 — `mie/cost/memory.py` 23·26·29·40·49·61행, `mie/config.py` 20·34·35·38행, `sim/kv_cache.py` 70·76행.
- 메모 6.3절 `test_ch04_kv_bytes.py` 시험 19개 중 함수·CLI로 돌 수 있는 17개 모두 존재하고 단언이 메모와 일치. `test_gqa_vs_mha_ratio`는 H=9/H_kv=3→3, `test_max_context_inverts_kv_bytes`는 24·2^30을 포함한 세 예산, `test_weight_bytes_matches_index_total`은 16_381_470_720으로 설치본이 실제 HF 체크포인트 크기와 정수 일치.
- 메모 4.3절 `ModelConfig` 시험도 존재(`test_config.py`). rope_theta 네 규칙(두 형식 일치/누락 오류/non-default/층별 dict)을 네 시험으로 세분화.
- 명목 차이(모두 지시서「만들지 않는 것」때문, 저자「넘길 것」에 기록됨, 범위 밖 항목):
  - `test_cli_kv_bytes_model_matches_ints` → `test_cli_kv_bytes_config_matches_ints`(`--model` 미구현이라 `--config` vs 정수 인자로 줄임)
  - `test_cli_kv_bytes_seq_list_table` / `test_cli_head_dim_table_two_rows` → stdout 버전(`--table-out` 미구현)
  - `test_config_reads_hf_saved_config`(transformers), `test_cache_nbytes_equals_formula` / `test_prealloc_allocated_vs_used`(torch `ContiguousKVCache`), `test_kv_report_seqs_reachable`(ch01 `FIXED_PROMPT_TOKENS`, `mie/prompts.py` 미존재 확인) → 전부 해당 단계로 넘김. 실행 가능한 시험을 빠뜨린 것이 아님.

### (2) 뮤턴트 (핵심 함수 6개, 각 1개 — 최소 5개 초과)

clone 소스 한 줄을 바꿔 컨테이너에서 관련 시험을 돌려 죽는지 확인.

| # | 파일:줄 | 함수 | 뮤턴트 | 죽은 시험(예) | 결과 |
|---|---|---|---|---|---|
| M1 | sim/kv_cache.py:51 | kv_bytes | `2*L`→`3*L` | test_kv_bytes_smollm2_by_hand, qwen3_8b_by_hand, … (8 실패) | 잡음 |
| M2 | sim/kv_cache.py:73 | kv_bytes_per_token | `2*L`→`4*L` | test_per_token_excludes_batch, test_kv_cache_vectors_match (4 실패) | 잡음 |
| M3 | sim/kv_cache.py:90 | max_context_for_budget | floor→`+1` | test_max_context_inverts_kv_bytes, 벡터 재계산 (2 실패) | 잡음 |
| M4 | mie/cost/memory.py:84 | weight_bytes | tied 조건 반전 | test_weight_bytes_counts_tied_embedding_once, test_weight_bytes_matches_index_total (2 실패) | 잡음 |
| M5 | mie/config.py:105 | _rope_theta | 누락 시 10000 채움 | test_config_rope_theta_missing_is_error (1 실패) | 잡음 |
| M6 | mie/config.py:81 | _head_dim | 명시값 무시(`return value`→`pass`) | test_config_head_dim_explicit_wins (1 실패) | 잡음 |

모든 뮤턴트가 시험에 잡힘(6/6). M5는 메모가 "기본값 10000으로 채우지 않는다"고 강제한 규칙을 고정함을 확인.

### (3) 허용 경로 밖 변경

- `d010423..2a9ef47` 변경 16개 파일 전부가 지시서 허용 경로 안(`pyproject.toml`·torch 파일·`models.py`·`report.py`·`--table-out` 없음). 4개 저자 커밋(`593da02` RED, `eda5ef3` GREEN, `7b46003`, `82ec77f`)의 경로 목록도 동일 집합. 작업 트리 깨끗(`git status` 청정), HEAD `2a9ef47`.

### (4) 컨테이너 실측

- `uv run pytest -m "not gpu"` 2회: 모두 `263 passed, 1 warning`, exit 0 (10.45s / 10.77s). 저자 기록(263 passed)과 일치.
- `uv run python sim/make_vectors.py --check`: exit 0 (바이트 일치, 낡은 파일 없음).

### (5) fixture sha256 (토큰 없이 받음)

- 4개 fixture 모두 커밋 파일의 sha256이 저자 표와 일치하고, 메모 고정 revision에서 HF 토큰 없이 받은 원본과 바이트 단위로 동일:
  - `qwen3-8b/config.json` (b968826) `f7c4eadf…447c30`
  - `qwen3-8b/model.safetensors.index.json` (b968826) `f9fdbcb9…db1bc`
  - `smollm2-135m/config.json` (93efa2f) `1d556eab…3843`
  - `qwen3-0.6b/config.json` (c1899de) `660db3b7…27dd`

### 넘길 것 (merge 시)

- merge 때 겹칠 파일: `mie/config.py`(ch02에서 RMSNorm/RoPE 등 추가 시 충돌 가능), `mie/cli.py`, `mie/cost/memory.py`, `sim/make_vectors.py`, `vectors/kv_cache.json`, `tests/test_vectors.py`, `tests/fixtures/configs/*`. ch01~ch03은 현재 이 파일들을 안 건드려 충돌 가능성은 낮으나 ch02의 config.py 추가는 주의.
- 안 한 것: torch/transformers 시험(`test_ch04_kv_equivalence.py`·`cache_impl.py`·`qwen3_min.py`), GPU 레코드, `--model` 내려받기, `--table-out` 표 파일은 F44 범위가 아니거나 미구현이라 검증하지 못함(저자도「넘길 것」에 기록).

### 질문

- 없음. HIGH·MEDIUM 없이 APPROVE.