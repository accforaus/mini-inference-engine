# F47 보고서: lab ch02 엔진 순전파 (브랜치 lab-ch02)

- 티켓: F47 (메모 4.1절 표, 4.2절 시그니처, 4.3절 RED 시험 중 이 범위로 돌 수 있는 전부, 4.5절 HF 레이어별 대조)
- 브랜치: lab-ch02, 기준 `2a9ef47` (lab-kv-calc)
- 커밋: 병합 `c7ed2d9` (F42 lab-a `03732c1`을 `--no-ff`로 합침, 충돌 없음), RED `a5ee05b`, GREEN `2c759bd`, 이 보고서 커밋
- 모델: SmolLM2-135M 하나만 (models.toml 고정 revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`), 토큰 없이 받음

## 저자 절

메모 4절에서 이 티켓이 정한 파일만 만들거나 고쳤다.

만든 것:

- `mie/weights.py` — safetensors 로딩, 묶인 임베딩이면 `lm_head.weight`를 `model.embed_tokens.weight`와 같은 저장소로 채움
- `mie/ref/numpy_attention.py` — NumPy 기준 어텐션 (float64, GQA는 `H % H_kv == 0`)
- `mie/model/layers.py` — `RMSNorm`, `rope_cos_sin`, `rotate_half`, `apply_rope`, `SwiGLU` (HF transformers 5.25.0 `modeling_llama.py` 규약)
- `mie/model/attention.py` — `attention_naive`(MHA/GQA 한 경로), `repeat_kv` (HF repeat_interleave 규약)
- `mie/model/transformer.py` — `Transformer(cfg, weights)`, `forward(ids, return_hidden=…)`은 `(로짓, hidden 목록)`을 돌려주고 hidden 목록은 임베딩·각 블록·최종 norm 뒤 32개
- `sim/attention_matrix.py` — 사이트 짝 다섯 함수 (float64)
- `sim/make_vectors.py` 확장 + `vectors/attention_matrix.json` (MHA·GQA·MQA 세 case, tolerance abs/rel 1e-12)
- `bench/run_ch02_maxabs.py` — 로짓 최대 절대 오차·greedy 일치율 (fp32·bf16)
- 시험: `tests/test_ch02_attention.py`, `test_ch02_rope.py`, `test_ch02_weights.py`, `test_ch02_config_saved.py`, `test_ch02_attention_matrix.py`, `test_ch02_model_vs_hf.py`. `tests/test_vectors.py`의 tmp 복사 목록에 `attention_matrix.json`을 더했다(생성기가 새 파일을 내므로 기존 두 시험이 실패했다).

메모 4.3절 시험 중 이 범위로 돌 수 있는 전부 담았다. `test_generate_engine_mie_matches_ch01`(generate.py)과 `test_cli_attn_dump_rows_sum_to_one`(cli)은 티켓이 금지한 대로 만들지 않았다. config 형식 시험 다수(`test_config_head_dim_*`, `test_config_rope_theta_*`)는 lab-kv-calc의 기존 `tests/test_config.py`가 이미 같은 단언으로 고정하고 있다. `tests/fixtures/configs/qwen3-0.6b/config.json`은 F44가 넣은 것을 그대로 썼다.

하지 않은 것(티켓 금지 목록): `mie/generate.py`의 `--engine`, `mie/cli.py`의 `mie generate --engine`·`mie attn-dump`, Qwen 분기, KV 캐시(ch04), 장 태그, 증거 레코드. 기준 브랜치의 파일(`mie/config.py`, `mie/models.py`, `mie/report.py`, `pyproject.toml`, `models.toml`)은 고치지 않았다. 검증하지 못한 것: arm64 이미지 빌드, GPU, bf16 레코드의 인과 분석.

## 구현 결정 (질문에 남긴 것 외)

- 가중치 키는 HF 저장소 이름을 그대로 쓴다. 메모는 「HF 이름 → 우리 이름」이라고만 하고 우리 이름 표를 주지 않아, 임의 발명 대신 HF 이름을 그대로 쓰는 가장 보수적인 선택을 했다(「질문」 1).
- RoPE는 HF `rotate_half` 규약(앞·뒤 절반 짝짓기)을 따르고 θ는 config에서 읽는다(코드에 10000 기본값 없음). `test_rope_matches_hf`, `test_rope_pairs_halves_not_adjacent`, `test_rope_theta_from_config`로 고정했다.
- attention softmax는 HF eager와 같이 float32로 계산한 뒤 입력 dtype으로 되돌린다. 스케일은 `d_head**-0.5`다.
- transformers 5.25.0의 `output_hidden_states`는 길이가 `num_hidden_layers + 1`이다. 실측 결과 첫 원소가 임베딩 출력, 마지막 원소가 최종 norm 뒤 값이고 마지막 블록(29)의 블록 출력은 기록하지 않는다. 대조는 우리 hidden[0..29] ↔ hidden_states[0..29], 우리 hidden[31](최종 norm 뒤) ↔ hidden_states[30]으로 했다. 이 형식 차이는 시험 단언과 주석에 적었다.

## HF 레이어별 첫 실측 (결정 Q6)

`bench/run_ch02_maxabs.py --dtype fp32`, 고정 입력 8토큰(`[1, 499, 29892, 3189, 492, 960, 29892, 311]`), 컨테이너 CPU, transformers 5.25.0 `attn_implementation="eager"`:

- 레이어별 hidden 최대 절대 오차: 31개 위치 전부 **0.0** (비트 단위 일치)
- 최종 로짓 최대 절대 오차: **0.0**
- greedy 일치율(fp32, 16단계): **16/16 = 1.0**

Q6대로 첫 실측 값을 그대로 시험 상수로 박았다: `tests/test_ch02_model_vs_hf.py`의 `HF_HIDDEN_TOL = 0.0`, `HF_LOGITS_TOL = 0.0`. 손으로 정한 상한은 아니다. 0.0 상세의 위험(기계·BLAS 편차로 1e-7이라도 벗어나면 실패)은 「질문」 2에 적었다.

bf16(레코드 값, 시험으로 고정하지 않음): `--dtype bf16 --steps 16`에서 hidden 최악 4.0, 로짓 최대 절대 오차 0.53125, greedy 일치율 1/16 = 0.0625. fp32가 비트 단위 일치인 것과 비교하면 구조는 맞고 bf16 연산 순서 차이에서 갈라진 것으로 보이나 원인은 확정하지 않았다(범위 밖, 「질문」 3).

## 시험 출력 줄

모두 컨테이너(`docker build -t mie:lab-ch02 -f Dockerfile .`) 안에서, 호스트 HF 캐시를 `/hf`에 마운트해 README 방식으로 실행했다.

RED (`a5ee05b` 시점, 구현 없음):

```
5 errors in 3.76s   (test_ch02_attention/rope/weights/model_vs_hf/attention_matrix 수집 오류)
tests/test_ch02_config_saved.py: 1 passed   (기존 mie/config.py로 이미 통과)
```

GREEN 후 최종 검증 (커밋 `2c759bd` 트리, 이미지 재빌드):

```
pytest 1회차: 287 passed in 36.44s   exit 0
pytest 2회차: 287 passed in 18.63s   exit 0
sim/make_vectors.py --check 1회차: exit 0
sim/make_vectors.py --check 2회차: exit 0
```

ch02 새 시험만: `17 passed in 6.09s` (attention 6, rope 3, weights 2, config_saved 1, attention_matrix 3, model_vs_hf 2).

이 보고서 커밋 직전에도 같은 명령으로 2회 더 돌렸고 모두 exit 0, 287 passed였다.

## merge 때 겹칠 파일

- `sim/make_vectors.py`, `vectors/`: ch01·ch03·ch04 브랜치도 case를 더한다. case 목록과 `_doc` 호출 지점이 겹친다.
- `tests/test_vectors.py`: tmp 복사 목록(`("prng.json", "kv_cache.json", …)`)에 다음 장이 파일을 더할 때 같은 줄이 겹친다.
- `mie/model/attention.py`: ch04가 KV 캐시용으로 같은 파일을 건드린다(메모 6.1절).
- `pyproject.toml`, `models.toml`: 이번 티켓에서는 건드리지 않았다.

## 넘길 것

- `bench/run_ch02_maxabs.py`의 greedy 루프는 KV 캐시 없이 매 단계 전체 문맥을 다시 실행한다(짧은 문맥이라 느리지 않음). ch04 캐시 도입 시 같은 대조를 캐시 경로로도 돌릴지 정할 것.
- `test_model_vs_hf_hidden_per_layer_fp32`의 매핑(hidden_states 31개 형식)은 transformers 버전 의존이다. 버전을 올리면 형식을 다시 실측해야 한다.
- `vectors/attention_matrix.json`의 tolerance(abs/rel 1e-12)는 사이트 대조 값으로 정한 기본이다. 사이트 쪽에서 다르면 보고서를 통해 조정한다.

## 질문

1. 메모 4.1절이 `mie/weights.py`를 「HF 이름 → 우리 이름」이라고만 하고 우리 이름 표를 주지 않았다. HF 이름을 그대로 썼다. 이름 바꾸기가 필요하면 표를 정하는 별도 티켓을 열어야 한다.
2. Q6 허용 오차 상수를 첫 실측 그대로 0.0으로 박았다. 비트 단위 일치는 같은 기계·같은 휠에서 재현되지만, 다른 CPU/BLAS에서는 0보다 큰 값이 나올 수 있다. 0.0 상수를 유지할지, 검토 단계에서 비영 상한(예: 1e-6)을 정할지 결정이 필요하다.
3. bf16 greedy 일치율이 1/16으로 낮다(레코드 값). 원인을 확정하지 않았고 이 티켓 범위(fp32 대조) 밖이라 손대지 않았다. ch02 태그 전에 원인을 규명할지, 레코드에 그대로 남길지 결정이 필요하다.

## 속도 기록

- 시작: 2026-12-15 02:38 UTC경(첫 명령, 정확한 시작 시각은 기록하지 않음), 끝: 03:05 UTC경(이 보고서 커밋 직전)
- 끊긴 턴 수: 0 (백그라운드 작업 없이 모두 앞단에서 이어 실행)
- 중간 실패와 수정: RED 단계에서 시험 쪽 버그 2개(위치 0을 위치 1로 적음, HF cos/sin에 배치 차원 누락), 생성기 list comprehension 버그 1개, `_dump`/`_doc` 인자 순서 1개, 벤치 매핑 버그 1개를 구현 커밋 전에 고쳤다. 전체 시험에서 기존 시험 2개가 새 벡터 파일 때문에 실패해 복사 목록을 고쳤다.

## 독립 확인 r1

2026-12-15. 다른 모델이 만든 이 보고서를 제3자가 독립으로 재확인했다. 작업은 저장소 밖 `$HOME/tmp/` 아래 사본에서 했고, 기준 트리는 읽기만 했다. 판정은 이 절의 근거 위다.

### 메모 대 실제

메모 4.2절 시그니처와 4.3절 시험 이름·단언을 실제 코드로 대조했다. `Transformer.forward(ids, *, return_hidden=False)`, `ModelConfig.from_hf(path)`, `load_weights(path, cfg, *, dtype)`, `attention_naive(q, k, v, *, causal=True)`, `repeat_kv(x, n_rep)`, `rope_cos_sin(positions, head_dim, theta, *, dtype)`, `apply_rope(x, cos, sin)`, `RMSNorm(weight, eps)`, `SwiGLU(gate, up, down)`, sim의 다섯 함수는 메모 시그니처와 같다. ch02 새 시험 17 개는 모두 메모 4.3절의 이름과 단언을 따른다: 어텐션 6, RoPE 3, 가중치 2, 저장 config 1, 시뮬레이터 벡터 3, HF 대조 2. 메모 4.3절의 config 형식 시험(`test_config_head_dim_*`, `test_config_rope_theta_*`)은 기준 브랜치의 기존 `tests/test_config.py`가 같은 단언으로 고정하고 있고, `test_config_reads_hf_saved_config`는 새 `test_ch02_config_saved.py`에 있다.

### 뮤턴트 검사(핵심 함수 7 개)

각 핵심 함수에 뮤턴트 하나를 넣어 기준 시험이 죽는지 `$HOME/tmp/` 아래 사본에서 실측했다. 적용마다 이미지를 다시 빌드하고, 넣었다 바로 복원했다. 되돌린 나무로 전체 시험을 다시 돌려 287개가 통과함을 확인했다.

| 핵심 함수(파일) | 뮤턴트 | 죽은 시험 | 실측 값 |
|---|---|---|---|
| `rope_cos_sin`(`mie/model/layers.py`) | RoPE 각도 θ를 1.0001배 | `test_rope_matches_hf`, `test_rope_theta_from_config`, `test_model_vs_hf_hidden_per_layer_fp32` | hidden 최대 절대 오차 5.11e-4 |
| `RMSNorm.forward`(`mie/model/layers.py`) | eps를 2배 | `test_model_vs_hf_hidden_per_layer_fp32`, `test_model_vs_hf_logits_fp32` | hidden 4.88e-1, logits 1.13e-2 |
| `attention_naive`(`mie/model/attention.py`) | 스케일 1.001배 | `test_numpy_vs_torch_attention_fp32` | 1.08e-3 |
| `repeat_kv`(`mie/model/attention.py`) | KV 반복 축을 바꿔 Q→KV 헤드 대응을 거스름 | `test_repeat_kv_axis`, `test_group_kv_heads_matches_repeat_kv` | Q 헤드 1에서 어긋남 |
| `SwiGLU.forward`(`mie/model/layers.py`) | 게이트 곱을 더하기로 바꿈 | `test_model_vs_hf_hidden_per_layer_fp32`, `test_model_vs_hf_logits_fp32` | hidden 2.07e4, logits 3.94e1 |
| `load_weights`(`mie/weights.py`) | 묶인 임베딩을 새 저장소로 복제 | `test_tied_embedding_shares_storage` | data_ptr 불일치 |
| `attention`(`mie/ref/numpy_attention.py`) | 기준 스케일 1.001배 | `test_sim_attention_matrix_matches_numpy_ref`, `test_attention_matrix_vectors_match` | 1.52e-3, 2.29e-4 |

### 엔진 독립성(가장 중점)

- `mie/` 엔진 코드에 transformers import 가 없음은 `grep` 으로 확인했다. 마주친 `transformers` 세 곳은 주석·독스트링뿐이고 실제 import 문은 없다. HF는 기준 대조용으로만 시험과 벤치 스크립트가 쓴다.
- HF 대조 시험은 엔진과 HF를 따로 실행해 비교한다: `ours(IDS, return_hidden=True)`(독립 엔진)와 `hf(IDS, output_hidden_states=True)`(HF `AutoModelForCausalLM`)는 서로 다른 객체의 서로 다른 순전파이고, `_max_abs` 가 두 결과를 대조한다. 같은 텐서를 두 번 비교하지 않는다.
- 이 점을 뮤턴트로 직접 증명했다. 엔진의 RoPE 각도나 RMSNorm eps를 조금 바꾸자 HF 대조 시험이 0이 아닌 차이(위 표, hidden 5.11e-4, 4.88e-1)로 죽었다. 엔진 출력이 실제로 바뀐 값으로 HF 값과 따로 계산되어 비교됨을 뜻한다. 반대로 시험이 같은 텐서를 비교했다면 엔진을 바꿔도 차이가 0으로 나와 시험은 죽지 않았을 것이다.

### 허용 오차 0.0 과 결정 Q6

`test_ch02_model_vs_hf.py`의 `HF_HIDDEN_TOL = 0.0`, `HF_LOGITS_TOL = 0.0` 은 결정 Q6 취기에 맞는다. Q6 는 로짓 최대 절대 오차를 시험 허용 상한로 두고, 값은 첫 실측을 본 뒤 정해 승인받는 것으로 정했다. 손으로 정한 상한을 먼저 두지 않는다. 저자는 첫 실측값 0.0 을 그대로 상수로 박았고, 이 확인에서 그 0.0 은 뮤턴트에 민감하게 반응해 의미 있는 상한임이 나왔다. 다만 저자가 「질문」 2 에 적은 대로 0.0 은 다른 CPU·BLAS에서는 0 보다 클 수 있다. 이 사본이 돈 기계·휠에서는 hidden·logits 모두 비트 단위 일치(최대 절대 오차 0.0)를 재확인했다.

### 허용 경로 밖 변경과 컨테이너 시험

- F42 병합 이후 F47 본인이 더한 파일은 19 개로, 전부 메모 4.1절 허용 경로 안이다(`mie/model/*`, `mie/weights.py`, `mie/ref/*`, `sim/attention_matrix.py`, `sim/make_vectors.py`, `vectors/attention_matrix.json`, `bench/run_ch02_maxabs.py`, `tests/test_ch02_*`, `tests/test_vectors.py`의 복사 목록 더하기). 기준 브랜치 파일(`mie/config.py`, `mie/models.py`, `mie/report.py`, `pyproject.toml`, `models.toml`)은 바꾸지 않았다.
- 컨테이너(`docker build -f Dockerfile .`, 호스트 HF 캐시를 `/hf`에 마운트) 안에서 `uv run pytest -m "not gpu"`를 2회 돌렸고 각각 287 passed, 종료 코드 0. `uv run python sim/make_vectors.py --check`도 2회, 종료 코드 0.

### 검증 기록

- 2026-12-15 03:17 UTC경 끝. 기준 트리는 읽기만 하고, 뮤턴트는 `$HOME/tmp/` 아래 사본에 적용했다가 바로 복원했다(7 개, 전부 되돌림, 최종 나무 287 통과). 끊긴 턴 수 0.