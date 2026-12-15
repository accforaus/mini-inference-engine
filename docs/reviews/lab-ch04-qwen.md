# lab-ch04-qwen 작업 보고서

브랜치: lab-ch04-qwen(시작 edf51d5, lab-int1) · 티켓: F55 · 날짜: 2026-12-15

## 저자 절

Qwen3 최소 지원(메모 6절 일부)과 GPU 진입점(CPU만 실행)을 구현했다.
저자: 메인 에이전트(구현과 저자 확인까지만 하고, 독립 확인 판정은 PL이 다른 창에 맡긴다).

커밋(모두 새 커밋, 경로 지정 `git add`만 사용):

- `6c40c64` merge: lab-ch01-rest 병합(F46, 0c297e6) — 충돌 3개 파일, 아래 「충돌 해결」 참고
- `9cf2332` merge: lab-ch02 병합(F47, 9107d71) — 충돌 2개 파일, 같은 방식
- `0aae2b7` test: ch04 Qwen3 최소 지원·GPU 진입점 시험 (RED)
- `9bb90bf` feat: Qwen3 최소 지원(q_norm/k_norm, RoPE 앞)과 GPU alloc delta 진입점 (GREEN)
- (이 보고서 커밋)

### 충돌 해결 (파일·줄 단위)

두 병합 모두 「양쪽 다 살리기」로 해결했다. 한쪽도 버리지 않고 한쪽도 줄이지 않았다.

- `6c40c64`(F46):
  - `mie/cli.py` 임포트 줄: HEAD의 ch03 벤치 임포트와 F46의 `mie.prompts.FIXED_PROMPT`를 합쳤다.
    `mie.cost.memory`는 HEAD 쪽(`kv_bytes, max_context_for_budget` 모두 임포트)을 채택했다.
  - `mie/cli.py` 함수 블록: HEAD의 `_kv`·`_parse_seq_list`·`_emit_table`·`_repeat_or_error`·
    `_cmd_bench_*`와 F46의 `_load_model_and_tokenizer`·`_cmd_tokenize`·`_cmd_generate`·`_cmd_flops`를
    모두 남겼다. `_cmd_bench_warmup` 끝에 `return 0`을 하나 더했다(공통 꼬리 `return 0`은
    `_cmd_flops` 쪽에 남긴다).
  - `mie/cli.py` `build_parser`: `bench` 하위 파서(HEAD)와 `tokenize`·`generate`·`flops`(F46)를
    모두 등록했다.
  - `sim/make_vectors.py`: 임포트는 양쪽 합치고, `sim.kv_cache`는 HEAD 쪽 3함수를 채택했다.
    `_roofline_doc`(HEAD)과 `_t64`·`_json_logits`·`_sampling_cases`(F46)를 모두 남겼다.
    `build()`의 반환 딕셔너리는 prng·kv_cache·roofline·sampling 4파일을 모두 낸다.
    kv case는 HEAD의 `PER_TOKEN_CASES`·`MAX_CONTEXT_CASES` 확장을 유지했다.
  - `tests/test_vectors.py` 2곳: 파일 목록 튜플에 `roofline.json`과 `sampling.json`을 모두 넣었다.
- `9cf2332`(F47):
  - `sim/make_vectors.py` 임포트: torch·`mie.sampling`(HEAD)과 numpy·`sim.attention_matrix`(F47)을
    모두 살렸다.
  - 상수 블록: `FLOAT_TOLERANCE`(HEAD)와 `ATTN_TOL`·`ATTN_SEED`·`ATTN_CASES`(F47)를 모두 남겼다.
  - `build()` 반환: prng·kv_cache·roofline·sampling·attention_matrix 5파일을 모두 낸다.
  - `tests/test_vectors.py` 2곳: 목록에 `attention_matrix.json`을 더했다(최종 5파일).

### 만든 것과 고친 것

- `mie/config.py`: 고치지 않았다. 목표의 `qk_norm`(model_type이 qwen3이면 참)과
  `attention_bias`는 설치본에 이미 있다(`mie/config.py:33-35`, `:58-59`, eda5ef3에서 들어옴).
  기존 시험 `tests/test_config.py::test_config_qk_norm_and_attention_bias`가 고정한다.
- `mie/model/transformer.py` `_Block`: 목표대로 qk_norm 분기만 더했다.
  - `__init__`: `cfg.qk_norm`이면 `self_attn.q_norm.weight`·`self_attn.k_norm.weight`를
    `RMSNorm`(크기 head_dim, eps는 config)으로 읽는다.
  - `forward`: 투영·view·transpose 뒤, `apply_rope` 앞에 `q_norm`·`k_norm`을 적용한다.
    마지막 차원이 head_dim이므로 HF `Qwen3Attention`의 view 뒤(transpose 전) 적용과 같은 자리다.
  - 시그니처는 바꾸지 않았다(캐시 인자 `cache`·`start_pos`는 F53 몫).
  - 추가 가드 하나: 체크포인트에 `.bias` 키가 있으면 `NotImplementedError`로 끝낸다.
    `attention_bias=true` 모델의 바이어스는 적용하지 않으므로 조용히 빼고 계산하면
    HF와 어긋난 값이 나오기 때문이다. Qwen3-8B·0.6B fixture는 둘 다 `attention_bias=false`라
    진입점에 영향이 없다. 이 가드는 목표 목록에 없던 것이라 「넘길 것」 1에 적었다.
- `mie/model/attention.py`: 고치지 않았다. 분기는 transformer.py `_Block`에 넣고,
  `attention_cached`(캐시 인자)는 F53이 더한다. 지시서의 파일 목록에 attention.py가 있었지만
  이 티켓 목표(qk_norm 분기)에는 transformer.py만으로 충족됐다.
- `mie/weights.py`: 코드 동작은 고치지 않았다. HF 이름을 그대로 쓰는 설계라
  `self_attn.q_norm.weight`·`self_attn.k_norm.weight`와 묶이지 않은 `lm_head.weight`는
  이미 통과한다. docstring에 Qwen3 이름과 묶이지 않은 LM head 사실을 적었다.
  이름 대응의 일치는 `test_qwen3_8b_weight_names_cover_index`가 fixture index로 고정한다.
- `bench/run_ch04_alloc_delta.py`(신규): 메모 6.1·6.2의 GPU 진입점.
  - `alloc_delta_record(deltas)`: `{"value": 중앙값, "stats": to_evidence_stats(summarize(deltas))}`.
    단위 B, scale 1. 순수 함수라 CPU에서 시험한다.
  - `main`: `--model`(기본 `Qwen/Qwen3-8B`) `--device`(기본값 없음, `cuda`만 받음) `--dtype`(bf16 기본)
    `--seq`(필수) `--warmup 3` `--repeat 30` `--json`.
  - `torch.cuda.is_available()`이 거짓이면 모델을 읽기 전에.stderr에 이유 한 줄과 함께
    종료 코드 1로 끝낸다(조용한 CPU 측정이 GPU 레코드가 되지 않게).
  - 반복마다 `torch.cuda.synchronize` 앞뒤로 `torch.cuda.memory_allocated` 차이를 재고
    stdout 마지막 줄에 record JSON 한 줄을 낸다. 캐시(`mie/kv`)가 없는 지금 측정하는 값은
    forward 한 번(프롬프트 seq 토큰, no_grad)의 할당 증가다. GPU 명령은 이 티켓에서 돌리지 않았다.
- `tests/test_ch04_qwen3_min.py`(신규): 메모 6.3의 Qwen3 최소 지원 항목 중 지시서가 지정한 것.
  - `test_qwen3_tiny_random_matches_hf`: 작은 무작위 Qwen3 config(레이어 2, 명시 head_dim 24가
    hidden/heads 16과 다르고, `rope_parameters`로 θ=1000000 명시, 묶이지 않은 LM head).
    `save_pretrained`로 쓰고 `from_hf`로 읽고, 같은 seed로 만든 HF `Qwen3ForCausalLM`(eager)의
    state dict를 우리 모델에 넣어 fp32 로짓을 대조한다. 가중치를 받지 않는다.
    q_norm/k_norm은 HF 기본값(모두 1)이 아닌 무작위로 둔다.
  - `test_qwen3_qk_norm_before_rope`: (1) 항등이 아닌 q_norm이면 출력이 바뀌고
    (2) 무작위 q_norm에서도 우리 로짓이 HF와 일치한다(RoPE 뒤에 적용하면 HF와 어긋나므로
    위치의 실측 고정).
  - `test_qwen3_8b_weight_names_cover_index`: fixture `model.safetensors.index.json`의
    `weight_map` 키가 모두 우리 이름 대응(상위 3종 + 블록 11종, 레이어 번호 범위 포함)에 있다.
  - `test_alloc_delta_cuda_unavailable_errors`, `test_alloc_delta_record_shape`: CPU에서 돈다.
    전자는 `mie.models.snapshot`을 monkeypatch해 장치 확인 전 모델 읽기를 잡는다.
  - `test_alloc_delta_close_to_formula_gpu`: `@pytest.mark.gpu`, 돌리지 않았다.
    진입점을 Qwen3-8B로 돌려 record 모양과 값의 부호만 확인하고 KV 공식과의 비를 출력한다.
    근접 상한은 첫 GPU 실측 뒤에 정한다(아래 「질문」 1).
  - 메모 6.3의 `test_cli_generate_device_default_cpu`·
    `test_cli_generate_device_cuda_unavailable_errors`는 `mie/cli.py`의 `--device` 시험이라
    F53 범위다(지시서가 cli.py 금지를 명시). 넣지 않았다.

### 결정 (요건이 명확하지 않은 곳은 가장 보수적인 쪽으로)

- 허용 오차(결정 Q6): 첫 실측(2026-12-15, fp32, transformers 5.25.0 eager,
  `tests/test_ch04_qwen3_min.py`의 고정 입력과 seed 0)은 로짓 최대 절대 오차 0.0
  (비트 단위 일치)이었다. ch02의 `HF_LOGITS_TOL = 0.0`과 같은 결과다.
  `QWEN3_TINY_LOGITS_TOL = 0.0`으로 박았다. 손으로 정한 상한이 아니다.
  0.0의 위험(기계·BLAS 편차)은 ch02 보고서 「질문」과 같은 성격이라 여기에 반복하지 않는다.
- `attention_bias=true` 지원 여부: 목표 목록에 없는 동작이라 적용하지 않고, 명시 오류로 막았다
  (위 「만든 것」 참고). ch05 `variants.py`에서 전체 분기로 다룬다.
- GPU 진입점의 「생성」 단위: 캐시가 없는 지금이라 forward 한 번으로 잰다.
  decode 단계 측정은 F53(캐시) 이후 의미가 있다. 「넘길 것」 3에 적었다.

## 시험 출력 줄

컨테이너에서만 돌렸다. 이미지: `docker build -t mie:lab-ch04-qwen-red -f Dockerfile .`(RED),
`docker build -t mie:lab-ch04-qwen-green -f Dockerfile .`(GREEN, 최종).
실행은 README 재현 절 서식(`--user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf`,
호스트 HF 캐시를 `/hf`에 마운트). 컨테이너 이름에 브랜치 이름을 넣었다
(`mie-lab-ch04-qwen-red1`, `-g1`, `-g2`, `-full1`, `-full2`, `-check1`, `-check2`).

RED (`0aae2b7` 시점, 구현 없음), 새 시험 파일만:

```
4 failed, 1 passed, 1 deselected in 4.27s
```

- 실패: `test_qwen3_tiny_random_matches_hf`, `test_qwen3_qk_norm_before_rope`(qk_norm 분기 없음),
  `test_alloc_delta_cuda_unavailable_errors`, `test_alloc_delta_record_shape`(모듈 없음).
- 통과: `test_qwen3_8b_weight_names_cover_index`(정적 이름 대응). 제외: gpu 표시 1개.

GREEN 첫 실측(`-s`로 출력):

```
qwen3-tiny logits: max_abs=0.000e+00
qk_norm non-identity: max_abs change=3.156e-01
qk_norm before rope vs HF: max_abs=0.000e+00
```

GREEN 후 새 시험 파일만(`9bb90bf` 트리):

```
5 passed, 1 deselected in 4.52s
```

전체 검증(이미지 `mie:lab-ch04-qwen-green`, `9bb90bf` 트리), 각 2회:

```
uv run pytest -m "not gpu"      1회차: 394 passed, 2 deselected in 53.99s   exit 0
                                2회차: 394 passed, 2 deselected in 55.45s   exit 0
uv run python sim/make_vectors.py --check   1회차: exit 0 (출력 없음)
                                            2회차: exit 0 (출력 없음)
```

deselected 2개는 gpu 표시 시험이다(`test_ch03_gpu.py::test_gemm_measure_with_cuda_sync`,
`test_ch04_qwen3_min.py::test_alloc_delta_close_to_formula_gpu`). `pytest -m gpu --collect-only`로
확인했다. 건너뜀(skip)은 없다.

## 넘길 것

1. `_Block`의 바이어스 가드(`.bias` 키가 있으면 `NotImplementedError`)는 목표 목록에 없던
   추가다. `attention_bias=true` 체크포인트를 조용히 오계산하지 않게 하려는 방어다.
   독립 확인에서 범위 밖이면 제거해도 됩니다(그 경우 어긋남은 조용해집니다).
2. `test_alloc_delta_close_to_formula_gpu`의 근접 단언은 비워 두었습니다(부호·모양만 확인,
   공식과의 비는 출력). 첫 GPU 실측(GPU 이미지 필요, ch04 이후) 후에 정합니다.
3. GPU 진입점이 지금 측정하는 값은 캐시 없는 forward 한 번의 할당 증가입니다. F53(캐시) 머지 뒤
   「생성 전후」 정의에 맞춰 measurement 단위를 다시 정해야 할 수 있습니다.
4. 보고서 커밋 이후 트리(이 보고서 파일만 added)로는 전체 검사를 다시 돌리지 않았습니다.
   코드 트리의 2회 결과를 인용합니다.

## 질문

1. `test_alloc_delta_close_to_formula_gpu`의 「공식과의 근접」 기준을 지금 정할까요,
   첫 GPU 실측 뒤에 정할까요? 메모 6.4는 「첫 글은 미측정으로 낸다」고 해서 실측 뒤로 미뤘습니다.
2. `mie/model/attention.py`를 지시서 목표에 함께 적었지만 qk_norm 분기는 transformer.py만으로
   충족됩니다. attention.py의 변경 기대가 따로 있었으면 알려 주세요(지금은 무변경).

## 속도 기록

- 시작: 2026-12-15 약 03:38 UTC(지시서 읽기)
- 끝: 2026-12-15 03:57 UTC(보고서 커밋 직전)
- 끊긴 턴 수: 0
- 오래 걸린 것: 전체 시험 2회(각 약 55초)와 이미지 빌드 3회(캐시 영향으로 수 초~1분).

## merge 때 겹칠 파일

- `mie/cli.py`: F46(bench 서브파서)·F47과 이번 체인이 모두 건드린다. 다음 통합에서는
  kv-bytes 옵션(F54)과 `--device`(F53)가 같은 `build_parser`에 들어와 충돌할 가능성이 높다.
- `sim/make_vectors.py`: kv case·sampling·attention·roofline이 한 함수(`build`)에 모인다.
  F53·F54의 kv_cache 새 case가 같은 자리에 추가된다.
- `tests/test_vectors.py`: 파일 목록 튜플 2곳이 새 벡터 파일마다 늘어난다.
- `mie/model/transformer.py`·`mie/model/attention.py`: F53이 `cache`·`start_pos`를 같은 파일에
  더한다. 이번 변경은 `_Block`의 두 줄과 `__init__`의 qk_norm 블록뿐이라 겹치는 줄이 적다.
- `pyproject.toml`·`uv.lock`: transformers 5.25.0이 본 의존성으로 옮겨져 있다(6fd228f).

## 독립 확인 r1

대상: HEAD `64ffdfa`. 새 사본(`$HOME/tmp/ 아래 사본`)에서 실측했고 저자 트리는 고치지 않았다.

판정: **CHANGES**. 중간 지적 3, 낮음 지적 2.

### 시험 실측

- 컨테이너 `uv run pytest -m "not gpu"` 2회(이미지 `mie:lab-ch04-qwen-review`, 대상 트리 `Dockerfile` 빌드):
  - 1회차: `1 failed, 393 passed, 2 deselected in 67.99s`, exit 1
  - 2회차: `1 failed, 393 passed, 2 deselected in 62.81s`, exit 1
  - 실패는 `tests/test_public_docs.py::test_no_private_document_references` 하나다. 이 보고서 8행과 156행에 공개 문서 금지 낱말이 남아 있다(2건). 저자 절의 `394 passed`는 이 보고서를 더하기 전 `9bb90bf` 트리 기준이다.
  - deselected 2개는 `@pytest.mark.gpu` 시험 2개이고 skip은 없다.
- `uv run python sim/make_vectors.py --check`: exit 0(출력 없음).
- 컨테이너 이름: `mie-lab-ch04-qwen-rev1-p2c`(전체 시험), `mie-lab-ch04-qwen-rev1-mut*`(뮤턴트), 모두 `--rm`으로 끝났다.

### 뮤턴트

새 사본에서 하나씩 넣고 `uv run`에 해당하는 `/app/.venv/bin/python -m pytest tests/test_ch04_qwen3_min.py -m "not gpu"`로 확인한 뒤 원복했다. 9개 중 7개가 죽고 2개가 살았다.

| 번호 | 위치 | 뮤턴트 | 결과 |
|---|---|---|---|
| M1 | `mie/model/transformer.py` | qk_norm을 RoPE 뒤로 옮김(지정) | 2 failed (죽음) |
| M2 | `mie/model/transformer.py` | `q = self.q_norm(q)` 제거(지정) | 2 failed (죽음) |
| M3 | `mie/model/transformer.py` | qk_norm 순전파 분기 비활성화 | 2 failed (죽음) |
| M4 | `mie/model/transformer.py` | view에 명시 `head_dim` 대신 `hidden_size // heads` | 2 failed (죽음) |
| M5 | `mie/model/transformer.py` | RMSNorm eps를 `1e-5`로 변경 | 2 failed (죽음) |
| M6 | `bench/run_ch04_alloc_delta.py` | `alloc_delta_record`의 value를 중앙값 대신 평균으로 | 5 passed (생존) |
| M7 | `bench/run_ch04_alloc_delta.py` | CUDA 사용 불가 가드 제거 | 1 failed (죽음) |
| M8 | `mie/model/transformer.py` | q_norm·k_norm 가중치 맞바꿈 | 2 failed (죽음) |
| M9 | `mie/model/transformer.py` | `.bias` 키 가드 제거 | 5 passed (생존) |

- 지정 뮤턴트(qk_norm의 투영 뒤·RoPE 앞 위치, q_norm 제거)는 모두 죽었다.
- M6가 사는 이유: `test_alloc_delta_record_shape`의 표본 `[1000 + 7*i for i in range(30)]`이 등차수열이라 평균과 중앙값이 둘 다 1101.5다. `value`가 중앙값이라는 계약을 시험이 구분하지 못한다.
- M9가 사는 이유: `.bias` 가드는 목표 목록 밖 추가 코드인데 이를 확인하는 시험이 없다. 가드가 사라져도 CPU 시험은 통과한다.

### 메모 6절과 대조

- 공개 API·시그니처: `Transformer.forward`는 티켓대로 시그니처를 바꾸지 않았다. `alloc_delta_record`와 진입점 옵션(`--model`, `--device cuda` 필수, `--dtype`, `--seq`, `--warmup 3`, `--repeat 30`, `--json`)은 메모 6.1·6.2와 같다.
- 시험 이름: 메모 6.3이 `tests/test_ch04_qwen3_min.py`에 든 시험 7개 중 5개가 있다. `test_cli_generate_device_default_cpu`와 `test_cli_generate_device_cuda_unavailable_errors`는 없다. 저자 보고서 91~93행대로 `mie/cli.py`의 `--device` 시험이라 이번 티켓이 금지한 파일에 속한다.
- 단언: `test_qwen3_tiny_random_matches_hf`는 메모 6.3과 티켓이 이르는 「레이어별 대조」를 하지 않고 최종 로짓만 비교한다. 시험 파일 첫머리 설명에도 「레이어별 대조」라 적혀 있다. `Transformer.forward(return_hidden=True)`의 hidden 목록을 쓰지 않는다.
- `test_qwen3_qk_norm_before_rope`의 두 단언(항등 아닌 q_norm에서 출력 변화, HF 일치 0.0)과 `test_alloc_delta_cuda_unavailable_errors`의 단언(0 아닌 종료 코드, stderr 이유 한 줄, stdout 없음, 모델 읽기 전 종료)은 메모 6.3과 같다.
- `test_alloc_delta_record_shape`는 메모 6.3의 키·`p95`·JSON 한 줄을 확인하지만 M6처럼 평균과 중앙값을 구분하지 못한다.

### HF 대조 독립성

- `tests/test_ch04_qwen3_min.py`는 시험 안에서 `transformers.models.qwen3.Qwen3ForCausalLM`(eager)과 우리 `Transformer`를 각각 만들어 같은 가중치로 따로 순전파한다.
- `mie/`에서 `transformers`를 import하는 곳은 `mie/cli.py:192`, `mie/cli.py:284`뿐이고 둘 다 ch01/ch02 경로다. `mie/config.py`, `mie/model/*`, `mie/weights.py`, `mie/stats.py`, `bench/run_ch04_alloc_delta.py`에는 import가 없다. 새 Qwen3 대조는 `transformers`를 시험 쪽에서만 쓴다.

### alloc_delta CUDA 시험의 조기 종료

- `test_alloc_delta_cuda_unavailable_errors`는 `mie.models.snapshot`을 `AssertionError`로 바꿔 두고 `torch.cuda.is_available`을 거짓으로 한다. `bench/run_ch04_alloc_delta.py`는 43~46행 가드에서 return 1하므로 51~56행의 import와 `snapshot` 호출에 닿지 않는다. M7(가드 제거)에서 이 시험이 죽는 것으로 확인했다.

### 허용 경로 밖 변경

- F55 커밋(`0aae2b7`, `9bb90bf`, `b4ef7c6`, `64ffdfa`)의 변경 파일은 목표 경로와 `tests/test_ch04_qwen3_min.py`, `docs/reviews/lab-ch04-qwen.md`다.
- 그 밖에 `mie/model/__init__.py` docstring 3줄이 `9bb90bf`에서 바뀌었다. 동작 변경은 아니다.

### 지적

중간 지적 3:

1. 보고서 커밋 `64ffdfa`에서 전체 시험이 실패한다(`test_no_private_document_references`, 8행·156행). 2회 모두 exit 1이다. 보고서 문구를 고쳐야 한다.
2. `test_qwen3_tiny_random_matches_hf`가 메모 6.3과 티켓이 요구한 레이어별 대조를 하지 않는다. hidden 목록을 HF와 위치별로 비교하는 단언을 더해야 한다.
3. `test_alloc_delta_record_shape`가 `alloc_delta_record`의 중앙값 계약을 구분하지 못한다(M6 생존). 평균과 중앙값이 다른 표본으로 시험을 보강해야 한다.

낮음 지적 2:

1. `.bias` 가드가 목표 밖 추가 코드인데 시험이 없다(M9 생존).
2. `mie/model/__init__.py` docstring 변경이 목표 경로 밖이다.
## 수정 1

독립 확인 r1의 「지적」 5건을 반영했다. 저자 트리에 새 커밋 3개로 올렸다.

- `72b6156` test: ch04 시험 보강 - 레이어별 HF 대조, 평균·중앙값 구분 표본, .bias 가드 고정
- `1250b89` docs: mie/model/__init__.py docstring을 F55 이전 상태로 되돌린다(목표 경로 밖 변경)
- `f4a3367` docs: 보고서 8행·156행의 공개 문서 금지 낱말을 고친다

### 지적별 반영

1. 공개 문서 규칙(중간 1): 보고서 8행·156행의 비공개 문서 가리킴 낱말 하나를 「독립 확인」으로
   바꿨다(`f4a3367`). `test_no_private_document_references`는 녹색이다(아래 컨테이너 검증 참고).
2. 레이어별 대조(중간 2): `test_qwen3_tiny_random_matches_hf`에 hidden 목록 위치별 HF 대조 단언을
   더했다(`72b6156`). 자리는 ch02의 `test_model_vs_hf_hidden_per_layer_fp32`와 같은 대응이다:
   우리 hidden(임베딩 + 블록 출력 + 최종 norm 뒤, L+2개)의 i번째와 HF hidden_states의 i번째를
   i = 0..L-1에서 비교하고, 최종 norm 뒤(우리 L+1번째)와 HF의 마지막(L번째)을 비교한다.
   첫 실측(2026-12-15, 같은 고정 입력·seed 0, fp32): layer 0, layer 1, final_norm 모두
   `max_abs=0.000e+00`(비트 단위 일치, 로짓과 같다). 결정 Q6 방식으로 측정값 0.0을
   `QWEN3_TINY_HIDDEN_TOL`에 박았다. 손으로 정한 상한이 아니다.
3. 중앙값 계약(중간 3): `test_alloc_delta_record_shape`의 표본을 등차수열 29개(`1000 + 7*i`)에
   큰 하나(`1_000_000`)로 바꿨다. 중앙값 1101.5, 평균 약 34394.73으로 다르고,
   「value가 평균이 아니다」 단언을 하나 더했다(`72b6156`).
4. `.bias` 가드(낮음 1): 가드를 유지하고 시험 하나로 고정했다
   (`test_attention_bias_checkpoint_errors`, q_proj 바이어스 키를 넣으면 블록 생성에서
   `NotImplementedError`). 티켓은 「시험 하나로 고정」 또는 「가드 제거」를 골라 적으라고 해서
   「시험 하나로 고정」을 택했다.
   이유는 가드가 조용한 오계산(attention_bias=true 체크포인트의 바이어스 무시)을 막는 방어이고,
   고정한 뒤에는 뮤턴트 M9가 죽기 때문이다. 「넘길 것」 1의 처리 방법도 이 절로 대체된다.
5. 목표 밖 docstring(낮음 2): `git show 9bb90bf~1:mie/model/__init__.py > mie/model/__init__.py`로
   되돌렸다(`1250b89`). 변경 전 내용(「범위는 Llama 구조(SmolLM2-135M)만이다…」)과 바이트 단위로 같다.

### 뮤턴트 재확인 (M6·M9)

이미지 `mie:lab-ch04-qwen-fix1`, 저장소 밖 사본(임시 폴더)에서 하나씩 넣고
`/app/.venv/bin/python -m pytest tests/test_ch04_qwen3_min.py -m "not gpu"`로 확인했다.

- M6(`alloc_delta_record`의 value를 중앙값 대신 평균으로): **죽음**.
  `test_alloc_delta_record_shape` FAILED(`assert 1101.5 == 34394.73333333333`),
  `1 failed, 5 passed, 1 deselected`.
- M9(`.bias` 키 가드 제거): **죽음**.
  `test_attention_bias_checkpoint_errors` FAILED(`DID NOT RAISE NotImplementedError`),
  `1 failed, 5 passed, 1 deselected`.

### 컨테이너 검증 (수정 후)

이미지 `mie:lab-ch04-qwen-fix1`(`f4a3367` 트리에서 빌드, 보고서 「수정 1」 절은 빌드 뒤에 추가된다).
컨테이너 이름 `mie-lab-ch04-qwen-fix2-p1`, `-p2`, `-c1`, `-c2`, 모두 `--rm`.

```
uv run pytest -m "not gpu"      1회차: 395 passed, 2 deselected in 62.46s   exit 0
                                2회차: 395 passed, 2 deselected in 64.85s   exit 0
uv run python sim/make_vectors.py --check   1회차: exit 0 (출력 없음)
                                            2회차: exit 0 (출력 없음)
```

395 = 기존 394 + 새 가드 시험 1개(레이어별 대조는 기존 시험 안에 추가돼서 수가 그대로다).
deselected 2개는 gpu 표시 시험, skip은 없다. 보고서 커밋 뒤 pytest 1회는 하트비트
파일(`F55-ready-fix1`)에 수를 적었다.

### 수정 1 속도 기록

- 시작: 2026-12-15 약 04:05 UTC(지시서 읽기)
- 끝: 2026-12-15 04:19 UTC(보고서 커밋 직전)
- 끊긴 턴 수: 0
- 오래 걸린 것: 이미지 빌드 2회(첫 빌드 수 분, 재빌드는 바뀐 보고서 파일만 다시 복사), 전체 시험 4회(각 약 60초).

## 독립 확인 r2

대상: 끝 `4bcebe2`, 기준 `4c0b63f`(수정 1 커밋 범위). 새 사본(`$HOME/tmp/ 아래 사본`)에서 실측했고 저자 트리는 고치지 않았다. 2차 확인 항목(메모 대조, 뮤턴트, 허용 바깥 변경, 컨테이너 검증, 1차 지적 해소 확인)을 모두 돌렸다.

판정: **APPROVE**. 기준 안 결함으로 올린 높음·중간 지적은 없다.

### 메모 대조 (시그니처·시험 이름·단언)

- `mie/config.py`의 `qk_norm`(`model_type` 이 "qwen3" 이면 참)과 `attention_bias` 는 메모 6절과 티켓 목표대로 있고, `from_hf` 는 rope 의 두 형식을 모두 읽는다.
- `Transformer.forward(self, ids, *, return_hidden=False)` 는 티켓대로 시그니처를 바꾸지 않았다.
- `bench/run_ch04_alloc_delta.py`의 `alloc_delta_record(deltas)` 는 `{"value": 중앙값, "stats": to_evidence_stats(summarize(deltas), scale=1.0)}` 을 내고, 진입점 옵션(`--model`, `--device cuda` 필수, `--dtype`, `--seq`, `--warmup 3`, `--repeat 30`, `--json`)은 메모 6.2와 같다.
- `tests/test_ch04_qwen3_min.py` 에 메모 6.3의 범위 안 시험 5개(`test_qwen3_tiny_random_matches_hf`, `test_qwen3_qk_norm_before_rope`, `test_alloc_delta_cuda_unavailable_errors`, `test_alloc_delta_record_shape`, `test_qwen3_8b_weight_names_cover_index`)와 티켓의 gpu 시험 1개, 그리고 `.bias` 가드 시험 1개가 있다.
- 메모 6.3이 나열한 `test_cli_generate_device_*` 두 개는 `mie/cli.py` 옵션 시험이라, 티켓이 건드리지 말라고 한 파일에 속해 있어 넣지 않았다. `mie/cli.py` 가 아직 `--device` 를 받지 않으므로 이 생략은 맞다.
- `mie/model/attention.py` 는 무변경이다. qk_norm 분기는 `_Block` 에 들어가고, 캐시 인자(`attention_cached`)는 다음 티켓 몫이라 여기에 기대 변경이 없었다.

### 뮤턴트 (핵심 함수당 하나, 최소 5개)

새 사본에서 하나씩 넣고 `tests/test_ch04_qwen3_min.py -m "not gpu"` 로 확인한 뒤 `git show HEAD:<경로>` 로 원복했다. 8개 전부 죽었다.

| 번호 | 위치 | 뮤턴트 | 결과 |
|---|---|---|---|
| A | `mie/model/transformer.py` | qk_norm 적용을 RoPE 뒤로 옮김 | 죽음(로짓 0.089 차이) |
| B | `mie/model/transformer.py` | `q = self.q_norm(q)` 무효화 | 죽음 |
| C | `mie/model/transformer.py` | `.bias` 키 가드 제거 | 죽음(`test_attention_bias_checkpoint_errors`) |
| D | `mie/model/transformer.py` | view 에 명시 head_dim 대신 `hidden // heads` | 죽음 |
| E | `bench/run_ch04_alloc_delta.py` | value 를 중앙값 대신 평균 | 죽음(`test_alloc_delta_record_shape`) |
| F | `bench/run_ch04_alloc_delta.py` | cuda 사용 불가 가드 제거 | 죽음(`test_alloc_delta_cuda_unavailable_errors`) |
| G | `mie/model/transformer.py` | q_norm·k_norm 가중치 맞바꿈 | 죽음 |
| H | `mie/model/transformer.py` | 레이어별 hidden 목록 위치 뒤섞임 | 죽음(위치별 HF 대조) |

A 는 지정한 위치 뮤턴트이고, 로짓이 hf 와 0.089 어긋나 두 위치 시험이 죽는다. E 는 1차의 M6 를, C 는 M9 를, F 는 M7 를 다시 넣어 죽인 것이다. H 는 레이어별 hf 대조가 빈 단언이 아닌지(실제로 위치별로 비교하는지)를 밝힌 뮤턴트로, 로짓 단언은 그대로 두고 hidden 목록만 뒤집어 위치별 대조만 죽였다.

### 허용 경로 밖 변경

- 수정 1 범위(`4c0b63f..4bcebe2`)가 건드린 파일은 보고서, `tests/test_ch04_qwen3_min.py`, `mie/model/__init__.py` 셋이다. 그중 `mie/model/__init__.py` 는 1차 지적의 무관한 docstring 변경을 되돌리는 것이라, 최종 트리에서 그 바이트가 F55 이전 상태(`9bb90bf~1`)와 정확히 같다(`git diff` 가 비어 있음). 그래서 순 변경은 0이다.
- F55 기능 커밋(`9bb90bf`)에서 허용 바깥으로 들어간 것은 `mie/model/__init__.py` docstring 하나뿐이었으며, 이미 되돌려졌다.

### 컨테이너 검증

이미지 `mie:lab-ch04-qwen-r2`(새 사본 `Dockerfile` 빌드). 컨테이너 이름에 브랜치를 넣었다.

```
uv run pytest -m "not gpu"      1회차: 395 passed, 2 deselected in 53.24s   exit 0
                                 2회차: 395 passed, 2 deselected in 50.11s   exit 0
uv run python sim/make_vectors.py --check   exit 0 (출력 없음)
```

deselected 2개는 `@pytest.mark.gpu` 시험 2개이고 skip 은 없다. 395 = 기존 394 + `.bias` 가드 시험 1개(레이어별 대조는 기존 시험 안에 추가돼 수가 그대로). gpu 진입점 시험 `test_alloc_delta_close_to_formula_gpu` 는 `@pytest.mark.gpu` 라 기본 선택에서 빠져 돌리지 않았다(메모 6.4의 「첫 글은 미측정」대로).

### 1차 지적 해소 확인

| # | 1차 지적 | 해소 |
|---|---|---|
| 1 | 보고서 공개 문서 금지 낱말(`test_no_private_document_references` 적음) | `f4a3367` 로 보고서에 남은 금지 표기 하나를 「독립 확인」으로 고쳤고, 그 시험이 녹색이다(위 컨테이너 검증). |
| 2 | 레이어별 hf 대조가 부족함 | `test_qwen3_tiny_random_matches_hf` 에 hidden 목록 위치별 대조(`QWEN3_TINY_HIDDEN_TOL = 0.0`)를 더했고, 뮤턴트 H 로 그 대조가 위치별로 작동함을 확인했다. |
| 3 | `test_alloc_delta_record_shape` 가 평균·중앙값을 구분 못 함 | 표본을 등차수열 29 개와 큰 하나(평균 약 34394.7, 중앙값 1101.5)로 바꾸고 「value 가 평균이 아니다」를 더했으며, 뮤턴트 E 로 중앙값 계약을 고정했다. |
| 4 | `.bias` 가드에 시험이 없음 | `test_attention_bias_checkpoint_errors` 로 가드를 고정했고, 뮤턴트 C 로 죽는다. |
| 5 | 목표 바깥 docstring 변경 | `git show <기준>:<경로> > <경로>` 로 바이트 단위에 맞게 되돌렸다. |

허용 오차 `QWEN3_TINY_LOGITS_TOL`·`QWEN3_TINY_HIDDEN_TOL` 은 0.0(비트 단위 일치)으로, 손으로 정한 상한이 아니라 결정 Q6 방식의 첫 실측 값 그대로다. 이것은 ch02의 로짓 허용 오차와 같은 성격이라 새 지적으로 올리지 않았다.

### 새 지적

기준 안 결함은 없다.

### 속기록 (2차)

- 시작: 2026-12-15 (r2 작업 시작)
- 끝: 2026-12-15 05:17 UTC (보고서 커밋 직전)
- 끊긴 턴 수: 0
- 오래 걸린 것: 이미지 빌드 1회, 전체 시험 2회(각 약 50~53초), 뮤턴트 8개.
