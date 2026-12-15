# F69 보고서 — lab 증거 레코드 진입점 이름을 명령에 붙인다 (ch01~ch04)

브랜치: lab-record-ids(시작 d2c9d53) · 날짜: 2026-12-15 · 티켓: F69

목표는 메모의 레코드 id 마다 그 레코드를 만드는 명령이 저장소 안에서 이름으로
찾리게 하는 것이다. 방법은 하나로 통일했다: `bench/records.toml`에
`id → 명령, kind, 단위, 출력 열`을 적고, 명령은 이미 있는 CLI·bench 스크립트·
시험을 그대로 가리킨다. `mie/` 동작은 바꾸지 않았고, 새 측정 기능은 만들지
않았고, measured 명령은 돌리지 않았다(이름만 붙였다). 태그·README 장 표·녹화는
만들지 않았다.

## 저자 절

만든 것:

1. `tests/test_records.py`(RED): 메모에 나오는 레코드 id 33개를 시험 안에 옮겨
   적고, `bench/records.toml`의 id와 대조한다(빠짐 0, 남음 0, 중복 0). 행마다
   id·kind·명령·단위·출력 열이 있고, 명령은 절대 경로·URL이 아님을 검사한다.
   RED 확인: `bench/records.toml`이 없어 4 failed(컨테이너, 로그 `red1.log`).
2. `bench/records.toml`(GREEN): 레코드 33행. 명령이 있는 것 24개, 「없음」
   9개. 명령 없는 레코드는 표에 「없음」으로 적고 만들지 않았다.
3. 보고서 이 파일.

커밋: `43172d6`(RED, 시험), `84bb0a9`(GREEN, 표), 보고서 커밋. 새 커밋만 올리고
경로를 지정해 add했다.

표의 행 순서는 메모 절 순서다: 3.6절 ch01 6개, 4.6절 ch02 6개, 5.4절 ch03
10개, 6.6절 ch04 11개. 총 33개.

## 메모와 설치본이 다른 곳 (가장 보수적인 쪽으로 진행)

1. **메모 5.6절에는 레코드 표가 없다.** 지시서가 가리킨 3.6·4.6·5.6·6.6절 중
   5.6절(ch03)은 실습 명령과 CI 조건만 적혀 있다. ch03 레코드 id는 메모 5.4절
   표에서, kind는 series 문서(01) ch03 레코드 표에서 옮겨 적었다. 질문 1에
   적었다.
2. **`mie generate`에 `--device`가 없다.** 메모 6.6절의
   `ch04-step-latency-qwen3-8b-cache-gpu` 명령은 `mie generate --device cuda …`를
   쓰지만 설치본 `mie/cli.py:583-612`(generate 해석기)에 `--device` 옵션이 없고,
   `mie/cli.py` 전체에도 `device`라는 낱말이 없다. 명령을 그대로 적으면 exit 2로
   깨지므로 이 레코드는 「없음」으로 적었다(질문 2).
3. **`mie bench`에는 장치 선택 옵션이 없다.** `mie/cli.py:549-575`(bench
   bandwidth·gemm·warmup)에 `--device`가 없어 `ch03-copy-bw-gpu`,
   `ch03-gemm-sweep-gpu`는 「없음」이다.
4. **`mie bench gemm`은 정사각(M=K=N) 모양만 재고 M=1(GEMV) 진입점이 없다.**
   `bench/run_ch03_gemm.py`의 `sweep_sides`·`gemm_sweep_table`이 정사각 변만
   받는다. 그래서 `ch03-gemv-resident-cpu`는 「없음」이다.
5. **메모 3.1절의 `--n-ctx-list <목록>`은 자리표시자다.** 표에는 시험이 쓰는
   목록 `1,64`를 적었다(`tests/test_ch01_flops.py`의 CLI 시험이 같은 목록을
   쓴다). 컨테이너에서 exit 0을 확인했다.

## 레코드별 표

「확인」 열: computed이고 명령이 있으면 컨테이너 실측 결과, measured는
「이름만 붙임(미실행)」, 명령 없으면 「명령 없음」. measured 명령은 지시서대로
돌리지 않았다.

| id | kind | 명령 | 확인 |
|---|---|---|---|
| ch01-step-latency-smollm2-135m-nocache-cpu | measured | `mie generate --model HuggingFaceTB/SmolLM2-135M --dtype fp32 --max-new-tokens 64 --timing --cache-impl none --warmup 3 --repeat 30 --table-out step_latency.json` | 이름만 붙임(미실행) |
| ch01-tokens-per-sample-ko-en-cpu | measured | `python bench/run_ch01_tokens.py` | 이름만 붙임(미실행). 이름은 `bench/run_ch01_tokens.py:3`에도 있음 |
| ch01-greedy-match-hf-smollm2-135m-cpu | measured | `pytest tests/test_ch01_generate.py -k test_greedy_matches_hf_generate` | 이름만 붙임(미실행). 시험 기반 |
| ch01-fwd-flops-smollm2-135m-model | computed | `mie flops --model HuggingFaceTB/SmolLM2-135M --n-ctx-list 1,64 --table-out fwd_flops.json` | exit 0(컨테이너). 표 파일 생성 |
| ch01-sampling-example-illustrative | illustrative | 없음 | 명령 없음. 코드만 mie/sampling.py에 있음 |
| ch01-sampling-dist-test-cpu | measured | `pytest tests/test_ch01_sampling.py -k test_sample_distribution_chi_square` | 이름만 붙임(미실행). 시험 기반 |
| ch02-logits-maxabs-smollm2-135m-fp32-cpu | measured | `python bench/run_ch02_maxabs.py --dtype fp32` | 이름만 붙임(미실행) |
| ch02-logits-maxabs-smollm2-135m-bf16-cpu | measured | `python bench/run_ch02_maxabs.py --dtype bf16` | 이름만 붙임(미실행) |
| ch02-greedy-agree-smollm2-135m-bf16-cpu | measured | `python bench/run_ch02_maxabs.py --dtype bf16` | 이름만 붙임(미실행). 위 명령의 greedy.rate 출력 |
| ch02-attn-flops-per-layer-smollm2-135m-model | computed | 없음 | 명령 없음(지시서의 예). 계산 명령도 찾지 못함 |
| ch02-attn-matrix-example-illustrative | illustrative | `mie attn-dump --model HuggingFaceTB/SmolLM2-135M --layer 0 --head 0` | 이름만 붙임(미실행). 어텐션 행렬을 내는 유일한 명령이라 붙임(질문 3) |
| ch02-gqa-equivalence-cpu | measured | `pytest tests/test_ch02_attention.py -k test_gqa_with_hkv_equal_h_is_mha` | 이름만 붙임(미실행). 시험 기반 |
| ch03-llc-size-cpu | measured | `mie env` | 이름만 붙임(미실행). JSON에 캐시 계층 크기 포함 |
| ch03-copy-bw-cpu | measured | `mie bench bandwidth` | 이름만 붙임(미실행) |
| ch03-gemm-sweep-llc-cpu | measured | `mie bench gemm --sweep --size-mode llc` | 이름만 붙임(미실행) |
| ch03-gemv-resident-cpu | measured | 없음 | 명령 없음. M=1(GEMV) 진입점 부재 |
| ch03-gemm-peak-cpu | measured | 없음 | 명령 없음. 「큰 정방 GEMM」 모양 미정(질문 4) |
| ch03-warmup-effect-cpu | measured | `mie bench warmup` | 이름만 붙임(미실행). 이름은 `bench/run_ch03_bandwidth.py:47`에도 있음 |
| ch03-ridge-point-cpu | computed | 없음 | 명령 없음. inputs에서 증거 수집 도구가 파생 |
| ch03-gemv-intensity-model | computed | 없음 | 명령 없음. 공식만 sim/roofline.py에 있음 |
| ch03-copy-bw-gpu | measured | 없음 | 명령 없음. mie bench에 장치 선택 없음 |
| ch03-gemm-sweep-gpu | measured | 없음 | 명령 없음. mie bench에 장치 선택 없음 |
| ch04-kv-bytes-smollm2-135m-bf16-model | computed | `mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --seq-list "16,32,48,64" --batch 1 --dtype bf16 --table-out kv_bytes.json` | exit 0(컨테이너). seq 16→368640 B 등 |
| ch04-kv-bytes-qwen3-8b-bf16-model | computed | `mie kv-bytes --config tests/fixtures/configs/qwen3-8b/config.json --seq-list "1024,2048,4096,8192,16384,32768,40960" --batch 1 --dtype bf16 --table-out kv_bytes.json` | exit 0(컨테이너). config fixture만 읽음 |
| ch04-kv-bytes-qwen3-0-6b-head-dim-model | computed | `mie kv-bytes --config tests/fixtures/configs/qwen3-0.6b/config.json --head-dim-check --dtype bf16 --table-out head_dim.json` | exit 0(컨테이너). explicit 128→114688, derived 64→57344 |
| ch04-kv-gqa-vs-mha-ratio-smollm2-135m-model | computed | `mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --mha-ratio --json` | exit 0(컨테이너). `{"value": 3, "unit": "배"}` |
| ch04-max-context-qwen3-8b-bf16-24gib-model | computed | `mie kv-bytes --config tests/fixtures/configs/qwen3-8b/config.json --dtype bf16 --budget-gib 24 --json` | exit 0(컨테이너). `{"value": 63668, "unit": "token"}` |
| ch04-kv-bytes-actual-smollm2-135m-cpu | measured | `mie generate --model HuggingFaceTB/SmolLM2-135M --cache --max-new-tokens 64 --report-kv --seq-list "16,32,48,64" --dtype bf16 --table-out kv_actual.json` | 이름만 붙임(미실행) |
| ch04-logits-equivalence-smollm2-135m-cpu | measured | `python bench/run_ch04_equivalence.py --model HuggingFaceTB/SmolLM2-135M --dtype fp32 --max-new-tokens 64 --teacher-forcing --json` | 이름만 붙임(미실행) |
| ch04-step-latency-smollm2-135m-cpu | measured | `mie generate --model HuggingFaceTB/SmolLM2-135M --dtype fp32 --max-new-tokens 64 --timing --cache-impl none,prealloc --interleave --warmup 3 --repeat 30 --table-out step_latency.json` | 이름만 붙임(미실행) |
| ch04-cache-impl-latency-smollm2-135m-cpu | measured | `mie generate --model HuggingFaceTB/SmolLM2-135M --dtype fp32 --max-new-tokens 64 --timing --cache-impl none,cat,prealloc --interleave --warmup 3 --repeat 30 --table-out cache_impl.json` | 이름만 붙임(미실행) |
| ch04-kv-alloc-delta-qwen3-8b-gpu | measured | `python bench/run_ch04_alloc_delta.py --model Qwen/Qwen3-8B --device cuda --dtype bf16 --seq <n> --warmup 3 --repeat 30 --json` | 이름만 붙임(미실행). `--seq <n>`은 메모 자리표시자 그대로 |
| ch04-step-latency-qwen3-8b-cache-gpu | measured | 없음 | 명령 없음. 메모 명령의 `--device`가 설치본 CLI에 없음(메모와 설치본 차이 2) |

합계: 33행 = 명령 있음 24 + 「없음」 9. kind: measured 22, computed 9,
   illustrative 2. computed 중 명령이 있는 6개를 컨테이너에서 모두 exit 0으로
돌렸다(명령 없는 computed 3개는 돌릴 것이 없다).

표에서 정한 것(메모가 고치지 않은 자리, 표의 note 열에도 적었다):

- pytest로 끝나는 진입점 3개(ch01-greedy-match-hf, ch01-sampling-dist-test,
  ch02-gqa-equivalence)는 시험이 판정만 내고 표를 쓰지 않는다. 책 확장안의
  02-2 행이 `pytest -k gqa`를 ch02-gqa-equivalence-cpu의 명령으로 쓰는 것과
  같은 방식이다.
- 단위·출력 열은 메모가 정한 것(ch04: seq·nbytes는 B, 비는 배, 최대 문맥은
  token, 로짓 오차는 logit, 지연 표는 ms, GPU 할당 증가량은 B)을 그대로 썼고,
  메모가 정하지 않은 ch01·ch02 레코드는 명령의 실제 출력에서 읽은 이름을
  적었다(예: tokens-per-sample의 `sample`·`text`·`n_tokens`, bench bandwidth의
  `bytes`·`n`·`median`·`GB/s`).
- ch04-kv-alloc-delta-qwen3-8b-gpu의 `--seq <n>`은 메모 6.6절 자리표시자를
  그대로 두었다. run-experiment에서 정할 값이다.

## 시험 출력 줄

이미지: `docker build -t mie:lab-record-ids -f Dockerfile .` → exit 0.
컨테이너 이름에 브랜치 이름을 넣었다(`lab-record-ids-red1`, `lab-record-ids-green1`,
`lab-record-ids-test1`, `lab-record-ids-test2`, `lab-record-ids-computed1`).
표와 시험 파일은 이미지 안 소스(/app)에 덮어마운트해 붙였다(`-v <파일>:/app/<경로>:ro`).

- RED(표 없음): `uv run pytest tests/test_records.py -q` → exit 1,
  `4 failed`(FileNotFoundError: bench/records.toml).
- GREEN: `uv run pytest tests/test_records.py tests/test_public_docs.py -q` →
  exit 0, `201 passed in 8.10s`.
- 시험 1회(전체): `uv run pytest -m "not gpu" -q` → exit 0,
  `592 passed, 2 deselected in 72.55s`. (`uv run python sim/make_vectors.py --check` → exit 0, 출력 없음.)
- 시험 2회(전체): `uv run pytest -m "not gpu" -q` → exit 0,
  `592 passed, 2 deselected in 71.44s`. (`--check` → exit 0, 출력 없음.)
- 기준 d2c9d53의 직전 보고서 값은 588 passed였다. 새로 더한 것은
  tests/test_records.py의 4개뿐이라 588 + 4 = 592로 맞다.
- computed 명령 6개(컨테이너, `EVIDENCE_TABLE_DIR=/tmp/tables`, HF 캐시 마운트):
  ch01-fwd-flops exit 0, ch04-kv-bytes-smollm2 exit 0,
  ch04-kv-bytes-qwen3-8b exit 0, ch04-head-dim exit 0,
  ch04-mha-ratio exit 0(`{"value": 3, "unit": "배"}`),
  ch04-max-context exit 0(`{"value": 63668, "unit": "token"}`).
  표 파일 fwd_flops.json·kv_bytes.json·head_dim.json이 생성됐다.

## 넘길 것

1. 「없음」 9개의 명령은 각 장 태그 전에 만들어야 한다: ch01-sampling-example,
   ch02-attn-flops-per-layer, ch03-gemv-resident, ch03-gemm-peak,
   ch03-ridge-point(증거 수집 도구 쪽 파생일 수 있음), ch03-gemv-intensity,
   ch03-copy-bw-gpu, ch03-gemm-sweep-gpu, ch04-step-latency-qwen3-8b-cache-gpu.
   표의 note 열에 각 레코드의 이유를 적었다.
2. measured 24개의 명령은 run-experiment 절차에서 실제로 돌려 레코드를 만들어야
   한다. 이 티켓은 이름만 붙였다.
3. ch03 레코드의 단위·출력 열 중 메모가 정하지 않은 것(ch03-gemv-resident의
   GB/s 등)은 표 작성자의 해석이다. run-experiment에서 실제 출력 열로 맞출 수
   있다.

## 질문

1. 지시서는 메모 5.6절의 레코드 표를 가리키지만 5.6절에는 표가 없다. ch03
   id는 메모 5.4절, kind는 series 문서(01)의 ch03 레코드 표에서 가져왔다.
   ch03을 표에 넣은 것이 맞는지, 다른 표가 의도였는지 확인 필요하다.
2. `ch04-step-latency-qwen3-8b-cache-gpu`의 메모 명령은 `mie generate --device
   cuda`를 쓰는데 설치본에 `--device`가 없다(메모와 설치본 차이 2). 「없음」으로
   두었다. CLI에 `--device`를 추가하는 별도 작업이 필요할 수 있다.
3. `ch02-attn-matrix-example-illustrative`의 진입점으로 `mie attn-dump`를 붙였다.
   어텐션 행렬을 내는 유일한 명령이지만 메모가 이 짝을 명시하지는 않았다.
   다른 진입점이 의도면 알려 달라.
4. `ch03-gemm-peak-cpu`의 「큰 정방 GEMM」 모양을 메모가 정하지 않았다.
   `mie bench gemm` 단일 실행(기본 llc 모드 최대 변)이 가장 가깝지만 확정이
   아니어서 「없음」으로 두었다.

## 속도 기록

- 시작: 2026-12-15 07:20 UTC 전후(이 창. 디스크에 남은 가장 이른 로그는
  build1.log 07:32 UTC).
- 끝: 2026-12-15 07:45 UTC 전후(보고서 커밋 직전).
- 끊긴 턴 수: 0.

## merge 때 겹칠 파일

- `bench/records.toml`(신규), `tests/test_records.py`(신규),
  `docs/reviews/lab-record-ids.md`(신규). 다른 브랜치가 이 경로를 건드리지
  않는 한 겹치지 않는다.

## 독립 확인 r1

다른 사본에서 지시서 절차대로 다시 측정했다. 확인은 HEAD f3da3e2 새 사본
($HOME/tmp/ 아래 복제)과 컨테이너에서 돌렸고, 저자 트리는 바꾸지 않았다.

### id 대조와 명령 실측

- 메모 3.6·4.6·5.4·6.6절의 레코드 id 33개를 시험 MEMO_IDS와 대조했다. 빠짐·
  남음·중복 0으로 정확히 맞고 전사 오류는 없다.
- computed 명령 6개를 컨테이너에서 돌렸다(EVIDENCE_TABLE_DIR=/tmp/tables, HF
  캐시 마운트). 전부 exit 0이고 출력 열은 표의 columns와 맞다:
  - `mie flops` → n_ctx, 2N, lm_head, attention, total, lm_head_over_2N
  - `mie kv-bytes`(smollm2-135m, seq 16/32/48/64) → seq, bytes(4행)
  - `mie kv-bytes`(qwen3-8b, seq 7개) → seq, bytes(7행)
  - `mie kv-bytes --head-dim-check` → head_dim_source, head_dim, bytes_per_token(2행)
  - `mie kv-bytes --mha-ratio --json` → 스칼라 `{"value": 3, "unit": "배"}`
  - `mie kv-bytes --budget-gib 24 --json` → 스칼라 `{"value": 63668, "unit": "token"}`
- 「없음」 9개는 진입점이 정말 없다. mie 하위명령에 per-layer 어텐션 flops,
  ridge-point, GEMV(M=1)가 없고, mie bench·generate에는 장치 선택 옵션이 없다.
  `bench/run_ch03_gemm.py`는 정사각 모양만 재고 M=1 진입점이 없다.
- 허용 밖 변경은 0이다. 바뀐 파일은 `bench/records.toml`,
  `docs/reviews/lab-record-ids.md`, `tests/test_records.py` 세 개뿐이다.
- 기준 실측: `pytest -m "not gpu"`를 같은 조건에서 2회 돌리고 각 592 passed,
  2 deselected. `uv run python sim/make_vectors.py --check`은 exit 0, 출력 없음.

### 뮤턴트

핵심 검사마다 뮤턴트를 컨테이너에서 켰다. 6개 중 3개는 시험이 죽였다:

- ch01-step-latency 레코드의 id를 빼면 `test_ids_match_memo_exactly`가 죽인다.
- id 철자를 바꿀 수 있는 부분(ch03-gemm-sweep-llc-cpu → -cp)을 바꾸면 같은
  시험이 죽인다.
- kind를 유효치 않은 값(observed)으로 바꾸면 `test_each_record_has_required_fields`
  가 죽인다.

나머지 3개는 시험이 살려 두었다. 시험이 명시적으로 검사하지 않는 영역이라,
레코드 표의 결함이 아니라 검사 범위의 한계다:

- kind를 다른 유효 값(ch01-fwd-flops의 computed → measured)으로 바꾸면 살았다.
  시험은 kind가 허용 집합에 있는지만 본다.
- 명령 인자(ch01-step-latency의 --max-new-tokens 64 → 128)를 바꾸면 살았다.
  시험은 명령이 절대 경로·URL 아님을 볼 뿐 인자를 보지 않는다.
- 출력 열 이름(ch01-step-latency의 p95 → max)을 바꾸면 살았다. 시험은 columns
  필드가 비어 있지 않음을 볼 뿐, 이름이 메모와 맞는지 보지 않는다.

### 지적

- 낮음 1: 보고서 93행 산문이 "kind: measured 24, computed 7"이라고 쓰지만,
  실제 데이터(33행 표와 `bench/records.toml`)는 measured 22, computed 9이다.
  보고서 안의 모순이다. 표와 시험은 맞고 산문 숫자만 잘못됐다.

## 수정 1

지시서: F69 수정 1. 독립 확인 r1에서 살아남은 뮤턴트 3개와 낮은 지적 1개를
다루는 티켓이다. 브랜치 lab-record-ids에서 f356b79 위로 새 커밋만 올렸다.

### 만든 것

1. `tests/fixtures/memo_record_tables.md`(신규): 메모 표를 그대로 옮긴 고정
   파일이다. series 01 문서의 ch01~ch04 레코드 표 4개(30행)와 메모 6.6절
   ch04 표(11행)를 글자 그대로 옮겼고, 출처 파일 이름과 40자 커밋을 머리에
   적었다. 메모 파일이 lab 저장소에 없으므로 고정 파일을 두는 것은 지시서
   1번 항목이 정한 방식이다. 메모가 kind를 주지 않는 id 3개(책 확장안 신규)는
   별도 목록으로 적었다.
2. `tests/test_records.py`에 시험 3개를 더했다(4개 → 7개):
   - `test_kinds_match_memo`: 고정 파일을 읽어 레코드마다 kind가 메모와 같은지
     본다. id 대조(빠짐·남음 0)도 함께 본다.
   - `test_columns_match_memo`: 메모가 열 이름을 정한 레코드 12개(ch04 11개 +
     ch01-step-latency)의 열 이름과 개수를 본다. 형식이 스칼라인 레코드는 열이
     빈 목록임을 본다. 「p95 또는 max」처럼 둘 중 하나인 열은 대체 목록으로 본다.
   - `test_computed_table_commands_emit_table_columns`: computed이고
     --table-out이 있는 명령 4개를 실제로 돌려 낸 뒤, 낸 표의 열 이름이 표의
     columns와 같은지 본다. --json 스칼라 명령 2개는 비교할 표가 없다.

커밋: `dd95f79`(RED, 시험만 추가), `71ceb55`(GREEN, 고정 파일 추가 + 파서
보정). 새 커밋만 올리고 경로를 지정해 add했다. RED는 컨테이너에서 확인했다:
RED 버전 시험 파일과 고정 파일 없이 돌리면 `2 failed, 5 passed`(exit 1,
FileNotFoundError). 파서 보정 2곳은 RED를 만드는 과정에서 로컬 시험으로 잡아
고쳤다: 「토큰열 일치」 같은 낱말 속 「열 」에 걸리지 않게 백틱 시작을 요구했고,
「위 지연 표와 같은 열」이 앞의 스칼라 행 열을 물려받지 않게 목록 행만 앞 행으로
추적하게 했다.

### 컨테이너 시험

이미지 `mie:lab-record-ids-fix1`을 이 브랜치 HEAD 71ceb55로 빌드했다(exit 0).
HF 캐시는 호스트 것을 컨테이너에 마운트했다.

- 시험 1회(전체): `uv run pytest -m "not gpu" -q` → exit 0,
  `595 passed, 2 deselected in 95.47s`.
- 시험 2회(전체): 같은 명령 → exit 0,
  `595 passed, 2 deselected in 95.61s`.
- `uv run python sim/make_vectors.py --check` → exit 0, 출력 없음.
- 595 = 592(기존) + 3(새로 추가한 시험).

### 뮤턴트 (독립 확인 r1의 살아남은 것 3개)

이미지 /app 소스 위에 고친 `bench/records.toml`을 덮어마운트로 넣고
`uv run pytest tests/test_records.py -q`를 돌렸다.

1. kind computed→measured(ch01-fwd-flops): 죽었다. exit 1,
   `test_kinds_match_memo` — `표 kind 'measured' != 메모 kind 'computed'`.
2. 인자 --max-new-tokens 64→128(ch01-step-latency): 살았다. exit 0,
   `7 passed`. 이유는 이 레코드가 measured이기 때문이다. 새 시험은 kind와 열만
   메모와 대조하고, 명령을 실제로 돌리는 시험은 computed만 돌린다. measured
   명령의 인자를 보는 시험은 없다. measured 명령은 run-experiment 절차에서
   실제로 돌려 레코드를 만들 때 인자 오류가 드러난다(지시서 4번 항목이 예상한
   경우).
3. 열 p95→max(ch01-step-latency): 죽었다. exit 1,
   `test_columns_match_memo` — `열 'max' != 메모 'p95'`.

### 낮은 지적 1

93행 산문 「kind: measured 24, computed 7」을 실제 표와 맞게 「measured 22,
computed 9」로 고쳤다. illustrative 2는 그대로이고 합계는 33이다.

### 메모가 정하지 않은 자리 (대조에서 빠진 것)

- kind: 책 확장안 신규 id 3개(ch01-sampling-dist-test-cpu,
  ch02-gqa-equivalence-cpu, ch03-warmup-effect-cpu)는 어떤 메모 표에도 kind가
  없어서 대조에서 빠진다. 고정 파일에 목록으로 적었다. 이 3개의 kind 뮤턴트는
  잡지 못한다.
- 열: 메모가 열 이름을 정한 것은 ch04 11개와 ch01-step-latency 1개뿐이다.
  ch01~ch03의 나머지 레코드는 메모가 열을 정하지 않았으므로(위 「넘길 것」 3)
  열 대조 대상이 아니다.
- computed 스칼라 명령 2개(--json)는 표를 내지 않아 열을 비교할 것이 없다.

### 안 한 것

- `mie/` 동작은 바꾸지 않았다. 표와 메모가 실제로 다른 곳은 없었고 따라서
  멈출 조건에 걸리지 않았다.
- `--device`는 만들지 않았다(PL 결정 2대로 「없음」 유지).
- measured 명령은 돌리지 않았다(이름만 붙인 상태).

### 수정 1에서 겹칠 파일

`tests/test_records.py`(수정), `tests/fixtures/memo_record_tables.md`(신규),
`docs/reviews/lab-record-ids.md`(이 보고서). 다른 브랜치가 이 경로를
건드리지 않는 한 겹치지 않는다.

## 독립 확인 r2

수정 1을 다른 사본에서 다시 측정했다. 확인은 HEAD b6b8343의 새 사본
($HOME/tmp/ 아래 사본)과 컨테이너에서 돌렸고, 저자 트리는 바꾸지 않았다.
기준 f356b79..b6b8343의 변경 파일은 `docs/reviews/lab-record-ids.md`,
`tests/fixtures/memo_record_tables.md`, `tests/test_records.py` 세 개로 허용
경로 밖 변경은 0이다.

### 고정 파일과 새 시험

- 고정 파일의 표 행을 메모 출처(연재 01 문서 `7ef534e`, 설계 메모 `1fa050b`)와
  대조했다. series 01 문서 표 4개(30행)와 6.6절 ch04 표(11행)는 글자 그대로
  같고, 나머지 3행은 kind를 주지 않는 id 목록이다. 표 행 41개가 원문과 일치한다.
- `_parse_memo_fixture`가 읽은 값: kind 30개, columns 12개(스칼라 4개, 표 8개),
  no_kind 3개, 레코드 33개다. kind 30 + no_kind 3 = 레코드 33으로 빠짐·남음이 없다.
- 새 시험 3개는 kind와 열 이름을 고정 파일에서 읽는다. 새 시험 안에 메모 값을
  손으로 옮긴 부분은 없다. computed이고 `--table-out`이 있는 레코드는 4개
  (`ch01-fwd-flops`, `ch04-kv-bytes` 3개)이고, 시험이 그 4개를 실제로 돌려
  출력 열 이름을 표의 columns와 대조한다.
- 고정 파일 출처의 커밋 두 개와 파일 이름이 머리에 적혀 있다.

### 컨테이너 시험

이미지 `mie:lab-F69-check-2`를 HEAD b6b8343으로 빌드했다(exit 0).
HF 캐시는 호스트 것을 컨테이너에 마운트했다.

- 전체 시험 1회: `uv run pytest -m "not gpu" -q` → exit 0,
  `595 passed, 2 deselected in 91.81s`.
- 전체 시험 2회: 같은 명령 → exit 0, `595 passed, 2 deselected in 90.64s`.
- `uv run python sim/make_vectors.py --check` → exit 0, 출력 없음.
- 보고서를 고친 뒤 전체 시험을 한 번 더 돌려 exit 0, `595 passed, 2 deselected`를
  확인했다(아래 「보고서 커밋」).

### 뮤턴트

이미지 /app 소스 위에 고친 `bench/records.toml`을 덮어마운트로 넣고
`uv run pytest tests/test_records.py -q`를 돌렸다. 5개 중 4개는 시험이 죽였고
1개는 살았다.

| 뮤턴트 | 결과 | 죽인 시험·이유 |
|---|---|---|
| kind computed→measured (`ch01-fwd-flops`) | 죽음(exit 1) | `test_kinds_match_memo` — 표 kind 'measured' != 메모 kind 'computed' |
| 인자 `--max-new-tokens` 64→128 (`ch01-step-latency`) | 생존(exit 0) | 7 passed. 이 레코드는 measured여서 computed 실행 시험 대상이 아니고, 새 시험은 kind와 열만 대조한다. measured 명령 인자를 보는 시험은 없다(지시서 수정 1 #4가 예상한 경우) |
| 열 p95→max (`ch01-step-latency`) | 죽음(exit 1) | `test_columns_match_memo` — 열 'max' != 메모 'p95' |
| 다른 레코드 kind computed→measured (`ch04-kv-bytes-smollm2-135m-bf16-model`) | 죽음(exit 1) | `test_kinds_match_memo` — 표 kind 'measured' != 메모 kind 'computed' |
| 열 하나 더하기 (`ch04-kv-bytes-qwen3-8b-bf16-model`에 `extra`) | 죽음(exit 1) | `test_columns_match_memo`와 `test_computed_table_commands_emit_table_columns` 2개 실패 |

### 지적

- 새 지적은 없다. 높음·중간·낮음 모두 0이다. 인자 뮤턴트 생존은 지시서 수정 1
  #4가 허용한 measured 레코드 범위이고 보고서에 이유가 적혀 있어 결함으로 보지
  않는다. 따라서 기준 안이다.

### 보고서 커밋

이 절을 더한 보고서만 경로를 지정해 새 커밋으로 올렸다. 커밋 뒤 같은 이미지
소스에 보고서를 덮어마운트해 `tests/test_public_docs.py`를 포함한 전체 시험을
다시 돌렸고 exit 0, `595 passed, 2 deselected`였다.
