# 메모 레코드 표 고정 파일 (티켓 F69 수정 1)

메모 파일이 lab 저장소에 없으므로, 메모 표를 그대로 옮긴 이 파일을 tests/fixtures/
아래 두고 tests/test_records.py가 읽어 표의 kind·출력 열과 대조한다. 아래 표는
메모 표 행을 글자 그대로 옮긴 것이며 문구를 바꾸지 않았다. 메모가 바뀌면
다시 옮기고 아래 출처 커밋도 함께 갱신한다.

출처(메모 저장소. 경로는 공개 문서 표기 규칙에 따라 파일 이름과 커밋으로 적는다):

1. 01-llm-inference.md @ 7ef534e412008c5405685dd910dc221b9031aca1
  : ch01, ch02, ch03, ch04 레코드 표(kind 열, ch01-step-latency 행의 열 이름)
2. lab-plan 문서 @ 1fa050b1f6c6292521c35d2c801345cae06d64f7
  : 6.6절 ch04 표(kind, 형식, 열 (단위) 열)
3. lab-plan 문서 @ 1fa050b1f6c6292521c35d2c801345cae06d64f7
  : 3.6, 4.6, 5.4절에 적힌 책 확장안 신규 id(메모가 kind를 주지 않는 id)
4. 01-llm-inference.md @ 777ce54a7f5989c49ecde8c91de2345e92913943
  : ch06 레코드 표(kind)
5. 01-llm-inference.md @ 7c34c092aad9688da71724089d9628e94c351618
  : ch16 레코드 표(kind, 열 이름). 옮긴 시각: 2026-12-28.
6. 01-llm-inference.md @ 71fa302e87d9086e58d55e727340f74a77ec2ed6
  : ch09 레코드 표(kind 열)

옮긴 시각: 2026-12-15 (lab 브랜치 lab-record-ids, 티켓 F69 수정 1).

## series 01 문서 ch01 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch01-step-latency-smollm2-135m-nocache-cpu` | measured | 표 레코드(S14). 위치별 단계 지연. 워밍업 3회, 생성 전체 30회 반복. 열 `position`, `mode`(`none`), `n`, `median`, `p95`(ch04 지연 표와 같다) | CPU |
| `ch01-tokens-per-sample-ko-en-cpu` | measured | 표 레코드(S14). 같은 의미의 한국어·영어 문장 묶음의 토큰 수(두 토크나이저) | CPU |
| `ch01-greedy-match-hf-smollm2-135m-cpu` | measured | 표 레코드(S14). 우리 루프와 `generate`의 토큰열 일치 여부(불리언 + 비교 토큰 수) | CPU |
| `ch01-fwd-flops-smollm2-135m-model` | computed | 표 레코드(S14). 항별 FLOPs(\(2N\), LM head, 어텐션)와 합, \(2N\) 대비 비율 | 계산 |
| `ch01-sampling-example-illustrative` | illustrative | 표 레코드(S14). 설명용 로짓 5개와 온도별 확률 | 계산 |

## series 01 문서 ch02 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch02-logits-maxabs-smollm2-135m-fp32-cpu` | measured | 프롬프트 묶음에서 로짓 최대 절대 오차 | CPU |
| `ch02-logits-maxabs-smollm2-135m-bf16-cpu` | measured | 같은 측정, bf16 | CPU |
| `ch02-greedy-agree-smollm2-135m-bf16-cpu` | measured | greedy 토큰 일치율 | CPU |
| `ch02-attn-flops-per-layer-smollm2-135m-model` | computed | 표 레코드(S14). 시퀀스 길이별 어텐션 FLOPs | 계산 |
| `ch02-attn-matrix-example-illustrative` | illustrative | 표 레코드(S14). 짧은 문장의 어텐션 행렬(시각화용) | 계산 |

## series 01 문서 ch03 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch03-llc-size-cpu` | measured | 표 레코드(S14). sysfs에서 읽은 캐시 계층 크기(실험 조건 기록용) | CPU |
| `ch03-copy-bw-cpu` | measured | 큰 텐서 복사 대역폭 | CPU |
| `ch03-gemm-sweep-llc-cpu` | measured | 표 레코드(S14). LLC보다 큰 행렬로 \(M\) 스윕 처리량·실효 대역폭 | CPU |
| `ch03-gemv-resident-cpu` | measured | 대조: 캐시 상주 크기의 \(M=1\) 실효 대역폭 | CPU |
| `ch03-gemm-peak-cpu` | measured | 큰 정방 GEMM 처리량 | CPU |
| `ch03-ridge-point-cpu` | computed (측정 파생, 4.1절) | `inputs` = `ch03-copy-bw-cpu`, `ch03-gemm-peak-cpu` | 계산 |
| `ch03-copy-bw-gpu` | measured | 같은 측정 | **GPU** |
| `ch03-gemm-sweep-gpu` | measured | 표 레코드(S14). 같은 측정 | **GPU** |
| `ch03-gemv-intensity-model` | computed | 표 레코드(S14). dtype별 \(M=1\) 연산 강도 | 계산 |

## series 01 문서 ch04 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch04-kv-bytes-smollm2-135m-bf16-model` | computed | 표 레코드(S14). 공식으로 계산한 문맥 길이별 캐시 바이트 | 계산 |
| `ch04-kv-bytes-qwen3-8b-bf16-model` | computed | 표 레코드(S14). 같은 계산 | 계산 |
| `ch04-kv-gqa-vs-mha-ratio-smollm2-135m-model` | computed | 같은 모델을 MHA로 가정했을 때와의 비 | 계산 |
| `ch04-kv-bytes-actual-smollm2-135m-cpu` | measured | 표 레코드(S14). 문맥 길이별 생성 후 `cache.nbytes` 합. 행은 공식값 레코드와 같은 문맥 길이 목록 | CPU |
| `ch04-logits-equivalence-smollm2-135m-cpu` | measured | 캐시 판과 없는 판의 로짓 최대 절대 오차 | CPU |
| `ch04-step-latency-smollm2-135m-cpu` | measured | 표 레코드(S14). 위치별 단계 지연. 캐시 없는 판과 캐시 판을 한 실행 안에서 반복마다 번갈아 돌리고, 열 `mode`(`none`, `prealloc`)로 구분한다 | CPU |
| `ch04-kv-alloc-delta-qwen3-8b-gpu` | measured | `torch.cuda.memory_allocated` 증가량. **첫 글 범위 밖**(미측정으로 발행, 나중에 수정 이력) | **GPU** |
| `ch04-step-latency-qwen3-8b-cache-gpu` | measured | 표 레코드(S14). 위치별 단계 지연. 첫 글 범위 밖 | **GPU** |
| `ch04-max-context-qwen3-8b-bf16-24gib-model` | computed | 가상 24 GiB 예산에서 Qwen3-8B 가중치를 뺀 나머지로 담을 수 있는 최대 토큰 수(활성값·오버헤드 무시한 단순 모델) | 계산 |
| `ch04-kv-bytes-qwen3-0-6b-head-dim-model` | computed | 표 레코드(S14). `head_dim` 명시값과 계산값으로 각각 센 토큰당 캐시 바이트(2행) | 계산 |
| `ch04-cache-impl-latency-smollm2-135m-cpu` | measured | 표 레코드(S14). 위치별 단계 지연. 구현은 열 `mode`(`none`, `cat`, `prealloc`)로 구분한다. 04-3 편. **첫 공개 범위 밖**(대표 결정 C1, 04-3은 다음에 낸다) | CPU |

## series 01 문서 ch05 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch05-ttft-vs-prompt-smollm2-135m-cpu` | measured | 표 레코드(S14). 프롬프트 길이별 TTFT·TPOT | CPU |
| `ch05-tpot-vs-batch-smollm2-135m-cpu` | measured | 표 레코드(S14). 배치별 TPOT | CPU |
| `ch05-throughput-vs-batch-smollm2-135m-cpu` | measured | 표 레코드(S14). 배치별 처리량 | CPU |
| `ch05-ttft-vs-prompt-qwen3-8b-gpu` | measured | 표 레코드(S14). 같은 프롬프트 길이 측정 | **GPU** |
| `ch05-tpot-vs-batch-qwen3-8b-gpu` | measured | 표 레코드(S14). 같은 배치 측정 | **GPU** |
| `ch05-intensity-prefill-decode-smollm2-135m-model` | computed | 표 레코드(S14). prefill·decode 단계의 FLOPs·바이트·연산 강도 | 계산 |
## series 01 문서 ch10 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch10-hit-rate-model` | computed | 표 레코드(S14). 앞부분 비율별 기대 적중률(블록 크기로 내린 식) | 계산 |
| `ch10-hit-rate-cpu` | measured | 실제 적중률 | CPU |
| `ch10-ttft-vs-prefix-ratio-smollm2-135m-cpu` | measured | 표 레코드(S14). TTFT | CPU |
| `ch10-itl-p95-chunked-smollm2-135m-cpu` | measured | 표 레코드(S14). 토큰 예산별 p95 ITL | CPU |
| `ch10-ttft-long-chunked-smollm2-135m-cpu` | measured | 표 레코드(S14). 긴 프롬프트 TTFT | CPU |
| `ch10-serving-qwen3-8b-gpu` | measured | 표 레코드(S14). 같은 실험 | **GPU** |
## series 01 문서 ch16 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch16-metrics-vs-log-smollm2-135m-cpu` | measured | **(신규)** 표 레코드(S14). 지표로 추정한 TTFT 분위수와 오프라인 로그 분위수. 열 `rate`, `n`, `completed`, `errors`, `throughput_req_s`, `p95_ttft_ms_log`, `p95_ttft_ms_hist`, `queue_length_max`, `threads` | CPU |
| `ch16-metrics-overhead-smollm2-135m-cpu` | measured | **(신규)** 표 레코드(S14). 지표 켬·끔 짝 비교와 쌍별 차이. 열 `metrics`, `round`, `n`, `completed`, `errors`, `throughput_req_s`, `p50_ttft_ms`, `p95_ttft_ms`, `threads`, `delta_metric`, `delta_pct_median`, `delta_pct_min`, `delta_pct_max`, `sign_flipped` | CPU |
| `ch16-saturation-sweep-smollm2-135m-cpu` | measured | **(신규)** 표 레코드(S14). 도착률별 대기열·TTFT·errors. 열 `rate`, `n`, `completed`, `errors`, `throughput_req_s`, `p95_ttft_ms_log`, `p95_ttft_ms_hist`, `queue_length_max`, `threads` | CPU |
| `ch16-kv-pressure-smollm2-135m-cpu` | measured | **(신규)** 표 레코드(S14). 같은 KV 예산의 실제 블록 사용률·대기열·선점 관찰. 열 `rate`, `kv_budget`, `n`, `completed`, `errors`, `block_usage_max`, `queue_length_max`, `preemptions`, `recomputed_tokens`, `p95_ttft_ms`, `threads` | CPU |
## series 01 문서 ch08 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch08-throughput-static-vs-cont-smollm2-135m-cpu` | measured | 표 레코드(S14). 같은 트레이스 두 스케줄러 | CPU |
| `ch08-latency-pctl-static-vs-cont-smollm2-135m-cpu` | measured | 표 레코드(S14). p50/p95 | CPU |
| `ch08-variance-sweep-smollm2-135m-cpu` | measured | 표 레코드(S14). 출력 길이 분산 스윕 | CPU |
| `ch08-serving-qwen3-8b-gpu` | measured | 표 레코드(S14). 같은 실험 | **GPU** |
| `ch08-static-waste-model` | computed | 표 레코드(S14). 정적 배칭 낭비율 식 | 계산 |
| `ch08-sim-example-illustrative` | illustrative | 표 레코드(S14). 시뮬레이터 기본 화면의 예시 부하 | 계산 |

## 설계 메모 6.6절 ch04 표

| id | kind | 형식 | 열 (단위) | lab 명령(PLAN.md 8절과 같음) | 편 |
|---|---|---|---|---|---|
| `ch04-kv-bytes-smollm2-135m-bf16-model` | computed | 표 | `seq`(token), `bytes`(B) | `mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --seq-list "$KV_REPORT_SEQS" --batch 1 --dtype bf16 --table-out kv_bytes.json` | 04-2 |
| `ch04-kv-bytes-qwen3-8b-bf16-model` | computed | 표 | 같음 | `mie kv-bytes --config tests/fixtures/configs/qwen3-8b/config.json --seq-list "$SEQ_QWEN" --batch 1 --dtype bf16 --table-out kv_bytes.json` | 04-2 |
| `ch04-kv-bytes-qwen3-0-6b-head-dim-model` | computed | 표 | `head_dim_source`(문자열: `explicit`/`derived`), `head_dim`, `bytes_per_token`(B). 행 순서 explicit, derived. 열마다 단위가 달라 차트는 `y="bytes_per_token"`을 명시한다 | `mie kv-bytes --config tests/fixtures/configs/qwen3-0.6b/config.json --head-dim-check --dtype bf16 --table-out head_dim.json` | 04-2 |
| `ch04-kv-gqa-vs-mha-ratio-smollm2-135m-model` | computed | 스칼라 | 비(무차원) | `mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --mha-ratio --json` | 04-2 |
| `ch04-max-context-qwen3-8b-bf16-24gib-model` | computed | 스칼라 | 토큰 | `mie kv-bytes --config tests/fixtures/configs/qwen3-8b/config.json --dtype bf16 --budget-gib 24 --json` | 04-2 |
| `ch04-kv-bytes-actual-smollm2-135m-cpu` | measured | 표 | `seq`(token), `nbytes`(B) | `mie generate --model HuggingFaceTB/SmolLM2-135M --cache --max-new-tokens 64 --report-kv --seq-list "$KV_REPORT_SEQS" --dtype bf16 --table-out kv_actual.json` | 04-2 |
| `ch04-logits-equivalence-smollm2-135m-cpu` | measured | 스칼라 | teacher forcing 위치별 로짓의 최대 절대 오차(로짓 단위) | `python bench/run_ch04_equivalence.py --model HuggingFaceTB/SmolLM2-135M --dtype fp32 --max-new-tokens 64 --teacher-forcing --json` | 04-1 |
| `ch04-step-latency-smollm2-135m-cpu` | measured | 표 | `position`(token), `mode`(문자열: `none`/`prealloc`), `n`, `median`(ms), `p95` 또는 `max`(ms) | `mie generate --model HuggingFaceTB/SmolLM2-135M --dtype fp32 --max-new-tokens 64 --timing --cache-impl none,prealloc --interleave --warmup 3 --repeat 30 --table-out step_latency.json` | 04-1 |
| `ch04-cache-impl-latency-smollm2-135m-cpu` | measured | 표 | `position`, `mode`(문자열: `none`/`cat`/`prealloc`), `n`, `median`(ms), `p95` 또는 `max`(ms) | 같은 명령에 `--cache-impl none,cat,prealloc`, `--table-out cache_impl.json` | 04-3 |
| `ch04-kv-alloc-delta-qwen3-8b-gpu` | measured | 스칼라 + `stats` | B | `python bench/run_ch04_alloc_delta.py --model Qwen/Qwen3-8B --device cuda --dtype bf16 --seq <n> --warmup 3 --repeat 30 --json`(6.2절) | 04-2(미측정) |
| `ch04-step-latency-qwen3-8b-cache-gpu` | measured | 표 | 위 지연 표와 같은 열(`mode` 포함) | `mie generate --model Qwen/Qwen3-8B --device cuda --dtype bf16 --max-new-tokens 64 --timing --cache-impl prealloc --warmup 3 --repeat 30 --table-out step_latency.json` | 04-3(미측정) |

## series 01 문서 ch06 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch06-tiled-maxabs-cpu` | measured | 기준 대비 최대 절대 오차 | CPU |
| `ch06-peak-mem-naive-cpu` | measured | 표 레코드(S14). 길이별 최대 메모리 | CPU |
| `ch06-peak-mem-tiled-cpu` | measured | 표 레코드(S14). 길이별 최대 메모리 | CPU |
| `ch06-time-naive-vs-tiled-cpu` | measured | 표 레코드(S14). 길이별 시간 | CPU |
| `ch06-sdpa-backend-time-gpu` | measured | 표 레코드(S14). 백엔드별 시간 | **GPU** |
| `ch06-sdpa-backend-mem-gpu` | measured | 표 레코드(S14). 백엔드별 최대 메모리 | **GPU** |
| `ch06-hbm-traffic-model` | computed | 표 레코드(S14). 순진·타일의 HBM 접근량 모델 | 계산 |

## series 01 문서 ch07 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch07-plan-smollm2-135m-model` | computed | 표 레코드(S14). 가상 예산별 메모리 계획 | 계산 |
| `ch07-plan-qwen3-8b-24gib-model` | computed | 표 레코드(S14). 가상 24 GiB 예산 계획 | 계산 |
| `ch07-rss-breakdown-smollm2-135m-cpu` | measured | 표 레코드(S14). 적재·prefill·decode 시 프로세스 메모리 | CPU |
| `ch07-alloc-breakdown-qwen3-8b-gpu` | measured | 표 레코드(S14). 같은 단계별 `memory_allocated`/`reserved` | **GPU** |
| `ch07-plan-vs-actual-qwen3-8b-gpu` | computed (측정 파생, 4.1절) | 표 레코드(S14). 위 측정과 계산값의 차이. `inputs` = `ch07-alloc-breakdown-qwen3-8b-gpu`, `ch07-plan-qwen3-8b-24gib-model` | **GPU** |

## series 01 문서 ch11 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch11-distribution-test-cpu` | measured | 표 레코드(S14). 카이제곱 통계량과 p값 | CPU |
| `ch11-acceptance-smollm2-360m-135m-cpu` | measured | 표 레코드(S14). γ·온도별 수용률 | CPU |
| `ch11-tokens-per-verify-smollm2-360m-135m-cpu` | measured | 표 레코드(S14). 검증당 토큰 수 | CPU |
| `ch11-expected-tokens-model` | computed | 표 레코드(S14). 측정 수용률을 넣은 기대값 | 계산 |
| `ch11-speedup-smollm2-360m-135m-cpu` | measured | 표 레코드(S14). tokens/s 비 | CPU |
| `ch11-speedup-vs-batch-qwen3-8b-gpu` | measured | 표 레코드(S14). 배치별 속도 향상 | **GPU** |

## series 01 문서 ch12 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch12-flags-equivalence-smollm2-135m-cpu` | measured | 표 레코드(S14). 플래그 조합별 행. 열: `combo`(x), `match`(조합과 기준 판의 greedy 토큰열 일치 0/1), `tokens`(비교한 토큰 수), `prefix_hit_tokens`, `prefill_chunks`, `effective`(의존 관계 적용 구성). 그림은 `y="match"`로 그린다(기본 규칙대로면 `match`가 빠진다) | CPU |
| `ch12-stage-time-smollm2-135m-cpu` | measured | 표 레코드(S14). 요청 하나의 단계별 시간과 비율. 배치 크기 고정. 기능 조합별 행이고, 첫 행은 기준 판(모든 최적화를 끈 판)이다. 단계 열은 `prefill`, `decode`, `sched`(스케줄링 오버헤드, 블록 저장소와 블록 할당 시간), `other`(전체 지연에서 앞 세 단계를 뺀 나머지: 토큰 선택·콜백·입출력; 토큰화는 측정 시작 전에 끝나므로 제외)다. 네 열의 합이 전체 지연이다. 비율 \(f_i\)는 기준 판 행에서 계산한다 | CPU |
| `ch12-amdahl-smollm2-135m-cpu` | computed (측정 파생, 4.1절) | 표 레코드(S14). 기능 조합별 행. 열: `combo`(x), `predicted_speedup`, `measured_latency_ratio`, `limit_speedup`. 단위는 모두 배이고, 세 열 모두 1보다 크면 빨라진 것이다. 열 정의는 아래 목록에 있다. `inputs` = `ch12-stage-time-smollm2-135m-cpu` | CPU |
| `ch12-interaction-smollm2-135m-sharedprefix-cpu` | computed (측정 파생, 4.1절) | 표 레코드(S14). paged·prefix·without_prefix·chunked 네 조건의 회차별 상호작용을 TTFT와 TPOT에 계산한다. 열: `metric`, `median`, `min`, `max`, `sign_changed`. `inputs` = `ch12-ablation-smollm2-135m-sharedprefix-cpu` | CPU |

## series 01 문서 ch15 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch15-rope-wavelength-smollm2-135m-model` | computed | 표 레코드(S14). 차원별 RoPE 파장. 열 `dimension`, `wavelength`(token) | 계산 |
| `ch15-passkey-smollm2-135m-cpu` | measured | 표 레코드(S14). 길이와 위치 스케일별 합성 passkey 정답률. 열 `length`, `rope_scaling`, `policy`, `accuracy`, `correct`, `total` | CPU |
| `ch15-ppl-vs-length-smollm2-135m-cpu` | measured | 표 레코드(S14). 정책별 길이별 합성 텍스트 퍼플렉서티. 열 `length`, `policy`, `ppl` | CPU |
| `ch15-kv-bytes-policy-smollm2-135m-cpu` | measured | 표 레코드(S14). 정책별 KV 바이트와 남은 블록 수. 열 `policy`, `seq_len`, `remaining_tokens`, `remaining_blocks`, `nbytes`(B) | CPU |
| `ch15-passkey-policy-smollm2-135m-cpu` | measured | 표 레코드(S14). 정책별 합성 passkey 정답률. 열 `length`, `rope_scaling`, `policy`, `accuracy`, `correct`, `total` | CPU |

## 메모가 kind를 주지 않는 id

아래 세 id는 설계 메모 3.6·4.6·5.4절에 「책 확장안 신규」로 적혀 있지만 어떤
레코드 표에도 없으므로 메모가 kind를 주지 않는다. 대조 시험은 kind를 건너뛰고
이 목록에 적힌 id가 표에 있는 것만 확인한다.

| id | 메모 위치 |
|---|---|
| `ch01-sampling-dist-test-cpu` | 설계 메모 3.6절 |
| `ch02-gqa-equivalence-cpu` | 설계 메모 4.6절 |
| `ch03-warmup-effect-cpu` | 설계 메모 5.4절 |

## series 01 문서 ch13 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch13-weight-bytes-smollm2-135m-model` | computed | **(신규)** 표 레코드(S14). dtype별 가중치 바이트. 열 `dtype`, `bytes` | 계산 |
| `ch13-ppl-smollm2-135m-cpu` | measured | **(신규)** 표 레코드(S14). 가중치 방식별 퍼플렉서티. 열 `weights`, `kv_dtype`, `ppl`, `n_tokens` | CPU |
| `ch13-greedy-agree-int8-smollm2-135m-cpu` | measured | **(신규)** 스칼라. int8과 기준 판의 greedy 토큰 일치율 | CPU |
| `ch13-decode-step-smollm2-135m-cpu` | measured | **(신규)** 표 레코드(S14). dtype별 단계 지연과 반복 수. 열 `position`, `mode`, `n`, `median`, `trial_min`, `trial_max` | CPU |
| `ch13-kv-bytes-int8-smollm2-135m-model` | computed | **(신규)** 표 레코드(S14). K·V dtype별 캐시 바이트. 열 `seq`, `k_code_bytes`, `k_scale_bytes`, `k_residual_bytes`, `v_code_bytes`, `v_scale_bytes`, `bytes`, `bf16_bytes`, `per_element_bytes` | 계산 |
| `ch13-kv-int8-logits-maxabs-smollm2-135m-cpu` | measured | **(신규)** 스칼라. KV int8과 기준 판의 로짓 최대 절대 오차 | CPU |
| `ch13-ppl-kv-int8-smollm2-135m-cpu` | measured | **(신규)** 표 레코드(S14). KV 방식별 퍼플렉서티. 열 `weights`, `kv_dtype`, `ppl`, `n_tokens`, `k_quantized_tokens` | CPU |
| `ch13-plan-kv-int8-qwen3-8b-24gib-model` | computed | **(신규)** 표 레코드(S14). 24 GiB 예산 preset의 문맥·동시 요청 수. 활성값·오버헤드는 가정값이며 실제 GPU 측정이 아니다. 열 `kv_dtype`, `weights_dtype`, `budget_gib`, `util`, `weight_bytes`, `activation_assumed`, `overhead_assumed`, `available_bytes`, `per_token_bytes`, `max_context`, `kv_bytes_at_max_context`, `bf16_bytes_at_max_context`, `per_element_bytes_at_max_context`, `max_concurrent_requests` | 계산 |

## series 01 문서 ch14 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch14-regex-valid-rate-smollm2-135m-cpu` | measured | 표 레코드(S14). 정규식 제약 유무별 형식 일치율 | CPU |
| `ch14-index-build-time-smollm2-135m-cpu` | measured | 표 레코드(S14). 패턴별 어휘 색인 구축 시간 | CPU |
| `ch14-json-valid-rate-smollm2-135m-cpu` | measured | 표 레코드(S14). 스키마 요청별 JSON 형식 일치율. 변환 규칙 확인 후 측정 | CPU |
| `ch14-tpot-overhead-smollm2-135m-cpu` | measured | 표 레코드(S14). 제약 유무별 TPOT | CPU |

## series 01 문서 ch09 레코드 표

| 레코드 id | kind | 무엇을 어떻게 | 환경 |
|---|---|---|---|
| `ch09-waste-contig-vs-paged-model` | computed | 표 레코드(S14). 길이 분포별 낭비 기댓값. 연속 할당은 reserved와 internal을 나눠 내고, 블록 할당은 블록 내부 빈칸을 낸다 | 계산 |
| `ch09-max-concurrency-smollm2-135m-cpu` | measured | 표 레코드(S14). 같은 예산에서 최대 동시 요청 수 | CPU |
| `ch09-waste-vs-blocksize-cpu` | measured | 표 레코드(S14). 할당기 통계로 본 낭비율(분류별) | CPU |
| `ch09-step-latency-vs-blocksize-smollm2-135m-cpu` | measured | 표 레코드(S14). 블록 크기별 단계 지연 | CPU |
| `ch09-cow-blocks-cpu` | computed | 표 레코드(S14). 샘플 수별 사용 블록 수 | 계산 |
| `ch09-serving-paged-qwen3-8b-gpu` | measured | 표 레코드(S14). ch08 실험에 paged 추가 | **GPU** |
| `ch09-sim-example-illustrative` | illustrative | 표 레코드(S14). 시뮬레이터 기본 시나리오 | 계산 |
