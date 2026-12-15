# lab-tol 보고서 (F73)

- 브랜치: lab-tol (기준 bfafff3에서 시작)
- 티켓: F73 (사내 개발 저장소의 티켓 문서, 이 저장소 밖)
- 목표: CI 실패 시험 `tests/test_ch04_kv_equivalence.py::test_cached_logits_match_nocache_fp32`의
  허용 오차 상수(CACHE_LOGIT_TOL)가 「한 번 잰 값 그대로」라 러너마다 갈린다. 원인을 확정하고,
  같은 방식으로 정한 상수를 전수 조사하고, 규칙을 정해 적용하고, 뮤턴트로 상한이 진짜 결함을
  잡는지 확인한다.
- 범위 준수: `mie/` 동작은 바꾸지 않았다. 시험 상수·주석·보고서만 바꿨다.

## 1. 원인 확정: 스레드·백엔드별 최대 오차 분포

측정 방법: 컨테이너 mie:lab-tol(docker build -t mie:lab-tol -f Dockerfile ., 로그
$HOME/tmp/kb-F73-scan/build.log), torch 2.15.0+cpu, SmolLM2-135M fp32, FIXED_PROMPT(10토큰),
N_TOKENS=64. 시험과 같은 흐름: prealloc greedy 생성 → 토큰열 고정 → teacher_forced_logits
none vs prealloc → 위치별 로짓 최대 절대 오차. 설정당 3회 반복. 스크립트:
$HOME/tmp/kb-F73-scan/scan.py, scan64.py(threads=64 보충), 로그 scan.log, scan64.log.
수정 1(F73-fix1)에서 결정 2의 스레드 32를 넣어 threads 1·2·4·32로 다시 잰다(scan3.py,
$HOME/tmp/kb-F73-fix1-work/, 로그 scan3.log). threads 1·2·4는 위 옛 측정과 같은 값이
나왔고, 표는 재스캔 값으로 고쳤다. 스레드 64 행은 참고(과부하)로 남긴다.

| threads | 백엔드 | max_abs (반복 3회 모두 동일) | max \|logit\| |
|---|---|---|---|
| 1 | default | 5.245208740234375e-05 | 37.33180236816406 |
| 1 | mkldnn-off | 5.245208740234375e-05 | 37.33180236816406 |
| 2 | default | 5.4836273193359375e-05 | 37.331783294677734 |
| 2 | mkldnn-off | 5.4836273193359375e-05 | 37.331783294677734 |
| 4 | default | 5.4836273193359375e-05 | 37.33180618286133 |
| 4 | mkldnn-off | 5.4836273193359375e-05 | 37.33180618286133 |
| 32(torch 기본 = 장비 전체, 결정 2) | default | 6.389617919921875e-05 | 37.33180618286133 |
| 32(torch 기본 = 장비 전체, 결정 2) | mkldnn-off | 6.389617919921875e-05 | 37.33180618286133 |
| 64(참고, 과부하) | default | 4.8160552978515625e-05 | - |
| 64(참고, 과부하) | mkldnn-off | 4.8160552978515625e-05 | - |

- 로짓 크기 max |logit|는 스레드 설정별로 조금 다르다: threads=1 37.33180236816406,
  threads=2 37.331783294677734, threads=4·32 37.33180618286133. (a)은 이 중 최대값으로
  계산하므로 LOGIT_SCALE = 37.33180618286133으로 바뀌지 않는다. (옛 표는 「전 설정에서
  동일」이라고 적었는데, threads=4 한 설정의 값만 보고 쓴 서술이라 수정 1에서 고친다.)
- 같은 설정 안에서 실행마다 값이 달랐는지: 아니오. 재스캔도 8개 설정(4 스레드 ×
  mkldnn 켜짐·꺼짐) × 3회 모두 설정별로 고정된 한 값이었다(결정론적). 「같은 설정에서
  실행마다 크게 다름」인 멈춤 조건에 해당하지 않는다.
- GitHub Actions run 49499874653의 실패 값 5.626678466796875e-05는 로컬 분포
  [5.245208740234375e-05(threads=1), 6.389617919921875e-05(threads=32)] 안에 든다
  (로컬 최악의 0.88배). 옛 서술은 「로컬 분포 [4.816e-5, 5.484e-5] 밖에 있으나 같은
  자릿수(로컬 최댓값의 1.026배)」였는데, 이는 threads=32를 재지 않은 표 기준의 말이었고
  스레드 32 재스캔 뒤엔 거짓이 되어 수정 1에서 고친다. PL 가설(행렬곱 축소 순서가 다른
  러너에서 한 번의 실측보다 약간 큰 오차가 남)은 유효하다: 실패 당시의 상수는 스레드 4
  첫 실측 5.4836e-05였고, 그 러너는 5.6267e-5를 잤다. CI를 다시 돌려 확인하지는
  않았다(티켓 금지). 로컬에서 재현되지는 않았다.
- threads=64는 32개 물리 코어에 64스레드를 올려붙이는 과부하이므로 OpenMP spin 대기로
  반당 100초를 넘는 느린 속도가 나왔다. 처음 띄운 컨테이너는 20분 넘게 한 반도 못 끝내
  컨테이너 이름(kb-F73-scan-1)으로 stop하고, OMP_WAIT_POLICY=passive로 다시 띄웠다
  (scan64.py). 대기 정책은 스레드 분할을 바꾸지 않으므로 부동소수 결과에 영향이 없다.
  threads=1·2·4는 첫 컨테이너(scan.log)에서, threads=64는 scan64.log에서 뒀다.
  결정 2가 「장비 전체」를 torch 기본(32)으로 정하면서 64 행은 참고값으로만 둔다.

## 2. 「첫 실측 값」 방식으로 정한 허용 오차 전수 조사 (결정 Q6 방식)

grep 명령: `grep -rn "Q6\|첫 실측" tests/ bench/ --include="*.py"` (2026-12-15, 505142b).

| 파일:줄 | 상수 | 값 | 대조 대상 |
|---|---|---|---|
| tests/test_ch04_kv_equivalence.py:28 | CACHE_LOGIT_TOL | 5.4836273193359375e-05 → F73에서 변경 | none vs prealloc (fp32) |
| tests/test_ch02_model_vs_hf.py:27-28 | HF_HIDDEN_TOL, HF_LOGITS_TOL | 0.0, 0.0 (비트 단위 일치) | 우리 엔진 vs HF eager (fp32) |
| tests/test_ch02_cli.py:68 | HF_ATTN_TOL | 1.175437e-07 | attn-dump vs HF 어텐션 확률 (fp32) |
| tests/test_ch04_qwen3_min.py:28,30 | QWEN3_TINY_LOGITS_TOL, QWEN3_TINY_HIDDEN_TOL | 0.0, 0.0 (비트 단위 일치) | 우리 엔진 vs HF (fp32, Qwen3 최소) |

- bf16: 시험 상수로 고정하지 않았다(메모 결정: bf16은 레코드로만 남긴다).
  bench/run_ch02_maxabs.py가 레코드용 명령이고, 첫 실측 레코드 값(hidden 최악 4.0,
  로짓 0.53125, greedy 1/16)은 docs/reviews/lab-ch02.md:45에 있다.
- 결정 Q4 계열(이 티켓의 「첫 실측」 방식과 다름, 목록에만 남김): 벡터 시험의
  {"abs":0,"rel":0}(tests/test_vectors.py:42-49, fp64 기준 구현 대조), vectors/
  attention_matrix.json의 1e-12(fp64 체인, tests/test_ch02_attention_matrix.py:31).
- 위험 평가: 같은 방식의 상수 중 0.0 세 쌍(HF_HIDDEN_TOL·HF_LOGITS_TOL·QWEN3_TINY_*)과
  1.175437e-07은 이번 CI 실패와 같은 구조의 위험(비트 단위 일치·한 번의 실측에 의존)을
  안고 있다. 이 티켓의 범위는 CACHE_LOGIT_TOL이므로 손대지 않았고 「질문」 1에 적었다.
- 참고(결정 Q6 방식은 아니지만 같은 부동소수 대조): tests/test_ch04_cache_impl.py:118의
  rtol=0, atol=0(cat과 prealloc 비트 단위 일치)도 러너에 따라 갈릴 수 있는 자리다.

## 3. 규칙과 새 상수

규칙(F73): fp32 허용 오차 = max((a) eps_fp32 × 로짓 크기 × 레이어 수,
(b) 2 × 스레드 설정별 실측 최댓값) 중 큰 쪽.

- (a) = 2^-23 × 37.33180618286133 × 30 = 1.3350894278119085e-04.
  근거: none/prealloc 차이는 같은 수의 행렬곱을 다른 축소 순서로 돌려 생기는 오차이고,
  레이어마다섭동은 eps × 출력 크기에 비한다. 실측 최악(5.4836e-5)은 12.3×eps×scale이고,
  30레이어 상한은 그 값의 약 2.4배다. CI 실패 값의 2.37배다.
- (b) = 2 × 5.4836273193359375e-05 = 1.0967254638671875e-04. 기계 간 변이를
  실측 분포의 2배 여유로 덮는 하한.
- 규칙 값 = max(a, b) = 1.3350894278119085e-04. 1번 표의 모든 값(최대 5.4836e-5)과
  CI 실패 값(5.6267e-5)이 모두 안에 든다.
  (수정 1 이전 기준. 수정 1에서 스레드 32를 재고 최악이 6.389617919921875e-05가
  되면서 (b) = 2 × 6.389617919921875e-05 = 1.277923583984375e-04로 바뀌었지만
  여전히 (a)보다 작아 규칙 값과 CACHE_LOGIT_TOL은 그대로다. 「수정 1」 절 참고.)
- 적용: tests/test_ch04_kv_equivalence.py에서 CACHE_LOGIT_TOL을 규칙 계산식으로
  바꾸고, 계산값이 1.3350894278119085e-04로 고정되는지 모듈 수준 단언을 넣었다.
  근거 상수(LOCAL_SCAN_WORST, CI_RUN_WORST, LOGIT_SCALE, N_LAYERS)는 리터럴로 박아
  두었다. 머리 주석과 이 보고서에 규칙·근거를 적었다.
- TDD: RED 커밋 e38454d(규칙 시험 추가, 옛 상수로 실패 확인:
  「허용 오차 5.4836273193359375e-05가 규칙 상한 0.00013350894278119085 미만」),
  GREEN 커밋 505142b(상수 변경, 파일 전체 8 passed).

## 4. 뮤턴트 확인: 새 상한이 진짜 결함을 잡는가

방법: 저장소 사본에 뮤턴트를 넣고 같은 측정 흐름(scan_mut.py, 스레드 4, 2회)으로
최대 오차를 잤다. 뮤턴트 파일은 $HOME/tmp/kb-F73-mut/(이미지 파일을 파일 단위 마운트로
교체, mie/ 저장 트리 자체는 건드리지 않음).

| 뮤턴트 | 변경 | max_abs | 새 상한(1.335e-4) 대비 |
|---|---|---|---|
| M1 마지막 위치 K를 0으로 | contiguous.py view()가 마지막 위치 K 하나를 0으로 클론해attention에 전달 | 4.170722484588623 (2회 동일) | 약 31,000배 |
| M2 RoPE 위치를 하나 밀기 | transformer.py 캐시 판에서 K의 RoPE 위치만 +1 | 26.17276954650879 (2회 동일) | 약 196,000배 |
| M3 캐시를 한 칸 late 쓰기 | contiguous.py prealloc 쓰기를 start+1로, 위치 0은 0으로 남김( generate.py의 teacher_forced 캐시 max_seq도 +1) | 49.00674819946289 (rep0), NaN (rep1) | 약 367,000배 |

세 뮤턴트 모두 새 상한보다 여러 자릿수(4~5자릿수) 크다. 상한을 2.4배 키워도 진짜
결함은 여전히 잡힌다.

설계 과정에서 고친 것: 처음에는 캐시 판 전체의 RoPE 위치를 +1 밀는 뮤턴트를 만들었는데,
RoPE가 상대 위치에만 의존하므로 Q·K를 같이 미는 것은 수학적 no-op이라 오차가 그대로
5.44e-5로 나왔다. K의 위치만 미는 방식으로 고쳐 26.2이 됐다. M3 첫 구현은 _len에 패딩
한 칸을 매 스텝 더해 위치가 계속 어긋나 캐시 초과 오류가 났고, 논리 토큰 수를 따로
세는 방식으로 고쳤다.

## 5. 컨테이너 시험

방법: 이미지를 현재 커밋(505142b)에서 다시 빌드(`docker build -t mie:lab-tol -f Dockerfile .`,
로그 $HOME/tmp/kb-F73-run/rebuild.log)하고, README 방식으로 컨테이너 안에서 돌렸다.
전체 시험을 스레드 1과 장비 전체(64)로 각각 돌리기 위해 pytest 플러그인
($HOME/tmp/kb-F73-run/kbthread.py, 저장소에 포함하지 않음)로 torch.set_num_threads 호출의
대상을 맞췄다. 시험 파일의 engine 픽스처는 스레드 4를 강제하지만, 플러그인이 그 호출까지
1 또는 64로 맞춘다.

첫 시도(저장소 워크트리를 /lab으로 마운트하고 -w /lab)에서는 환경에 묶인 시험 3건이
실패했다: test_safe_directory_lists_exact_paths_only(워크트리 gitdir이 컨테이너 안에서
잡히지 않음), test_uv_run_works_for_other_uid·test_pytest_cache_is_writable_for_other_uid
(마운트된 /lab에서 uv가 새 .venv를 만들어 mie를 못 찾음, .venv는 mv로 치움).
이 3건은 스레드·F73과 무관한 실행 방식 부산물이라, README 방식(이미지 안 /app, 마운트 없음)으로
다시 돌렸다. 로그 $HOME/tmp/kb-F73-run/pytest-final.log.

| 실행 | 스레드 | 결과 | exit |
|---|---|---|---|
| RUN A | 1 (플러그인) | 1 failed, 596 passed, 2 deselected (140.16s) | 1 |
| RUN B | 64 = 장비 전체 (플러그인, spin 대기) | 14분 넘게 한 지점도 진행되지 않아 컨테이너 이름(kb-F73-pytest-t64)으로 stop | 137(강제 종료) |
| RUN B2 | 64 = 장비 전체 (플러그인, OMP_WAIT_POLICY=passive) | 597 passed, 2 deselected (630.93s) | 0 |
| CHECK | - | sim/make_vectors.py --check | 0 (출력 없음) |

- 64스레드는 32개 논리 코어에서 OpenMP spin 대기로 과부하가 생겨 전체 시험이 사실상
  멈춘 수준이었다. 스캔 때와 같은 이유로 passive로 다시 돌렸다(B2). 대기 정책은 스레드
  분할을 바꾸지 않으므로 부동소수 결과에 영향이 없다. 로그 pytest-final.log(RUN A, B),
  pytest-t64b.log(B2).

- RUN A의 실패 1건: tests/test_ch02_cli.py::test_cli_attn_dump_matches_hf_attentions.
  layer 0 head 0 max_abs=1.665770787973031e-07 > HF_ATTN_TOL=1.175437e-07.
  이 상수 역시 결정 Q6 「첫 실측 값 그대로」(스레드 4에서 첫 실측)라 스레드 1에서 갈린다.
  F73 범위(CACHE_LOGIT_TOL) 밖이라 고치지 않고 「질문」 1에 적었다. F73이 건드린
  CACHE_LOGIT_TOL을 쓰는 시험은 스레드 1에서 모두 통과했다.
- make_vectors --check: 이미지의 /app 소스로 exit 0(출력 없음), 워크트리 마운트 실행으로도
  exit 0을 각각 확인했다.

## 저자 절

- 작업: 메인 에이전트(이 저장소의 lab-tol worktree). RED→GREEN 커밋만 올렸다.
- 커밋: e38454d(RED), 505142b(GREEN), 보고서 커밋(이 파일).
- 시험 출력 줄:
  - RED 확인: 「AssertionError: 허용 오차 5.4836273193359375e-05가 규칙 상한 0.00013350894278119085 미만」, 1 failed
  - GREEN(파일 전체): 「8 passed in 17.84s」
  - RUN A(스레드 1): 「1 failed, 596 passed, 2 deselected in 140.16s (0:02:20)」, exit 1
  - RUN B2(스레드 64): 「597 passed, 2 deselected in 630.93s (0:10:30)」, exit 0
  - CHECK: exit 0, 출력 없음
- 넘길 것:
  1. RUN A에서 실패한 test_cli_attn_dump_matches_hf_attentions는 F73 범위 밖이다.
     질문 1로 넘긴다.
  2. 첫 시도(워크트리 /lab 마운트)에서 실패한 환경 의존 시험 3건(test_safe_directory...,
     test_uv_run_works_for_other_uid, test_pytest_cache_is_writable_for_other_uid)은
     실행 방식 부산물이고 README 방식(/app)에서는 통과한다. 저장소 결함이 아니다.
  3. .venv 부산물은 $HOME/tmp/kb-removed/lab-tol-venv-*로 mv했다.
- 질문:
  1. 결정 Q6 「첫 실측 그대로」 방식으로 정한 다른 상수들도 같은 구조의 위험을 안고 있다.
     실측: HF_ATTN_TOL=1.175437e-07은 스레드 1에서 1.665770787973031e-07로 실패했다
     (RUN A). HF_HIDDEN_TOL·HF_LOGITS_TOL·QWEN3_TINY_LOGITS_TOL·QWEN3_TINY_HIDDEN_TOL은
     0.0(비트 단위 일치), tests/test_ch04_cache_impl.py:118의 rtol=0·atol=0도 그렇다.
     F73 규칙을 이 상수들에도 적용할지(각각 새 실측·재승인 필요) 결정이 필요하다.
     이 티켓은 CACHE_LOGIT_TOL만 범위 삼았다.
  2. 「장비 전체」의 정의: 이 장비는 논리 코어 64, torch 기본 스레드 32(물리 코어 수)다.
     전체 시험을 64스레드로 돌리면 과부하로 매우 느리므로 passive 대기로 돌렸다.
     「장비 전체」를 torch 기본(32)으로 볼지 확인이 필요하다.

## 결정 반영 (2026-12-15, 2차)

결정 2건을 받았습니다. 이 결정은 위 「질문」 1(HF_ATTN_TOL 등 Q6 상수 확장 여부)과
2(「장비 전체」의 정의)에 대한 답이다.

1. HF_ATTN_TOL은 스레드 1에서 실제로 실패했으므로 F73 규칙을 적용한다. 스레드 1·2·4·32
   실측 분포를 표로 남기고, 상한을 바꾸고, 진짜 결함 뮤턴트 1~2개가 여전히 잡히는지
   확인한다. 0.0(비트 일치) 상수와 test_ch04_cache_impl.py:118은 같은 네 스레드 설정에서
   실측해 모두 0이면 그대로 두고 표만 이 보고서에 남긴다. 0이 아닌 값이 나오면 같은 규칙을
   적용한다.
2. 「장비 전체」는 torch 기본 스레드(32)로 본다. 끝에 컨테이너 pytest를 스레드 1과 32로
   각 1회 돌려 둘 다 실패 0이어야 한다.

### HF_ATTN_TOL 분포 스캔과 새 상한

측정: 시험 test_cli_attn_dump_matches_hf_attentions와 같은 흐름(cli.main의 attn-dump
확률 행렬 vs HF eager attentions, 쌍 (0,0)·(0,1)·(17,5), 프롬프트 동일), 설정당 2회.
컨테이너 mie:lab-tol, torch 2.15.0+cpu. 스크립트 $HOME/tmp/kb-F73-run/scan2/scan2.py,
로그 scan2.log.

| threads | max_abs (2회 모두 동일) |
|---|---|
| 1 | 1.665770787973031e-07 |
| 2 | 1.1754367534866361e-07 |
| 4 | 1.1754367534866361e-07 |
| 32 | 1.1754367534866361e-07 |

- threads=1의 값이 구 상수(1.175437e-07, 스레드 4 첫 실측)보다 크다. RUN A에서
  스레드 1로 실패한 메커니즘이 이 값이다.
- 새 상한(F73 규칙, CACHE_LOGIT_TOL과 같은 모양):
  - (a) eps_fp32 × 1.0(softmax 확률은 [0, 1] 상한) × 30레이어 = 3.5762786865234375e-06
  - (b) 2 × 1.665770787973031e-07 = 3.331541575946062e-07
  - HF_ATTN_TOL = max(a, b) = 3.5762786865234375e-06. 모듈 수준 assert로 계산값을 고정했다.
- TDD: 7e6e55e(RED, test_hf_attn_tol_follows_f73_rule이 구 값으로 실패:
  「HF_ATTN_TOL 1.175437e-07가 규칙 상한 3.5762786865234375e-06 미만」) →
  7446c94(GREEN, 규칙 기반 상수). 변경 후 test_ch02_cli.py는 스레드 1·4에서 모두
  6 passed.

### 뮤턴트 (스레드 1, 같은 대조 흐름)

| 뮤턴트 | 결함 | worst max_abs | 새 상한에 잡힘 |
|---|---|---|---|
| M-A | 인과 마스크 한 칸 밀기(sim/attention_matrix.py apply_causal_mask, k=1→2) | 0.9406730007985464 | 예(상한보다 약 26만 배 큼) |
| M-B | 스케일에 제곱근 빠뜨리기(같은 파일 scaled_dot_scores, /√dim→/dim) | 0.6493571943737076 | 예(상한보다 약 18만 배 큼) |

뮤턴트 파일을 /app/sim/attention_matrix.py로 마운트한 컨테이너에서 돌렸다.
스크립트 $HOME/tmp/kb-F73-run/mutants/mut_eval.py, 로그 ma.log·mb.log.

### 0.0(비트 일치) 상수 실측: 모두 0, 그대로 둔다

같은 네 스레드 설정 × 2회, 각 시험과 같은 고정 입력·같은 흐름(scan2.py 섹션 B·C·D,
scan2.log). 전부 0.0(비트 단위 일치)이었다. 결정대로 상수는 바꾸지 않고 이 표만 남긴다.

| 실측 | 대상 | t=1 | t=2 | t=4 | t=32 |
|---|---|---|---|---|---|
| B: hidden·logits | test_ch02_model_vs_hf.py의 HF_HIDDEN_TOL·HF_LOGITS_TOL(SmolLM2-135M, 8토큰 IDS) | 0.0 | 0.0 | 0.0 | 0.0 |
| C: logits·hidden | test_ch04_qwen3_min.py의 QWEN3_TINY_LOGITS_TOL·QWEN3_TINY_HIDDEN_TOL(seed 0 무작위 Qwen3) | 0.0 | 0.0 | 0.0 | 0.0 |
| D: cat vs prealloc | test_ch04_cache_impl.py:118의 rtol=0·atol=0(작은 무작위 모델 teacher forcing) | 0.0 | 0.0 | 0.0 | 0.0 |

이 세 쌍의 「0.0」은 같은 산술 경로가 같은 축소 순서로 돌아서 비트까지 일치하는
성질이다. 이 장비의 네 스레드 설정에서는 안정적으로 성립했다. 단, BLAS가 다른
머신에서는 축소 순서가 달라질 수 있다는 위험은 남아 있다(1절의 CI 실패가 그 예다).
「다음에 넘길 것」에 적었다.

### 결정 2: 최종 pytest (스레드 1·32)

최종 이미지는 7446c94 커밋 상태에서 다시 빌드했다(docker build -t mie:lab-tol .,
로그 build-final2.log). README 방식(이미지의 /app, 저장소 마운트 없이)으로
`uv run pytest -m "not gpu"`에 스레드 강제 플러그인(-p kbthread, KB_TEST_THREADS)을
붙여 각각 1회씩 돌렸다.

| runs | 결과 | 시간 | 로그 |
|---|---|---|---|
| threads=1 | 598 passed, 2 deselected, 실패 0 (exit 0) | 148.99s | pytest-final2-t1.log |
| threads=32(torch 기본) | 598 passed, 2 deselected, 실패 0 (exit 0) | 122.86s | pytest-final2-t32.log |

- 직전 시도(수정 전 이미지)는 두 스레드 모두에서
  test_public_docs.py::test_no_private_document_references 1건으로 실패했다
  (1 failed, 597 passed, 로그 pytest-final-t1.log·pytest-final-t32.log). 원인은 이
  보고서 4줄의 비공개 저장소 이름 참조다. 1차 최종 검증 이미지가 보고서 커밋
  (485bda2) 전에 빌드되어 이 결함을 못 잡았고, 2차 이미지가 잡았다. 줄을 일반 표현으로
  고친 뒤 다시 빌드해 위 표의 통과 결과를 냈다. 보고서 자체의 비공개 참조는
  test_public_docs로 따로 확인했다(197 passed).

## 속도 기록

- 시작: 2026-12-15 08:40 UTC 전후(티켓·병행 규칙 읽기)
- 끝: 2026-12-15 09:55 UTC(보고서 커밋 직전)
- 끊긴 턴 수: 0(백그라운드 작업은 1~2분 간격 로그 확인으로 이어 감)
- 오래 걸린 곳: threads=64 측정·전체 시험은 32개 논리 코어에 64스레드를 올려붙이는
  과부하이므로 spin 대기에서는 진행이 거의 없다. 두 차례 컨테이너를 이름으로 멈추고
  OMP_WAIT_POLICY=passive로 다시 돌렸다(부동소수 결과에 영향 없음).

### 2차(결정 반영)

- 시작: 2026-12-15 10:05 UTC 전후(결정 메시지 수신)
- 끝: 2026-12-15 11:00 UTC 전후(보고서 커밋 직전)
- 끊긴 턴 수: 0
- 재작업: 최종 pytest 첫 시도가 보고서의 비공개 저장소 참조로 실패해 줄을 고치고
  이미지 재빌드 후 다시 돌렸다(위 「결정 2」 절).

## merge 때 겹칠 파일

- tests/test_ch04_kv_equivalence.py (상수·주석·새 시험)
- tests/test_ch02_cli.py (HF_ATTN_TOL 규칙 상수·주석·새 시험, 2차)
- docs/reviews/lab-tol.md (신규)

## 독립 확인 r1

기준 커밋 2b069e7830ec87c68c5a3d3ab14b61e44288fd5b(작성자 트리, clean)를
$HOME/tmp/ 아래 새 사본에 옮기고 컨테이너 mie:lab-F73-check-1(이미지 안 /app,
저장소 마운트 없음, torch 2.15.0+cpu, 논리 코어 64)에서 확인했다. 작성자 트리는
이 절 추가 전까지 고치지 않았다.

### 범위와 메모 대조

- base bfafff3 대비 바뀐 파일은 tests/test_ch02_cli.py,
  tests/test_ch04_kv_equivalence.py, docs/reviews/lab-tol.md 3개뿐이다.
  mie/ 변경과 추적 밖 새 파일은 없다.
- 메모 6.3절의 시험 이름 7개(test_cached_logits_match_nocache_fp32,
  test_teacher_forced_positions, test_teacher_forcing_survives_divergence,
  test_cached_greedy_tokens_identical, test_cached_matches_hf_use_cache,
  test_attention_cached_mask_offset, test_cache_append_shapes)가 모두 있고
  단언 흐름도 메모와 일치한다. 시그니처·이름 차이는 없다.

### 컨테이너 전체 시험

| 실행 | 결과 |
|---|---|
| uv run pytest -m "not gpu", threads=1 | 598 passed, 2 deselected in 149.78s (exit 0) |
| uv run pytest -m "not gpu", threads=32 | 598 passed, 2 deselected in 110.25s (exit 0) |

`uv run python sim/make_vectors.py --check`는 exit 0이고 출력이 없었다.
이 절을 추가한 커밋에서 같은 조건으로 다시 돌린 전체 시험도 두 스레드 모두
598 passed, 2 deselected, 실패 0(exit 0)이었다.

### 독립 스캔: 캐시 로짓, HF 어텐션, 0.0 상수

캐시 스캔은 시험과 같은 흐름(FIXED_PROMPT, N_TOKENS=64)으로 스레드 1·2·4·32 ×
mkldnn 켜짐·꺼짐 × 반복 3회를 직접 돌렸다. 반복과 백엔드에 따라 값이 달라지지
않았다.

| threads | max_abs | max \|logit\| |
|---|---|---|
| 1 | 5.245208740234375e-05 | 37.33180236816406 |
| 2 | 5.4836273193359375e-05 | 37.331783294677734 |
| 4 | 5.4836273193359375e-05 | 37.33180618286133 |
| 32(torch 기본 = 장비 전체) | 6.389617919921875e-05 | 37.33180618286133 |

HF_ATTN_TOL 스캔(쌍 (0,0)·(0,1)·(17,5), 스레드 1·2·4·32 × 2회)은
스레드 1이 1.665770787973031e-07, 2·4·32가 1.1754367534866361e-07로 보고서와
같았고 각 쌍 값도 같았다. 0.0 상수 세 쌍(섹션 B·C·D)도 네 스레드 설정 × 2회에서
모두 0.0이었다. 보고서의 HF 표·0.0 표와 어긋나지 않는다.

### 뮤턴트

새 사본 옆에서 시험 파일과 함께 뮤턴트 파일을 바꿔 컨테이너에서 직접 돌렸다.
지정된 네 결함과 추가 결함이 모두 새 상한에서 잡혔다.

| 뮤턴트 | 바꾼 곳·결함 | 결과 |
|---|---|---|
| m1 | mie/kv/contiguous.py, append 뒤 마지막 위치 K 하나를 0 | test_cached_logits_match_nocache_fp32 FAIL, max_abs 46.23894500732422 > 1.3350894278119085e-04 |
| m2 | mie/model/transformer.py, 캐시 판 RoPE 위치 +1 | 같은 시험 FAIL, max_abs 26.17276954650879 |
| m3 | mie/kv/contiguous.py, 캐시 쓰기를 한 칸 늦게 | 같은 시험 FAIL, max_abs 11.755071640014648 |
| m4 | sim/attention_matrix.py apply_causal_mask, 인과 마스크 한 칸 밀기 | test_causal_mask_zeroes_future FAIL; test_cli_attn_dump_matches_hf_attentions FAIL, max_abs 0.40359915879997194 > 3.5762786865234375e-06 |
| m5 | mie/model/attention.py, 캐시 마스크 경계 >를 >=로 | test_attention_cached_mask_offset FAIL(불일치·nan) |
| m6 | sim/attention_matrix.py scaled_dot_scores, 제곱근 제거 | test_scale_uses_head_dim FAIL, 1.5718540794861433 > 1e-12; HF 어텐션 시험 FAIL, max_abs 0.16963504926291068 |
| m7 | mie/model/layers.py apply_rope, 부호 뒤집기 | test_rope_matches_hf FAIL |
| m9a | tests/test_ch04_kv_equivalence.py, CACHE_LOGIT_TOL 계수만 ×1000 | 모듈 수집 단계 단언 FAIL: 0.054836273193359375 == 0.00013350894278119085, exit 4 |
| m10a | tests/test_ch02_cli.py, HF_ATTN_TOL 계수만 ×1000 | 모듈 수집 단계 단언 FAIL: 0.0001665770787973031 == 3.5762786865234375e-06, exit 4 |
| m9b | 위 m9a에 더해 모듈 수준 고정 단언까지 5.4836273193359375e-02로 고침 | test_cache_logit_tol_follows_f73_rule 1 passed(아래 지적 3) |

### 지적

1. (중간) 캐시 분포에서 결정 2가 「장비 전체」로 정한 스레드 32가 빠져 있고,
   근거 상수 LOCAL_SCAN_WORST가 실제 최악값이 아니다. 보고서 1절 표(27~28줄)는
   여전히 64를 장비 전체로 표시하며 1·2·4·64만 재고, 시험 파일 머리 주석과
   LOCAL_SCAN_WORST=5.4836273193359375e-05도 같은 분포를 전제로 한다.
   독립 스캔의 스레드 32 최댓값은 6.389617919921875e-05로 LOCAL_SCAN_WORST보다
   크다. 규칙 (b)는 2 × 6.389617919921875e-05 = 1.277923583984375e-04가 되어야
   하고, (a)=1.3350894278119085e-04가 더 커서 CACHE_LOGIT_TOL 값 자체와 모듈
   단언은 그대로 통과한다. 그러나 결정 2의 정의와 어긋난 표·상수·주석을 그대로
   두면 「분포 전체를 덮는 상수」라는 시험의 근거가 실제 최악값을 덮지 못한다.
   캐시 스캔을 1·2·4·32로 다시 재고 표·LOCAL_SCAN_WORST·규칙 시험의 분포 서술을
   고쳐야 한다.
2. (낮음) 보고서 1절의 두 서술이 스레드 32 스캔과 맞지 않는다. 「CI 실패 값
   5.626678466796875e-05는 로컬 분포 밖」은 t=32 최댓값 6.389617919921875e-05와
   t=1 최솟값 5.245208740234375e-05 사이에 들어오므로 거짓이다. 「로짓 크기는 전
   설정에서 동일」도 위 표처럼 설정별로 다르다(1·2·4·32의 max |logit|가
   37.33180236816406, 37.331783294677734, 37.33180618286133, 37.33180618286133).
   (a)는 가장 큰 값으로 계산해 현재 상수와 같다.
3. (낮음) 지시서의 상한 부풀리기 뮤턴트는 계수만 바꾸면 모듈 수집 단언이 잡지만
   (m9a·m10a), 모듈 고정 단언까지 함께 바꾼 m9b에서는 규칙 시험
   test_cache_logit_tol_follows_f73_rule이 「1 passed」로 살아남았다. 이 시험은
   CACHE_LOGIT_TOL >= max(a,b)와 근거 상수 <= 상한만 보므로 상한을 키우는 쪽은
   통과한다. HF 쪽 test_hf_attn_tol_follows_f73_rule도 같은 모양이다. 규칙 시험이
   양쪽 방향을 막으려면 CACHE_LOGIT_TOL == max(a,b)(HF도 같음) 단언이 필요하다.
## 수정 1 (F73-fix1, 2026-12-15)

독립 확인 r1의 지적 1~3을 고쳤다. `mie/` 동작은 바꾸지 않았다(이미지 빌드 지점
7446c94 이후 `mie/`·`sim/` 무변경을 git diff로 확인).

### 1. 캐시 분포 재스캔(threads 1·2·4·32)

결정 2가 「장비 전체」를 torch 기본 스레드(32)로 정했는데, 원래 1절 표는 1·2·4·64만
재고 LOCAL_SCAN_WORST=5.4836273193359375e-05를 그 분포 전제로 두었다. 스레드
1·2·4·32로 다시 잰다.

측정: 시험과 같은 흐름(FIXED_PROMPT 10토큰, N_TOKENS=64, prealloc greedy 생성 →
teacher_forced_logits none vs prealloc → 위치별 로짓 최대 절대 오차), 스레드
1·2·4·32 × mkldnn 켜짐·꺼짐 × 3회 반복. 컨테이너 mie:lab-tol, torch 2.15.0+cpu.
스크립트 $HOME/tmp/kb-F73-fix1-work/scan3.py, 로그 scan3.log.

| threads | max_abs (3회 모두 동일, mkldnn 켜짐·꺼짐도 동일) | max \|logit\| |
|---|---|---|
| 1 | 5.245208740234375e-05 | 37.33180236816406 |
| 2 | 5.4836273193359375e-05 | 37.331783294677734 |
| 4 | 5.4836273193359375e-05 | 37.33180618286133 |
| 32(torch 기본 = 장비 전체) | 6.389617919921875e-05 | 37.33180618286133 |

- threads=32 최악값은 독립 확인 r1의 독립 스캔(6.389617919921875e-05)과 정확히
  일치했다. threads 1·2·4도 원래 1절 표 값과 같아서, 둘이 달라서 둘 다 적고
  원인을 적어야 하는 경우는 없었다.
- 반영: LOCAL_SCAN_WORST를 6.389617919921875e-05로 바꾸고
  tests/test_ch04_kv_equivalence.py 머리 주석과 이 보고서 1절 표·서술을 새
  분포에 맞게 고쳤다(커밋 f3f1bfe). 스레드 64 행은 「참고(과부하)」로 남긴다.
- 규칙 값: (b) = 2 × 6.389617919921875e-05 = 1.277923583984375e-04가 여전히
  (a) = 1.3350894278119085e-04보다 작아서 max(a, b)는 불변이다. CACHE_LOGIT_TOL과
  모듈 수준 고정 단언은 1.3350894278119085e-04 그대로다. LOGIT_SCALE =
  37.33180618286133은 이미 스레드 설정별 max |logit|의 최대값(threads=4·32)이라
  (a)을 최대값으로 계산해도 같은 값이다.

### 2. 규칙 시험 양방향 단언(상한 부풀리기 뮤턴트: 살아남음 → 죽음)

지적 3: 계수만 바꾸고 모듈 수준 고정 단언까지 함께 고친 상한 부풀리기 뮤턴트
(m9b)가 「CACHE_LOGIT_TOL >= max(a, b)」 단언만으로는 살았다.
test_cache_logit_tol_follows_f73_rule에 `CACHE_LOGIT_TOL == max(bound_a, bound_b)`
단언을 더하고, test_hf_attn_tol_follows_f73_rule에도 같은 모양의 단언을 더했다.

뮤턴트는 $HOME/tmp/kb-F73-fix1-mut/clone 사본에서 r1의 m9b와 동일하게 재현했다
(`max(EPS_F32 * LOGIT_SCALE * N_LAYERS, 1000 * LOCAL_SCAN_WORST)` + 모듈 고정
단언 5.4836273193359375e-02), HF 쪽에는 대응 뮤턴트(`1000 * ATT_LOCAL_SCAN_WORST`
+ 모듈 고정 단언 1.665770787973031e-04)를 넣었다. 컨테이너 mie:lab-tol에서 규칙
시험 두 개만 돌렸다(모델이 필요 없는 모듈 수준 시험이라 빠르다).

| 조건 | 구 시험(>= 단언만) | 새 시험(== 단언 포함) |
|---|---|---|
| 뮤턴트 | 2 passed — 살아남음(m9b-old-survival.log) | 2 failed — 죽음(m9b-new-death.log) |
| 깨끗한 트리 | 2 passed(r1 전체 시험에 포함돼 통과 기록) | 2 passed(newrule-clean.log) |

실패 문구(새 시험 + 뮤턴트): 「허용 오차 0.054836273193359375가 규칙 값
max(a, b) 0.00013350894278119085과 다름 — 상한을 키우거나 줄이는 방향 모두
금지」, HF 쪽은 「HF_ATTN_TOL 0.0001665770787973031가 규칙 값 max(a, b)
3.5762786865234375e-06과 다름 — …」. 로그는 모두 $HOME/tmp/kb-F73-fix1-work/.

커밋: 06201d1(시험에 == 단언 추가, 뮤턴트에서 죽음 확인), f3f1bfe
(LOCAL_SCAN_WORST·주석·1절 표 갱신).

### 3. 컨테이너 시험(스레드 1·32 각 1회)

이미지를 f3f1bfe 커밋에서 다시 빌드했다(docker build -t mie:lab-tol -f Dockerfile .,
로그 build.log). README 방식(이미지 안 /app, 저장소 마운트 없음)으로
`uv run pytest -m "not gpu"`를 스레드 강제 플러그인(-p kbthread, KB_TEST_THREADS)과
함께 각각 1회 돌렸다. 플러그인은 r1 때까지 쓴 것과 같은
$HOME/tmp/kb-F73-run/kbthread.py를 $HOME/tmp/kb-F73-fix1-work/plugins/에 복사해
마운트했다.

| 실행 | 스레드 | 결과 | exit | 로그 |
|---|---|---|---|---|
| RUN 1 | 1 | 598 passed, 2 deselected, 실패 0 (152.35s) | 0 | pytest-fix1-t1b.log |
| RUN 2 | 32(torch 기본) | 598 passed, 2 deselected, 실패 0 (134.26s) | 0 | pytest-fix1-t32.log |
| CHECK | - | sim/make_vectors.py --check, 출력 없음 | 0 | check.log |

- RUN 1은 먼저 한 번 돌렸는데(pytest-fix1-t1.log, 「598 passed, 2 deselected in
  152.21s」) 셸이 종료 코드를 못 받아 exit 코드를 남기도록 다시 돌렸다. 두 실행의
  통과 수는 같다.
- `uv run python sim/make_vectors.py --check`는 exit 0이고 출력이 없었다.

### 저자 절 (수정 1)

- 작업: 메인 에이전트(lab-tol worktree). 커밋 06201d1(시험), f3f1bfe(상수·주석),
  문서 커밋(이 절). RED→GREEN 순서: 구 시험+뮤턴트가 사는 것을 기록한 뒤 == 단언을
  넣고 뮤턴트에서 죽는 것을 확인했다.
- 시험 출력 줄:
  - 구 시험 + 뮤턴트(살아남음 기록): 「2 passed in 1.72s」
  - 새 시험 + 뮤턴트(죽음): 「2 failed in 1.75s」, AssertionError 문구는 위 2절
  - 새 시험 + 깨끗한 트리: 「2 passed in 1.67s」, 상수 갱신 후 규칙 시험만 「1 passed in 1.50s」
  - RUN 1(스레드 1): 「598 passed, 2 deselected in 152.35s (0:02:32)」, exit 0
  - RUN 2(스레드 32): 「598 passed, 2 deselected in 134.26s (0:02:14)」, exit 0
  - CHECK: exit 0, 출력 없음
- 넘길 것:
  1. HF_ATTN_TOL 쪽 규칙 시험에도 같은 == 단언을 넣었다. HF 분포는 2차에서 이미
     스레드 1·2·4·32로 재서 ATT_LOCAL_SCAN_WORST가 실제 최악(threads=1)이라
     재스캔이 필요 없었다.
  2. 1절 표의 스레드 64 행은 「참고(과부하)」로 남겼다. 완전히 지울지 여부도
      필요하면 결정할 사항이다.
- 질문: 없음.

### 속도 기록 (수정 1)

- 시작: 2026-12-15 10:47 UTC 전후(티켓·병행 규칙 읽기)
- 끝: 2026-12-15 11:10 UTC 전후(문서 커밋 직전)
- 끊긴 턴 수: 0(백그라운드 스캔·컨테이너 시험은 1~2분 간격 로그 직접 확인으로 이어 감)
- 오래 걸린 곳: 스캔 24측정(스레드 1이 행당 약 17초)과 컨테이너 pytest 세 실행
  (각 2분 남짓).

## 독립 확인 r2

기준 커밋 d8163c5d5d5559c020a1eb158662cd5b36c22690(작성자 트리, clean)을
$HOME/tmp/ 아래 새 사본에 옮기고 컨테이너 mie:lab-tol-check2(이미지 안 /app,
저장소 마운트 없음, torch 2.15.0+cpu, 논리 코어 64)에서 확인했다. 작성자 트리는
이 절 추가 전까지 고치지 않았다.

### 범위와 동작 대조

- base bfafff3 대비 바뀐 파일은 tests/test_ch02_cli.py,
  tests/test_ch04_kv_equivalence.py, docs/reviews/lab-tol.md 3개뿐이다.
  mie/·sim/ 변경 줄 수는 0이고 추적 밖 새 파일은 없다.
- 메모 6.3절의 시험 이름 7개(test_cached_logits_match_nocache_fp32,
  test_teacher_forced_positions, test_teacher_forcing_survives_divergence,
  test_cached_greedy_tokens_identical, test_cached_matches_hf_use_cache,
  test_attention_cached_mask_offset, test_cache_append_shapes)와 4.3절 시험
  이름이 모두 있고 단언 흐름도 메모와 일치한다.
- 수정 1 지적 1~3은 모두 해결됐다고 실측으로 확인했다.
  1. (중간) 1절 표가 스레드 1·2·4·32 × mkldnn 켜짐·꺼짐으로 다시 잰 값과 일치하고,
     LOCAL_SCAN_WORST=6.389617919921875e-05, 시험 파일 머리 주석의 분포·계산
     (14.4×eps×scale, 30레이어 상한은 그 값의 약 2.1배)도 새 표와 맞다.
  2. (낮음) 「CI 실패 값은 로컬 분포 안」·「로짓 크기는 설정별로 다름」 서술이
     새 표(최댓값 6.389617919921875e-05, 스레드 1이 최솟값 5.245208740234375e-05,
     스레드별 max |logit| 37.33180236816406·37.331783294677734·37.33180618286133)와
     일치한다.
  3. (낮음) 규칙 시험 두 개(test_cache_logit_tol_follows_f73_rule,
     test_hf_attn_tol_follows_f73_rule)에 == max(a, b) 단언이 있고, 계수와 모듈
     고정 단언을 함께 바꾼 뮤턴트 m9b·m10b에서 두 시험이 죽는다(아래 표).

### 컨테이너 전체 시험

| 실행 | 결과 |
|---|---|
| uv run pytest -m "not gpu", threads=1 | 598 passed, 2 deselected in 143.52s (exit 0) |
| uv run pytest -m "not gpu", threads=32 | 598 passed, 2 deselected in 95.77s (exit 0) |

`uv run python sim/make_vectors.py --check`는 exit 0이고 출력이 없었다.
두 실행 모두 시험 파일과 저장소를 고치지 않은 d8163c5 상태에서 돌렸다.

### 독립 재스캔: 캐시 로짓 분포

시험과 같은 흐름(FIXED_PROMPT, N_TOKENS=64)으로 스레드 1·2·4·32를 직접 쟀다.
스레드마다 default 백엔드 2회, mkldnn-off 백엔드 1회를 돌렸고 설정별로 값이 모두
같았다.

| threads | max_abs | max \|logit\| |
|---|---|---|
| 1 | 5.245208740234375e-05 | 37.33180236816406 |
| 2 | 5.4836273193359375e-05 | 37.331783294677734 |
| 4 | 5.4836273193359375e-05 | 37.33180618286133 |
| 32(torch 기본 = 장비 전체) | 6.389617919921875e-05 | 37.33180618286133 |

- 최악은 6.389617919921875e-05로 LOCAL_SCAN_WORST와 정확히 같고, 보고서 1절 표·
  서술·시험 파일 머리 주석과 어긋나지 않는다.
- CI 실패 값 5.626678466796875e-05는 [5.245208740234375e-05, 6.389617919921875e-05]
  안에 들고 로컬 최악의 약 0.88배다. 규칙 (b) = 2 × 6.389617919921875e-05 =
  1.277923583984375e-04 < (a) = 1.3350894278119085e-04라 규칙 값과
  CACHE_LOGIT_TOL은 그대로다.

### 뮤턴트

새 사본에서 저장소 파일을 바꿔 컨테이너에서 직접 돌렸다. 시험 파일 단위로
마운트를 바꿔 원본 트리는 건드리지 않았다.

| 뮤턴트 | 바꾼 곳·결함 | 결과 |
|---|---|---|
| m1 | mie/kv/contiguous.py, view가 마지막 위치 K 하나를 0으로 | test_cached_logits_match_nocache_fp32 FAIL, max_abs 4.170722484588623 |
| m2 | mie/model/transformer.py, 캐시 판에서 K만 RoPE 위치 +1 | 같은 시험 FAIL, max_abs 2.617e+01 |
| m3 | mie/kv/contiguous.py, 캐시 쓰기를 한 칸 늦게 | 같은 시험 FAIL, max_abs 1.041e+01 |
| m4 | sim/attention_matrix.py, 인과 마스크 한 칸 밀기 | test_causal_mask_zeroes_future FAIL; test_cli_attn_dump_matches_hf_attentions FAIL, max_abs 0.40359915879997194 > 3.5762786865234375e-06 |
| m5 | mie/model/attention.py, 캐시 마스크 경계 >를 >=로 | test_attention_cached_mask_offset FAIL(불일치) |
| m6 | sim/attention_matrix.py, 제곱근 제거 | test_scale_uses_head_dim FAIL, 1.5718540794861433 > 1e-12; HF 어텐션 시험 FAIL, max_abs 0.16963504926291068 |
| m7 | mie/model/layers.py apply_rope, 부호 뒤집기 | test_rope_matches_hf FAIL |
| m9a | tests/test_ch04_kv_equivalence.py, CACHE_LOGIT_TOL 계수만 ×1000 | 모듈 수집 단계 단언 FAIL: 0.06389617919921875 == 0.00013350894278119085, exit 4 |
| m9b | 위 m9a에 더해 모듈 고정 단언까지 고침 | test_cache_logit_tol_follows_f73_rule FAIL, 「허용 오차 0.06389617919921875가 규칙 값 max(a, b) 0.00013350894278119085과 다름」, exit 1 |
| m10a | tests/test_ch02_cli.py, HF_ATTN_TOL 계수만 ×1000 | 모듈 수집 단계 단언 FAIL: 0.0001665770787973031 == 3.5762786865234375e-06, exit 4 |
| m10b | 위 m10a에 더해 모듈 고정 단언까지 고침 | test_hf_attn_tol_follows_f73_rule FAIL, 「HF_ATTN_TOL 0.0001665770787973031가 규칙 값 max(a, b) 3.5762786865234375e-06과 다름」, exit 1 |

지정 뮤턴트(m1·m2·m3)와 규칙 시험 양방향 뮤턴트(m9a·m9b·m10a·m10b)가 모두
죽었다. m2는 r1과 같은 방식(K만 위치 +1)으로 다시 만들었고 max_abs가 r1의
26.17276954650879와 같은 자릿수다.

### 지적

1. (낮음) 보고서 3절의 (a) 근거 문단(84~92줄)은 수정 1 이전 실측 최악
   5.4836273193359375e-05 기준의 「12.3×eps×scale」「약 2.4배」를 그대로 두고
   있다. 바로 아래 괄호에 「수정 1 이전 기준」이라고 밝혔고 수정 1 지시서는 1절만
   요구했지만, 같은 문단의 「실측 최악(5.4836e-5)」은 새 표의 최악
   6.389617919921875e-05와 대조하면 어긋나고 시험 파일 머리 주석(14.4×·2.1배)과
   다르다. 규칙 값 max(a, b)와 CACHE_LOGIT_TOL에는 영향이 없다.

### 안 한 것

- HF_ATTN_TOL 분포와 0.0 상수 세 쌍은 수정 1에서 바뀌지 않아 이번에 다시 재지
  않았다(독립 확인 r1에서 스레드 1·2·4·32 × 2회 측정).
- 1절 표의 threads=64 참고값과 CI 재실행(티켓 금지)은 확인하지 않았다.
