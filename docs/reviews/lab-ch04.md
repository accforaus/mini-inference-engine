# F53 보고서: lab ch04 캐시 본체 (브랜치 lab-ch04)

- 티켓: F53 (메모 6.1절 표·6.2절 시그니처·6.3절 RED 시험 중 이 범위로 돌 수 있는 전부, 6.5절 동등성, 6.6절 측정 조건)
- 브랜치: lab-ch04, 기준 `edf51d5` (main + roofline + ch03)
- 커밋: 병합 1 `1cd0153` (`0c297e60` ch01 나머지, F46 APPROVE), 병합 2 `de61073` (`9107d71` ch02 엔진, F47 APPROVE), RED `e134a32`, GREEN `0639a12`, 이 보고서 커밋
- 모델: SmolLM2-135M 하나만 (models.toml 고정 revision), 토큰 없이 받음

## 저자 절

메모 6절에서 이 티켓이 정한 파일만 만들거나 고쳤다.

만든 것:

- `mie/kv/__init__.py`, `mie/kv/contiguous.py` — `ContiguousKVCache`(impl `cat`·`prealloc`), `CacheImpl`·`Mode` 별칭. `append(layer, k, v)`는 `[B, H_kv, s_new, d]`를 받아 현재까지의 K, V 뷰를 돌려준다. `cat`은 매 append마다 `torch.cat`(HF DynamicCache 대응), `prealloc`은 `max_seq`만큼 미리 잡아 채우고 넘으면 `ValueError`(StaticCache 대응). `nbytes`·`allocated_bytes`는 `sim.kv_cache.kv_bytes`로 계산한다(공식과 구현이 갈라지지 않게). `append`는 한 단계에서 레이어 0부터 순서대로 한 번씩 호출된다고 전제한다.
- `mie/model/attention.py` — `attention_cached(q, k_all, v_all, *, q_start)`. causal mask는 절대 위치 `q_start` 기준이고, `k_all`이 `q_start + s_new`보다 길면 그 뒤 위치는 mask에 자동 차단된다.
- `mie/model/transformer.py` — `forward(ids, *, cache=None, start_pos=0, return_hidden=False)`. cache가 있으면 위치 `start_pos`부터의 새 토큰만 넣고 K, V를 캐시에 붙인다. `_Block.forward`에 `cache`·`layer`·`start_pos`를 더했다. `dtype` 속성(가중치 dtype)을 추가했다.
- `mie/generate.py` — `prefill(model, ids, cache)`, `decode_step(model, token, cache)`, `generate(..., mode, cache, report_seqs)`, `run_interleaved(make_forward, prompt_ids, *, modes, max_new_tokens, warmup, repeat)`, `teacher_forced_logits(model, ids, *, prompt_len, mode)`. `GenerateResult.kv_report`에 cache 판의 (seq, nbytes) 실측을 남긴다.
- `mie/cli.py` — `mie generate`에 `--cache`/`--no-cache`/`--cache-impl`(쉼표 목록)/`--interleave`/`--report-kv`/`--seq-list`를 더했다(`--timing`/`--warmup`/`--repeat`/`--table-out`는 ch01부터 있었다). `_resolve_generate_modes`로 조합 검사를 하고, `_load_engine_and_tokenizer`로 우리 엔진을 한 번만 읽는다.
- `bench/run_ch04_equivalence.py` — 동등성 실측 진입점. `--teacher-forcing --json`이면 위치별 로짓 최대 절대 오차를 마지막 줄 JSON(`value`, 단위 logit)으로 낸다.
- 시험: `tests/test_ch04_cache_impl.py` 14개, `tests/test_ch04_kv_equivalence.py` 7개. 합 21개(RED `e134a32`).

하지 않은 것(티켓 금지 목록): Qwen3 분기(`qk_norm` 등, `mie/config.py`·`mie/weights.py` 미변경), `mie kv-bytes` 옵션과 `mie/cost/memory.py` 변경(F54), GPU 진입점 `bench/run_ch04_alloc_delta.py`, 녹화, 태그, 증거 레코드. 검증하지 못한 것: GPU, bf16 동등성(fp32만 실측), 다른 CPU·BLAS에서의 허용 오차.

## 메모와의 차이 (보고서 필수 기록)

1. `generate()`의 `mode` 기본값을 `"none"`으로 두었다. 메모 시그니처 초안은 인자 기본값을 명시하지 않아(`...`), 이미 설치된 ch01 시험(`test_ch01_generate.py` 등)이 캐시 없는 동작을 기대하므로 가장 보수적인 `"none"`을 골랐다.
2. `generate()`에 메모 시그니처 초안이 적던 `timing` 인자를 더하지 않았다. CLI `--timing`은 `run_interleaved`가 대신하고, `generate()`는 한 번의 생성 결과를 돌려주는 책임만 둔다.
3. `run_interleaved`의 첫 인자는 `make_forward`(인자 없는 callable, 모델을 한 번 만들어 돌려줌)다. 모든 판이 같은 가중치 객체를 쓴다(판마다 다시 읽지 않는다). 모델은 `.cfg`·`.dtype` 속성과 `forward(ids, *, cache=None, start_pos=0)`를 가져야 한다.
4. CLI `--timing`은 판이 `none`이어도 우리 엔진(Transformer)으로 돌린다. 번갈아 실행의 측정을 한 경로로 통일하기 때문이다. ch01의 `test_timing_table_excludes_prefill`은 엔진과 HF가 비트 단위 일치라 그대로 통과한다. `--timing` 없는 일반 `generate`는 ch01 호환을 위해 HF 경로를 유지한다.
5. 옵션 조합 검사: `--interleave`는 `--timing`과 함께, `--seq-list`는 `--report-kv`와 함께, `--report-kv`는 판 하나에서만 쓸 수 있다. `--cache-impl`에 둘 이상을 주면 `--interleave`가 필요하다.
6. `test_kv_formula_and_actual_tables_agree`는 메모가 적은 `mie kv-bytes --table-out`(F54 범위) 대신 `kv-bytes`의 stdout TSV를 읽는다. 공식 쪽 config는 `tests/fixtures/configs/smollm2-135m/config.json`을 쓴다.

## 병합 충돌 (파일·줄 단위)

병합 1 `1cd0153`(`edf51d5` + `0c297e60`): 충돌 3개 파일.

- `mie/cli.py` 3 hunks(9~27행 import 블록, 121~329행 명령 함수 영역, 355~415행 parser 영역): 양쪽 모두 살렸다. import는 합집합, ch03 벤치 명령과 ch01 `generate`·`tokenize`·`kv-bytes` 명령을 모두 남기고, parser 두 섹션을 모두 두었다.
- `sim/make_vectors.py` 3 hunks(8~22행, 109~190행, 208~246행): case 목록과 import를 합집합으로.
- `tests/test_vectors.py` 2 hunks(17~21행, 109~113행): case·import 합집합.

병합 2 `de61073`(`1cd0153` + `9107d71`): 충돌 2개 파일.

- `sim/make_vectors.py` 3 hunks(8~23행, 40~56행, 279~287행): case 목록·import 합집합.
- `tests/test_vectors.py` 2 hunks(17~21행, 109~113행): tmp 복사 목록 합집합.

두 병합은 각 충돌 파일의 해결을 lab-int1 브랜치가 이미 같은 부모로 해결한 커밋(병합 1은 `4f8e11f`, 병합 2는 `9517fdc`)에서 가져와 적용했고, `git write-tree` 결과가 각 커밋의 트리와 정확히 같음을 확인했다(d4ff4594…, ec3c2cdc…). 같은 충돌을 두 브랜치가 서로 다른 방법으로 풀면 안 되므로, 이후 lab-int1과의 재병합도 충돌 없이 떨어진다.

## 동등성 첫 실측 (결정 Q6)

`bench/run_ch04_equivalence.py --teacher-forcing --json`, fp32, SmolLM2-135M, 스레드 4, `FIXED_PROMPT`(P=10), greedy 64토큰, 컨테이너 CPU:

- 위치별 로짓 최대 절대 오차(none vs prealloc, teacher forcing): **5.4836273193359375e-05** (logit). 두 번의 실측이 같은 값이었다.
- greedy 토큰열 일치: 예(두 판 모두 64토큰, 같은 토큰).
- 허용 오차를 손으로 정하지 않고 측정값을 그대로 상수로 박았다: `tests/test_ch04_kv_equivalence.py`의 `CACHE_LOGIT_TOL = 5.4836273193359375e-05`.
- 크게 어긋난 사례는 없다. 5.5e-5는 fp32에서 캐시 유무에 따른 연산 순서 차이 수준의 값이고, greedy 토큰열과 HF 대조(`test_cached_matches_hf_use_cache`, `use_cache=True`)가 모두 일치한다. 멈출 조건(큰 어긋남)에 해당하지 않았다.

## 시험 출력 줄

모두 컨테이너(`docker build -t mie:lab-ch04 -f Dockerfile .`) 안에서, 호스트 HF 캐시를 `/hf`에 마운트해 README 방식(`--user` 포함)으로 실행했다. 컨테이너 이름에는 브랜치 이름을 넣었다.

RED (`e134a32` 시점, 구현 없음):

```
ImportError: cannot import name 'run_interleaved' from 'mie.generate'
1 error in 1.73s   (exit 1)
```

GREEN 후 (`0639a12` 트리, 이미지 재빌드):

```
ch04 새 시험만: 21 passed in 25.90s   (exit 0)
pytest 1회차: 410 passed, 1 deselected in 76.54s   (exit 0)
pytest 2회차: 410 passed, 1 deselected in 83.41s   (exit 0)
sim/make_vectors.py --check 1회차: exit 0
sim/make_vectors.py --check 2회차: exit 0
```

skip은 없다(건너뜀은 실패로 보는 규칙대로). `test_junit_floor.py` 6개는 하한(82) 위에서 통과했다.

## 넘길 것

- F54(`mie kv-bytes` 옵션): `test_kv_formula_and_actual_tables_agree`는 지금은 `kv-bytes` stdout TSV를 읽는다. `--table-out`이 생기면 이 시험을 표 출력 쪽으로 바꿀 수 있다.
- `ContiguousKVCache.append`는 레이어 0이 한 단계에서 가장 먼저 호출된다고 전제한다(레이어>0은 `self._len - s_new` 위치에 쓴다). 모델 순전파의 레이어 루프 순서가 바뀌면 prealloc의 오프셋이 깨진다.
- GPU 티켓으로 갈 때: `run_interleaved`의 `make_forward`는 모든 판이 같은 모델 객체를 쓴다고 전제한다. 기기·dtype 관리가 필요하면 이 지점에서 정해야 한다.
- CLI `--timing`의 `none` 판도 엔진 경로다. ch01식 HF 기준 지연 대조가 필요하면 별도 경로가 필요하다.

## 질문

1. `generate()`의 `mode` 기본값을 `"none"`으로 두었다(메모 시그니처 초안은 기본값 미명시). ch01 호환을 위한 선택인데, 메모 쪽 의도가 `"prealloc"` 기본이면 알려달라.
2. `CACHE_LOGIT_TOL`이 비영(5.48e-5)이다. 같은 기계·같은 휠에서는 두 번의 실측이 같은 값이지만, 다른 CPU·BLAS에서는 클 수도 작을 수도 있다. ch02 질문 2와 같은 맥락인데, 측정값 고수를 유지할지 검토 단계에서 비영 상한(예: 1e-4)을 정할지 결정이 필요하다.
3. 측정 조건 상수(R=30, 워밍업 3)는 메모 6.6절 그대로 `run_interleaved`의 기본값으로 두었다. 정식 지연 레코드 생성(64토큰 × 30반복 × 3판)은 이 티켓 범위 밖이라 돌리지 않았다. 어느 티켓에서 만들지 정해달라.

## 속도 기록

- 시작: 2026-12-15 03:40 UTC경(이어진 턴의 첫 병합 명령), 끝: 04:10 UTC경(이 보고서 커밋 직전)
- 끊긴 턴 수: 2 (사용자의 턴 종료 지시 1회, 서버 재부팅 1회. 재부팅 때 돌던 전체 시험 2회차가 중단돼 같은 명령으로 다시 돌렸다)
- 스스로 고친 실수: (a) `teacher_forced_logits`가 `decode_step`의 결과([1, 1, V])를 인덱싱 없이 쌓아 stack 모양 오류가 났다. `[0, -1]`로 고쳤다. (b) `attention_cached`의 k 전체 길이 검사가 `==`라 메모의 시험(전체 길이 k를 넘김)에서 실패했다. `>=`로 늦췄다(더 긴 위치는 causal mask에 자동 차단된다). (c) 컨테이너 실행에 README 방식의 `--user`를 빠뜨려 `/tmp/.cache/uv` 소유권이 root가 되고 `test_runtime_user` 2개가 실패했다. 표준 방식으로 다시 돌려 통과했다. (d) 시험 파일의 import 정리를 RED 커밋 전에 마쳤다(첫 시도에서 잘못된 치환 한 줄이 들어갔다가 바로 고침).

## 독립 확인 r1 (F53)

이 절은 지시서 F53 에 따른 독립 확인 결과다. 확인은 $HOME/tmp/ 아래 새 사본에서 실측·뮤턴트로 했고, 저자 소스는 읽기만 했다. 저자 트리는 고치지 않았다.

### 실측 결과 (컨테이너,mie:lab-ch04 이미지, 모델 캐시 /hf 마운트, 스레드 4)

| 항목 | 결과 |
|---|---|
| pytest -m "not gpu" 1회차 | 410 passed, 1 deselected (exit 0, 76.80s) |
| pytest -m "not gpu" 2회차 | 410 passed, 1 deselected (exit 0, 77.37s) |
| sim/make_vectors.py --check | exit 0 |
| 허용 경로 밖 변경 | 0 (F53 커밋 세 개가 건넌 파일은 메모 6.1절 허용 목록과 이 보고서뿐) |

### 메모 대조 (시그니처·시험 이름·단언)

메모 6.2절 시그니처와 6.3절 시험 이름·단언을 설치본과 대조했다. 모두 맞다. 시험 이름은 메모 6.3의 21개(impl 14, equivalence 7)를 그대로 담았다. 두 곳의 차이가 저자 보고서 「메모와의 차이」 1·2번에 기록되어 있고, 둘 다 보수적인 선택이다: `generate()` 의 mode 기본값을 메모 초안의 "prealloc" 에서 "none" 으로 바꿔 ch01 캐시 없는 생성 호환을 지켰고(전체 시험 410개가 그대로 통과), `timing` 인자를 두지 않고 `--timing` 측정은 `run_interleaved` 가 담당하게 했다.

### 뮤턴트 표 (핵심 함수마다 하나씩 직접 적용)

컨테이너 안에서 설치본 소스 한 파일씩을 어긋나게 바꾸고 관련 시험을 돌렸다. 적용 후 모두 원본으로 되돌렸고, 사본은 깨끗하며 끝 커밋은 불변이다.

| # | 함수 | 뮤턴트 | 죽은 시험 | 실측 |
|---|---|---|---|---|
| M-A | `generate.decode_step` | `start_pos` 를 `cache.seq_len + 1` | test_cached_logits_match_nocache_fp32, test_cached_matches_hf_use_cache | failed x2 |
| M-B | `ContiguousKVCache.append`(prealloc) | 레이어 0 쓰기 시작 위치를 `self._len - 1` | test_cat_and_prealloc_same_logits, test_cache_append_shapes, test_cached_logits_match_nocache_fp32 | failed x3 |
| M-C | `ContiguousKVCache.append`(cat) | `torch.cat([이전, 새])` 를 새만으로(이전 캐시 버림) | test_cat_and_prealloc_same_logits, test_cache_append_shapes | failed x2 |
| M-D | `attention_cached` | 마스크 부호를 `>` 에서 `>=` 로(대각선 차단) | test_attention_cached_mask_offset, test_cached_logits_match_nocache_fp32 | failed x2 (max_abs=nan) |
| M-E | `teacher_forced_logits` | 캐시 판에 넣는 토큰을 한 위치 앞당김(`t-1`→`t`) | test_teacher_forced_positions, test_cached_logits_match_nocache_fp32 | failed x2 (max_abs=3.04e+01) |
| M-F | `run_interleaved._rotated` | 회전 없이 `modes` 그대로 반환 | test_interleave_order_rotates | failed x1 |

지시서가 요구한 세 뮤턴트(M-A start_pos 어긋남, M-B prealloc 쓰기 위치, M-C cat 이전 캐시 버림)는 모두 동등성·구현 시험을 죽였다. M-E 는 허용 오차 5.48e-5 를 크게 넘는 3.04e+01 을, M-D 는 nan 을 내려 동등성 시험이 실마진 회귀를 잡음을 실측으로 보였다.

### 로짓 허용 오차 검증 (메모 결정 Q6)

- 허용 오차 `5.4836273193359375e-05` 는 손으로 상한을 먼저 정하지 않고 첫 실측 값 그대로 상수로 고정했다. 시험 주석, 저자 보고서 「동등성 첫 실측」 절, 설치본 상수 값이 세 곳에서 같다.
- 동등성 시험은 캐시 없는 판과 prealloc 판을 따로 계산한다: `teacher_forced_logits` 를 `mode="none"` 과 `mode="prealloc"` 으로 각각 불러 결과만 비교한다. 두 경로는 독립이다.
- 위 뮤턴트가 허용 오차를 깨는 것을 실측했다. 오차가 5.48e-5 한도를 넘어서야 시험이 실패하므로, 이 한도는 실제 회귀를 잡는 살아 있는 경계다.

### 저자 질문 3개 대조 (메모 6절)

1. `generate()` mode 기본값 "none": 메모 6.2절 초안은 "prealloc" 이다. ch01 의 캐시 없는 생성 호환을 해치지 않으려 "none" 을 골라 보고서에 기록했고 전체 시험이 그대로 통과한다. 지시서 "메모와 설치본이 다르면 가장 보수적인 쪽으로 진행한다"에 맞다. 수용.
2. 허용 오차 5.48e-5 가 비영: 메모 결정 Q6 은 "첫 실측을 적고 상수로 고정, 손으로 상한을 먼저 두지 않는다"는 방식이고 저자는 그대로 따랐다. 다른 CPU·BLAS 에선 값이 달라질 수 있다는 점은 이 방식의 한계로, 메모가 명시적으로 유보한 사안이다. 비영 상한(1e-4 등)을 새로 정하면 오히려 Q6 방식을 거스른다. 수용.
3. 측정 상수(R=30, 워밍업 3)를 `run_interleaved` 기본값으로 두고 정식 지연 레코드 생성은 티켓 범위 밖으로 한 것: 메모 6.6절 측정 조건과 같고, 레코드 생성은 코드 작업이 아니라 증거 수집 단계라 범위가 맞다. 수용.

### 끝맺음

허용 경로 밖 변경은 없고, 컨테이너 시험은 2회 모두 녹색, make_vectors --check 도 통과했다. 핵심 함수 뮤턴트 6개 모두가 관련 시험을 죽였다. 저자 질문 3개는 메모 6절과 맞고, 높음·중간 등급의 지적은 없다.