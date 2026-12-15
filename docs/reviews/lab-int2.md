# lab-int2 작업 보고서

브랜치: lab-int2(시작 07cfc5a, lab main) · 날짜: 2026-12-15

## 저자 절

lab main(07cfc5a)에 갈래 두 개를 차례로 `git merge --no-ff`로 합쳤다. 충돌은 두 번 모두 `mie/cli.py` 하나씩이었고, 두 갈래의 기능(kv-bytes의 `--model`·`--table-out`, generate의 캐시 판 옵션)과 양쪽 시험을 모두 살려 해결했다. 새 기능은 더하지 않았고, 한쪽 시험을 지우거나 느슨하게 하지 않았다. 저자: 메인 에이전트(구현과 저자 확인까지만 하고, 판정은 다른 창에 맡긴다).

커밋(새 커밋만, 경로 지정 `git add`만 사용):

- `e9e67ef` merge: lab-ch04 병합(F53 APPROVE, 0d1488f)
- `ca64c75` merge: lab-ch04-calc 병합(F54 2차 APPROVE, f91c0e4)
- (이 보고서 커밋)

## 충돌 해결 (파일·줄 단위)

### 병합 1: lab-ch04(0d1488f)

충돌은 `mie/cli.py` 한 파일이었다. `sim/make_vectors.py`와 `tests/test_vectors.py`는 자동 병합됐다(아래 4·5번).

1. `mie/cli.py` 충돌 블록 1(해결 전 184~329행): HEAD 측에 ch01 시절의 `_load_model_and_tokenizer`·`_cmd_tokenize`·`_cmd_generate`·`_cmd_flops`가, theirs 측에 같은 자리가 비어 있었다. theirs의 새 버전 함수들(`_resolve_generate_modes`·`_load_engine_and_tokenizer`·캐시판 `_cmd_generate`·`_cmd_flops`)는 충돌 블록 뒤 이미 자동 병합된 자리에 있었다. HEAD→theirs 전체 차이를 줄 단위로 대조한 결과 theirs가 HEAD의 기능을 모두 포함(ch01 경로는 theirs `_cmd_generate`의 `modes == ["none"]` 분기에 그대로 남아 있음)함을 확인하고, theirs 파일 전체를 채택했다(`git show 0d1488f:mie/cli.py > mie/cli.py`).
2. `mie/cli.py` 108행 주석과 438행 `--json` 도움말: theirs가 기저의 비공개 도구 이름 표기를 그대로 물러왔다. 이 이름은 비공개 이름 해시 목록(`tests/private_name_hashes.txt` 639행)에 등록되어 있어 HEAD 쪽 공개 저장소 정리(비공개 도구 이름 제거)를 살렸다. 108행은 "증거 수집 도구", 438행은 "마지막 줄에 JSON 한 줄로 출력한다"로 HEAD 문구를 유지했다.
3. `bench/run_ch04_equivalence.py` 83행 주석: 같은 이유(해시 목록에 등록된 비공개 도구 이름)로 "증거 수집 도구가 읽을 값은 마지막 줄 JSON의 value다"로 바꿔 커밋에 포함했다.
4. `sim/make_vectors.py`: 자동 병합 결과가 theirs(0d1488f)판과 바이트 단위로 동일했다. 양쪽이 같은 F46 변경을 같은 내용으로 품고 있어서였다.
5. `tests/test_vectors.py`: 자동 병합됐다. theirs와의 차이 줄은 주석 한 줄(HEAD 쪽 "브라우저 계산기(JavaScript number)" 문구 유지)뿐이고, 시험 코드와 case는 양쪽 모두 살았다.

### 병합 2: lab-ch04-calc(f91c0e4)

충돌은 다시 `mie/cli.py` 한 파일, 네 블록이었다. `sim/make_vectors.py`·`tests/test_vectors.py`는 자동 병합 결과가 HEAD와 동일했다(두 갈래가 같은 F46·F47 병합을 같은 해결로 품고 있어서).

1. 블록 1(해결 전 228~373행): HEAD 측이 비어 있고 theirs 측에 구 ch01 함수 묶음이 있었다. theirs(f91c0e4)는 F53을 품지 않은 갈래라 구버전 `_cmd_generate`를 갖고 있고, 이 구버전은 이미 병합된 트리에 있는 F53판(`modes == ["none"]` 분기가 ch01 경로를 그대로 실행)이 포함한다. HEAD 측(빈 쪽)을 채택해 구버전 함수 묶음을 지웠다.
2. 블록 2(628~639행, kv-bytes 파서 옵션): theirs(F54) 측을 채택했다. `--head-dim-check` 도움말의 "--config 또는 --model", `--dtype`의 `default=None`과 "값을 세는 모드에서만 필요" 도움말, `--table-out` 추가가 F54의 기능이다. 다만 `--json` 도움말에 들어 있던 비공개 도구 이름 표기는 블록 1-2와 같은 이유로 HEAD 문구("마지막 줄에 JSON 한 줄로 출력한다")로 되돌렸다.
3. 블록 3(676~680행, generate 파서 도움말): HEAD 측을 채택했다("토큰 생성. --cache/--cache-impl로 KV 캐시 판을 고른다"). theirs의 "캐시 없는 토큰 생성(ch01)"은 F53 이전 문구다.
4. 블록 4(689~703행, generate 캐시 옵션): HEAD 측을 채택했다. F53의 `--cache`·`--no-cache`·`--cache-impl`(쉼표 목록)·`--interleave`·`--report-kv`·`--seq-list` 여섯 옵션이 살았고, theirs의 구 `--cache-impl choices=["none"]`는 버렸다(포함 범위만 좁히는 구버전이라 기능 손실이 없다).
5. `mie/models.py`(`snapshot`의 config·index 전용 받기)와 `tests/test_ch04_kv_bytes.py`(F54 시험 추가, `run_cli`에 `env` 인자 추가): 자동 병합됐다. 지워진 줄은 `run_cli` 헬퍼의 인자 추가 둘뿐이고 시험 정의는 삭제되지 않았다.

해결 검증: 병합 후 `mie/cli.py`와 0d1488f판의 차이는 F54의 kv-bytes 추가분과 주석 표기 변경뿐이고, F53의 generate 기능(캐시 판 정리 함수, 엔진 로더, `--report-kv` 경로)이 온전히 남아 있음을 diff로 확인했다. `python -c "import ast; ast.parse(...)"`로 구문 검사를 통과했다. 충돌 원문은 작업 중 임시 폴더에 사본(`cli.py.conflicted.bak`)으로 남겨 두었다(저장소 밖).

## 시험 출력

이미지: `docker build -t mie:lab-int2 -f Dockerfile .`(exit 0, 빌드 로그는 로컬 임시 폴더에 받음). 컨테이너 실행은 lab README의 명령(`--user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf`, HF 캐시 마운트)을 따랐고 컨테이너 이름에 브랜치 이름을 넣었다. HF는 토큰 없이 받았고, 컨테이너 안에서는 마운트한 HF 캐시만 썼다.

`uv run pytest -m "not gpu"` 2회:

```
1회차(컨테이너 mie-lab-int2-test1): ============= 575 passed, 1 deselected in 74.75s (0:01:14) =============  exit=0
2회차(컨테이너 mie-lab-int2-test2): ============= 575 passed, 1 deselected in 77.73s (0:01:17) =============  exit=0
```

`uv run python sim/make_vectors.py --check` 2회:

```
1회차(컨테이너 mie-lab-int2-vec1): exit=0
2회차(컨테이너 mie-lab-int2-vec2): exit=0
```

시험 수: 575 passed + 1 deselected(GPU 표시, 기본 선택에서 빠짐) = 576 collected. 575는 lab main의 548에 갈래 추가분 27이다. 추가 내역: `tests/test_ch04_cache_impl.py` 시험 정의 14개(F53), `tests/test_ch04_kv_equivalence.py` 7개(F53), `tests/test_ch04_kv_bytes.py` 5개(F54, 그중 1개가 parametrize라 수집 2건) = 정의 26개 + parametrize 1건. 시험 정의 개수는 `grep -c '^def test_'`로 07cfc5a에서 244, 병합 후 270으로 확인했다(+=26). 줄어든 시험은 없다. deselected 1건은 lab main에서도 같은 GPU 표시 시험이다.

메모 6.6절 computed 명령 5개와 generate 명령(컨테이너 mie-lab-int2-cmds, `EVIDENCE_TABLE_DIR` 지정):

```
c1 mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --seq-list "16,32,48,64" --batch 1 --dtype bf16 --table-out kv_bytes.json
   → exit 0, 표 4행(16→368640 B, 32→737280 B, 48→1105920 B, 64→1474560 B)
c2 mie kv-bytes --config tests/fixtures/configs/qwen3-8b/config.json --seq-list "1024,...,40960" --batch 1 --dtype bf16 --table-out kv_bytes.json
   → exit 0, 표 7행(1024→150994944 B ~ 40960→6039797760 B)
c3 mie kv-bytes --config tests/fixtures/configs/qwen3-0.6b/config.json --head-dim-check --dtype bf16 --table-out head_dim.json
   → exit 0, explicit 128/114688 B, derived 64/57344 B
c4 mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --mha-ratio --json
   → exit 0, {"value": 3, "unit": "배"}
c5 mie kv-bytes --config tests/fixtures/configs/qwen3-8b/config.json --dtype bf16 --budget-gib 24 --json
   → exit 0, {"value": 63668, "unit": "token"}
c6 mie generate --model HuggingFaceTB/SmolLM2-135M --dtype fp32 --max-new-tokens 64 --timing --cache-impl none,cat,prealloc --interleave --warmup 0 --repeat 2 --table-out cache_impl.json
   → exit 0
```

두 갈래의 커밋 메시지가 적힌 F55(lab-ch04-qwen)은 아직 리뷰 중이라 병합하지 않았다(지시서대로 뒤 티켓).

공개 문서 검사(`uv run pytest tests/test_public_docs.py -q`, 보고서 파일을 이미지에 마운트해 실행) 2회:

```
1회차(컨테이너 mie-lab-int2-docs): 1 failed, 196 passed exit=1 - 보고서가 비공개 도구 이름을 3줄 인용해 적발됨(22·23·32행)
2회차(컨테이너 mie-lab-int2-docs2): 197 passed in 9.41s exit=0 - 낱말 없는 설명으로 고친 뒤 재실행
```

## 넘길 것

1. 커밋 `e9e67ef`의 메시지에 비공개 도구 이름 낱말이 들어 있다(병합 1을 커밋하는 시점에 이 낱말이 해시 목록에 있다는 것을 몰랐다). 커밋 메시지는 파일 검사가 스캔하지 않아 시험은 통과하지만, 티켓의 공개 규칙(커밋 메시지에 비공개 이름 쓰지 않기)에 어긋난다. 히스토리 갱신(amend·force)은 금지 규칙이라 그대로 두고 이 절에 남긴다. 리뷰 창에서 이력 정리가 필요하면 PL이 판단한다.
2. 지시서 범위(두 차례 병합, 충돌 해결 기록, pytest 2회, `--check` 2회, computed 명령 5개와 generate 명령 exit code)는 전부 채웠다. 그 외 넘길 것은 없다.

## 질문

없음. 멈출 조건(한쪽 시험을 지우거나 느슨하게 해야만 녹색이 되는 경우)에 걸리지 않았다. 충돌 해결에서 두 갈래의 기능을 모두 살렸고, 공개 저장소 표기 정리(비공개 도구 이름 제거)만 HEAD 쪽 규칙으로 유지했다.

## 속도 기록

- 시작: 2026-12-15 04:12 UTC(첫 저장소 확인 명령)
- 끝: 2026-12-15 05:22 UTC(공개 문서 검사 재실행 통과와 보고서 최종 커밋)
- 끊긴 턴 수: 0(한 턴에서 계속 이어 감)

## 독립 확인 r1

- 날짜: 2026-12-15
- 대상: lab-int2 `b49222457a19cb9db6b40d9cc3d07f6c45550031`, 기준 `07cfc5a89d4b9e399eb93204c7afb472ec91f247`
- 방법: 저자 트리는 고치지 않고 `$HOME/tmp/ 아래 사본`에서 확인했다. 컨테이너는 `mie:lab-int2` 이미지를 썼고, 바뀐 코드 파일과 `tests/private_name_hashes.txt`의 sha256이 사본과 이미지에서 같음을 먼저 확인했다.
- 판정: **APPROVE** (높음 0·중간 0·낮음 3)

### 시험과 명령 실측

컨테이너 `uv run pytest -m "not gpu"` 2회:

```
1회차(컨테이너 mie-lab-int2-review-test1): ============= 575 passed, 1 deselected in 76.50s (0:01:16) =============  exit=0
2회차(컨테이너 mie-lab-int2-review-test2): ============= 575 passed, 1 deselected in 75.90s (0:01:15) =============  exit=0
```

`uv run python sim/make_vectors.py --check` 2회: 각각 exit=0(컨테이너 `mie-lab-int2-review-vec1`·`mie-lab-int2-review-vec2`).

메모 6.6절 computed 명령 5개와 generate 명령(컨테이너 `mie-lab-int2-review-cmds`, 쓰기 가능한 `EVIDENCE_TABLE_DIR` 마운트):

| 번호 | 명령 | exit | 확인 값 |
|---|---|---|---|
| c1 | `mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --seq-list "16,32,48,64" --batch 1 --dtype bf16 --table-out kv_bytes.json` | 0 | 표 4행: 16→368640, 32→737280, 48→1105920, 64→1474560 B, 열 `seq`·`bytes` |
| c2 | `mie kv-bytes --config tests/fixtures/configs/qwen3-8b/config.json --seq-list "1024,2048,4096,8192,16384,32768,40960" --batch 1 --dtype bf16 --table-out kv_bytes.json` | 0 | 표 7행: 1024→150994944 … 40960→6039797760 B |
| c3 | `mie kv-bytes --config tests/fixtures/configs/qwen3-0.6b/config.json --head-dim-check --dtype bf16 --table-out head_dim.json` | 0 | explicit 128/114688 B, derived 64/57344 B, 열 `head_dim_source`·`head_dim`·`bytes_per_token` |
| c4 | `mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --mha-ratio --json` | 0 | `{"value": 3, "unit": "배"}` |
| c5 | `mie kv-bytes --config tests/fixtures/configs/qwen3-8b/config.json --dtype bf16 --budget-gib 24 --json` | 0 | `{"value": 63668, "unit": "token"}` |
| c6 | `mie generate --model HuggingFaceTB/SmolLM2-135M --dtype fp32 --max-new-tokens 64 --timing --cache-impl none,cat,prealloc --interleave --warmup 0 --repeat 2 --table-out cache_impl.json` | 0 | 표 5열 `position`·`mode`·`n`·`median`·`max`, 189행, 판 `none`·`cat`·`prealloc`, `n=2` |

### 충돌 해결과 범위 확인

두 병합 커밋의 `git show --cc`는 양쪽 부모와 한쪽씩만 다른 줄이라 결합 hunk를 출력하지 않았다. 그래서 부모별 직접 diff로 확인했다.

- 병합 1 `e9e67ef`(부모 `07cfc5a`, `0d1488f`): `07cfc5a..e9e67ef`는 10파일(+1280/−47)로 F53 추가분 그대로다. `0d1488f..e9e67ef`의 차이는 메인 공개 정리분(17파일)이고, F53이 건드린 파일에서는 `mie/cli.py` 4줄과 `bench/run_ch04_equivalence.py` 2줄의 공개 문구 변경 3곳(`mie/cli.py` 108·438행, `bench/run_ch04_equivalence.py` 83행)뿐이다. F53 기능과 시험은 온전히 남았다.
- 병합 2 `ca64c75`(부모 `e9e67ef`, `f91c0e4`): `e9e67ef..ca64c75`는 4파일(+632/−20)로 F54 추가분(`docs/reviews/lab-ch04-calc.md`, `mie/cli.py`, `mie/models.py`, `tests/test_ch04_kv_bytes.py`) 그대로다. `f91c0e4..ca64c75`는 25파일(+2794/−135)이고 F53의 `mie/kv/`·`mie/generate.py`·`tests/test_ch04_*`와 메인 공개 정리분을 함께 품는다. 즉 두 갈래의 기능과 시험이 모두 살아 있다.
- 병합 뒤 커밋 추가분 `ca64c75..b492224`는 `docs/reviews/lab-int2.md` 하나뿐이다.
- 기준 대비 변경 경로 `07cfc5a..b492224`는 14개로, 허용 경로 밖은 0개다. 추가 8개(`bench/run_ch04_equivalence.py`, `docs/reviews/lab-ch04-calc.md`, `docs/reviews/lab-ch04.md`, `docs/reviews/lab-int2.md`, `mie/kv/__init__.py`, `mie/kv/contiguous.py`, `tests/test_ch04_cache_impl.py`, `tests/test_ch04_kv_equivalence.py`), 수정 6개(`mie/cli.py`, `mie/generate.py`, `mie/models.py`, `mie/model/attention.py`, `mie/model/transformer.py`, `tests/test_ch04_kv_bytes.py`)다.
- 시험 정의 수는 `git grep '^def test_'` 기준 244(기준)→265(병합 1, +21)→270(병합 2, +5)→270(현재)이다. 수집은 575 passed + 1 deselected = 576이며, 기준 548에 갈래 추가 27건(정의 26개 + parametrize 1건)을 더한 값과 같다. 두 갈래 부모와 비교해 병합으로 사라진 시험은 없고, 갈래 부모에는 있고 메인 공개 정리에서 이미 빠진 `test_readme_records_history_cleanup` 하나만 차이난다.

### 메모 대조

- 6.2절 시그니처: `ContiguousKVCache`의 `__init__`·`append`·`view`·`seq_len`·`nbytes`·`allocated_bytes`, `attention_cached(q, k_all, v_all, *, q_start)`, `generate`, `run_interleaved`, `teacher_forced_logits`, `mie.cost.memory`의 상수와 함수(`KV_REPORT_SEQS`, `SEQ_QWEN3_8B`, `kv_bytes_for`, `kv_bytes_per_token`, `weight_bytes`, `max_context_for_budget`), `models.toml`의 qwen3 두 항목(revision·gating·`config_only`)이 메모와 같다. 갈래 보고서에 적힌 차이(`generate` 기본 mode `none`, `timing` 인자 없음, `--timing`에서 `none` 판도 Transformer 사용, `test_kv_formula_and_actual_tables_agree`가 표 파일 대신 stdout TSV 비교)는 실제 코드와 일치한다.
- 6.3절 시험: 범위 안 시험 이름과 단언은 메모와 맞고, 메모 6.3절 이름 50개 가운데 미병합 F55 몫 8개를 빼면 두 개(`test_cache_nbytes_equals_formula`, `test_prealloc_allocated_vs_used`)만 없다. 이 둘은 모든 갈래 이력에 없고(`git log --all -S`로 확인), F54 보고서 「넘길 것」에 이미 적혀 있다.

### 뮤턴트

충돌 파일 `mie/cli.py`에 6개 뮤턴트를 하나씩 넣어(사본에서 컨테이너 `mie-lab-int2-review-mut1`~`mut6`, 시험 파일 `tests/test_ch04_kv_bytes.py`와 `tests/test_ch04_cache_impl.py` 수집 38개) 돌리고 매번 복원했다.

| 번호 | 위치 | 변이 | 결과 |
|---|---|---|---|
| M1 | `mie/cli.py` 54행 | `with_index=True`→`False` | 2 failed, 36 passed, exit 1 — `test_cli_kv_bytes_model_requests_only_config_and_index` 두 경우 |
| M2 | 102행 | Q/KV 헤드 비를 반대로 | 2 failed, 36 passed, exit 1 — `test_cli_mha_ratio_json`, `test_cli_mha_ratio_json_without_dtype` |
| M3 | 112행 | `2**30`→`10**9` | 1 failed, 37 passed, exit 1 — `test_cli_budget_gib_json` |
| M4 | 142행 | 표 행 정렬 제거 | 1 failed, 37 passed, exit 1 — `test_cli_kv_bytes_seq_list_table` |
| M5 | 340행 | position 시작값 `+1` 제거 | 1 failed, 37 passed, exit 1 — `test_timing_positions_absolute` |
| M6 | 370행 | 도달 못 한 seq 오류 반환 1→0 | 1 failed, 37 passed, exit 1 — `test_report_kv_errors_if_seq_not_reached` |

생존 뮤턴트는 0개다. 복원 뒤 사본의 `git status`는 비었고 `mie/cli.py` sha256은 `e4c8ac797f777617a6ec364e9f9b62935056dea3d09344b21a9aa1e5f82d278c`로 돌아왔다.

### 지적

높음 0·중간 0·낮음 3.

1. (낮음) 메모 6.3절의 `test_cache_nbytes_equals_formula`와 `test_prealloc_allocated_vs_used`가 없다. F54 보고서가 범위 밖으로 넘긴 항목이고 F62는 기능 추가를 받지 않는 병합 티켓이므로 병합 회귀는 아니지만, 이제 구현체가 있으니 후속 티켓에서 추가하는 것이 좋다.
2. (낮음) 저자 보고서 22행은 `tests/private_name_hashes.txt`가 639행이라고 적었으나 실제 파일은 785행(해시 784개)이다. 해시 파일 개수·다이제스트 고정 시험은 통과하므로 기능 영향은 없고 문서 수치만 바로잡을 사항이다.
3. (낮음) 병합 1 커밋 `e9e67ef`의 메시지에 비공개 도구 이름 낱말이 들어 있다. 저자 보고서 「넘길 것」 1에 이미 기재된 사항이고 이력을 바꾸는 것은 금지 규칙이므로 그대로 두었다. 파일 검사 시험은 통과한다.

### 확인 범위

- 하지 않은 것: GPU 표시 시험 1건(deselected, 기준과 같음)은 돌리지 않았다. F55 갈래는 티켓대로 병합하지 않았다. push·PR·배포는 하지 않았다.
# F64: lab main(F61)과 lab-ch04-qwen(F55) 병합

브랜치: lab-int2(시작 `ea862c0`, F62 APPROVE 끝) · 날짜: 2026-12-15

## 저자 절 (F64)

`ea862c0`에서 두 갈래를 차례로 `git merge --no-ff`로 합쳤다. 병합 3(lab main `c6c5b0a`, F61 CI 실습 명령)은 충돌이 없었다. 병합 4(lab-ch04-qwen `e43bc7e`, F55 2차 APPROVE)는 `mie/cli.py` 세 블록과 `sim/make_vectors.py` 세 블록이 충돌했고, `tests/test_vectors.py`는 자동 병합됐다. 충돌 해결은 아래 「병합 3」·「병합 4」 절에 파일·줄 단위로 적었다. 지시서의 「병합 2」라는 이름은 위 「충돌 해결 (파일·줄 단위)」 절에 이미 써 둔 상태라 이번 두 병합은 3·4로 이어 번호를 매겼다. 새 기능은 더하지 않았고, 한쪽 시험을 지우거나 느슨하게 하지 않았다. lab-ch02-cli(F63)는 리뷰 중이라 넣지 않았다. 저자: 메인 에이전트(구현과 저자 확인까지만 하고, 판정은 다른 창에 맡긴다).

커밋(새 커밋만, 경로 지정 `git add`만 사용):

- `d3b6451` merge: lab main 병합(F61 CI 실습 명령, c6c5b0a)
- `1fb8924` merge: lab-ch04-qwen 병합(F55 2차 APPROVE, e43bc7e)
- `38f4d55` fix: 병합으로 들어온 F55 파일의 --json 도움말 낱말 교체(공개 문서 검사)
- (이 보고서 커밋)

### 병합 3: lab main c6c5b0a(F61)

충돌이 없다. `git merge --no-ff`가 자동으로 세 파일을 합쳤다: `.github/workflows/ci.yml`(+11, 4단계 실습 명령에 ch01 실습 1~3단계와 ch03 실습 추가), `tests/test_ci_and_docs.py`(+54, `test_ci_step4_runs_ch01_exercises`·`test_ci_step4_runs_ch03_exercises` 두 시험과 `_ci_step4_section` 헬퍼 추가), `docs/reviews/lab-ci-practice.md`(신규 보고서). F61이 건드린 자리에 F62 갈래가 만져 둔 파일이 없었다.

### 병합 4: lab-ch04-qwen e43bc7e(F55)

충돌은 `mie/cli.py` 세 블록, `sim/make_vectors.py` 세 블록이었다. `tests/test_vectors.py`는 자동 병합됐고, 차이는 주석 한 줄(HEAD 쪽 "브라우저 계산기(JavaScript number)" 문구 유지)뿐이다.

1. `mie/cli.py` 블록 1(해결 전 228~373행): HEAD 측이 비어 있고 theirs 측에 구 ch01 함수 묶음(`_load_model_and_tokenizer`·`_cmd_tokenize`·구버전 `_cmd_generate`·`_cmd_flops`)이 있었다. 갈래에서 `mie/cli.py`를 건드린 커밋은 F46 병합(`6c40c64`) 하나이고, 그 내용은 이미 병합된 트리에 더 최신 형태로 들어 있다. HEAD의 `_cmd_generate`(캐시판, `modes == ["none"]` 분기가 ch01 경로인 HF 모델 순전파를 그대로 실행)·`_resolve_generate_modes`·`_load_engine_and_tokenizer`가 theirs의 구버전 함수들을 모두 포함함을 `git show` 양쪽 파일의 함수 목록과 diff로 대조해 확인했다. HEAD 측(빈 쪽)을 채택해 구버전 함수 묶음을 지웠다. theirs의 `_require_dtype`·`--model` kv-bytes 받기 등 F53·F54 기능은 HEAD가 더 최신 버전으로 갖고 있다.
2. `mie/cli.py` 블록 2(해결 전 670~674행, generate 파서 도움말): HEAD 측을 채택했다("토큰 생성. --cache/--cache-impl로 KV 캐시 판을 고른다"). theirs의 "캐시 없는 토큰 생성(ch01)"은 F53 이전 문구다.
3. `mie/cli.py` 블록 3(해결 전 683~697행, generate 캐시 옵션): HEAD 측을 채택했다. F53의 `--cache`·`--no-cache`·`--cache-impl`(쉼표 목록)·`--interleave`·`--report-kv`·`--seq-list` 여섯 옵션이 살았고, theirs의 구 `--cache-impl choices=["none"]`는 버렸다(포함 범위만 좁히는 구버전이라 기능 손실이 없다).
4. `mie/cli.py` 152행 부근 주석(비공개 도구 이름 낱말): 충돌 블록 밖 자동 병합에서 HEAD 문구("증거 수집 도구")가 유지됐다. theirs 측 낱말은 비공개 이름 해시 목록에 등록되어 있어 공개 저장소 규칙상 HEAD 문구가 맞다.
5. `sim/make_vectors.py` 블록 1·2(해결 전 8~11행, 22~26행): `import numpy as np`의 자리 차이다. HEAD는 `import torch` 앞, theirs는 `mie.sampling` import 뒤. 같은 import를 두 곳 중 어디에 두는지만 다르므로 HEAD 쪽을 채택했다.
6. `sim/make_vectors.py` 블록 3(해결 전 281~287행): 반환 dict의 key 순서 차이다(HEAD는 `sampling.json`이 `roofline.json` 앞, theirs는 반대). 각 파일은 따로 쓰이므로 기능상 같고, HEAD 쪽 순서를 채택했다.
7. 해결 검증: 병합 후 `mie/cli.py`·`sim/make_vectors.py`는 각각 HEAD판과 바이트 단위로 동일했다(diff exit 0). `python3 -c "import ast; ast.parse(...)"`로 구문 검사를 통과했다. F55의 실제 추가분(`mie/model/transformer.py`의 qk_norm·attention_bias 가드, `mie/weights.py` docstring, `bench/run_ch04_alloc_delta.py`, `tests/test_ch04_qwen3_min.py`)은 자동 병합으로 그대로 들어왔다.

### 병합 뒤 공개 문서 검사 적발과 수정 (`38f4d55`)

병합 4 직후 컨테이너 `uv run pytest -m "not gpu"`에서 `tests/test_public_docs.py::test_no_private_document_references` 1건이 실패했다(1 failed, 582 passed, 2 deselected). 적발 지점은 F55 갈래의 `bench/run_ch04_alloc_delta.py` 38행 `--json` 도움말의 비공개 도구 이름 낱말이었다. F55 갈래가 공개 저장소 정리(메인 쪽) 이전 기준에서 나와 들어온 낱말이다. 같은 갈래 보고서와 F61 보고서에는 적발 지점이 없었다. 낱말을 HEAD 문구("증거 수집 도구가 읽는다")로 바꿔 커밋했다(`38f4d55`). 시험을 지우거나 느슨하게 하지 않았다.

## 시험 출력 (F64)

이미지: `docker build -t mie:lab-int2 -f Dockerfile .`(exit 0, 빌드 로그는 로컬 임시 폴더에 받음). 컨테이너 실행은 lab README의 명령(`--user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf`, HF 캐시 마운트)을 따랐고 컨테이너 이름에 브랜치 이름을 넣었다. HF는 토큰 없이 받았고, 컨테이너 안에서는 마운트한 HF 캐시만 썼다. 첫 실행은 `38f4d55` 이전 트리에서 돌렸고(공개 문서 검사 1건 실패, 그 외 전부 통과), 수정 뒤 이미지를 다시 빌드해 아래 결과를 전부 재실행했다.

`uv run pytest -m "not gpu"` 2회(수정 뒤):

```
1회차(컨테이너 mie-lab-int2-f64-test1): ============= 583 passed, 2 deselected in 66.50s (0:01:06) =============  exit=0
2회차(컨테이너 mie-lab-int2-f64-test2): ============= 583 passed, 2 deselected in 70.68s (0:01:10) =============  exit=0
```

`uv run python sim/make_vectors.py --check` 2회(수정 뒤): 각각 exit=0(컨테이너 `mie-lab-int2-f64-vec1`·`vec2`, stdout 없음).

시험 수: 583 passed + 2 deselected = 585 collected. 시작점 `ea862c0`의 576(575 passed + 1 deselected)에서 +9이다. 추가 내역: F61이 `tests/test_ci_and_docs.py`에 더한 시험 정의 2개(`test_ci_step4_runs_ch01_exercises`·`test_ci_step4_runs_ch03_exercises`), F55가 새로 만든 `tests/test_ch04_qwen3_min.py`의 시험 정의 7개(그중 `test_alloc_delta_close_to_formula_gpu` 1개가 `@pytest.mark.gpu`라 deselected). 시험 정의 수는 `git grep -c '^def test_'` 기준 270(`ea862c0`)→279(병합 뒤)로 +9이고, 수집 차이와 같다. 줄어든 시험은 없다. deselected는 기존 GPU 표시 1건에 F55 GPU 표시 1건이 추가된 2건이다.

F55의 Qwen3 시험(모델 파일을 받지 않는 구성: 무작위 config의 HF 대조, 픽스처 index 이름 대응):

```
컨테이너 mie-lab-int2-f64-qwen3: uv run pytest tests/test_ch04_qwen3_min.py -v
→ ============= 6 passed, 1 deselected in 3.16s =============  exit=0 (deselected는 GPU 표시 1건)
```

F61이 CI 4단계에 넣은 명령을 컨테이너에서 그대로 실행(컨테이너 `mie-lab-int2-f64-ci4`, `set -x` 로그):

```
uv run mie generate --temperature 0 --seed 0 --show-ids  (2회 실행 후 stdout diff 비교)  → exit 0
uv run pytest tests/test_ch01_sampling.py tests/test_ch01_generate.py  → 29 passed, exit 0
uv run mie env  → exit 0 (JSON 출력)
uv run mie bench bandwidth --quick  → exit 0 (표 출력)
uv run mie bench gemm --sweep --size-mode llc --quick  → exit 0 (표 출력)
uv run mie kv-bytes --layers 30 --kv-heads 3 --head-dim 64 --seq 2048 --batch 1 --dtype bf16  → 47185920, exit 0
전체 exit=0
```

메모 6.6절 computed 명령 5개(컨테이너 `mie-lab-int2-f64-cmds`, `EVIDENCE_TABLE_DIR` 지정):

```
c1 mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --seq-list "16,32,48,64" --batch 1 --dtype bf16 --table-out kv_bytes.json
   → exit 0, 표 4행(16→368640 B, 32→737280 B, 48→1105920 B, 64→1474560 B)
c2 mie kv-bytes --config tests/fixtures/configs/qwen3-8b/config.json --seq-list "1024,...,40960" --batch 1 --dtype bf16 --table-out kv_bytes.json
   → exit 0, 표 7행(1024→150994944 B ~ 40960→6039797760 B)
c3 mie kv-bytes --config tests/fixtures/configs/qwen3-0.6b/config.json --head-dim-check --dtype bf16 --table-out head_dim.json
   → exit 0, explicit 128/114688 B, derived 64/57344 B
c4 mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --mha-ratio --json
   → exit 0, {"value": 3, "unit": "배"}
c5 mie kv-bytes --config tests/fixtures/configs/qwen3-8b/config.json --dtype bf16 --budget-gib 24 --json
   → exit 0, {"value": 63668, "unit": "token"}
전체 exit=0
```

공개 문서 검사(`uv run pytest tests/test_public_docs.py -q`, 보고서 파일을 이미지에 마운트해 실행)를 여섯 번 돌렸다(컨테이너 `mie-lab-int2-f64-docs`~`docs6`): 여섯 회차 모두 `197 passed`, exit 0이다. 1~5회차는 이 문단과 「속도 기록 (F64)」이 확정되기 전 텍스트로 돌렸고, 6회차는 커밋 직전 최종 텍스트(이 문장과 정정된 속도 기록을 포함)로 돌렸다. 6회차 이후 이 파일은 고치지 않는다.

## 넘길 것 (F64)

1. `38f4d55` 이전 커밋 `1fb8924`(병합 4)의 트리에는 `bench/run_ch04_alloc_delta.py` 38행에 비공개 도구 이름 낱말이 들어 있다. 병합 커밋을 만들기 전에 적발할 수 있었다면 좋았으나, 공개 문서 검사 시험이 이미 그 낱말을 잡도록 되어 있어 첫 시험 실행에서 적발되고 다음 커밋에서 고쳤다. 히스토리 갱신은 금지 규칙이라 그대로 두는다.
2. 지시서 범위(두 차례 병합, 충돌 해결 기록, pytest 2회, `--check` 2회, CI 4단계 명령, Qwen3 시험, computed 명령 5개)는 전부 채웠다. 그 외 넘길 것은 없다.

## 질문 (F64)

없음. 멈출 조건(한쪽 시험을 지우거나 느슨하게 해야만 녹색이 되는 경우)에 걸리지 않았다. 충돌 해결에서 두 갈래의 기능을 모두 살렸고, 공개 저장소 표기 정리(비공개 도구 이름 제거)만 HEAD 쪽 규칙으로 유지했다.

## 속도 기록 (F64)

- 시작: 2026-12-15 약 05:35 UTC(지시서 확인. 병합 3 커밋 `d3b6451`은 05:39:18 UTC)
- 끝: 2026-12-15 05:50 UTC(보고서 최종 커밋 `36bacc0`, 05:50:40 UTC. 시각 정정 커밋은 그 뒤)
- 끊긴 턴 수: 0(한 턴에서 계속 이어 감. 셸 권한 거부 1회(`rm` 사용 명령)가 있었으나 금지 목록대로 `mv`로 다시 보내 즉시 해결했다)

## 독립 확인 r1 (F64)

확인 대상은 작업 폴더의 `1355eb1`(기준 `ea862c0`)이다. 새 사본을 `$HOME/tmp/` 아래에 따로 두고 시험과 뮤턴트를 돌렸으며, 저자 작업 폴더는 이 절을 더하는 커밋 밖에 건드리지 않았다. 시험은 이미지 `mie:lab-int2`에 사본의 변이 파일을 읽기 전용으로 덮어 씌워 컨테이너 안에서 실행했다.

### 메모 대조

- 메모 6.6절 computed 명령 5개를 컨테이너에서 그대로 실행해 모두 exit 0을 받았고 값도 메모와 같았다: c1 4행(368640·737280·1105920·1474560 B), c2 7행(150994944 B~6039797760 B), c3 explicit 128/114688 B·derived 64/57344 B, c4 `{"value": 3, "unit": "배"}`, c5 `{"value": 63668, "unit": "token"}`.
- 메모 6.2·6.3의 Qwen3 범위는 `mie/model/transformer.py`의 `qk_norm`(투영 뒤·RoPE 앞)과 `.bias` 체크포인트 거절 가드, `mie/weights.py`의 이름 대응, `bench/run_ch04_alloc_delta.py` 진입점으로 들어 있다. `tests/test_ch04_qwen3_min.py`에는 메모 6.3의 `test_cli_generate_device_default_cpu`·`test_cli_generate_device_cuda_unavailable_errors` 두 시험이 없는데, F55 지시서가 `mie/cli.py` 수정을 금지한 결과이고 F55 보고서와 이 문서의 F55 독립 확인 절에 사유가 있다. 대신 `.bias` 가드 시험 `test_attention_bias_checkpoint_errors`가 더해져 있다.
- 호환: `mie/cli.py`의 `_resolve_config_mode`·`_resolve_generate_modes`·`_parse_seq_list`·`_kv`·`_cmd_kv_bytes`·`_cmd_generate`와 `sim/make_vectors.py`의 `build`·`main` 시그니처는 메모 6.2·6.6의 명령으로 실측한 동작과 같다.

### 병합 확인

- `d3b6451`(부모 `ea862c0`·`c6c5b0a`): `git show --cc`에 파일과 hunk가 없다(충돌 없는 자동 병합). 시험 함수 정의 수는 `ea862c0` 270→`d3b6451` 272(+2), `c6c5b0a` 246→272(+26)로 양쪽 부모와 맞다. 첫 부모 대비 더한 시험은 `test_ci_step4_runs_ch01_exercises`·`test_ci_step4_runs_ch03_exercises` 2개이고 뺀 시험은 없다.
- `1fb8924`(부모 `d3b6451`·`e43bc7e`): `git show --cc`에 `mie/model/transformer.py` 1개 파일이 조합 diff로 보인다. 첫 부모에는 없는 F55의 `qk_norm`·`.bias` 가드와 둘째 부모에는 없는 캐시(`cache.append`, `attention_cached`)가 서로 겹치지 않아 자동 병합으로 함께 남은 것이다. 시험 함수 정의 수는 `d3b6451` 272→`1fb8924` 279(+7), `e43bc7e` 227→279(+53, −1)로 맞다. 첫 부모 대비 더한 시험 7개는 `test_qwen3_tiny_random_matches_hf`, `test_qwen3_qk_norm_before_rope`, `test_qwen3_8b_weight_names_cover_index`, `test_attention_bias_checkpoint_errors`, `test_alloc_delta_cuda_unavailable_errors`, `test_alloc_delta_record_shape`, `test_alloc_delta_close_to_formula_gpu`다. 둘째 부모 대비 뺀 시험 1개는 `test_readme_records_history_cleanup`인데, 첫 부모의 `test_public_docs.py`가 같은 뜻을 반대로 고정한 `test_readme_has_no_history_justification`으로 바꿔 둔 것이므로 시험 완화가 아니라 최신 규칙 채택이다.
- 충돌 파일 3개(`mie/cli.py`, `sim/make_vectors.py`, `tests/test_vectors.py`)은 병합 결과가 `d3b6451`판과 바이트 단위로 같다(`git diff --quiet d3b6451 1fb8924 -- <파일>`이 각각 exit 0). 따라서 두 파일의 기능(캐시 판·report-kv·seq-list 표·make_vectors 5파일)이 모두 살아 있고 F55의 구버전 함수 묶음과 구 옵션은 들어오지 않았다.

### 실측 명령과 결과

- 새 사본에서 `uv run pytest -m "not gpu"` 2회(컨테이너 `mie-lab-F64-check-test1`·`test2`): `583 passed, 2 deselected in 75.56s` exit 0, `583 passed, 2 deselected in 70.97s` exit 0.
- 새 사본에서 `uv run python sim/make_vectors.py --check` 2회(컨테이너 `mie-lab-F64-check-vec1`·`vec2`): 각각 exit 0, stdout 없음.
- `uv run pytest tests/test_ch04_qwen3_min.py -v`(컨테이너 `mie-lab-F64-check-qwen3`): `6 passed, 1 deselected in 3.21s` exit 0(deselected는 GPU 표시 1건).
- `.github/workflows/ci.yml` 4단계 명령을 컨테이너에서 그대로 실행: `mie generate --temperature 0 --seed 0 --show-ids` 2회 출력 diff exit 0, `pytest tests/test_ch01_sampling.py tests/test_ch01_generate.py` 29 passed exit 0, `mie env` exit 0, `mie bench bandwidth --quick` exit 0, `mie bench gemm --sweep --size-mode llc --quick` exit 0, `mie kv-bytes --layers 30 --kv-heads 3 --head-dim 64 --seq 2048 --batch 1 --dtype bf16` → `47185920` exit 0.
- 변경 경로 `ea862c0..HEAD`는 9개(`.github/workflows/ci.yml`, `bench/run_ch04_alloc_delta.py`, `docs/reviews/lab-ch04-qwen.md`, `docs/reviews/lab-ci-practice.md`, `docs/reviews/lab-int2.md`, `mie/model/transformer.py`, `mie/weights.py`, `tests/test_ch04_qwen3_min.py`, `tests/test_ci_and_docs.py`)이고 두 병합과 보고 커밋 밖의 변경은 0건이다. `git diff --shortstat ea862c0..HEAD`는 `9 files changed, 1009 insertions(+), 1 deletion(-)`이다.

### 뮤턴트 실측

사본의 `mie/cli.py`에 9개, `sim/make_vectors.py`에 9개, 모두 18개를 하나씩 넣고 컨테이너에서 `uv run pytest -x -q`로 시험을 돌렸다. `mie/cli.py` 뮤턴트는 `tests/test_cli.py`, `tests/test_ch03_cli.py`, `tests/test_ch04_kv_bytes.py`, `tests/test_ch04_cache_impl.py`를, `sim/make_vectors.py` 뮤턴트는 `tests/test_vectors.py`, `tests/test_ch01_sampling.py`, `tests/test_ch02_attention_matrix.py`를 돌렸다. 변이마다 `git show HEAD:<경로>`로 복원하고 `git status --porcelain`이 빈 것을 확인했다. 결과의 시험 수는 `-x`로 멈춘 시점까지의 통과·실패 수다.

| 번호 | 파일 | 변이 | 결과 |
|---|---|---|---|
| C1 | mie/cli.py | `_resolve_config_mode`의 `with_index=True`→`False` | 죽음 — `test_cli_kv_bytes_model_requests_only_config_and_index`, 1 failed, 50 passed |
| C2 | mie/cli.py | 예산 GiB 환산 `2**30`→`10**9` | 죽음 — `test_cli_budget_gib_json`, 1 failed, 58 passed |
| C3 | mie/cli.py | `--head-dim-check` 파생값 `hidden_size // heads`→`cfg.head_dim` | 죽음 — `test_cli_head_dim_table_two_rows`, 1 failed, 53 passed |
| C4 | mie/cli.py | `--seq-list` 표 행 정렬 제거 | 죽음 — `test_cli_kv_bytes_seq_list_table`, 1 failed, 52 passed |
| C5 | mie/cli.py | `_parse_seq_list` 구분자 `,`→`;` | 죽음 — `test_cli_kv_bytes_seq_list_table`, 1 failed, 52 passed |
| C6 | mie/cli.py | `_resolve_generate_modes`의 `--cache` 판을 `none`으로 | 죽음 — `test_cli_report_kv_two_lines_equal`, 1 failed, 69 passed |
| C7 | mie/cli.py | `--mha-ratio` 정수 변환 제거 | 죽음 — `test_cli_mha_ratio_json`, 1 failed, 56 passed |
| C8 | mie/cli.py | `--report-kv` 도달 실패 반환값 1→0 | 죽음 — `test_report_kv_errors_if_seq_not_reached`, 1 failed, 72 passed |
| C9 | mie/cli.py | kv-bytes JSON 단위 `B`→`bytes` | 죽음 — `test_kv_bytes_json_last_line`, 1 failed, 11 passed |
| V1 | sim/make_vectors.py | `--check` 불일치 반환값 1→0 | 죽음 — `test_check_fails_after_one_byte_change`, 1 failed, 1 passed |
| V2 | sim/make_vectors.py | 생성기가 모르는 낡은 파일 검사 제거 | 죽음 — `test_check_fails_on_extra_file`, 1 failed, 9 passed |
| V3 | sim/make_vectors.py | `_doc`의 `version` 1→2 | 죽음 — `test_committed_vectors_match_regeneration`, 1 failed |
| V4 | sim/make_vectors.py | `top-p-0.9` case의 p 0.9→0.8 | 죽음 — `test_committed_vectors_match_regeneration`, 1 failed |
| V5 | sim/make_vectors.py | 토큰당 case의 `func`를 `kv_breakdown`으로 | 죽음 — `test_committed_vectors_match_regeneration`, 1 failed |
| V6 | sim/make_vectors.py | `_attn_case`에서 인과 마스크 제거 | 죽음 — `test_committed_vectors_match_regeneration`, 1 failed |
| V7 | sim/make_vectors.py | `_json_logits`에서 `-inf`를 `null`로 바꾸는 처리 제거 | 죽음 — `test_committed_vectors_match_regeneration`, 1 failed |
| V8 | sim/make_vectors.py | `_dump`의 끝 줄바꿈 제거 | 죽음 — `test_committed_vectors_match_regeneration`, 1 failed |
| V9 | sim/make_vectors.py | `ATTN_SEED` 20261215→20261214 | 죽음 — `test_committed_vectors_match_regeneration`, 1 failed |

생존 뮤턴트는 0개다. 복원 뒤 사본의 `mie/cli.py` sha256은 `e4c8ac797f777617a6ec364e9f9b62935056dea3d09344b21a9aa1e5f82d278c`, `sim/make_vectors.py` sha256은 `67bd8009a2304d2dfff762b9b92d640ae4106c1cd6d93332d96ed1de1283d2f3`이고 두 값 모두 확인 대상 작업 폴더의 파일과 같다.

### 지적

높음 0·중간 0·낮음 2.

1. (낮음) 병합 4 커밋 `1fb8924`의 트리에는 `bench/run_ch04_alloc_delta.py` 38행에 비공개 도구 이름 낱말이 들어 있다. `38f4d55`에서 고쳤고 현재 트리의 공개 문서 검사 시험은 통과한다. 이력은 바꾸지 않았고 저자 보고서 「넘길 것」 1에 이미 적혀 있다.
2. (낮음) 메모 6.3절의 `test_cli_generate_device_default_cpu`·`test_cli_generate_device_cuda_unavailable_errors` 두 시험이 `tests/test_ch04_qwen3_min.py`에 없다. F55 지시서가 `mie/cli.py` 수정을 금지한 결과이고 F55 보고서에 사유가 있으며, 이번 병합으로 새로 줄어든 시험은 아니다. 후속 티켓에서 보강하는 것이 좋다.

### 확인 범위

- GPU 표시 시험 2건은 돌리지 않았다(`-m "not gpu"` 실행의 deselected와 같다).
- 뮤턴트는 사본에서 위 대상 시험 묶음만 돌려 죽음을 확인했고 변이마다 전체 시험을 돌리지는 않았다.
- push·병합·배포는 하지 않았고 저자 작업 폴더에는 이 절 추가 커밋만 했다.
- 이 절을 커밋한 뒤 같은 이미지에서 `uv run pytest -m "not gpu"`를 1회 더 실행해 녹색을 확인한다(결과는 판정 보고에 적는다).

# F68: lab-int2에 lab-ch02-cli(F63)를 더한다

브랜치: lab-int2(시작 `bbf1e7e`, F64 APPROVE 끝) · 날짜: 2026-12-15

## 저자 절 (F68)

`bbf1e7e`에서 `git merge --no-ff c546c68`(lab-ch02-cli, F63 2차 APPROVE)을실행했다. 충돌이 없어 `mie/cli.py`가 자동 병합됐고, 들어온 파일은 `mie/cli.py`(변경)·`tests/test_ch02_cli.py`(신규)·`docs/reviews/lab-ch02-cli.md`(신규) 셋이다. 새 기능은 더하지 않았고, 한쪽 시험을 지우거나 느슨하게 하지 않았다. 지시서의 「병합 3」이라는 이름은 위 F64 절의 「병합 3」·「병합 4」(lab main, lab-ch04-qwen)가 이미 써 둔 상태라 이번 병합은 5로 이어 번호를 매겼다. 저자: 메인 에이전트(구현과 저자 확인까지만 하고, 판정은 다른 창에 맡긴다).

커밋(새 커밋만, 경로 지정 `git add`만 사용):

- `fd90d28` merge: lab-ch02-cli 병합(F63 2차 APPROVE, c546c68)
- (이 보고서 커밋)

### 병합 5: lab-ch02-cli c546c68(F63)

충돌이 없다. `git merge --no-ff`가 `mie/cli.py`를 자동 병합했고, 나머지 두 파일은 신규 추가라 충돌이 될 수 없었다. 겹칠 수 있다고 지시서가 적힌 세 자리(`mie/cli.py`·`mie/generate.py`·`tests/`)를 각각 대조했다.

1. `mie/cli.py`: 양쪽 갈래의 변경 영역이 겹치지 않았다. F63 측 변경은 `_cmd_generate`의 `--engine` 가드(병합 후 323~327행)와 `modes == ["none"]` 분기의 mie/HF 갈래(387~398행), `_cmd_attn_dump` 함수(428행부터), generate 파서의 `--engine` 인자와 `attn-dump` 하위 명령(585~618행)이었다. HEAD 측 변경은 `_resolve_config_mode`의 `--model` 받기·`_require_dtype`·`_cmd_kv_bytes`의 `--table-out`·kv-bytes 파서(32~160행, 531~547행)로, 서로 다른 함수와 파서 블록만 건드렸다. 병합 결과에서 F63의 `--engine`·`attn-dump`과 HEAD의 kv-bytes `--model`·`--table-out`이 모두 살아 있음을 `grep -n`으로 확인했다.
2. `mie/generate.py`: F63 갈래는 이 파일을 건드리지 않았다(`git diff --stat 0d1488f..c546c68`에 없다).
3. `tests/`: F63 갈래는 `tests/test_ch02_cli.py` 신규 파일만 더했다(기존 시험 파일 수정 없음). HEAD 측이 건드린 `tests/test_cli.py` 등은 F63이 만지지 않아 겹치지 않았다.
4. 공개 문서 규칙: F63이 추가한 텍스트에 비공개 이름 낱말이 없음을 컨테이너 시험(`tests/test_public_docs.py` 포함 전체 pytest) 통과로 확인했다. 별도 낱말 수정 커밋은 필요하지 않았다.

## 시험 출력 (F68)

이미지: `docker build -t mie:lab-int2 -f Dockerfile .`(exit 0, 빌드 로그는 로컬 임시 폴더에 받음). 컨테이너 실행은 lab README의 명령(`--user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf`, HF 캐시 마운트)을 따랐고 컨테이너 이름에 브랜치 이름을 넣었다(`mie-lab-int2-f68-<용도>`). HF는 토큰 없이 받았고, 컨테이너 안에서는 마운트한 HF 캐시만 썼다. 모든 명령은 병합 커밋 `fd90d28` 트리에서 돌렸고 종료 코드는 파일로 받아 확인했다.

`uv run pytest -m "not gpu"` 2회:

```
1회차(mie-lab-int2-f68-pytest1): ================= 588 passed, 2 deselected in 71.05s (0:01:11) =================  exit=0
2회차(mie-lab-int2-f68-pytest2): ================= 588 passed, 2 deselected in 73.15s (0:01:13) =================  exit=0
```

시험 수는 F64 보고서의 583에서 588로 늘었다. 늘어난 5개는 F63의 `tests/test_ch02_cli.py`(`test_generate_engine_mie_matches_ch01`·`test_cli_attn_dump_rows_sum_to_one`·`test_cli_attn_dump_matches_hf_attentions`·`test_generate_engine_rejects_unknown_choice`·`test_engine_hf_with_cache_is_error`)이다. 줄어든 시험은 없다.

`uv run python sim/make_vectors.py --check` 2회: 둘 다 exit 0, 표준 출력·표준 에러 없음(`--check`는 성공 시 출력이 없는 동작이고, 불일치가 있으면 stderr에 `vectors mismatch:` 행과 함께 exit 1을 낸다, `sim/make_vectors.py` 289~300행).

ch02 실습 2·3단계:

| 명령 | exit |
|---|---|
| `mie generate --engine mie` | 0 (생성 텍스트 출력) |
| `mie attn-dump --layer 0 --head 0` | 0 (첫 행 `layer 0 head 0`, 뒤로 프롬프트 토큰 수만큼 행, 각 행 합 1이고 pos+1 이후 값은 0) |

ci.yml 4단계 명령(같은 실행 서식):

| 명령 | exit |
|---|---|
| `mie generate --temperature 0 --seed 0 --show-ids` | 0 |
| 위 명령 두 번 실행 뒤 `diff`(컨테이너 안) | 0 |
| `pytest tests/test_ch01_sampling.py tests/test_ch01_generate.py` | 0 (29 passed) |
| `mie env` | 0 |
| `mie bench bandwidth --quick` | 0 |
| `mie bench gemm --sweep --size-mode llc --quick` | 0 |
| `mie kv-bytes --layers 30 --kv-heads 3 --head-dim 64 --seq 2048 --batch 1 --dtype bf16` | 0 (`47185920`) |

메모 6.6절 computed 명령 5개(`--table-out`은 `EVIDENCE_TABLE_DIR`을 임시 폴더로 마운트):

| # | 명령 | exit | 값 |
|---|---|---|---|
| 1 | `mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --seq-list 16,32,48,64 --batch 1 --dtype bf16 --table-out kv_bytes.json` | 0 | 16→368640, 32→737280, 48→1105920, 64→1474560 B |
| 2 | `mie kv-bytes --config tests/fixtures/configs/qwen3-8b/config.json --seq-list 1024,…,40960 --batch 1 --dtype bf16 --table-out kv_bytes.json` | 0 | 1024→150994944 … 40960→6039797760 B |
| 3 | `mie kv-bytes --config tests/fixtures/configs/qwen3-0.6b/config.json --head-dim-check --dtype bf16 --table-out head_dim.json` | 0 | explicit 128→114688, derived 64→57344 B/token |
| 4 | `mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --mha-ratio --json` | 0 | `{"value": 3, "unit": "배"}` |
| 5 | `mie kv-bytes --config tests/fixtures/configs/qwen3-8b/config.json --dtype bf16 --budget-gib 24 --json` | 0 | `{"value": 63668, "unit": "token"}` |

지연 실측 명령(종료 코드 0 확인):

- 지시서 명령은 `mie generate --cache-impl none,cat,prealloc --interleave --warmup 0 --repeat 2 --timing`으로 적혀 있으나, 설치본은 `--timing`을 `--table-out`과 세트로만 받는다(`mie/cli.py` 635행 `--timing은 --table-out과 함께 써야 하다`). 메모도 `--timing`을 `--table-out`과 짝으로 명령한다(메모 119·224·737행). F64 보고서의 c6도 `--table-out`을 붙여 돌렸다. 그래서 가장 보수적인 쪽으로 메모 형태 그대로 `--table-out cache_impl.json`을 붙여 실행했다: exit 0, 표 열 `position`·`mode`·`n`·`median`·`max`, 189행(판 `none`·`cat`·`prealloc` × 63행), `n=2`. `--table-out` 없이 지시서 명령 그대로 돌리면 exit 2(인자 오류)이다.

## 넘길 것 (F68)

1. 지시서의 지연 명령에 `--table-out`이 빠져 있다. 설치본(`mie/cli.py` 635행)과 메모(119·224·737행)는 `--timing`에 `--table-out`을 필수로 짝지어 둔다. 다음 티켓부터는 명령에 `--table-out <이름>`을 적는 편이 맞다.
2. 지시서의 「병합 3」 절 이름은 F64 절이 이미 3·4를 써 두어 5로 이어 매겼다. 보고서 안 두 곳(저자 절, 「병합 5」 제목)에 사유를 적었다.

## 질문 (F68)

없다.

## 속도 기록 (F68)

- 시작: 2026-12-15 약 06:00 UTC(지시서 읽기), 끝: 이 보고서 커밋 시각(`git log`의 끝 커밋 시각을 따른다).
- 끊긴 턴: 0회.
- 컨테이너 실측 19회(이미지 빌드 1회 포함) 전부 exit 0.

## 독립 확인 r1 (F68)

확인 대상은 작업 폴더의 `fd90d28`(기준 `bbf1e7e`, F64 APPROVE 끝)이다. 새 사본을 `$HOME/tmp/` 아래에 따로 두고 시험·뮤턴트·명령을 돌렸으며, 저자 작업 폴더는 이 절을 더하는 커밋 밖에 건드리지 않았다. 컨테이너는 사본의 바뀐 코드 파일을 읽기 전용으로 덮어 쓰는 `mie:lab-F68-check-1` 이미지를 썼고, 네 파일(`sim/attention_matrix.py`, `mie/model/attention.py`, `mie/model/layers.py`, `mie/cli.py`)의 md5가 사본과 이미지에서 같음을 먼저 확인했다.

판정: **APPROVE** (높음 0·중간 0·낮음 1)

### 병합과 범위 확인

- 병합 `fd90d28`은 부모 `bbf1e7e`(lab main)·`c546c68`(lab-ch02-cli)이고, `git show --cc`에 결합 diff가 없다. 충돌 없이 자동 병합됐다.
- 기준 대비 병합이 더한 경로는 3개(`docs/reviews/lab-ch02-cli.md` 신규, `mie/cli.py` 변경, `tests/test_ch02_cli.py` 신규)이고 허용 경로 밖은 0개다.
- `mie/cli.py`는 기준 대비 +75/−6로, F63의 `--engine` 가드(323~326행), mie/HF 분기(387행), 신규 `_cmd_attn_dump`(428행), generate·attn-dump 서브파서(585·614행)가 들어왔다.
- 시험 정의 수는 `git grep '^def test_'` 기준 279(`bbf1e7e`)→284(`fd90d28`)로, 늘어난 5개는 새 파일 `tests/test_ch02_cli.py`의 정의다. 줄어든 시험은 없다.
- `tests/test_ch02_cli.py`는 blob `e49b944`로 F63 부모와 현재가 동일하다. 병합이 이 파일을 손상하지 않았다.

### 시험과 명령 실측

컨테이너 `uv run pytest -m "not gpu"` 2회:

```
1회차(컨테이너 mie-lab-F68-check-test1): 588 passed, 2 deselected in 77.07s exit=0
2회차(컨테이너 mie-lab-F68-check-test2): 588 passed, 2 deselected in 74.33s exit=0
```

`uv run python sim/make_vectors.py --check` 2회: 각각 exit=0(표준 출력 없음, 벡터 일치).

ch02 실습·ci.yml 4단계·메모 6.6절 computed 5개를 컨테이너에서 그대로 실행해 종료 코드를 확인했다.

| 구분 | 명령 | 결과 |
|---|---|---|
| ch02 실습 | `mie generate --engine mie`, `mie attn-dump --layer 0 --head 0` | 둘 다 exit 0 |
| ci.yml 4단계 | generate temp0 greedy, 생성 반복 동일성 diff, ch01 시험 2파일, mie env, bench bandwidth --quick, bench gemm --sweep --size-mode llc --quick, kv-bytes 직접 세기 | 7개 전부 exit 0 |
| computed 5개 | c1~c5 kv-bytes | 5개 전부 exit 0 |

생성 반복 동일성은 같은 명령을 두 번 돌려 stdout을 diff한 결과다. exit 0으로 두 출력이 완전 일치했다. computed 5개의 확인 값: c1 표 4행(16→368640, 32→737280, 48→1105920, 64→1474560 B), c2 표 7행(1024→150994944 … 40960→6039797760 B), c3 explicit 128/114688 B·derived 64/57344 B, c4 `{"value": 3, "unit": "배"}`, c5 `{"value": 63668, "unit": "token"}`. `--table-out` 파일 `kv_bytes.json`·`head_dim.json`은 열쇠·칸 구조의 유효한 JSON으로 생성됐다.

### 뮤턴트 실측

핵심 계산 함수 7개와 충돌 파일 `mie/cli.py` 5곳에 뮤턴트 12개를 하나씩 넣어 사본에서 컨테이너를 돌려 시험이 죽는지 확인하고 매번 복원했다. rc=1(실제 단언 실패)을 죽음으로 보고, arg 파싱 오류(exit 4)는 죽음에서 제외했다.

| 번호 | 위치 | 변이 | 죽음 시험 |
|---|---|---|---|
| M1 | sim/attention_matrix.py | scaled_dot_scores의 나눗셈을 곱셈으로 | test_ch02_attention_matrix |
| M2 | mie/model/attention.py | causal 마스크의 -inf를 0으로 | test_ch02_attention_matrix |
| M3 | mie/model/attention.py | softmax_rows의 온도를 2배 | test_ch02_attention_matrix |
| M4 | mie/model/layers.py | repeat_kv의 reshape 개수 | test_ch02_attention |
| M5 | mie/model/layers.py | rotate_half의 부호 제거 | test_ch02_rope |
| M6 | mie/model/attention.py | attention_naive의 스케일 | test_ch02_attention |
| M7 | mie/model/layers.py | group_kv_heads의 //를 *로 | test_ch02_attention_matrix |
| C1 | mie/cli.py | HF 가드를 if False로 | test_engine_hf_with_cache_is_error |
| C2 | mie/cli.py | attn-dump의 kv_head //를 %로 | test_cli_attn_dump_matches_hf_attentions |
| C3 | mie/cli.py | attn-dump 구분자를 tab→space | test_cli_attn_dump_rows_sum_to_one |
| C4 | mie/cli.py | mie forward 인자 2개 빠뜨림 | test_generate_engine_mie_matches_ch01 |
| C5 | mie/cli.py | --engine choices에 other 추가 | test_generate_engine_rejects_unknown_choice |

생존 뮤턴트는 0개다. 복원 뒤 사본의 `git status`는 비었고, 네 바뀐 파일의 md5는 baked 값과 동일했다(`sim/attention_matrix.py` 20470f5, `mie/model/attention.py` 4de3b17, `mie/model/layers.py` febdb19, `mie/cli.py` 7708659).

### 지적

낮음 1. 지시서의 지연 명령 `mie generate --cache-impl none,cat,prealloc --interleave --warmup 0 --repeat 2 --timing`은 설치본이 거둔다(`mie/cli.py` 635행 `--timing은 --table-out과 함께 써야 하다`). `--table-out` 없이 지시서 그대로 돌리면 exit 2(인자 오류)이고, 붙이면 exit 0이다. 저자 보고서 「넘릴 것」 1에 이미 적힌 항목으로, 이 창에서도 실측해 옳음을 확인했다. 다음 티켓부터는 명령에 `--table-out <이름>`을 적는 편이 맞다.

### 확인 범위

- 하지 않은 것: GPU 표시 시험 2건(deselected)은 돌리지 않았다. push·병합·배포는 하지 않았다.
- 뮤턴트는 각 대상 시험 묶음만 돌려 죽음을 확인했고 변이마다 전체 시험을 돌리지는 않았다.
- 이 절을 커밋한 뒤 같은 이미지에서 `uv run pytest -m "not gpu"`를 1회 더 실행해 녹색을 확인한다(결과는 판정 보고에 적는다).
