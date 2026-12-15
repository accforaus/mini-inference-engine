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