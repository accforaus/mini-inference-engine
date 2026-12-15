# lab-ch04-calc 작업 보고서 (F54)

브랜치: lab-ch04-calc(시작 edf51d5, lab-int1) · 날짜: 2026-12-15 · 티켓: F54

## 저자 절

F54 범위(kv-bytes CLI 옵션, cost/memory 확인, Qwen3-8B fixture 확인, test_ch04_kv_bytes.py 나머지)를
구현하고 저자 확인까지 했다. 판정은 하지 않는다(독립 확인은 다른 창에 맡긴다).
저자: 메인 에이전트.

커밋(모두 새 커밋, 경로 지정 `git add`만 사용):

- `8e92c12` merge: lab-ch01-rest 병합(F46 APPROVE, 0c297e6) — 충돌 3파일, 아래 「병합 충돌 해결」 절
- `2a939c3` merge: lab-ch02 병합(F47 APPROVE, 9107d71) — 충돌 2파일, 같은 절
- `c00dbf6` test: kv-bytes --model·--table-out·dtype 없는 --mha-ratio RED 시험 4개
- `9307784` feat: kv-bytes에 --model·--table-out 추가, --dtype은 값 세는 모드에서만 필수 (GREEN)
- (이 보고서 커밋)

### 만든 것과 고친 것

- `mie/cli.py`(kv-bytes 부분만 고침, generate/tokenize/flops/bench 쪽은 건드리지 않음):
  - `--model <repo>`: models.toml 키 또는 repo 이름을 받는다. `mie.models.snapshot(name, config_only=True, with_index=True)`로
    고정 revision에서 config.json과 model.safetensors.index.json만 받는다(가중치는 받지 않는다, 토큰도 쓰지 않는다).
    `--config`·`--layers/--kv-heads/--head-dim`와 함께 쓰면 오류로 끝낸다. 정수 인자 방식은 그대로 둔다.
  - `--table-out <이름>`: `--seq-list` 표(열 `seq`, `bytes`, 행은 seq 오름차순)와 `--head-dim-check` 표
    (열 `head_dim_source`, `head_dim`, `bytes_per_token`, 행 순서 explicit·derived)를
    `$EVIDENCE_TABLE_DIR/<이름>`에 `mie.report.write_table`로 쓴다. 표가 없는 모드(--seq, --mha-ratio,
    --budget-gib)에 주면 오류다. stdout 출력 형식은 기존(탭 구분) 그대로 유지하고 파일만 더 쓴다.
    stdout의 행 순서는 입력 순서를 유지하고, 표 파일만 메모 6.3절 단언대로 seq 오름차순으로 정렬한다.
  - `--dtype`: 필수에서 선택으로 바꿨다. 값을 세는 모드(--seq, --seq-list, --budget-gib, --head-dim-check)에서
    빠지면 `parser.error("--dtype이 필요하다")`로 끝낸다(종료 코드 2, 기존 argparse 필수 인자 실패와 동일).
    `--mha-ratio`은 dtype을 쓰지 않으므로 없어도 동작한다. 근거: 메모 6.6절의 mha-ratio 레코드 명령이
    `--dtype` 없이 적혀 있고(`mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --mha-ratio --json`),
    메모 6.3절 `test_cli_mha_ratio_json`의 명령에도 dtype이 없다. 기존 설치본은
    `mie/cli.py:203`(병합 전)에서 `required=True`였다. 모든 기존 호출부는 dtype을 주므로 동작 변화는 없다.
  - 오류 메시지: "--mha-ratio, --budget-gib, --head-dim-check는 --config가 필요하다"를
    "--config 또는 --model이 필요하다"로 고쳤다. 이 메시지를 단언하는 시험은 없다(grep 확인).
- `mie/models.py`: `snapshot`에 키워드 인자 `with_index: bool = False`를 더했다.
  config_only 경로에서 `allow_patterns`가 `["config.json", "model.safetensors.index.json"]`이 된다.
  기본값은 기존 동작과 같다(`test_models.py`의 가짜 snapshot_download 단언과 양립).
- `mie/cost/memory.py`: 고치지 않았다. 목표에 적힌 ModelConfig를 받는 함수
  (`kv_bytes_for`, `kv_bytes_per_token`, `weight_bytes`, `max_context_for_budget`, 상수 `KV_REPORT_SEQS`·`SEQ_QWEN3_8B`)가
  이미 있고 계산이 전부 `sim.kv_cache`를 부른다(파일:줄 memory.py:29-58). 이번에 새로 만들 것이 이미 준비된 상태였다.
- `tests/test_ch04_kv_bytes.py`: 메모 6.3절 중 이 파일 범위에서 빠져 있던 시험 4개를 더했다(RED 4개 확인 후 GREEN).
  - `test_cli_kv_bytes_model_matches_ints`: --model·--config·정수 인자 방식의 출력 바이트가 모두 `47185920`.
  - `test_cli_kv_bytes_seq_list_table`: `--table-out kv_bytes.json`이 열 `seq`·`bytes`, 행 seq 오름차순인 표를 쓴다
    (입력은 "64,16,32"로 뒤섞어서 넣어도 표는 오름차순).
  - `test_cli_head_dim_table_two_rows`: Qwen3-0.6B config으로 explicit(128)·derived(64) 두 행, bytes_per_token이 다르다.
  - `test_cli_mha_ratio_json_without_dtype`: 메모 6.6절 명령대로 dtype 없이 `--mha-ratio --json`이 exit 0과 `{"value": 3}`을 낸다.
    메모 6.3절 표에 없는 이름이지만, 위 --dtype 결정의 고정용이다.
  - 메모 6.3절의 `test_cache_nbytes_equals_formula`, `test_prealloc_allocated_vs_used`는 `ContiguousKVCache`
    (`mie/kv/`)가 필요한데 그건 F53 범위다. 이번 범위에서 뺐고 「넘길 것」에 적는다.

### 확인만 한 것

- `models.toml` qwen3 항목과 메모 6.1절(534행) 대조: `qwen3-8b`(repo `Qwen/Qwen3-8B`, revision
  `b968826d9c46dd6066d109eabc6255188de91218`, apache-2.0, gated false, `config_only` 없음),
  `qwen3-0.6b`(repo `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`, apache-2.0,
  gated false, `config_only = true`). 메모와 같고 F44가 넣은 그대로 두었다. `tests/test_models_toml.py`가
  이미 이 값들을 고정한다(통과 확인).
- `tests/fixtures/configs/qwen3-8b/config.json`, `model.safetensors.index.json`이 고정 revision
  `b968826d9c46dd6066d109eabc6255188de91218`의 원본과 바이트 단위 같은지 확인했다. 토큰 없이
  `https://huggingface.co/Qwen/Qwen3-8B/resolve/<revision>/...`로 받아 `diff`로 비교했고 두 파일 모두
  `IDENTICAL`이었다(수정 없음). sha256:
  - `tests/fixtures/configs/qwen3-8b/config.json`:
    `f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30`
  - `tests/fixtures/configs/qwen3-8b/model.safetensors.index.json`:
    `f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc`
- `vectors/kv_cache.json`에 메모 6.1절·6.8절의 새 case(Qwen3-8B, Qwen3-0.6B 명시 head_dim,
  `kv_bytes_per_token`·`max_context_for_budget` func case, 예산 경계 3개)가 이미 들어 있음을 확인했다
  (이전 티켓 산출물). `test_kv_cache_vectors_match`가 통과한다.

### 안 한 것(범위 밖)

- `mie generate` 쪽 옵션(`--cache/--no-cache`, `--cache-impl`, `--interleave`, `--report-kv` 등),
  `mie/model/`, `mie/generate.py`의 캐시 확장, `mie/kv/`: F53이 만든다. 건드리지 않았다.
  (단, 병합으로 ch01의 `mie/generate.py`·`mie/generate` CLI가 트리에 들어온 것은 지시서 3행의 병합 결과다.)
- 증거 레코드, 태그: 만들지 않았다(지시서 16행).
- `bench/run_ch04_alloc_delta.py`, `bench/run_ch04_equivalence.py`, recordings: F53·후속 범위.

## 병합 충돌 해결 (파일·줄 단위)

지시서대로 두 병합을 각각 `--no-ff`로 했다. F52가 lab-int1에서 같은 병합을 먼저 끝냈고
(merge-base가 이 창의 시작점 edf51d5와 정확히 같음) 그 해결본을 그대로 따랐다.
병합 1의 parents(edf51d5, 0c297e6)·병합 2의 parents(4f8e11f, 9107d71)가 이 창의 대응 지점과 같아서
`git show <lab-int1의 머지커밋>:<파일>`로 충돌 파일을 받아 썼다. 검증: `git diff --stat 9517fdc HEAD`가
출력 없음(두 트리가 바이트 단위 동일).

병합 1 `8e92c12`(0c297e6, ch01 나머지). 충돌 3파일, 영역 위치는 `git merge-file`로 재현한 행 번호:

- `mie/cli.py` 3개 영역:
  - 9~27행(임포트): 이쪽(ch03)의 bench/report/config/cost.memory/stats/sim.kv_cache 임포트와
    그쪽(ch01)의 `mie.cost.memory`·`mie.prompts.FIXED_PROMPT` 임포트가 겹쳤다.
    양쪽 합집합으로 해결(ch03 임포트 유지 + FIXED_PROMPT 추가).
  - 121~329행(함수 본문): 이쪽의 `_kv`·`_parse_seq_list`·`_emit_table`·`_repeat_or_error`·bench 명령 3개와
    그쪽의 `_load_model_and_tokenizer`·`_cmd_tokenize`·`_cmd_generate`·`_cmd_flops`가 겹쳤다.
    양쪽 모두 살렸다(순서는 이쪽 함수 후 그쪽 함수).
  - 355~415행(서브파서 등록): 이쪽의 `bench` 서브파서(bandwidth/gemm/warmup)와 그쪽의
    `tokenize`·`generate`·`flops` 서브파서가 겹쳤다. 양쪽 모두 살렸다.
- `sim/make_vectors.py` 3개 영역:
  - 8~22행(임포트): 이쪽의 `sim.kv_cache` 임포트(3함수)와 그쪽의 torch·`mie.sampling` 임포트가 겹쳤다. 합집합.
  - 109~190행(case 목록·상수): 이쪽의 kv case(신규 per_token·max_context 포함)와 그쪽의 sampling case·`FLOAT_TOLERANCE`가 겹쳤다. 합집합.
  - 208~246행(쓰기 목록): 이쪽의 `kv_cache.json`·`roofline.json`과 그쪽의 `sampling.json`이 겹쳤다. 합집합.
- `tests/test_vectors.py` 2개 영역:
  - 17~21행(재생성 대조 파일 목록): 이쪽의 `("prng.json", "kv_cache.json", "roofline.json", "sampling.json")`과
    그쪽의 목록이 겹쳤다. 합집합.
  - 109~113행(검사용 파일 목록): 같은 방식의 합집합.

병합 2 `2a939c3`(9107d71, ch02 엔진). 충돌 2파일:

- `sim/make_vectors.py` 3개 영역(merge-base 2a9ef47 기준 8~23, 40~56, 279~287행):
  이쪽의 torch·sampling 임포트와 그쪽의 numpy·`sim.attention_matrix` 임포트, 이쪽의 `FLOAT_TOLERANCE`와
  그쪽의 `ATTN_TOL`·`ATTN_SEED`·`ATTN_CASES`, 이쪽의 쓰기 목록(sampling·roofline)과 그쪽의
  `attention_matrix.json`이 겹쳤다. 모두 합집합으로 살렸다.
- `tests/test_vectors.py` 2개 영역(17~21, 109~113행): 파일 목록의 합집합.
  최종 줄은 `for f in ("prng.json", "kv_cache.json", "roofline.json", "sampling.json", "attention_matrix.json"):`.

## 시험 출력

이미지: `docker build -t mie:lab-ch04-calc -f Dockerfile .`(최종 커밋 트리에서 빌드, exit 0).
실행 서식은 README 그대로 `--user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf` + HF 캐시 마운트.
컨테이너 이름에 브랜치 이름을 넣었다(mie-lab-ch04-calc-f1/f2/f3).

- 1회차: `uv run pytest -m "not gpu" -q` → exit 0, `393 passed, 1 deselected in 59.30s`
  (deselected 1개는 `@pytest.mark.gpu`, 선택 제외이지 건너뜀이 아님)
- 2회차: 같은 명령 → exit 0, `393 passed, 1 deselected in 58.98s`
- `uv run python sim/make_vectors.py --check` → exit 0, 출력 없음(성공 시 침묵)
- RED 확인: 구현 전 이미지에서 `pytest tests/test_ch04_kv_bytes.py -q` → exit 1,
  `4 failed, 18 passed`. 실패 사유가 모두 기대한 것(`unrecognized arguments: --model`,
  `unrecognized arguments: --table-out` 2건, `the following arguments are required: --dtype`)인지 로그로 확인.
- 참고 1: 구현 후 첫 시도는 README의 `--user` 없이 root로 돌렸다가 `test_runtime_user.py` 2건이
  실패했다(root의 `uv run`이 `/tmp/.cache/uv`를 root 소유로 만들어 uid 2000이 쓰지 못함).
  README 서식(`--user`)으로 다시 돌려 통과했다. 코드 문제가 아닌 실행 방식 차이이며,
  CI는 root에 기본 HOME(이미지의 `/root`)을 써서 이 조합이 생기지 않는다.
- 참고 2: 이 보고서를 첫 커밋한 뒤 컨테이너에서 전체 시험을 다시 돌렸을 때
  `test_public_docs.py::test_no_private_document_references` 1건이 실패했다(보고서에 비공개 문서
  표기를 3줄 넣었기 때문). 후속 커밋에서 그 3줄을 고쳐(티켓 번호만 남기고 경로·역할 이름·홈 경로를
  뺌) 같은 검사를 로컬에서도 0hits로 확인했고, 그 뒤 이미지에 전체 시험을 다시 돌려야 통과한다
  (결과 아래 「보고서 수정 후 확인」에 적는다).

- 보고서 수정 후 확인: 비공개 표기를 고친 트리(2e9577c)에서 이미지를 다시 빌드하고
  `uv run pytest -m "not gpu" -q`를 돌려 exit 0, `393 passed, 1 deselected in 58.48s`.
  이 커밋(보고서 수정분)은 문서 한 줄만 더하므로 코드 시험에 영향이 없고, 비공개 표기 검사는
  같은 검사를 로컬에서도 0hits로 확인했다.

### 메모 6.6절 computed 명령 5개의 실측 출력 (컨테이너)

`--table-out` 명령은 `-e EVIDENCE_TABLE_DIR`로 임시 디렉터리를 마운트해 돌렸고 표 파일도 생성 확인했다.

1. `ch04-kv-bytes-smollm2-135m-bf16-model` (exit 0):

   ```
   $ mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --seq-list "16,32,48,64" --batch 1 --dtype bf16 --table-out kv_bytes.json
   seq	bytes
   16	368640
   32	737280
   48	1105920
   64	1474560
   ```

   검산: per_token = 2·30·3·64·2 = 23040. 16·23040=368640 등 모두 일치.

2. `ch04-kv-bytes-qwen3-8b-bf16-model` (exit 0):

   ```
   $ mie kv-bytes --config tests/fixtures/configs/qwen3-8b/config.json --seq-list "1024,2048,4096,8192,16384,32768,40960" --batch 1 --dtype bf16 --table-out kv_bytes.json
   seq	bytes
   1024	150994944
   2048	301989888
   4096	603979776
   8192	1207959552
   16384	2415919104
   32768	4831838208
   40960	6039797760
   ```

   검산: per_token = 2·36·8·128·2 = 147456. 1024·147456=150994944 등 모두 일치.

3. `ch04-kv-bytes-qwen3-0-6b-head-dim-model` (exit 0):

   ```
   $ mie kv-bytes --config tests/fixtures/configs/qwen3-0.6b/config.json --head-dim-check --dtype bf16 --table-out head_dim.json
   head_dim_source	head_dim	bytes_per_token
   explicit	128	114688
   derived	64	57344
   ```

   검산: explicit 2·28·8·128·2=114688, derived 2·28·8·64·2=57344. 표 파일의 행 순서는 explicit, derived.

4. `ch04-kv-gqa-vs-mha-ratio-smollm2-135m-model` (exit 0):

   ```
   $ mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --mha-ratio --json
   {"value": 3, "unit": "배"}
   ```

5. `ch04-max-context-qwen3-8b-bf16-24gib-model` (exit 0):

   ```
   $ mie kv-bytes --config tests/fixtures/configs/qwen3-8b/config.json --dtype bf16 --budget-gib 24 --json
   {"value": 63668, "unit": "token"}
   ```

   검산: 가중치 16381470720(test_weight_bytes_matches_index_total이 index total_size와 같은 정수로 고정),
   예산 24·2^30=25769803776. (25769803776−16381470720)//147456 = 63668.

표 파일(`kv_bytes.json`, `head_dim.json`)은 `{"columns": [...], "rows": [...]}` JSON으로 `$EVIDENCE_TABLE_DIR`에
쓰이는 것을 확인했다(열에 unit 메타데이터 포함: seq=token, bytes=B, bytes_per_token=B).

## 넘길 것

- `test_cache_nbytes_equals_formula`, `test_prealloc_allocated_vs_used`(메모 6.3절): `mie/kv/contiguous.py`의
  `ContiguousKVCache`가 필요한 F53 범위. 그 파일이 생기면 이음새로 넣으면 된다.
- `test_cli_kv_bytes_model_matches_ints`는 `--model`이 HF 캐시(또는 네트워크)를 탄다. CI는 모델 내려받기
  단계를 pytest 앞에 두므로 문제없지만, 오프라인 환경에서는 SmolLM2 config 캐시가 필요하다.
- SmolLM2-135M 저장소에는 `model.safetensors.index.json`이 없다(단일 `model.safetensors`). 그래서
  `--model`의 `with_index` 요청이 이 저장소에서 실제로 받는 것은 config.json 하나다("Fetching 1 files").
  allow_patterns는 없는 파일을 조용히 건너뛴다. Qwen3 계열(sharded)에서는 index도 받는다.
- `--table-out`을 줄 때 stdout은 기존 탭 형식, 표 파일만 seq 오름차순이다. 입력 순서가 오름차순이 아닌
  호출에서 stdout과 파일 순서가 달라질 수 있다(레코드 명령은 오름차순 입력이므로 실제 차이는 없다).
- `mie generate` 쪽 옵션(`--cache-impl`, `--interleave`, `--report-kv` 등)은 F53에서 `mie/cli.py`의
  generate 부분을 다시 열어야 한다. 이번 변경은 kv-bytes 함수와 파서 등록부 안에만 있다.

## 질문

- 없음. (결정이 필요했던 자리: `--dtype` 선택화는 메모 6.6절 명령과 6.3절 시험 이름이 dtype 없이를
  가리켜 선택으로 진행했고, 근거는 위 「만든 것과 고친 것」에 적었다. `--model`이 index도 받는 것은
  지시서 15행 문구를 따랐고, 실제 필요는 config뿐임을 위 「넘길 것」에 적었다.)

## merge 때 겹칠 파일

- F52(lab-int1)가 같은 두 병합을 이미 했다. 이 트리는 lab-int1@9517fdc와 바이트 단위로 같으므로
  lab-int1과 lab-ch04-calc를 서로 병합해도 충돌이 없다.
- F53(lab-kv-calc 또는/lab-ch04-qwen 계열)이 `mie/cli.py`의 generate 부분과 `mie/models.py`,
  `sim/make_vectors.py`, `tests/test_ch04_kv_bytes.py`를 열면 이 트리와 겹친다. 특히
  `mie/cli.py`의 kv-bytes 함수(70~159행)와 파서 kv-bytes 등록부, `mie/models.py`의 `snapshot`
  인자 목록(이번에 `with_index`를 더했음)이 겹칠 자리다.

## 속도 기록

- 시작: 2026-12-15 03:45 UTC
- 끝: 2026-12-15 03:57 UTC(최종 보고서 수정 커밋 직전)
- 끊긴 턴 수: 0
- 임시 파일: 홈의 tmp 폴더 아래 F54 이름 접두사 디렉터리에만 두었다(빌드 로그, RED/GREEN 로그,
  명령 출력, 표 파일, 충돌 재현 사본). 지운 것은 없고 남아 있다.

## 독립 확인 r1

$HOME/tmp/ 아래 사본에서 컨테이너로 실측해 확인했다. 저자 트리는 읽기만 했다.

- 확인 대상: 브랜치 `lab-ch04-calc`, 끝 SHA `d46f67d040247156d9ff69f80ffecd46ba4aca80`(기준 `edf51d5`).
- 판정: **CHANGES**. 기준 안 중간 지적 1건(아래 「지적」). 나머지 수용 기준은 실측으로 맞았다.

### 대조 (메모·시그니처·시험 이름·단언)

- `mie/cost/memory.py`의 공개 함수 `kv_bytes_for(cfg, *, seq, batch, dtype)`, `kv_bytes_per_token(cfg, *, dtype)`,
  `max_context_for_budget(cfg, *, budget_bytes, batch, dtype)`, `weight_bytes(cfg, *, dtype)`가 메모 6.2절 시그니처와
  같고, `sim.kv_cache`의 `kv_bytes_per_token`·`max_context_for_budget`을 호출한다.
- `mie/models.py`의 `snapshot(name, *, config_only=False, with_index=False)`는 기존 호출부와 양립하며,
  `with_index`가 참일 때만 `allow_patterns`에 `model.safetensors.index.json`을 더한다.
- `tests/test_ch04_kv_bytes.py`의 시험 이름 22개+보조 2개는 메모 6.3절 이름과 같다. 더한 4개
  (`test_cli_kv_bytes_model_matches_ints`, `test_cli_kv_bytes_seq_list_table`, `test_cli_head_dim_table_two_rows`,
  `test_cli_mha_ratio_json_without_dtype`)의 단언도 메모 6.6절 표의 열·값과 맞는다.
- `models.toml` qwen3 항목의 revision·license(apache)·gated(false)·config_only(true)가 메모 6.1절과 같다.
- fixture sha256이 보고서와 같다: `config.json`
  `f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30`, `model.safetensors.index.json`
  `f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc`.
- `--model`은 가중치를 받지 않는다: `mie/cli.py`의 `snapshot(args.model, config_only=True, with_index=True)`와
  `allow_patterns = ["config.json", "model.safetensors.index.json"]`를 확인했고, 실측 로그에도 SmolLM2는
  "Fetching 1 files"(index가 없는 저장소라 config만)가 찍혔다.

### 시험 (컨테이너)

| 실행 | 명령 | 결과 |
|---|---|---|
| 1회차 | `uv run pytest -m "not gpu" -q` | 393 passed, 1 deselected in 71.55s, exit 0 |
| 2회차 | 같은 명령 | 393 passed, 1 deselected in 69.67s, exit 0 |
| 벡터 | `uv run python sim/make_vectors.py --check` | 출력 없음, exit 0 |

이미지에 소스가 구워져 있고 `UV_NO_SYNC=1`이라, 사본을 컨테이너에 읽기 전용으로 마운트하고 `/app`으로
복사한 뒤 돌렸다. HF 캐시는 호스트 캐시를 복사해 마운트했다.

### computed 명령 5개 실측

표의 열 이름·단위·행 순서·값이 메모 6.6절 computed 레코드 5개와 같다.

1. seq 표: 열 `seq`(token), `bytes`(B); 행 16→368640, 32→737280, 48→1105920, 64→1474560. exit 0.
2. 경계: 같은 열; 1024→150994944, 2048→301989888, 4096→603979776, 8192→1207959552,
   16384→2415919104, 32768→4831838208, 40960→6039797760. exit 0.
3. head_dim: 열 `head_dim_source`, `head_dim`, `bytes_per_token`(B); explicit 128 114688,
   derived 64 57344. 손계산 2·28·8·128·2=114688, 2·28·8·64·2=57344. exit 0.
4. `--mha-ratio --json`: `{"value": 3, "unit": "배"}`. exit 0.
5. `--config ... --dtype bf16 --budget-gib 24 --json`: `{"value": 63668, "unit": "token"}`. exit 0.
   손계산: per_token = 2·36·8·128·2 = 147456, 가중치 16381470720,
   (24·2^30 − 16381470720) // 147456 = (25769803776 − 16381470720) // 147456 = 63668.

표 파일(`--table-out`)의 JSON은 `{"columns": [...], "rows": [...]}`이고 `unit`을 열 메타데이터에 담는다.

### 허용 경로와 병합

- 저자 커밋(`8e92c12`..`d46f67d`)이 바꾼 파일은 `mie/cli.py`, `mie/models.py`, `tests/test_ch04_kv_bytes.py`,
  `docs/reviews/lab-ch04-calc.md` 4개뿐이다. 허용 경로 밖 변경은 0건이다.
- `git diff --name-only 9517fdc HEAD`도 이 4개와 같다.
- 첫 커밋 `8e92c12`(ch01 나머지 F46 병합)와 `2a939c3`(ch02 F47 병합)은 각 부모 대비 삭제 파일이 0건이고,
  ch01·ch02 시험 파일이 모두 남아 있으며, 최종 HEAD에서 393개가 모두 통과한다. 충돌 해결은 양쪽 기능과
  시험을 모두 보존한 형태다.

### 뮤턴트 (10개: 8 KILLED, 2 SURVIVED)

사본에서 하나씩 넣고 대상 시험(필요하면 전체 스위트)을 돌린 뒤 `git show HEAD:<path>`로 되돌렸다.

| 번호 | 뮤턴트 | 결과 | 잡은 시험 |
|---|---|---|---|
| M1 | `kv_bytes_for`가 derived head_dim 대신 explicit 사용 | KILLED | `test_kv_bytes_qwen3_0_6b_uses_explicit_head_dim` 등 2개 |
| M2 | `kv_bytes_per_token`이 kv_heads 대신 q_heads 사용 | KILLED | `test_kv_bytes_boundaries` 등 3개 |
| M3 | `max_context_for_budget` 가중치 0으로 계산 | KILLED | `test_max_context_inverts_kv_bytes` 등 3개 |
| M4 | `weight_bytes`가 항상 lm_head를 더함 | KILLED | `test_weight_bytes_counts_tied_embedding_once` |
| M5 | `--mha-ratio` 계산 뒤집음 | KILLED | `test_cli_mha_ratio_json` 등 2개 |
| M6 | `--budget-gib`에 1e9 사용 | KILLED | `test_cli_budget_gib_json` |
| M7 | `--seq-list` 표 정렬 안 함 | KILLED | `test_cli_kv_bytes_seq_list_table` |
| M8 | `cli.py`의 `with_index=True`를 `False`로 | SURVIVED | 없음 (대상 시험 29개 통과) |
| M9 | `--head-dim-check` derived를 explicit과 같게 | KILLED | `test_cli_head_dim_table_two_rows` 등 2개 |
| M10 | `snapshot`의 `allow_patterns`에서 index 제거 | SURVIVED | 없음 (대상 시험 26개 통과) |

### 지적

- 중간 1건: `--model`이 config와 index만 받는다는 지시서 수용 기준을 고정하는 시험이 없다(M8·M10 생존).
  `test_cli_kv_bytes_model_matches_ints`가 쓰는 SmolLM2에는 index 파일이 없어, index 요청 여부나
  `allow_patterns`에서 index가 빠져도 시험이 통과한다. 쪼개진 모델(Qwen3 등)에서 index를 받지 못하면
  가중치 바이트 계산이 달라지므로, `snapshot_download`를 가짜로 바꿔 `allow_patterns`와 `with_index` 전달
  (또는 `cli` 호출에서 index 포함)을 단언하는 시험을 더해야 한다. 대상은 `tests/test_ch04_kv_bytes.py`
  또는 `tests/test_models.py`다. 코드 동작 자체는 위 대조대로 확인했다.

## 수정 1 (F54-fix1: 독립 확인 r1의 중간 지적 1건)

날짜: 2026-12-15 · 기준 커밋 `46d7359`에서 이어 간다. 코드(`mie/cli.py`, `mie/models.py`)는 고치지 않았다.

### 만든 것

- `tests/test_ch04_kv_bytes.py`에 시험 `test_cli_kv_bytes_model_requests_only_config_and_index`를 더했다
  (parametrize 2 case):
  - 쪼개진 모델 `Qwen/Qwen3-8B`: 가짜 저장소 목록에 config.json, index, 청크 가중치 2개가 있다.
  - 단일 파일 모델 `HuggingFaceTB/SmolLM2-135M`: 가짜 저장소 목록에 config.json과 `model.safetensors` 하나만 있고
    index가 없다(실제 저장소와 같은 형태).
- `mie.models.snapshot_download`를 가짜로 바꾼다(네트워크 없이 돈다). 가짜는 저장소 파일 목록에서
  `allow_patterns`와 매칭되는 파일만 "내려받아" 임시 디렉터리에 넣고 경로를 돌려준다(config는 fixture 사본,
  가중치는 읽지 않는다는 전제로 내용 없는 더미).
- 단언:
  - `snapshot_download` 호출이 1회이고 `repo_id`·`revision`(models.toml에서 읽어 비교)이 맞다.
  - 요청한 `allow_patterns`의 집합이 `{config.json, model.safetensors.index.json}`과 같다.
  - 가중치 파일과 매칭될 수 있는 패턴이 하나도 없다(`*.safetensors` 형태의 파일명을 패턴에 fnmatch).
  - 실제로 받은 파일이 case별 기대와 같다(쪼개진 모델: config+index, 단일 파일 모델: config만).
  - 계산 출력은 손계산 정수와 같다(seq 2048, bf16: Qwen3-8B `301989888` = 2·36·8·128·2·2048,
    SmolLM2-135M `47185920` = 2·30·3·64·2048).

### RED와 GREEN

- RED 커밋은 없다. 현재 구현이 이미 기준(`--model`은 config와 index만 요청)을 satisfy하므로 새 시험이
  추가 즉시 통과했다(24 passed). 대신 독립 확인 r1에서 생존했던 뮤턴트를 사본에 직접 다시 넣어
  새 시험이 죽이는 것을 확인했다:
  - M8(`mie/cli.py`의 `with_index=True`를 `False`로): 새 시험 2 case 모두 실패, `2 failed, 22 passed`.
  - M10(`mie/models.py`의 `allow_patterns`에서 index 제거): 새 시험 2 case 모두 실패, `2 failed, 22 passed`.
  - 실행은 사본을 컨테이너에 읽기 전용으로 마운트해 `/app`에 복사한 뒤 `uv run pytest tests/test_ch04_kv_bytes.py -q`
    (대상 파일만, root, 네트워크 불필요). 사본은 `$HOME/tmp` 아래 작업 폴더에 두었고 저자 트리는 읽기만 했다.
- 커밋(새 커밋만, 경로 지정 add만):
  - `8f92af0` test: --model이 config·index만 요청하는 시험(가짜 snapshot_download, 쪼개진·단일 모델)
  - `c7619ea` test: 공개 문서 검사에 걸리지 않게 주석의 비공개 표기를 제거
  - `8f92af0`의 주석 한 줄에 비공개 문서 참조로 잡히는 단어가 들어 있어 `tests/test_public_docs.py::test_no_private_document_references`가
    실패했다(1 failed, 394 passed). `c7619ea`에서 표현을 바꿔(원래 단어를 빼고 「독립 확인」으로 씀) 해결했다.

### 확인 (컨테이너, 이미지 `c7619ea` 트리에서 재빌드 exit 0)

- 1회차: `uv run pytest -m "not gpu" -q` → exit 0, `395 passed, 1 deselected in 64.49s`
  (기존 393 + 새 시험 2 case. deselected 1개는 gpu 선택 제외)
- 2회차: 같은 명령 → exit 0, `395 passed, 1 deselected in 63.03s`
- `uv run python sim/make_vectors.py --check` → exit 0, 출력 없음
- 컨테이너 이름에 브랜치 이름을 넣었다(`mie-lab-ch04-calc-f54fix1*`). 주석 수정 전 트리(8f92af0)로 돌린
  첫 측정 2회차(`1 failed, 394 passed`)는 위의 주석 표기 문제였고, `c7619ea` 재빌드 후의 측정이 위 숫자다.
- 보고서 커밋 뒤에도 pytest를 1회 더 돌렸다(결과는 하트비트 보고에 포함).

### 안 한 것

- 코드 변경 없음. 지적의 나머지(M8·M10 외)는 이미 r1에서 KILLED로 확인했다.
- `tests/test_models.py`에는 손대지 않았다(시험은 지시서대로 `tests/test_ch04_kv_bytes.py`에만 추가).

### 속도 기록 (수정 1)

- 시작: 2026-12-15 04:05 UTC경 · 끝: 2026-12-15 04:30 UTC경(보고서 커밋 직전)
- 끊긴 턴 수: 0
- 임시 파일: `$HOME/tmp` 아래 F54-fix1 이름 접두사 디렉터리에만 두었다(빌드 로그, 시험 로그, 뮤턴트 사본).
  지운 것은 없다.

## 독립 확인 r2 (독립 확인 2차)

날짜: 2026-12-15 · 대상 커밋 `56f853c322b110eff4ab5cd4976c485439676e54`(기준 `46d7359`).
새 사본을 `$HOME/tmp` 아래에 만들어 실측했다. 대상 작업 트리는 읽기만 했다.

### 방법과 결과

- 사본에서 컨테이너 이미지를 새로 빌드(exit 0)하고 컨테이너 안에서 측정했다.
- `uv run pytest -m "not gpu" -q` 2회: 모두 exit 0, `395 passed, 1 deselected`
  (1회차 56.16s, 2회차 52.41s).
- `uv run python sim/make_vectors.py --check`: exit 0, 출력 없음.
- 허용 경로 확인: `46d7359..56f853c` 변경 파일은 `docs/reviews/lab-ch04-calc.md`,
  `tests/test_ch04_kv_bytes.py` 2개뿐이고 허용 경로 밖은 0건이다. 사본 작업 뒤 `git status`는 깨끗하다.

### 메모(시그니처·시험 이름·단언) 대 실제

- `mie/cost/memory.py`의 `kv_bytes_for`, `kv_bytes_per_token`, `weight_bytes`,
  `max_context_for_budget` 시그니처와 `sim.kv_cache` 호출은 메모 6.2절과 같다.
- `mie/models.py`의 `snapshot(..., with_index=False)`와 `mie/cli.py`의
  `snapshot(args.model, config_only=True, with_index=True)` 호출이 시험 이름·단언과 같다.
- 새 시험 `test_cli_kv_bytes_model_requests_only_config_and_index`는 parametrize 2 case로 쪼개진
  모델(Qwen3-8B)과 단일 파일 모델(SmolLM2-135M)을 각각 단언한다. `snapshot_download` 가짜로 `repo_id`,
  `revision`, `allow_patterns` 집합이 `{config.json, model.safetensors.index.json}`인지, 가중치 패턴이
  없는지, 실제 받은 파일, 계산 바이트(301989888 / 47185920)를 확인한다. 단일 파일 모델에서는 index가
  저장소에 없어 config만 받는 것까지 본다.

### 뮤턴트 재확인

사본에서만 실행했다(결과는 모두 exit 1, 사본 원복 뒤 깨끗함). 대상 파일은 `tests/test_ch04_kv_bytes.py`,
시험 24개다.

| 번호 | 뮤턴트 | 결과 | 출력 |
|---|---|---|---|
| M1 | `kv_bytes_for`가 derived head_dim 대신 explicit 사용 | KILLED | `2 failed, 22 passed` |
| M2 | `kv_bytes_per_token`이 kv_heads 대신 q_heads 사용 | KILLED | `3 failed, 21 passed` |
| M3 | `max_context_for_budget` 가중치 0으로 계산 | KILLED | `3 failed, 21 passed` |
| M4 | `weight_bytes`가 tied에도 lm_head를 더함 | KILLED | `1 failed, 23 passed` |
| M5 | `--mha-ratio` 계산 뒤집음 | KILLED | `2 failed, 22 passed` |
| M6 | `--budget-gib`에 `10**9` 사용 | KILLED | `1 failed, 23 passed` |
| M7 | `--seq-list` 표 정렬 제거 | KILLED | `1 failed, 23 passed` |
| M8 | `cli.py`의 `with_index=True`를 `False`로 | KILLED | `2 failed, 22 passed` — 새 시험 2 case 모두 실패 |
| M10 | `models.py`의 `with_index` 무시(index 패턴 제거) | KILLED | `2 failed, 22 passed` — 새 시험 2 case 모두 실패 |

### 지적과 판정

- 새 기준 안에서 높음·중간·낮음 모두 0건이다. 앞선 확인의 중간 지적(`--model`이 config와 index만
  받는다는 시험 부재)은 새 시험이 쪼개진 모델과 단일 파일 모델 두 경우를 모두 단언하고 M8·M10을
  직접 사멸시켜 해소되었다.
- 판정: **APPROVE**
