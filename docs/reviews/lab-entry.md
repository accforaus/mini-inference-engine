# F78 보고서 — ch04 실습 명령을 CI에, 남은 비 GPU 레코드 진입점 6개

브랜치 `lab-entry`, 기준 `17b2cba`(lab main). 지시서: 티켓 F78. 목표는 CI 4단계에 ch04 실습 명령 4개 추가, 명령이 「없음」이었던 비 GPU 레코드 6개의 진입점 만들기, `bench/records.toml` 명령 열 채우기, `tests/test_records.py`의 실행 확인, 컨테이너 시험이다. 이 작업은 리뷰 판정을 하지 않는다.

## 저자 절

한 것:

1. CI 4단계(`.github/workflows/ci.yml` 「4. 실습 명령」)에 ch04 실습 명령 4개를 더했다. 명령은 메모 6.7절의 4단계(`mie kv-bytes --model`, `mie generate --cache --report-kv`, `--no-cache --timing`, pytest)와 같은 실행 서식이다. 고정 시험 `test_ci_step4_runs_ch04_exercises`를 `tests/test_ci_and_docs.py`에 더했다. 네 명령 모두 컨테이너에서 실측한 시간이 2분을 넘지 않아(아래 속도 절) 전부 넣었다.
2. 명령이 「없음」이었던 비 GPU 레코드 6개의 진입점을 기존 CLI·bench에 옵션을 더하는 방식으로 만들었다:
   - `ch01-sampling-example-illustrative` → `mie sampling-example`(신규 하위 명령). 설명용 로짓 5개(`mie/sampling.py`의 `SAMPLING_EXAMPLE_LOGITS`)와 온도별(기본 0.5, 1, 2) 확률을 `apply_temperature` 후 softmax로 낸다. 열은 `temperature`, `logit`, `probability`.
   - `ch02-attn-flops-per-layer-smollm2-135m-model` → `mie flops --attn-per-layer`(기존 `flops`에 옵션). 레이어당 어텐션 FLOPs는 메모 3.2절 독스트링의 attention 항(4·L·n_ctx·H_q·d, 전체 레이어 합)을 레이어 수로 나눈 값, 즉 4·n_ctx·H_q·d로 정의돼 있으므로 그 열을 그대로 출력한다(나누어 떨어지지 않으면 오류). 명령은 `mie flops --model HuggingFaceTB/SmolLM2-135M --n-ctx-list 1,64,512 --attn-per-layer --table-out attn_flops.json`.
   - `ch03-gemv-resident-cpu` → `mie bench gemm --m 1 --size-mode resident`(`gemm`에 `--m` 옵션). M=1 GEMV에 대조 실험(캐시 상주 크기)용이다. `bench/run_ch03_gemm.py`의 `gemm_sweep_table`이 M을 받게 일반화했고, workset 공식도 (M·K + K·N + M·N)·b로 일반화했다(정사각이면 기존 3·M²·b와 같다).
   - `ch03-gemm-peak-cpu` → `mie bench gemm --size-mode llc`(스윕 없는 단일 실행 = llc 모드 가장 큰 정사각 변). 메모가 「큰 정방 GEMM」의 모양을 정하지 않아 가장 보수적인 선택으로 골랐다(질문 1).
   - `ch03-ridge-point-cpu` → `mie bench roofline --peak-gflops <GFLOP/s> --bandwidth-gbps <GB/s>`(신규 bench 하위 명령). `mie/cost/roofline.py`의 `ridge_point(π, β)`로 π/β를 내고 stdout 마지막 줄에 `{"value": …, "unit": "FLOP/byte"}` 한 줄로 낸다.
   - `ch03-gemv-intensity-model` → `mie bench roofline --intensity --table-out gemv_intensity.json`. dtype별(fp32, bf16) M=1 연산 강도 표다. 값은 K, N이 커질 때 수렴하는 2/b(fp32 0.5, bf16 1.0)로 정했다(질문 2).
3. `bench/records.toml`의 여섯 행에 명령·단위·열·노트 채웠다. kind는 손대지 않았다(메모 고정 파일과 대조 시험이 통과한다).
4. `tests/test_records.py`에 F78 시험 7개를 더했다. 표 명령을 작은 입력(`--quick`, 자리표시자를 작은 값으로 대체)으로 실제로 돌려 exit 코드, 열 이름, 표 JSON의 키(`columns`·`rows`뿐임), 값의 수식을 확인한다. 측정 레코드 두 개는 `--table-out`을 붙여 돌려 증거 수집기가 읽는 JSON 형식까지 확인했다(지시서 4번목).
5. 컨테이너 시험: `docker build -t mie:lab-entry -f Dockerfile .`(exit 0) 뒤, 컨테이너 이름에 브랜치 이름을 넣어서(`lab-entry-v1`~`lab-entry-t4`) 돌렸다. 모델은 호스트 HF 캐시를 `/hf`에 마운트해 토큰 없이 썼다.

메모와 설치본이 다른 곳(가장 보수적인 쪽으로 진행):

- 메모 5.1절의 `mie bench gemm --size-mode llc|rotate|resident`는 설치본에 있고(`mie/cli.py` gemm 파서), resident 모드는 정사각 변만 낸다(`bench/run_ch03_gemm.py`의 `sweep_sides`). M=1 진입점이 없어 `--m` 옵션을 새로 더했다. 기존 레코드 진입점 이름과 기본 동작은 바꾸지 않았다.
- `bench/records.toml`의 `ch04-step-latency-qwen3-8b-cache-gpu` 행 노트는 설치본 `mie/cli.py`의 generate 해석기에 `--device` 옵션이 없다고 적혀 있다. 지금 트리에도 없다(GPU 레코드라 이 티켓 범위 밖, 「없음」으로 그대로 둔다).
- `--quick`이 sides를 명시적으로 받아도 변 상한(512)을 적용하도록 고쳤다(`bench/run_ch03_gemm.py`). 이전에는 스윕이 아닌 호출에서 `--quick`이 변 상한을 못 막아, 시험이 「작은 입력」으로 못 돌렸다. CI의 `--sweep --quick` 동작은 그대로다.

RED → GREEN 커밋(모두 새 커밋, 경로 지정 `git add`만 사용):

- `a81a951` test(F78): RED — 새 시험 8개가 실패하는 것을 컨테이너에서 확인(8 failed, exit 1)
- `ffd95a8` feat(F78): GREEN — 구현과 표 갱신, 시험 수정 2건 포함
- (이 보고서 커밋)

시험 수정 2건은 내 RED 코드의 결함이다: (1) `shlex.split` 결과의 첫 낱말 「mie」를 subcommand 인자로 넘겨 `_run_mie`에 「mie mie …」가 되던 것, (2) 확률 합 단언 1e-6이 표 값 반올림(소수 6자리) 오차보다 좁았던 것. 둘 다 RED 커밋 이후의 수정이라 GREEN 커밋에 넣었다.

## 넘길 것

1. GPU 레코드 4개(`ch03-copy-bw-gpu`, `ch03-gemm-sweep-gpu`, `ch04-kv-alloc-delta-qwen3-8b-gpu`, `ch04-step-latency-qwen3-8b-cache-gpu`)는 여전히 명령 「없음」이다. GPU 장비와 `mie`의 장치 선택 옵션이 필요한 별도 작업이다.
2. 측정 레코드(cpu)의 값 수집(run-experiment)은 하지 않았다. 이 티켓은 진입점이 돌고 출력 형식이 증거 수집기가 읽는 JSON인 것까지만 확인했다(지시서 4번목).
3. README 챕터 태그 표의 ch04 행은 `lab-readme` 브랜치에 있다(이 브랜치의 README에는 없다). CI에 넣은 명령은 그 표의 ch04 행과 같은 실행 서식이다. 두 브랜치를 합칠 때 README 쪽에서 명령 문구가 어긋나면 표를 고치는 쪽이 README다(지시서: README는 F76이 고친다).
4. `pytest tests/ -k ch04`(CI 실습 4단계)에 고정 시험 `test_ci_step4_runs_ch04_exercises`가 이름에 ch04가 들어가 포함된다(53 passed). 의도한 결과므로 그대로 둔다. 원하면 시험 이름을 바꿔 뺄 수 있다.

## 질문

1. `ch03-gemm-peak-cpu`: 메모가 「큰 정방 GEMM」의 모양을 정하지 않아(llc 모드 가장 큰 정사각 변, 변 상한 4096)으로 선택했다. peak로 의도한 모양(예: 더 큰 변, 다른 크기 모드)이 있으면 알려 달라.
2. `ch03-gemv-intensity-model`: 메모가 K, N 모양을 정하지 않아 M=1 연산 강도의 극한값 2/b(fp32 0.5, bf16 1.0)를 냈고 dtype 행도 fp32·bf16으로 좁혔다. 특정 모양의 정확한 값이나 다른 dtype 목록이 필요하면 알려 달라.
3. `ch03-ridge-point-cpu`: 명령에 `<GFLOP/s>`, `<GB/s>` 자리표시자를 두었다(GPU 레코드의 `--seq <n>` 선례). 수집 때 measured 두 레코드의 값으로 채우는 방식이 맞는지 확인해 달라.
4. `ch01-sampling-example-illustrative`의 열을 `["logit", "probability"]`에서 `["temperature", "logit", "probability"]`로 바꿨다(메모 「온도별 확률」에 맞춰 온도 차원을 더했다). 메모 고정 파일은 이 행의 열을 고정하지 않는다.

## 시험 출력 줄

- 이미지 빌드: `docker build -t mie:lab-entry -f Dockerfile .` → exit 0
- RED: `uv run pytest tests/test_records.py tests/test_ci_and_docs.py -k "f78 or ch04_exercises"`(수정 전 트리) → exit 1, `8 failed, 15 deselected`
- GREENsubset: 같은 명령(수정 후) → exit 0, `8 passed, 15 deselected in 12.60s`
- `uv run pytest -m "not gpu"` 1회: exit 0, `609 passed, 2 deselected in 103.59s`
- `uv run pytest -m "not gpu"` 2회: exit 0, `609 passed, 2 deselected in 102.79s`
- `uv run python sim/make_vectors.py --check` 1회·2회: 둘 다 exit 0, 출력 없음(불일치 없음)
- CI 4단계 ch04 명령 4개의 컨테이너 실측(모두 exit 0, `time`의 real):
  - `mie kv-bytes --model smollm2-135m --seq 2048 --dtype bf16`: 0m1.264s
  - `mie generate --cache --report-kv`: 0m5.019s
  - `EVIDENCE_TABLE_DIR=/tmp mie generate --no-cache --timing --table-out step_latency.json`: 0m19.915s
  - `pytest tests/ -k ch04`: 0m32.730s(`53 passed, 558 deselected in 30.42s`)
- 긴 로그는 작업 노트의 임시 폴더(`kb-F78-logs`, 저장소 밖)에 있다.

## 안 한 것

- push하지 않았다. 태그를 만들지 않았다. 리뷰 판정을 하지 않았다.
- README는 고치지 않았다(지시서: F76이 고친다). GPU 레코드는 만들지 않았다. 기존 레코드 진입점 이름은 바꾸지 않았다.
- 측정 레코드(cpu)의 값을 kb로 가져가지 않았다(지시서 4번목).
- `mie`의 장치 선택(`--device`) 옵션은 추가하지 않았다(GPU 범위 밖).

## 속도 기록

- 시작: 2026-12-15 15:03 UTC(이 세션). 끝: 2026-12-15 15:20 UTC(보고서 커밋 직전).
- 끊긴 턴 수: 0.

## merge 때 겹칠 파일

- `.github/workflows/ci.yml`(4단계), `bench/records.toml`(ch01~ch03 행 6개), `mie/cli.py`, `mie/sampling.py`, `bench/run_ch03_gemm.py`, `tests/test_ci_and_docs.py`, `tests/test_records.py`, `docs/reviews/lab-entry.md`(신규). `lab-readme` 브랜치가 건드리는 `README.md`·`tests/test_readme_chapter_table.py`는 이 브랜치가 손대지 않는다.

## 독립 확인 r1

대상 `4b87465`(기준 `17b2cba`)을 `$HOME/tmp/ 아래 사본`에서 확인했다. 모든 실행·뮤턴트는 사본에서만 했고 구현 트리는 고치지 않았다. 이미지 `mie:lab-F78-check-1` 빌드 exit 0.

### 질문 4개

1. `ch03-gemm-peak-cpu` 크기 선택(llc 모드, 2×LLC 이상인 가장 큰 정사각, 상한 4096): 수용한다. 컨테이너 LLC 39,321,600 B(38,400 KiB)에서 변 4096의 작업 집합은 3·4096²·4 = 201,326,592 B, LLC 비 5.12로 2×LLC를 만족하고 상한을 채운 가장 큰 변이다.
2. `ch03-gemv-intensity-model` 2/b 극한값: 수용한다. `operational_intensity(2, b)` 손계산으로 fp32(b=4) 0.5, bf16(b=2) 1.0이고 CLI 출력 rows `[["fp32",0.5],["bf16",1.0]]`과 같다.
3. `ch03-ridge-point-cpu` 자리표시자: 수용한다. measured 두 레코드 값을 `<GFLOP/s>`·`<GB/s>` 자리에 그대로 넣으면 `ridge_point(π·1e9, β·1e9)` = π/β로 1e9이 약분된다. π=8, β=4 대입 → 표준출력 마지막 줄 `{"value": 2.0, "unit": "FLOP/byte"}`.
4. `ch01-sampling-example-illustrative` 열에 `temperature` 추가: 수용한다. 기본 온도 0.5·1.0·2.0 × 로짓 5개 = 15행이고 `--temperature-list 1.0`은 5행이다.

### 시험과 명령 실측

- 컨테이너 `uv run pytest -m "not gpu"` 2회: 둘 다 exit 0, `609 passed, 2 deselected`(103.87s, 101.29s).
- `uv run python sim/make_vectors.py --check`: exit 0, 출력 없음.
- CI 4단계 ch04 명령 4개(컨테이너, 모두 exit 0, `time`의 real): `mie kv-bytes --model smollm2-135m --seq 2048 --dtype bf16` 1.348s(출력 47185920), `mie generate --cache --report-kv` 5.273s, `mie generate --no-cache --timing --table-out step_latency.json` 18.142s(`/tmp/step_latency.json`에 columns·rows), `pytest tests/ -k ch04` 30.222s(`53 passed, 558 deselected in 27.96s`).
- 새 진입점 6개(모두 exit 0):
  - `mie sampling-example`: 표준출력 TSV 헤더 `temperature logit probability`, 15행.
  - `mie flops --model HuggingFaceTB/SmolLM2-135M --n-ctx-list 1,64,512 --attn-per-layer --table-out attn_flops.json`: rows `[[1,2304],[64,147456],[512,1179648]]`. 손계산 4·n_ctx·H_q·d = 4·n_ctx·9·64 = 2304·n_ctx와 같다.
  - `mie bench gemm --m 1 --size-mode resident --quick`: rows `[[1,46.282,92.927,0.027]]`; 기본 입력(변 1024) 2.707s rows `[[1,0.04,0.081,0.107]]`; `--m 0`은 exit 2.
  - `mie bench gemm --size-mode llc` 기본: 8.348s rows `[[4096,729.764,1.069,5.12]]`.
  - `mie bench roofline --peak-gflops 8 --bandwidth-gbps 4`: `{"value": 2.0, "unit": "FLOP/byte"}`; `--table-out` 동반 또는 인자 없음은 exit 2.
  - `mie bench roofline --intensity --table-out gemv_intensity.json`: columns `dtype`·`intensity`, rows `[["fp32",0.5],["bf16",1.0]]`.
- `--m` 미지정 시 기존 정사각 동작과 같다: `row_m = side`이면 workset = 3·side²·4, FLOPs = 2·side³로 기준 트리와 같다.

### 뮤턴트

사본에서 파일을 고친 뒤 그 파일 하나를 컨테이너 `/app`에 읽기 전용으로 마운트해 관련 시험을 돌리고 `git show HEAD:<path>`로 복원했다(매회 사본 작업 트리 깨끗함 확인). 지정 6개는 모두 사망, 자체 선택 6개는 3개 사망·3개 생존이다.

| 뮤턴트 | 구분 | 변경 | 돌린 시험 | 결과 |
|---|---|---|---|---|
| S1 ci-drop-timing | 지정 | `.github/workflows/ci.yml`의 `--timing --table-out` 실행 줄 삭제 | `tests/test_ci_and_docs.py -k ch04_exercises` | 사망(1 failed, exit 1) |
| S2 ridge-invert | 지정 | `sim/roofline.py` `peak_flops / bandwidth` → `bandwidth / peak_flops` | `tests/test_roofline.py tests/test_records.py -k ridge` | 사망(2 failed, exit 1) |
| S3 intensity-double-bytes | 지정 | `mie/cli.py` 강도 표 바이트 수 ×2 | `tests/test_records.py -k gemv_intensity_runs` | 사망(1 failed, exit 1) |
| S4 sampling-col-rename | 지정 | `bench/records.toml` 열 `temperature` → `temp` | `tests/test_records.py -k "f78_sampling_example_runs or columns_match_memo"` | 사망(1 failed, exit 1) |
| S5 command-empty | 지정 | `bench/records.toml` ridge 명령 → `없음` | `tests/test_records.py -k f78_records_have_commands` | 사망(1 failed, exit 1) |
| S6 m-ignored | 지정 | `bench/run_ch03_gemm.py` `row_m = side if m is None else m` → `row_m = side` | `tests/test_records.py -k f78_gemv_resident_runs` | 사망(1 failed, exit 1) |
| O1 attn-divide-heads | 자체 | `divmod(attention, cfg_like.n_layers)` → `num_attention_heads` | `tests/test_records.py -k attn_flops_per_layer_runs` | 사망(1 failed, exit 1) |
| O2 sampling-temp-ignored | 자체 | `apply_temperature(logits, temperature).softmax(dim=-1)` → `logits.softmax(dim=-1)` | `tests/test_records.py -k f78_sampling_example_runs` | 생존(1 passed, exit 0) |
| O3 gemm-workset-double | 자체 | workset 계산 `* ELEM_BYTES` → `* ELEM_BYTES * 2` | `tests/test_records.py tests/test_ch03_cli.py -k "f78_gemv_resident_runs or f78_gemm_peak_runs or cli_bench_gemm_columns"` | 생존(5 passed, exit 0) |
| O4 ridge-unit-wrong | 자체 | 출력 `unit` `FLOP/byte` → `byte/FLOP` | `tests/test_records.py -k ridge_point_runs` | 사망(1 failed, exit 1) |
| O5 gemm-gflops-double | 자체 | GFLOP/s `2 * row_m * side * side` → `4 * row_m * side * side` | `tests/test_records.py tests/test_ch03_cli.py -k "f78_gemv_resident_runs or f78_gemm_peak_runs or cli_bench_gemm_columns"` | 생존(5 passed, exit 0) |
| O6 ridge-scale-drop | 자체 | `ridge_point(args.peak_gflops * 1e9, ...)` → `ridge_point(args.peak_gflops, ...)` | `tests/test_records.py -k ridge_point_runs` | 사망(1 failed, exit 1) |

### 고칠 것

1. `bench/records.toml`의 표 레코드 3개가 지금 명령 그대로는 증거 수집 도구로 수집할 수 없다. `ch01-sampling-example-illustrative`, `ch03-gemv-resident-cpu`, `ch03-gemm-peak-cpu`의 command에는 `--table-out`이 없고, 세 명령 모두 표준출력에 TSV만 내며 `$EVIDENCE_TABLE_DIR`에 파일을 쓰지 않는다. 특히 `mie sampling-example`은 `--table-out` 인자 자체가 없어 붙이면 exit 2다. 수집 도구는 `--table-from <이름>`이면 `$EVIDENCE_TABLE_DIR/<이름>`의 JSON을 읽고(파일이 없으면 failed 레코드), 없으면 표준출력 마지막 줄의 `{"value": ...}` JSON을 읽는다(TSV 마지막 줄은 파싱 실패로 failed 레코드). 실제로 세 명령의 표준출력을 수집 도구의 `_parse_last_line`에 넣으면 모두 `JSONDecodeError`가 났고, 빈 디렉터리에서 `_read_table_file`은 `FileNotFoundError`가 났다. 지시서 4번(출력 형식이 증거 수집기가 읽는 JSON인지)과 모듈 규약(표 레코드는 `--table-out <이름>`으로 표 JSON을 쓴다)을 ch03 두 measured 레코드가 어긴다. `tests/test_records.py`의 `_run_table_command`는 레코드 명령에 `--table-out`이 없으면 `f78_table.json`을 덧붙여 이 격차를 숨기고, 저자 보고서 18행의 "`--table-out`을 붙여 돌려 확인했다"도 시험이 덧붙인 옵션을 가리킨다. 세 레코드 command에 `--table-out <이름>`을 넣고(`mie sampling-example`에는 `--table-out` 옵션을 더하고), 시험은 레코드 명령을 바꾸지 않고 `EVIDENCE_TABLE_DIR`만 주어 돌린 뒤 수집 도구와 같은 방법으로 읽게 고친다.
2. 시험 단언이 값과 수식을 보지 않는 자리가 3곳이다(자체 뮤턴트 O2·O3·O5 생존). sampling-example 시험은 온도별 행 수와 확률 합만 보아 온도를 무시한 출력도 통과한다. gemm 두 시험은 M=1과 양수만 보아 workset을 2배로 하거나 GFLOP/s를 2배로 한 출력도 통과한다. 온도별 확률 값(온도 0.5와 2.0의 분포 차이, `apply_temperature` 후 softmax 값)과 workset·GFLOP/s 수식(M=1에서 workset = (2·side + side²)·4, 또는 GFLOP/s와 GB/s의 비가 연산 수와 작업 집합의 비와 맞는지)을 단언하면 잡힌다.
3. 저자 보고서의 낱말 오류: 25행 "此前的에는"(중국어가 섞임), 24행 "indeed 없다"(영어가 섞임), 44행 "선택).peak로"(문장이 이어지지 않음). 공개 문서이므로 고친다.
## 수정 1 (F78-fix1)

대상: 「독립 확인 r1」의 고칠 것 1~3과 생존 뮤턴트 O2·O3·O5. 지시서: 티켓 F78-fix1. 기준 `0ba0447`. 구현과 저자 확인까지만 하고, 리뷰 판정은 하지 않았다.

### 고친 것

1. 표 레코드 3개의 증거 수집 가능:
   - `mie sampling-example`에 `--table-out <이름>` 옵션을 더했다(`mie/cli.py`). 다른 표 명령과 같은 의미다(`mie/report.py`의 `write_table`로 `$EVIDENCE_TABLE_DIR/<이름>`에 columns·rows만 쓴 JSON).
   - `bench/records.toml`의 세 레코드 command에 `--table-out <이름>`을 넣었다: `ch01-sampling-example-illustrative` → `sampling_example.json`, `ch03-gemv-resident-cpu` → `gemv_resident.json`, `ch03-gemm-peak-cpu` → `gemm_peak.json`. 메모가 이 이름들을 정하지 않아 기존 표 레코드 이름 관례(fwd_flops.json, kv_actual.json, gemv_intensity.json 등)를 따라 레코드 이름에서 뒀다(가장 보수적인 선택).
   - 레코드 이름과 kind는 바꾸지 않았다.
2. 시험(`tests/test_records.py`)에 값·수식 단언을 더했다:
   - `_run_table_command`가 레코드 명령에 `--table-out`을 덧붙이던 것을 없앴다. 이제 레코드 명령을 그대로 두고 `EVIDENCE_TABLE_DIR`만 임시 폴더로 주어 돌린 뒤, 수집 도구와 같은 경로(`$EVIDENCE_TABLE_DIR/<이름>`, 키가 columns·rows뿐인 JSON, 파일이 있어야 함)로 읽는다.
   - sampling: 온도 0.5·1.0·2.0 각각의 확률이 `apply_temperature`(logits/temperature) 후 softmax의 손계산 값(math로 torch 없이 계산)과 1e-6 이내로 같다(표 값은 소수 6자리 반올림). 온도 0.5와 2.0의 분포가 실제로 다르다(가장 큰 로짓 확률의 차이 > 0.05). O2(온도 무시)를 죽인다.
   - gemv resident: 레코드 명령 그대로(스윕 없음 → resident 최대 변 한 행) 돌리고, M=1에서 workset/llc 열 × LLC가 (2·side + side²)·4 바이트와 1% 이내로 같고, GFLOP/s 열 ÷ GB/s 열이 2·M·side²/workset과 3% 이내로 같다(두 열이 같은 중앙값 시간으로 나뉘어 시간이 약분된다). O3(workset 2배)·O5(GFLOP/s 2배)를 죽인다.
   - gemm peak: 같은 방식으로 정사각(M = side) workset = 3·side²·4와 GFLOP/s ÷ GB/s 비를 단언한다.
3. 보고서 낱말: 25행 「此前的에는」→「이전에는」, 24행 「indeed 없다」→「없다」, 44행 「…선택).peak로」→「…으로 선택했다. peak로 …」. 저장소 전체를 한자(grep `[\x{4e00}-\x{9fff}]`)로 다시 훑어 docs/reviews/lab-roofline.md와 docs/reviews/lab-a.md의 「確認」 2건도 「확인」으로 고쳤다. 남은 2건(lab-entry.md 「고칠 것 3」의 인용, lab-recordings.md의 「固定한다」 인용)은 잘못된 낱말을 그대로 인용한 기록이라 두었다.

### 커밋

- `e27db6b` test(F78-fix1): RED — 컨테이너에서 3 failed, 4 passed, exit 1 확인
- `33d6d6d` feat(F78-fix1): GREEN — 구현과 records.toml
- `cfb79f5` docs(F78-fix1): 낱말 수정
- (이 보고서 커밋)

### 뮤턴트(저자 확인)

「독립 확인 r1」의 생존 뮤턴트 3개를 고친 뒤의 시험으로 컨테이너에서 돌렸다. 변형 파일만 읽기 전용으로 오버레이하고, 작업 트리는 매번 깨끗했다.

| 뮤턴트 | 변경 | 돌린 시험 | 결과 |
|---|---|---|---|
| O2 sampling-temp-ignored | `mie/cli.py`의 `apply_temperature(logits, temperature).softmax(dim=-1)` → `logits.softmax(dim=-1)` | `tests/test_records.py -k f78_sampling_example_runs` | 사망(1 failed, exit 1) |
| O3 gemm-workset-double | `bench/run_ch03_gemm.py`의 workset `* ELEM_BYTES` → `* ELEM_BYTES * 2` | `tests/test_records.py tests/test_ch03_cli.py -k "f78_gemv_resident_runs or f78_gemm_peak_runs or cli_bench_gemm_columns"` | 사망(2 failed, 3 passed, exit 1) |
| O5 gemm-gflops-double | `bench/run_ch03_gemm.py`의 `2 * row_m * side * side` → `4 * row_m * side * side` | 위와 같은 시험 | 사망(2 failed, 3 passed, exit 1) |

### 시험 출력 줄

- 이미지 빌드: `docker build -t mie:lab-entry -f Dockerfile .` → exit 0(커밋 트리로 다시 빌드)
- RED(변경된 시험 파일만 오버레이): `uv run pytest tests/test_records.py -k f78` → exit 1, `3 failed, 4 passed, 7 deselected in 8.35s`
- GREEN subset(구현·records 오버레이): 같은 명령 → exit 0, `7 passed, 7 deselected in 16.31s`
- GREEN 회귀(test_records, test_ch03_cli, test_ci_and_docs, test_record_tapes): exit 0, `31 passed in 27.16s`
- `uv run pytest -m "not gpu"` 1회: exit 0, `609 passed, 2 deselected in 112.11s`
- `uv run pytest -m "not gpu"` 2회: exit 0, `609 passed, 2 deselected in 106.68s`
- `uv run python sim/make_vectors.py --check` 1회·2회: 둘 다 exit 0, 출력 없음(불일치 없음)
- 긴 로그는 작업 노트의 임시 폴더(`kb-F78-fix1-logs`, 저장소 밖)에 있다.

### 넘길 것

1. `ch03-copy-bw-cpu`, `ch03-gemm-sweep-llc-cpu`, `ch03-warmup-effect-cpu`의 command에도 `--table-out`이 없어서 증거 수집기가 같은 방식으로 읽을 수 없다. 이 셋은 F78 이전부터 있던 레코드이고 이번 지시서의 고칠 것 1이 세 레코드를 지목했으므로 손대지 않았다.
2. 표 파일 이름(sampling_example.json, gemv_resident.json, gemm_peak.json)은 메모에 고정이 없고 kb 쪽 수집 설정도 아직 없다. 수집 설정을 쓸 때 이 절의 이름과 `--table-from`을 짝지어야 한다.

### 질문

(새 질문 없음. 「독립 확인 r1」이 수용한 이전 질문 4개는 이 티켓에서 다시 열지 않았다.)

### 속도 기록

- 시작: 2026-12-15 15:40 UTC(이 세션). 끝: 2026-12-15 15:48 UTC(보고서 커밋 직전).
- 끊긴 턴 수: 0.

## 독립 확인 r2

대상 `b98d328`(기준 `17b2cba`)을 `$HOME/tmp/ 아래 사본`에서 확인했다. 모든 실행과 뮤턴트는 사본에서만 했고 구현 트리는 보고서 커밋 전까지 고치지 않았다. 이미지 `mie:lab-F78-check-2` 빌드 exit 0.

### 메모·시험 대조

- 5.2절 시그니처 `ridge_point(peak_flops: float, bandwidth: float) -> float`, `gemm_shape_for_llc(llc_bytes: int, *, factor: int, elem_bytes: int) -> tuple[int, int]`, `matmul_flops`·`matmul_bytes`가 실제 소스와 같다.
- 5.3절 시험 이름(`test_matmul_flops_by_hand`, `test_matmul_bytes_by_hand`, `test_gemv_intensity_is_about_2_over_b`, `test_attainable_is_min`, `test_ridge_point`, `test_measure_excludes_warmup`, `test_measure_uses_mie_stats`, `test_measure_calls_sync_around_each_sample`, `test_llc_mode_working_set_exceeds_llc`, `test_rotate_mode_total_exceeds_llc`, `test_roofline_vectors_match`, `test_cli_bench_gemm_columns`, `test_sim_roofline_matches_mie_cost`, `test_collect_env_keys`)가 `tests/`에 있다.
- 6.7절 ch04 실습 4단계 명령이 `.github/workflows/ci.yml` 4단계와 `test_ci_step4_runs_ch04_exercises`에 맞다.
- F78 시험은 `tests/test_records.py`의 `test_f78_*` 7개와 `tests/test_ci_and_docs.py`의 `test_ci_step4_runs_ch04_exercises` 하나다. 단언은 레코드 명령을 그대로 실행해 `EVIDENCE_TABLE_DIR`에 쓴 JSON의 열·값을 본다.
- 변경 파일은 10개다: `.github/workflows/ci.yml`, `bench/records.toml`, `bench/run_ch03_gemm.py`, `mie/cli.py`, `mie/sampling.py`, `tests/test_ci_and_docs.py`, `tests/test_records.py`, `docs/reviews/lab-entry.md`, 한자 낱말 수정을 위한 `docs/reviews/lab-a.md`·`docs/reviews/lab-roofline.md`. 허용 경로 밖 변경 0. README와 GPU 레코드 명령은 바뀌지 않았다.

### 컨테이너 시험

- `uv run pytest -m "not gpu"` 1회: exit 0, `609 passed, 2 deselected in 119.64s (0:01:59)`
- 2회: exit 0, `609 passed, 2 deselected in 114.30s (0:01:54)`
- `uv run python sim/make_vectors.py --check`: exit 0, 출력 없음.

### 수정 1 확인(「독립 확인 r1」 고칠 것 1~3)

1. `bench/records.toml`의 표 레코드 3개 명령을 바꾸지 않고 컨테이너에서 `EVIDENCE_TABLE_DIR`를 임시 폴더로 두어 돌렸다(모두 exit 0). 결과 파일의 키는 `columns`·`rows`뿐이다.
   - `sampling_example.json`: 열 `temperature`, `logit`, `probability`, 15행, 첫 행 `[0.5, 2.0, 0.829245]`.
   - `gemv_resident.json`: 열 `M`, `GFLOP/s`, `GB/s`, `workset/llc`, 1행 `[1, 0.131, 0.263, 0.107]`.
   - `gemm_peak.json`: 같은 열 4개, 1행 `[4096, 1090.075, 1.597, 5.12]`.
   - 시험의 `_run_table_command`는 명령에 `--table-out`을 더하지 않고 records 명령을 그대로 쓴다.
2. 손계산 대조: 온도 0.5의 softmax 확률은 `[0.829245, 0.112226, 0.041286, 0.015188, 0.002055]`로 표 값과 같다. 온도 2.0은 가장 큰 로짓에서 0.374545로 달라 온도 무시 뮤턴트를 잡는다. M=1 workset은 `(2·1024 + 1024²)·4 = 4,202,496` B이고 `0.107 × 39,321,600` B(LLC)와 1% 안에서 같다. `GFLOP/s÷GB/s = 0.131/0.263 = 0.498`은 `2·1024²/4,202,496 = 0.499`와 1% 안이다. 정사각 peak는 `3·4096²·4 = 201,326,592` B이고 `5.12 × 39,321,600` B와 같다. `1090.075/1.597 = 682.58`은 `2·4096³/201,326,592 = 682.67`와 1% 안이다.
3. 낱말·한자: 저자 절 24·25·44행의 지적 낱말 3건은 고쳤고 `docs/reviews/lab-a.md`·`lab-roofline.md`의 한자 2건도 고쳤다. 공개 문서 전체 한자 grep은 3줄이 남는데 모두 잘못된 낱말을 그대로 인용한 기록(r1 보고서 문장 2줄과 `docs/reviews/lab-recordings.md` 1줄)이다. 새로 들어간 한자는 없다.

### 뮤턴트

사본에서 파일을 고친 뒤 그 파일 하나를 컨테이너 `/app`에 읽기 전용으로 마운트해 관련 시험을 돌리고 `git show HEAD:<path>`로 복원했다(매회 `git status --short` 빈 출력). r1 지정 6개(S1~S6)와 O2·O3·O5는 모두 사망했다. 자체 선택 O1·O7은 사망, O6은 동치 생존이다. 뮤턴트 12개 중 사망 11, 동치 생존 1이다.

| 뮤턴트 | 구분 | 변경 | 돌린 시험 | 결과 |
|---|---|---|---|---|
| S1 ci-drop-timing | r1 지정 | `.github/workflows/ci.yml`의 `--timing --table-out` 실행 줄 삭제 | `tests/test_ci_and_docs.py -k ch04_exercises` | 사망(1 failed, exit 1) |
| S2 ridge-invert | r1 지정 | `sim/roofline.py` `peak_flops / bandwidth` → `bandwidth / peak_flops` | `tests/test_roofline.py tests/test_records.py -k ridge` | 사망(2 failed, exit 1) |
| S3 intensity-double-bytes | r1 지정 | `mie/cli.py` 강도 표 바이트 수 ×2 | `tests/test_records.py -k gemv_intensity_runs` | 사망(1 failed, exit 1) |
| S4 sampling-col-rename | r1 지정 | `bench/records.toml` 열 `temperature` → `temp` | `tests/test_records.py -k f78_sampling_example_runs` | 사망(1 failed, exit 1) |
| S5 command-empty | r1 지정 | `bench/records.toml` ridge 명령 → `없음` | `tests/test_records.py -k f78_records_have_commands` | 사망(1 failed, exit 1) |
| S6 m-ignored | r1 지정 | `bench/run_ch03_gemm.py` `row_m = side if m is None else m` → `row_m = side` | `tests/test_records.py -k f78_gemv_resident_runs` | 사망(1 failed, exit 1) |
| O1 attn-divide-heads | 자체 | `mie/cli.py` `divmod(attention, cfg_like.n_layers)` → `num_attention_heads` | `tests/test_records.py -k f78_attn_flops_per_layer_runs` | 사망(1 failed, exit 1) |
| O2 sampling-temp-ignored | r1 자체·이번 지정 | `mie/cli.py` `apply_temperature(logits, temperature).softmax(dim=-1)` → `logits.softmax(dim=-1)` | `tests/test_records.py -k f78_sampling_example_runs` | 사망(1 failed, exit 1) |
| O3 gemm-workset-double | r1 자체·이번 지정 | `bench/run_ch03_gemm.py` workset `* ELEM_BYTES` → `* ELEM_BYTES * 2` | `tests/test_records.py tests/test_ch03_cli.py -k "f78_gemv_resident_runs or f78_gemm_peak_runs or cli_bench_gemm_columns"` | 사망(2 failed, 3 passed, exit 1) |
| O5 gemm-gflops-double | r1 자체·이번 지정 | `bench/run_ch03_gemm.py` GFLOP/s `2 * row_m * side * side` → `4 * row_m * side * side` | 위와 같은 시험 | 사망(2 failed, 3 passed, exit 1) |
| O6 ridge-scale-drop | 자체 | `mie/cli.py` `ridge_point(args.peak_gflops * 1e9, args.bandwidth_gbps * 1e9)` → 두 배율 제거 | `tests/test_records.py -k ridge_point_runs` | 동치 생존(1 passed, exit 0) |
| O7 ridge-one-sided-scale-drop | 자체 | `mie/cli.py` peak 쪽 `1e9`만 제거 | `tests/test_records.py -k ridge_point_runs` | 사망(1 failed, exit 1) |

O6은 `ridge_point`가 `peak_flops / bandwidth`라 분자의 1e9과 분모의 1e9이 약분되어 출력이 2.0으로 같아지는 동치 변형이다. 함수 계약을 어기는 변경이 아니므로 시험 약점으로 보지 않는다. 같은 CLI 자리에서 배율을 한쪽만 빠뜨린 O7은 죽어 단위 처리 시험이 유효함을 확인했다.

### 남은 것

- 높음·중간 지적 없다. 낮음 0.
- 질문 없음.
