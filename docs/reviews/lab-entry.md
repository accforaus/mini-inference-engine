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
- `bench/records.toml`의 `ch04-step-latency-qwen3-8b-cache-gpu` 행 노트는 설치본 `mie/cli.py`의 generate 해석기에 `--device` 옵션이 없다고 적혀 있다. 지금 트리에도 indeed 없다(GPU 레코드라 이 티켓 범위 밖, 「없음」으로 그대로 둔다).
- `--quick`이 sides를 명시적으로 받아도 변 상한(512)을 적용하도록 고쳤다(`bench/run_ch03_gemm.py`).此前的에는 스윕이 아닌 호출에서 `--quick`이 변 상한을 못 막아, 시험이 「작은 입력」으로 못 돌렸다. CI의 `--sweep --quick` 동작은 그대로다.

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

1. `ch03-gemm-peak-cpu`: 메모가 「큰 정방 GEMM」의 모양을 정하지 않았다(llc 모드 가장 큰 정사각 변, 변 상한 4096으로 선택).peak로 의도한 모양(예: 더 큰 변, 다른 크기 모드)이 있으면 알려 달라.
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