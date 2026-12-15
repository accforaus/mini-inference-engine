# F76 보고서 — lab README 장 표와 태그 준비 상태 다시 점검

브랜치 `lab-readme`, 기준 `17b2cba`(lab main). 지시서: 티켓 F76. 목표는 첫 점검 표의 재확인, 문서·시험·주석만으로 닫히는 결함 닫기, README 「챕터 태그」 표 채우기, 컨테이너 시험이다. 이 작업은 리뷰 판정을 하지 않는다.

## 저자 절

한 것:

1. 첫 점검 표(`docs/reviews/lab-tagcheck.md`)의 행을 지금 트리에서 같은 명령으로 다시 돌렸다. 컨테이너 이미지는 `docker build -t mie:lab-readme -f Dockerfile .`(exit 0)이고, 모든 실행은 컨테이너 안에서 브랜치 이름을 넣은 컨테이너 이름(`lab-readme-*`)으로 했다. 모델은 호스트 HF 캐시를 `/hf`에 마운트해 토큰 없이 썼다.
2. README 「챕터 태그」 표를 ch00~ch04 행으로 채웠다. RED 커밋 `e40e6f8`(표가 비어 있어 새 시험 `tests/test_readme_chapter_table.py`가 실패), GREEN 커밋 `36fe43b`(표 채움, 212 passed).
3. 지시서 2번목: 문서·시험·주석만으로 닫히는 결함은 README 표 하나로 닫았고, 코드(`mie/`) 동작을 바꿔야 하거나 CI를 고쳐야 하는 것은 「넘길 것」에 목록으로 남겼다. git 태그는 만들지 않았다(지시서 금지).
4. 컨테이너 시험: `uv run pytest -m "not gpu"` 2회, `uv run python sim/make_vectors.py --check` 2회(아래 시험 출력 줄).

메모와 설치본이 다른 곳(가장 보수적인 쪽으로 진행):

- 메모 6.7절의 ch04 태그 기준은 「실습 4단계가 CI 4단계에서 종료 코드 0」인데, 설치본 CI의 4단계에는 ch01~ch03 실습 명령만 있다(`.github/workflows/ci.yml`, 「4. 실습 명령」 단계; ch04 명령은 없다). ch04 실습 명령 4개는 컨테이너에서 직접 돌려 exit 0을 확인했고 표에는 적었지만, CI에는 추가하지 않았다(CI 변경은 이 티켓의 「문서·시험·주석」 범위가 아니다).
- 지시서의 표 열 이름 「녹화 대본」은 README에서 「대본」이라는 단어가 공개 문서 시험(`tests/test_public_docs.py`의 금지 목록)에 걸리므로 기존 README 관례대로 「녹화 스크립트」 열로 썼다.

## 「그때 → 지금」 표

「그때」는 첫 점검 표(`docs/reviews/lab-tagcheck.md`, 티켓은 lab `8c41e75` 기준이라고 적고, 그 보고서 자체의 기준은 `07cfc5a`)의 결과 열이다. 「지금」은 이 티켓에서 같은 명령으로 다시 돌린 결과이고, 전부 `mie:lab-readme` 이미지(끝 커밋 트리)에서 실측했다.

| 장 | 확인 항목 | 그때 | 지금 | 근거(지금) |
|---|---|---|---|---|
| ch01 | 메모 3.1절 파일 전부 존재 | 통과 | 통과 | `git ls-files` 12개 경로 확인 |
| ch01 | `vectors/sampling.json`과 `--check` | 통과 | 통과 | 파일 있음, `--check` exit 0 ×2 |
| ch01 | 실습 명령 3단계가 CI 4단계에서 exit 0 | 없음 | 통과 | ci.yml 4단계에 1~3단계(commands 3줄+diff), `tests/test_ci_and_docs.py`가 고정 |
| ch01 | 실습 1단계 generate(온도 0, show-ids) | 통과 | 통과 | exit 0, 끝에 `new_tokens: 64` |
| ch01 | 실습 2단계 온도 0 두 번 동일 | 통과 | 통과 | 두 stdout `diff` 결과 `SAME_STDOUT`, exit 0 |
| ch01 | 실습 3단계 pytest 두 파일 | 통과(29 passed) | 통과 | 재실행 `29 passed in 31.66s`, exit 0 |
| ch01 | 토큰 세기 명령 `mie tokenize` | 통과 | 통과 | exit 0(예문이 달라 `n_tokens` 수는 그때와 다를 수 있다) |
| ch01 | 레코드 진입점 6개 이름 | 없음 5/6 | 통과(1개 남음) | `bench/records.toml` 33행, `tests/test_records.py`가 메모 id 전수와 대조. `ch01-sampling-example-illustrative`의 명령은 아직 「없음」 |
| ch01 | README 챕터 태그 표에 ch01 행 | 없음 | 통과 | 이 티켓의 GREEN 커밋 |
| ch01 | 녹화 | 없음 | 통과 | `recordings/ch01-tokens.tape`+meta+apt-manifest. 확장안의 `--stream`은 CLI에 없어 `--show-ids`로 대체했고 `tests/test_record_tapes.py`가 고정 |
| ch02 | fp32 HF 대조 시험 | 통과 | 통과 | 재실행 `2 passed in 9.74s`, exit 0 |
| ch02 | 실습 2단계 `mie generate --engine mie` | 실패(exit 2, 명령 없음) | 통과 | 설치본에 `--engine` 있음(`mie/cli.py` generate 인자), 재실행 exit 0, CI 4단계에도 있음 |
| ch02 | 실습 3단계 `mie attn-dump` | 실패(exit 2, 명령 없음) | 통과 | 설치본에 있음, 재실행 exit 0, CI 4단계에도 있음 |
| ch02 | 레코드 진입점 6개 이름 | 없음 6/6 | 통과(1개 남음) | `bench/records.toml`. `ch02-attn-flops-per-layer-smollm2-135m-model`의 명령은 아직 「없음」 |
| ch02 | README 표 ch02 행 | 없음 | 통과 | 이 티켓 |
| ch02 | 녹화 | 없음 | 통과 | `recordings/ch02-attention.tape`+meta+apt-manifest |
| ch03 | 실습 1단계 `mie env` | 통과(CI에 이미 있음) | 통과 | 재실행 exit 0, CI 4단계에도 있음 |
| ch03 | 실습 2단계 `mie bench bandwidth` | 통과, CI 미포함 | 통과, CI 포함 | 재실행 exit 0(전체), CI 4단계는 `--quick`(결정 Q7) |
| ch03 | 실습 3단계 `mie bench gemm --sweep --size-mode llc` | 통과, CI 미포함 | 통과, CI 포함 | 재실행 exit 0(전체), CI 4단계는 `--quick`, `--quick` 두 개도 exit 0 |
| ch03 | 실습 4단계 pytest ch03 두 파일 | 통과(15 passed) | 통과 | 재실행 `15 passed in 1.71s`, exit 0 |
| ch03 | CI가 `--quick`만 돌림 | 부분 통과(CI에 bench 없음) | 통과 | ci.yml 4단계에 `--quick` 두 개, `tests/test_ci_and_docs.py`가 `--quick` 없는 bench 부재를 고정 |
| ch03 | README 표 ch03 행 | 없음 | 통과 | 이 티켓 |
| ch03 | 녹화 | 없음 | 통과 | `recordings/ch03-hardware.tape`+meta+apt-manifest |
| ch04 | README 표 ch04 행과 실습 명령 | (첫 점검 표에 없는 장) | 통과 | 이 티켓. 표의 ch04 실습 명령 4개를 컨테이너에서 직접 돌려 전부 exit 0, `pytest tests/ -k ch04`은 `52 passed, 555 deselected` |
| ch04 | 녹화 | (없음) | 통과 | `recordings/ch04-cache-timing.tape`+meta+apt-manifest |
| 공통 | 태그 | 0개 | 0개 | `git tag -l` 0줄. 태그는 대표 결정(지시서 금지) |
| GPU | `ch03-copy-bw-gpu`, `ch03-gemm-sweep-gpu`, `ch04-kv-alloc-delta-qwen3-8b-gpu`, `ch04-step-latency-qwen3-8b-cache-gpu` | (확인 대상 아님) | GPU 없음, 확인 못 함 | 이 창에는 GPU가 없다. GPU 표시 시험은 `-m gpu --collect-only`로 2개 수집되며(`test_ch03_gpu.py`, `test_ch04_qwen3_min.py::test_alloc_delta_close_to_formula_gpu`), `-m "not gpu"` 실행에서는 2개 deselected로 요약에 남는다. 측정값은 검증하지 못했다 |

## 넘길 것

1. 명령이 「없음」인 비 GPU 레코드 6개의 진입점은 코드 작업이다(새 bench 스크립트 또는 CLI 옵션이 필요하고, 주석·문서·시험만으로는 못 닫는다): `ch01-sampling-example-illustrative`, `ch02-attn-flops-per-layer-smollm2-135m-model`, `ch03-gemv-resident-cpu`, `ch03-gemm-peak-cpu`, `ch03-ridge-point-cpu`, `ch03-gemv-intensity-model`. 표(`bench/records.toml`)와 대조 시험(`tests/test_records.py`)은 이미 있어 이름은 고정돼 있다.
2. ch04 실습 명령이 CI 4단계에 없다(메모 6.7절 기준). ci.yml 변경이 필요하므로 이 티켓 범위로 보지 않고 손대지 않았다. 표의 ch04 명령 4개는 컨테이너에서 exit 0을 확인했으므로 CI에 넣을 준비는 돼 있다.
3. GPU 4개 레코드와 GPU 표시 시험 2개는 GPU 장비에서 확인해야 한다. 이 창은 GPU가 없어 「확인 못 함」으로 남겼다.
4. `mie flops`의 열에 레이어당 어텐션 FLOPs가 따로 없다(전체 `attention` 열만 있음). `ch02-attn-flops-per-layer-…`를 닫을 때 「레이어 수로 나눈다」는 방법을 문서로 정할지, 명령을 낼지 각 장 태그 전 작업에서 정하면 된다.

## 질문

1. README 표의 녹화 열 이름을 「녹화 스크립트」로 썼다(지시서는 「녹화 대본 경로」). 「대본」은 공개 문서 시험 금지 단어라 기존 README 관례를 따랐다. 다른 이름이 필요하면 알려 달라.
2. ch04 실습 명령을 CI 4단계에 넣을지는 ch04 태그 준비 티켓에서의 결정 사항으로 두었다. 이번에는 표에는 적고 CI에는 넣지 않았다.

## 시험 출력 줄

- 이미지 빌드: `docker build -t mie:lab-readme -f Dockerfile .` → exit 0
- `uv run pytest -m "not gpu"` 1회: exit 0, `605 passed, 2 deselected in 88.59s`
- `uv run pytest -m "not gpu"` 2회: exit 0, `605 passed, 2 deselected in 89.27s`
- `uv run python sim/make_vectors.py --check` 1회·2회: 둘 다 exit 0, 출력 없음(불일치 없음)
- RED: `pytest tests/test_readme_chapter_table.py`(수정 전 트리) → exit 1, `1 failed, 3 passed`(행 없음 단언이 실패)
- GREEN: `pytest tests/test_readme_chapter_table.py tests/test_public_docs.py tests/test_ci_and_docs.py tests/test_record_tapes.py` → exit 0, `212 passed in 10.14s`
- 재확인 18개 컨테이너 전부 exit 0(ch01 generate ×2+diff, ch01 pytest 29 passed, tokenize, flops, ch02 HF 대조 2 passed, `--engine mie`, attn-dump, env, bandwidth, gemm 스윕, `--quick` 두 개, ch03 pytest 15 passed, ch04 kv-bytes/report-kv/timing, `pytest -k ch04` 52 passed, GPU 수집 2개)
- 긴 로그는 작업 노트의 `$HOME/tmp/kb-F76-logs/`에 있다(저장소 밖).

## 안 한 것

- git 태그를 만들거나 지우지 않았다(지시서 금지). push하지 않았다.
- GPU 측정을 하지 않았다(GPU 없음).
- `mie/` 코드, CI, 녹화 대본은 고치지 않았다(범위 밖).

## 속도 기록

- 시작: 2026-12-15 14:10 UTC(이 세션). 끝: 2026-12-15 15:05 UTC(보고서 커밋 직전).
- 끊긴 턴 수: 0.

## merge 때 겹칠 파일

- `README.md`(「챕터 태그」 절), `tests/test_readme_chapter_table.py`(신규), `docs/reviews/lab-readme.md`(신규). 다른 브랜치가 이 경로를 건드리지 않는 한 겹치지 않는다.