# lab-ch02-cli 작업 보고서 (티켓 F63: mie generate --engine 과 mie attn-dump)

브랜치 `lab-ch02-cli`, 기준 `0d1488f`에서 시작. 이 문서는 구현과 저자 확인까지의 기록이다.
교차 확인 판정은 다른 에이전트가 새 사본에서 맡는다.

## 저자 절

- 범위: 티켓 F63의 목표 2항목.
  1. `mie generate --engine mie|hf`: 생성에 쓸 순전달 함수를 고른다. `mie`은 ch01의 순수 파이토치 설치본(`mie.model`의 가중치·`mie.generate`의 순전달), `hf`는 transformers 모델의 순전달. 캐시 없는 생성(`--cache-mode none`, 기본)에서만 선택지가 유효하다.
  2. `mie attn-dump`: 특정 층·헤드의 어텐션 확률 행을 표준 출력에 내보낸다. 출력 형식은 탭 구분, 첫 줄은 헤더 `layer<TAB>N<head<TAB>H`, 그 뒤 각 줄은 `pos<TAB>확률 들(공백 구분)`. 확률은 `vectors/attention_matrix.json`의 `expected.probs`와 같은 full S×S 행렬(대각선 뒤는 0)이며, 행 합은 1이다. 계산은 엔진 가중치에서 q/k를 뽑아 RoPE를 적용하고, `sim.attention_matrix`의 `scaled_dot_scores` → `apply_causal_mask` → `softmax_rows` 체인을 float64로 태운 것이다. GQA에서는 q head h가 kv head `h // (H/H_kv)`를 본다. dtype은 fp32로 고정했다(메모·연습 명령 어디에도 선택지가 없다).

- 커밋(모두 새 커밋, 경로 지정 add):
  - `40fb4c7` RED: `tests/test_ch02_cli.py`(신규, 시험 4개). 컨테이너에서 `4 failed in 0.24s`, exit 1. 실패 사유가 티켓이 말한 것과 같다: `unrecognized arguments: --engine mie`, `invalid choice: 'attn-dump'`.
  - `9decd11` GREEN: `mie/cli.py`에 `--engine mie|hf` 인자와 HF/엔진 분기, `attn-dump` 하위 명령·`_cmd_attn_dump` 추가.
  - `84f26dc` fix(시험): attn-dump 출력의 확률 칸(두 번째 탭 필드)을 공백으로 다시 나눈다. 구현은 맞고 시험 파싱이 틀렸다.
  - `0f78a5f` fix(시험): 단언을 full matrix 기준으로 고친다. 행은 pos+1 이후에 0을 가진 full S×S이고, 행 합이 1이다.
  - `edfc060` chore: `_cmd_attn_dump`에서 사용하지 않는 `import numpy as np` 제거.

- 두 엔진의 greedy 토큰 흐름: 같은 프롬프트에서 `--engine mie`와 `--engine hf`의 출력 텍스트가 문자 단위로 같았다(연습 명령의 프롬프트 "The capital of France is", temperature 0). 허용 오차를 만질 일이 없었다.
- 기본 엔진: `--engine`을 생략하면 `hf`로 동작한다(근거는 「메모와의 차이」 1번).
- 가드: `--engine hf`를 명시하면서 `--timing`·`--report-kv`·캐시 모드 중 하나를 함께 쓰면 parser 오류로 끝낸다(메시지에 "캐시 없는 생성"). 이 경로들은 항상 Transformer 엔진을 쓰고, HF 모델에는 `.cfg`가 없어서 캐시 경로를 탈 수 없기 때문이다.
- 하지 않은 것(범위 밖): `mie/generate.py`·`mie/model/`·`sim/`은 고치지 않았다. `--cache-impl`(F53)·`--kv-bytes`(F54) 동작은 그대로다. `ci.yml`은 손대지 않았다(ch02 연습 명령의 CI 편입은 F61에서 뒤로 미룬 별개 작업이다). `--engine`을 mie일 때의 캐시 생성·timing 조합은 만들지 않았다(티켓 범위 밖).

## 메모와의 차이

1. 기본 엔진: 메모 4.2절은 기본 엔진을 명시하지 않는다. 기준 커밋 `0d1488f`의 `mie/cli.py:337-349`은 캐시 없는 생성에서 항상 HF를 썼으므로, 기본값을 `hf`로 두는 것이 설치본 동작을 보존하는 가장 보수적인 선택이라고 판단했다. ch02 태그 이후 기본을 `mie`으로 뒤집을지는 질문 1로 넘긴다.
2. 구현 위치: 메모 4.1절의 표는 엔진 선택을 `mie/generate.py`에 두는 것처럼 적혀 있다. 그런데 `generate()`는 이미 `ForwardFn`을 인자로 받기 때문에, 엔진 선택은 사실상 순전달 함수 고르는 일이고, 그 결정 자리는 CLI다. 그래서 `mie/cli.py`의 `_cmd_generate`에서만 처리하고 `mie/generate.py`는 그대로 두었다. 질문 2로 넘긴다.

## 중간 실패 기록 (정직하게)

GREEN 이후 컨테이너 시험 4회차(run1, run2, final1, final2)에서 모두 `1 failed, 413 passed, 1 deselected`로 exit 1이었다. 실패한 것은 새 시험 `test_cli_attn_dump_rows_sum_to_one`였고, 원인은 구현이 아니라 시험 쪽이었다.

- run1/run2 실패: 확률을 한 칸으로 보고 `float()`로 바꾸려다 공백 구분 여러 수를 만나 실패했다. `84f26dc`로 파싱을 고쳤다.
- final1/final2 실패: 행을 삼각 형식으로 단언했으나 실제 출력은 대각선 뒤가 0인 full S×S(`vectors/attention_matrix.json`의 `expected.probs` 모양과 일치). `0f78a5f`로 단언을 고쳤다.
- 두 고침 모두 시험만 건드렸고, 구현 코드는 `9decd11` 이후 한 줄도 바뀌지 않았다(`edfc060`은 미사용 import 제거뿐).

## 시험 출력 (공식 검증, 트리의 끝 커밋 edfc060에서)

컨테이너 실행은 README 방식(`docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf -v "$HOME/.cache/huggingface:/hf" mie:lab-ch02-cli uv run ...`), 컨테이너 이름에는 브랜치명을 넣었다. 모델은 토큰 없이 캐시 마운트로 받았다.

| 항목 | 결과 |
|---|---|
| `uv run pytest -m "not gpu"` 1회차 | 414 passed, 1 deselected in 67.10s, exit 0 |
| `uv run pytest -m "not gpu"` 2회차 | 414 passed, 1 deselected in 64.97s, exit 0 |
| `uv run python sim/make_vectors.py --check` 1회차 | exit 0 |
| `uv run python sim/make_vectors.py --check` 2회차 | exit 0 |

시험 수는 기준 410(+1 deselected)에서 새 시험 4개를 더해 414다. 로그는 `$HOME/tmp/` 아래 로그 디렉터리에 남겼다.

## 연습 명령 실측 (메뉴얼 확인)

- 2단계 `mie generate --engine mie --model HuggingFaceTB/SmolLM2-135M --prompt "The capital of France is" --temperature 0`: exit 0, 출력 텍스트가 `--engine hf` 실행과 일치.
- 3단계 `mie attn-dump --model HuggingFaceTB/SmolLM2-135M --prompt "KV caching" --layer 0 --head 0`: exit 0, 행 3개, 각 행 합이 정확히 1.0.
- `--engine` 없이 같은 생성: exit 0, `--engine hf` 출력과 일치(기본값 확인).
- `attn-dump`를 기본 프롬프트(토큰 10개)로: exit 0.

## 넘길 것

1. `ci.yml`에 ch02 연습 명령(generate 두 엔진 비교, attn-dump 행 합)을 넣는 일은 범위 밖으로 미뤘다. CI 편입은 별개 티켓에서 하면 좋겠다.
2. ch02 증거 기록(연습 명령 실행 결과의 기록물) 생성 경로가 아직 없다. F53의 지연 레코드 생성 질문과 같은 맥락에서 어느 티켓에서 만들지 정하면 좋겠다.

## 질문

1. 기본 엔진을 언제 `mie`으로 바꿀지: 지금은 설치본 호환을 위해 기본 `hf`다. ch02 태그·문서 발행 시점에 기본을 `mie`으로 뒤집는 결정이 따로 있으면 알려달라.
2. 메모 4.1절 표의 `mie/generate.py` 위치를 CLI(`mie/cli.py`)로 둘지, 아니면 `generate.py`에 엔진 선택 인자를 만드는 리팩터링을 별도 티켓으로 둘지 정해달라.

## 속도 기록

- 시작: 2026-12-15 05:13 UTC, 끝: 05:35 UTC경(이 보고서 커밋 직전)
- 끊긴 턴 수: 0
- 서브에이전트: 쓰지 않았다(모든 컨테이너 실행은 백그라운드 셸 + pidfile로 직접 굴렸다).
- 스스로 고친 실수: 시험 쪽 버그 두 개(`84f26dc` 파싱, `0f78a5f` 단언)와 미사용 import 하나(`edfc060`). 구현 로직 자체는 RED→GREEN 이후 한 줄도 고지지 않았다.