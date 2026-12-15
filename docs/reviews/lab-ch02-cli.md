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

## 독립 확인 r1

다른 에이전트가 기준 `0d1488f`에서 끝 커밋 `5c36a72`를 받은 새 사본(`$HOME/tmp/` 아래)에서 실측과 뮤턴트로 확인했다. 저자 트리는 한 줄도 고치지 않았다.

- 기준선: 새 사본에서 `pytest -m "not gpu"`를 같은 조건으로 두 번 돌린 결과 각기 `414 passed, 1 deselected`, exit 0. `sim/make_vectors.py --check`도 exit 0. 저자 주장과 맞다.
- 두 엔진 greedy 동일성: 같은 프롬프트·temperature 0에서 `--engine mie`·`--engine hf`·기본값 세 출력을 토큰 16개까지 비교하니 문자 단위로 완전히 같았다(diff, 최대 차이 0).
- attn-dump 값: 헤더 `layer 0 head 0`, 6×6 full 행렬, 행 합 1.0, 인과 상삼 대각선 뒤 정확히 0. 표준 출력 값을 `sim.attention_matrix` 체인으로 직접 다시 계산한 값과 비겼을 때 최대 차이 0.0. GQA 대응(q head 0은 kv head 0을 봄)도 맞다.
- 캐시·kv-bytes 불변: 엔진 가드·none-모드 분기·`_cmd_attn_dump`를 제외한 나머지가 기준과 끝 커밋에서 byte로 동일하다. kv-bytes 수식과 report-kv/cat 출력도 실측으로 맞았다.

뮤턴트는 각각 `mie/cli.py`에 하나를 적용해 새 사본에서 `tests/test_ch02_cli.py`를 컨테이너로 돌리고 HEAD로 복원했다.

| 뮤턴트 | 적용 내용 | 시험 결과 | 판정 |
|---|---|---|---|
| M1 | attn-dump에서 행 정규화(softmax_rows) 제거 | 행 합 시험 실패 | 죽음 |
| M2 | attn-dump 층을 +1로 읽기(층 0 요청 시 층 1 출력) | 통과 | 살아남음 |
| M3 | attn-dump q 헤드를 +1로 읽기(q·kv 헤드 불일치) | 통과 | 살아남음 |
| M4 | 엔진 가드 조건을 hf에서 mie로 뒤집기 | hf+캐시 오류 시험 실패 | 죽음 |
| M5 | mie 생성 순전달의 입력 id를 +1로 바꾸기 | 두 엔진 동일성 시험 실패 | 죽음 |
| M6 | attn-dump 헤더의 헤드 칸을 고정 문자로 바꾸기 | 행 합 시험 실패 | 죽음 |
| M7 | attn-dump 행에서 pos 열을 제거하기 | 행 합 시험 실패 | 죽음 |

일곱 뮤턴트 중 다섯이 죽었다(죽임 비율 5/7). 각 핵심 함수마다 죽는 뮤턴트가 있다: attn-dump(M1·M6·M7), mie 생성(M5), 엔진 가드(M4).

약점 하나(중간 1): attn-dump의 행 합 시험은 정규화와 헤더 형식만 잡는다. M2(층 밀기)·M3(헤드 밀기)가 살아남은 것은 시험이 내보낸 값이 요청한 층·헤드의 값인지 근원까지 대조하지 않기 때문이다. softmax가 항상 행을 1로 정규화하고 헤더는 인자를 그대로 적어 출력하므로, 잘못된 층이나 q·kv 불일치 헤드의 값이라도 행 합 시험을 통과한다. attn-dump 결과의 정확함을 근원으로 확실히 하려면, 요청한 층·헤드에서 `sim.attention_matrix` 체인으로 다시 계산한 값과 표준 출력 값을 수치로 대조하는 시험이 더 필요하다.

확인 판정: 통과. 실측·뮤턴트·근원 대조가 모두 맞고, 요구한 뮤턴트 기준(핵심 함수당 죽는 뮤턴트, 최소 다섯)도 충족했다. 위 약점은 시험 강도의 문제이지 구현의 잘못이 아니다.

## 넘길 것

1. `ci.yml`에 ch02 연습 명령(generate 두 엔진 비교, attn-dump 행 합)을 넣는 일은 범위 밖으로 미뤘다. CI 편입은 별개 티켓에서 하면 좋겠다.
2. ch02 증거 기록(연습 명령 실행 결과의 기록물) 생성 경로가 아직 없다. F53의 지연 레코드 생성 질문과 같은 맥락에서 어느 티켓에서 만들지 정하면 좋겠다.

## 질문

1. 기본 엔진을 언제 `mie`으로 바꿀지: 지금은 설치본 호환을 위해 기본 `hf`다. ch02 태그·문서 발행 시점에 기본을 `mie`으로 뒤집는 결정이 따로 있으면 알려달라.
2. 메모 4.1절 표의 `mie/generate.py` 위치를 CLI(`mie/cli.py`)로 둘지, 아니면 `generate.py`에 엔진 선택 인자를 만드는 리팩터링을 별도 티켓으로 둘지 정해달라.
3. (수정 1) 티켓의 "허용 오차(ch02 fp32 상수)"를 Q6 방식(첫 실측을 상수로 고정)으로 해석하고
   `HF_ATTN_TOL = 1.175437e-07`을 박았다. 다른 특정 상수를 가리킨 것이면 알려달라. 상수를
   다시 승인받는 방식은 기존 Q6 상수와 같다.

## 속도 기록

- 시작: 2026-12-15 05:13 UTC, 끝: 2026-12-15 05:35 UTC경(이 보고서 커밋 직전)
- 끊긴 턴 수: 0
- 서브에이전트: 쓰지 않았다(모든 컨테이너 실행은 백그라운드 셸 + pidfile로 직접 굴렸다).
- 스스로 고친 실수: 시험 쪽 버그 두 개(`84f26dc` 파싱, `0f78a5f` 단언)와 미사용 import 하나(`edfc060`). 구현 로직 자체는 RED→GREEN 이후 한 줄도 고지지 않았다.

## 수정 1 (티켓 F63-fix1: attn-dump이 요청한 층·헤드의 값을 내는지 시험)

독립 확인 r1의 약점(중간 1)을 메우는 시험만 추가했다. `mie/` 동작은 한 줄도 바뀌지 않았다.

- 새 시험: `tests/test_ch02_cli.py`의 `test_cli_attn_dump_matches_hf_attentions`(커밋 `ab5eb1e`).
  `mie attn-dump --layer L --head H`의 표준 출력 행렬과, 같은 입력(같은 토크나이저로 인코딩한
  프롬프트 "KV caching speeds up decoding")을 넣은 HF 모델(`attn_implementation="eager"`,
  fp32)의 `output_attentions=True` 결과 `attentions[L][0, H]`를 최대 절대 오차로 대조한다.
- 쌍: 서로 다른 (layer, head) 세 쌍. SmolLM2-135M은 q 헤드 9개, kv 헤드 3개(그룹 크기 3)라서
  (0, 0)과 (0, 1)은 같은 kv 그룹(둘 다 kv 헤드 0) 안의 다른 q 헤드이고, (17, 5)는 다른 kv
  그룹(헤드 5 → kv 헤드 1)이다. kv 헤드가 틀리거나 q 헤드가 밀리면 값이 어긋나므로 이 쌍들이
  M2·M3 계열 구현을 잡는다. 같은 kv 그룹 안의 헤드 0·1도 q 투영이 달라 행렬이 실제로 다르다는
  것(실측 최대 차이 1.603654e-01)을 `> 1e-3` 단언으로 함께 고정했다. 행렬이 우연히 같으면
  헤드 밀기 구현을 이 시험이 잡지 못하기 때문이다.
- 허용 오차: 티켓의 "ch02 fp32 상수"를 기존 ch02 대조 시험들과 같은 Q6 방식(첫 실측 값을
  상수로 고정하고 손으로 상한을 먼저 두지 않는다)으로 해석했다. 저장소에 어텐션 확률 대조의
  fp32 상수는 이미 존재하지 않는다(기존 `HF_HIDDEN_TOL`·`HF_LOGITS_TOL`은 hidden·logits 전용,
  `vectors/attention_matrix.json`의 1e-12는 fp64 체인 대조 전용). 첫 실측(2026-12-15, 컨테이너,
  fp32, transformers 5.25.0 eager, 스레드 4): 세 쌍의 최대 절대 오차가 1.175437e-07,
  9.338295e-08, 7.430487e-08이었고, 최댓값을 그대로 시험 상수 `HF_ATTN_TOL = 1.175437e-07`로
  박았다. 다른 CPU·BLAS에서는 값이 달라질 수 있다는 점은 기존 Q6 상수와 같은 한계다(질문 3).
- 뮤턴트 재주입(수정 전 판 실패·수정 후 통과): 사본 `$HOME/tmp/mie-lab-ch02-cli-fix1/mutant`
  (작업 트리 c6a4ddb+새 시험)에 하나씩 적용하고 새 시험만 컨테이너에서 돌렸다.
  - M2(층을 +1로 읽기, `if i == args.layer:` → `if i == args.layer + 1:`): 실패.
    `layer 0 head 0: max_abs=0.4985613410487798 > 1.175437e-07`.
  - M3(q 헤드만 +1로 읽기, `q[0, args.head]` → `q[0, args.head + 1]`, q·kv 헤드 불일치): 실패.
    `layer 0 head 0: max_abs=0.1603655136027995 > 1.175437e-07`.
  - 뮤턴트 없이(작업 트리): 통과. 아래 공식 검증에서 두 번째로 확인했다.
- 공식 검증(이미지 `mie:lab-ch02-cli-fix1`, 커밋 `ab5eb1e`에서 빌드):
  - `uv run pytest -m "not gpu"` 1회차: 415 passed, 1 deselected in 61.69s, exit 0.
  - `uv run pytest -m "not gpu"` 2회차: 415 passed, 1 deselected in 60.16s, exit 0.
  - `uv run python sim/make_vectors.py --check`: exit 0.
  - 시험 수는 414(+1 new)에서 415다. 로그는 `$HOME/tmp/mie-lab-ch02-cli-fix1/` 아래에 있다.
- merge 때 겹칠 파일: `tests/test_ch02_cli.py`, `docs/reviews/lab-ch02-cli.md`.
- 하지 않은 것: `mie/`·`sim/` 동작 변경 없음(시험과 보고서만). `ci.yml` 편입은 하지 않았다(뒤
  티켓). 뮤턴트 사본은 `$HOME/tmp` 아래에 두었고 작업 트리는 건드리지 않았다.
- 속도 기록(수정 1): 시작 2026-12-15 06:04 UTC경, 끝은 이 커밋 직전. 끊긴 턴 수 0.
  서브에이전트는 쓰지 않았다. 스스로 고친 실수: 새 시험 주석에 문장이 중간에 끊인 주석을
  커밋 전에 한 번 고쳤다(동작에는 영향 없음).

## 독립 확인 r2

다른 서브에이전트가 기준 `c6a4ddb`에서 끝 `be56209`를 받은 새 사본(`$HOME/tmp/` 아래)에서
실측과 뮤턴트로 확인했다. 설치본 코드는 한 줄도 고치지 않았다. 이번은 2차다. 1차에서
잡힌 약점(attn-dump 값이 요청한 층·헤드의 값인지 근원까지 대조하는 시험이 없던 점)을
메운 수정 1의 시험을 이번에 검증했다.

- 범위 대조(`c6a4ddb..be56209`): 바뀐 파일은 `tests/test_ch02_cli.py`와
  `docs/reviews/lab-ch02-cli.md` 둘뿐이다. `mie/`·`sim/` 동작 코드는 한 줄도 바뀌지
  않았다. 작업 나무는 깨끗하다(`git status` 비어 있음).
- 메모 대조(시그니처·시험 이름·단언): 메모 4.3절의 `test_generate_engine_mie_matches_ch01`
  (단언: 두 엔진 greedy 토큰열 같음), `test_cli_attn_dump_rows_sum_to_one`
  (단언: 행 합 1, full 행렬, 인과 대각선 뒤 0)은 실제 시험과 이름·단언이 같다. 수정 1이
  더한 `test_cli_attn_dump_matches_hf_attentions`는 티켓 F63-fix1이 요구한 시험이다.
  메모 4.1·4.2절 명세와 설치본의 차이 두 가지는 이미 질문으로 남은 것이라 기준 안 결함이
  아니다: 엔진 선택을 `mie/generate.py`가 아니라 `mie/cli.py`의 `_cmd_generate`에 둔 점
  (`mie/cli.py:269`, 분기 `mie/cli.py:343-356`), 메모가 기본 엔진을 정하지 않아 `hf`로 둔
  점(`mie/cli.py:536`, `default=None`).
- 기준선 실측(새 사본, 컨테이너 `mie:lab-F63-check-2`, fp32, 스레드 4): `pytest -m "not
  gpu"`를 두 번 돌려 각기 `415 passed, 1 deselected`, 종료 코드 0. `sim/make_vectors.py
  --check`도 종료 코드 0. 수정 1의 주장(415 x2)과 맞다.
- 뮤턴트(각 핵심 함수 하나씩, 총 6개, 모두 죽음): 새 사본에 `mie/cli.py` 한 줄을 바꿔
  컨테이너에서 `tests/test_ch02_cli.py`를 돌리고 원본으로 되돌렸다.

  | 뮤턴트 | 적용 내용 | 죽인 시험 | 판정 |
  |---|---|---|---|
  | attn-dump 정규화 제거 | `softmax_rows`를 빼고 스케일 점수를 내보냄 | `test_cli_attn_dump_rows_sum_to_one` | 죽음 |
  | attn-dump 층 밀기 | 요청한 층보다 하나 높은 층을 읽음 | `test_cli_attn_dump_matches_hf_attentions` | 죽음 |
  | attn-dump 헤드 밀기 | 요청한 q 헤드를 하나 높임 | `test_cli_attn_dump_matches_hf_attentions` | 죽음 |
  | attn-dump kv 헤드 대응 깨기 | q 헤드를 그대로 kv 헤드로 쓰는 옳지 않은 대응 | `test_cli_attn_dump_matches_hf_attentions` | 죽음 |
  | 엔진 가드 반전 | hf 전용 가드를 mie로 바꿈 | `test_engine_hf_with_cache_is_error` | 죽음 |
  | mie 순전파 입력 밀기 | mie 엔진에 넣는 입력 id를 하나 높임 | `test_generate_engine_mie_matches_ch01` | 죽음 |

  층·헤드·kv 대응을 바꾸는 세 뮤턴트가 새 시험에서 죽은 실제 최대 절대 오차는 각기
  `layer 0 head 0: 0.4985613410487798`(층 밀기), `layer 0 head 0: 0.1603655136027995`
  (헤드 밀기), `layer 0 head 1: 0.4448942449699354`(kv 대응 깨기)였다. 층·헤드 밀기 값은
  수정 1 기록의 첫 실측과 정확히 같다.
- 새 시험의 타당성(`test_cli_attn_dump_matches_hf_attentions`): attn-dump 표준 출력 행렬과
  HF 모델(`attn_implementation="eager"`, fp32)의 `attentions[L][0, H]`를 원소 단위로 빼
  최대 절대 차이로 재는 것이 맞다(`(want - got).abs().max()`, 허용 오차 `1.175437e-07`).
  HF 모델을mie 엔진 가중치와 따로 받아 대조하므로 순환 대조가 아니다. 대조 쌍은 서로 다른
  (층, 헤드) 세 개: (0,0)·(0,1)은 같은 kv 그룹(둘 다 kv 헤드 0) 안의 다른 q 헤드이고,
  (17,5)는 다른 kv 그룹(kv 헤드 1)이다. 같은 kv 그룹 안의 두 행렬이 우연히 같으면 헤드를
  미는 구현을 못 잡으므로, 두 행렬의 최대 차이가 `1e-3`보다 큼도 함께 고정했다(실측
  0.1603655136027995). 세 쌍 모두 HF와 허용 오차 안에서 맞아, kv 헤드 대응과 층·헤드
  선택이 값까지 옳음을 근원에서 확인했다.
- 넘길 것: 없음(기준 안 신규 결함 0).
- 확인 판정: 통과. 시그니처·시험 이름·단언이 메모와 맞고, 허용 경로 밖 변경이 없으며, 6개
  뮤턴트가 전부 죽고, 새 시험이 HF 값과 원소 단위로 대조해 층·헤드·kv 대응을 가린다.