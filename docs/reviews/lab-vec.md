# F79 보고서: attention_matrix 벡터 재생성이 러너마다 다른 문제

- 브랜치: `lab-vec` (시작 `bc21e32`)
- 끝 SHA: `44a1cc6` (RED `88cf17c` → GREEN `44a1cc6`)
- 이미지: `mie:lab-vec` (`docker build -t mie:lab-vec -f Dockerfile .`, 수정 전·후 두 번 빌드)

## 저자 절

GitHub Actions run 49585597689(커밋 `bc21e32`)에서 `tests/test_vectors.py` 4개가
`make_vectors --check`의 `attention_matrix.json` 불일치로 실패했다. 원인은
`sim/attention_matrix.py`의 두 행렬곱(`scaled_dot_scores`의 `q @ k_rep.T`,
`attention_output`의 `p @ v_rep`)이 OpenBLAS 커널에 따라 합산 순서가 바뀌고,
그 차이(마지막 비트)가 바이트 단위 대조를 깨는 것이었다. 내적·가중합을
`math.fsum` 고정 순서 계산으로 바꾸고 벡터를 다시 만들었다.

## 1. 원인 확정(스윕 표)

컨테이너 `mie:lab-vec`(수정 전 코드, `bc21e32`)에서
`OPENBLAS_CORETYPE` × `OPENBLAS_NUM_THREADS`를 바꿔 `make_vectors --check`를
돌렸다. 컨테이너 이름은 `mie-labvec-sweep-1`~`10`, 로그는 작성자의 임시 폴더
(저장소 밖)에 두었다.

| CORETYPE | NUM_THREADS | check exit | 불일치 파일 | attention_matrix.json sha256(재생성) |
|---|---|---|---|---|
| (native) | 1 | 0 | 없음 | `0e827c4c…` |
| (native) | 4 | 0 | 없음 | `0e827c4c…` |
| Haswell | 1 | 0 | 없음 | `0e827c4c…` |
| Haswell | 4 | 0 | 없음 | `0e827c4c…` |
| SkylakeX | 1 | 0 | 없음 | `0e827c4c…` |
| SkylakeX | 4 | 0 | 없음 | `0e827c4c…` |
| Zen | 1 | 0 | 없음 | `0e827c4c…` |
| Zen | 4 | 0 | 없음 | `0e827c4c…` |
| Prescott | 1 | **1** | attention_matrix.json | `f33278a2…` |
| Prescott | 4 | **1** | attention_matrix.json | `f33278a2…` |

- 달라지는 것은 Prescott 커널(FMA 없는 구형 커널)뿐이고, 스레드 수와 무관하다.
- Prescott 재생성 파일과 커밋 파일의 차이: 510개 성분 중 158개가 다르고
  최대 절대차는 2.220446049250313e-16(1 ulp)이다. 즉 마지막 비트 차이뿐이다.
- 다른 벡터 파일(prng, kv_cache, sampling, roofline)은 모든 설정에서 커밋 파일과
  같았다. 같은 표에 포함해 확인했다.
- CI를 다시 돌려 확인하지 않았다(지시서대로).

## 2. 고침

- `sim/attention_matrix.py`: `scaled_dot_scores`의 내적과 `attention_output`의
  가중합을 `math.fsum`(정확 합산, 입력 순서와 무관하게 같은 값)으로 계산한다.
  시그니처(NDArray float64 입력·출력), 검증, `-inf` 마스크 의미는 그대로다.
  `mie/cli.py`의 `attn-dump`도 이 함수를 쓰므로 같은 결정론을 얻는다(동작 변경 아님,
  마지막 비트 수준). `mie/` 엔진 자체는 고치지 않았다.
- `vectors/attention_matrix.json` 재생성: 510개 성분 중 171개가 마지막 비트
  (최대 2.22e-16) 바뀌었다. 이 값은 이제 BLAS 커널과 무관하다.
- RED 커밋 `88cf17c`: `tests/test_vectors.py`에
  `test_check_survives_blas_kernel_env` 추가. 수정 전 컨테이너에서 실패를 확인했다
  (`OPENBLAS_CORETYPE=Prescott`에서 `vectors mismatch: …/attention_matrix.json`,
  exit 1). GREEN 커밋 `44a1cc6`: 수정 + 벡터 재생성.

### 같은 문제(행렬곱)가 있는 다른 곳(grep 결과)

- `sim/`, `mie/sampling.py`, `mie/ref/`에서 행렬곱(`@`, matmul, einsum, dot)을
  찾으면 `sim/attention_matrix.py`(고침)와 `mie/ref/numpy_attention.py` 두 곳뿐이다.
- `mie/ref/numpy_attention.py`는 벡터를 만들지 않고 시험의 독립 기준
  (허용 오차 1e-12 비교)으로만 쓰이므로 고치지 않았다.
- sampling 벡터는 `mie/sampling.py`의 원소별 연산·정수 index라 행렬곱이 없고,
  CI 러너들이 모두 통과한 내역도 있다. 건드릴 것이 없다고 판단했다.

### 사이트가 이 벡터를 쓰는 곳(grep 결과, 사이트 저장소는 고치지 않음)

- `scripts/sync-vectors.ts`는 `--lab <lab>`로 lab의 `vectors/` 디렉터리를
  `test-vectors/<lab>/`에 통째로 복사한다. 파일 이름별 특례는 없다.
- 현재 `test-vectors/mini-inference-engine/`에는 `kv_cache.json`, `prng.json`만
  있고(출처 `6165d9c`, 다른 lab 저장소 커밋), `attention_matrix.json`은 아직
  동기화되지 않았다.
- 사이트의 어텐션 계산기(`attentionMatrix` 함수)는 벡터
  파일을 읽지 않고, `tests/site/sim-attention.test.ts`도 행 합·결정성만 본다.
  즉 지금 kb 코드 중 `attention_matrix.json`의 값을 소비하는 곳은 없다.
  설계 메모의 계획(사이트 `attentionMatrix.ts` 대조)이 이어지면 새 값이 그대로
  대조 기준이 된다. 값 차이는 1 ulp라 허용 오차 대조에는 영향이 없다.

## 3. 검증(수정 후, 이미지 재빌드)

- 스윕 10개 설정 전부 `make_vectors --check` exit 0, 재생성
  `attention_matrix.json` sha256이 열 개 설정 모두 `7820fdfb…`로 동일하다.
- 컨테이너 pytest 2회(지시서 명령, `docker run mie:lab-vec`의 기본 CMD):
  - 1회: `614 passed, 2 deselected in 131.73s` (exit 0)
  - 2회: `614 passed, 2 deselected in 127.03s` (exit 0)
- `uv run python sim/make_vectors.py --check`: exit 0.
- 새 시험 `test_check_survives_blas_kernel_env`가 두 pytest 회차에 포함돼 통과했다.
  (2 deselected는 `@pytest.mark.gpu` 시험으로, 저장소에 GPU 시험은 아직 없다.)

## 넘길 것

- Prescott 커널 외 다른 커널(Haswell·SkylakeX·Zen)은 이 벡터 크기에서 우연히
  커밋 값과 일치했다. CI 러너 CPU가 어떤 커널을 고르는지는 확인하지 않았다
  (지시서대로 CI 재실행 안 함). 수정 후 코드는 BLAS를 쓰지 않으므로 커널 선택과
  무관하다.
- `math.fsum` 루프는 순수 파이썬이라 큰 입력에서는 NumPy 행렬곱보다 느리다.
  현재 사용처(시뮬레이터 벡터, `attn-dump`의 헤드 1개·짧은 프롬프트)는 수십
  성분 규모라 문제없음을 확인했다. 대형 입력이 필요해지면 고정 순서 분할
  계산으로 다시/fast 경로를 열 수 있다.
- `mie/ref/numpy_attention.py`의 행렬곱은 기준 구현이라 남겼다. 이 함수로
  벡터를 만들게 되는 계획이면 같은 방식으로 고쳐야 한다.

## 질문

- 없음. 권장안(fsum 고정 순서)이 그대로 먹혔고, 허용 오차 완화는 쓰지 않았다.

## 속도 기록

- 시작: 2026-12-15 약 16:20 UTC(지시서 읽기), 끝: 약 16:41 UTC.
- 끊긴 턴: 0.
- 임시 파일: `$HOME/tmp/kb-F79-sweep/`(스윕 로그·해시·빌드 로그). 저장소 안에
  컨테이너가 만든 `.venv`가 섞인 적 있어 `mv`로 치웠다(지시서 금지 목록대로 `rm` 미사용).
## 독립 확인 r1

새 사본(시작 커밋 `7100a3e`)에서 실측한 결과다. 판정은 **CHANGES**다.

### 높은 지적

1. 지정 뮤턴트 1개가 시험에 걸리지 않고 살아남았다.
   `tests/test_vectors.py::test_check_survives_blas_kernel_env`의
   `OPENBLAS_CORETYPE` 목록에서 Prescott을 Haswell로 바꾼 뮤턴트는 고친 판에서
   `23 passed`(exit 0)였다. 같은 뮤턴트 시험을 수정 전 코드에 붙여도
   `14 passed`(exit 0)로 버그를 잡지 못한다. Prescott을 포함한 수정 전 판만
   `1 failed`(exit 1, `vectors mismatch: /app/vectors/attention_matrix.json`)였다.
   즉 이 시험은 `OPENBLAS_CORETYPE` 환경변수를 넣는지만 보고, Prescott이 실제로
   버그를 드러내는 값인지는 시험이 스스로 지키지 못한다.
2. 현재 HEAD `7100a3e`에서 전체 시험이 실패한다.
   `tests/test_public_docs.py::test_no_private_document_references`가
   `docs/reviews/lab-vec.md` 66행(공개 사이트 이름 표기)과 73행(공개 사이트
   구현 경로 표기)을 잡아 `1 failed, 613 passed, 2 deselected in 108.93s`
   (exit 1)였다. 같은 명령을 한 번 더 돌린 결과도 `1 failed, 613 passed,
   2 deselected in 101.94s`(exit 1)였다. 보고서가 기록한 `614 passed` 두 회차는
   보고서 커밋 전에 돌린 값이고, 보고서 커밋 뒤 재시험이 빠진 것으로 본다.

### 원인 확정 재현

수정 전 판(`bc21e32` + 고친 판의 시험)과 고친 판(`44a1cc6`)을 각각 이미지로
빌드해 `OPENBLAS_CORETYPE` 5가지 × `OPENBLAS_NUM_THREADS` 2가지로
`make_vectors --check`를 돌렸다.

| 판 | CORETYPE × 스레드 | check exit | 불일치 | 재생성 `attention_matrix.json` sha256 |
|---|---|---|---|---|
| 수정 전 | native·Haswell·SkylakeX·Zen × 1·4 (8개) | 0 | 없음 | `0e827c4c43afc93f` |
| 수정 전 | Prescott × 1·4 (2개) | 1 | `attention_matrix.json` | `f33278a2ff2a427d` |
| 고친 판 | 10개 설정 전부 | 0 | 없음 | `7820fdfbdb80aa34` |

저자 보고서의 원인 확정 표와 수치가 같다. 수정 전 Prescott만 실패하고,
고친 판은 10개 설정 모두 같은 해시를 낸다.

### 뮤턴트 표

고친 판 사본에 뮤턴트를 넣고 `tests/test_vectors.py`,
`tests/test_ch02_attention_matrix.py`, `tests/test_ch02_attention.py`를 돌렸다.

| 번호 | 뮤턴트 | 결과 | 걸린 시험 수 |
|---|---|---|---|
| m1 | 지정: 두 `fsum`을 옛 `np.repeat` + `@`로 되돌리기 | exit 1 | 5 failed |
| m2 | 지정: 인과 마스크 `-inf` 대입 제거 | exit 1 | 8 failed |
| m3 | 지정: 스케일 나누기 제거 | exit 1 | 8 failed |
| m4 | softmax 안정화 `x - x.max(...)` 제거 | exit 1 | 5 failed |
| m5 | `attention_output` GQA 매핑 `%`로 바꿈 | exit 1 | 7 failed |
| m6 | `group_kv_heads` 매핑 `%`로 바꿈 | exit 1 | 1 failed |
| m7 | 지정: RED 시험 목록에서 Prescott을 Haswell로 바꿈 | exit 0 | **0 (생존)** |

지정 뮤턴트 4개 중 m7이 살아남아 CHANGES 사유가 된다.

### 수식·시그니처·범위 확인

- 계획 메모 4.2의 함수 5개(`scaled_dot_scores`, `apply_causal_mask`,
  `softmax_rows`, `attention_output`, `group_kv_heads`)의 시그니처와 의미는
  메모와 같다. 계획 메모 4.3의 시험 이름 2개
  (`test_attention_matrix_vectors_match`, `test_sim_attention_matrix_matches_numpy_ref`)도
  `tests/test_ch02_attention_matrix.py`에 있고 단언이 메모와 맞는다.
- fsum 계산은 같은 수식을 유지한다. 스케일은 `math.sqrt(float(dim))`로 나누고,
  마스크는 `np.triu(..., k=1)`을 `-inf`로 채우며, softmax는 행 최댓값을 빼고
  지수·정규화하고, GQA는 `h // group`으로 `np.repeat`과 같은 KV 헤드를 고른다.
  손계산(dim=2, seq=2, q=[[1,0],[0,1]], k=[[1,0],[0,1]], v=[[10,20],[30,40]])에서
  점수는 `[[0.70710678, 0], [0, 0.70710678]]`, 마스크 뒤는
  `[[s, -inf], [0, s]]`, 확률은 `[[1, 0], [0.33023845, 0.66976155]]`,
  출력은 `[[10, 20], [23.39523099, 33.39523099]]`로 코드 출력과 같다.
- 옛 벡터와 새 벡터는 1088개 float 중 171개가 다르고 최대 절대차는
  `2.220446049250313e-16`(1 ulp)으로 1e-12 안이다.
- 행렬곱 벡터 생성 경로를 grep했다. 고친 판 `sim/`에는 `@` 행렬곱이 없다.
  `mie/ref/numpy_attention.py`의 행렬곱은 시험의 독립 기준 구현이라 벡터를 만들지
  않는다. `mie/model/attention.py`는 torch 엔진이다. 벡터 생성기
  `sim/make_vectors.py`는 `sim/attention_matrix`만 쓴다. 공개 사이트의 벡터
  동기화 스크립트는 `vectors/`를 통째로 복사하고, 어텐션 계산기는 벡터 파일을
  읽지 않는다.
- `bc21e32..7100a3e`에서 바뀐 파일은 `sim/attention_matrix.py`,
  `tests/test_vectors.py`, `vectors/attention_matrix.json`,
  `docs/reviews/lab-vec.md` 넷뿐이고 허용 경로 밖 변경은 0이다.
- 고친 판에서 `uv run python sim/make_vectors.py --check`는 exit 0이다.

### 고쳐야 할 것

- RED 시험 `test_check_survives_blas_kernel_env`가 Prescott을 빼도 즉시
  깨지도록 시험을 보강해야 한다(예: 목록에 Prescott이 있는지 확인하는 단언,
  또는 커널별 비교 표에 Prescott을 포함).
- `docs/reviews/lab-vec.md` 66행과 73행의 비공개 표기를 고쳐 공개 문서 시험이
  통과하게 해야 한다. 고친 뒤 전체 시험을 다시 돌려 수치를 보고서에 갱신한다.

## 수정 1(F79-fix1)

독립 확인 r1의 「고쳐야 할 것」 2건과 뮤턴트 m7 생존을 고쳤다. 브랜치 `lab-vec`,
`9f5e1e7`에서 이었다. 커밋: RED `72dd1a0` → GREEN `1b44776` → 문서 표기 `4a145af`.

### 저자 절(수정 1)

1. `tests/test_vectors.py::test_check_survives_blas_kernel_env`에 판별 단언을
   더했다. `BLAS_KERNEL_ENVS` 상수로 커널 목록을 뽑고, 목록의 각 커널 환경에서
   수정 전(`bc21e32`) BLAS 행렬곱 공식 사본으로 어텐션 기대값을 다시 계산해
   기본 커널의 결과와 다른 결과가 하나라도 나오는지를 단언한다. 커밋값과 비교하지
   않는 이유는 fsum 수정 뒤 커밋값이 바뀌어, 결과를 바꾸지 않는 커널(Haswell)도
   커밋값과는 달라져 판별이 불가능해지기 때문이다.
   - RED(`72dd1a0`): 다시 계산에 지금 트리 구현(`math.fsum`)을 써서 어떤 커널도
     기본과 다른 결과가 나지 않는다. 컨테이너에서 판별 단언이 실패했다
     (`assert False`, exit 1).
   - GREEN(`1b44776`): 다시 계산을 수정 전 공식 사본(`np.repeat` + `@`)으로
     바꿨다. Prescott은 기본 커널과 다른 결과를 내고, 같은 시험은 통과한다.
2. 이 문서 66행과 73행의 비공개 표기를 고쳤다(공개 문서 시험이 잡아 던지던 곳).
   - 66행 제목: 비공개 이름 표기를 빼고 「사이트가 이 벡터를 쓰는 곳
     (grep 결과, 사이트 저장소는 고치지 않음)」으로 썼다.
   - 73행: 비공개 구현 경로를 빼고 「사이트의 어텐션 계산기
     (`attentionMatrix` 함수)」로 썼다.

### 검증(수정 후, 이미지 재빌드 `mie:lab-vec`)

- 뮤턴트 m7(`BLAS_KERNEL_ENVS`의 Prescott을 Haswell로 바꾼 사본, 이미지
  `mie:lab-vec-m7`): `1 failed`(exit 1), 판별 단언이 실패했다. m7은 죽었다.
- 수정 전 판 사본(`bc21e32`의 `sim/attention_matrix.py`와
  `vectors/attention_matrix.json`을 되돌린 복사본, 이미지 `mie:lab-vec-prefix`):
  `1 failed`(exit 1), `vectors mismatch: /app/vectors/attention_matrix.json`.
  보강된 시험도 원래 버그를 잡는다.
- 컨테이너 pytest 2회(`docker run --rm mie:lab-vec`, 기본 CMD):
  - 1회: `614 passed, 2 deselected in 148.12s`(exit 0)
  - 2회: `614 passed, 2 deselected in 137.13s`(exit 0)
- `uv run python sim/make_vectors.py --check`: exit 0.
- 시험 수 614는 수정 전과 같다. 시험 함수를 늘리지 않고 기존 시험의 단언만
  보강했기 때문이다.

### 넘길 것

- 판별 단언은 「커널 환경의 공식 사본 계산 vs 기본 커널의 공식 사본 계산」을
  비교한다. 기본 커널과 Prescott이 같은 결과를 내는 환경(러너 CPU에 따라
  가능)에서는 시험이 실패한다. 그 환경에서는 목록으로 버그를 잡을 수 없다는
  뜻이므로 실패가 의도된 동작이다. CI 러너에서 Prescott이 실제로 선택되는지는
  확인하지 않았다(지시서대로 CI를 재실행하지 않았다).
- 하트비트 파일 이름을 지시서는 `F79-ready-fix1.md`로, 티켓 전달 메시지는
  `F79-fix1-ready.md`로 적었다. 더 최근인 전달 메시지대로
  `/home/super/tmp/kb-hb/F79-fix1-ready.md`에 썼다.

### 질문(수정 1)

- 없음.

### 속도 기록(수정 1)

- 시작: 2026-12-15 16:57 UTC, 끝: 약 17:10 UTC.
- 끊긴 턴: 0.
- 임시 파일: `$HOME/tmp/kb-F79-fix1-scratch/`(로그·진단 스크립트),
  `$HOME/tmp/kb-F79-fix1-m7/`(m7 사본), `$HOME/tmp/kb-F79-fix1-prefix/`
  (수정 전 사본). 컨테이너는 `mie-labvec-fix1-*` 이름으로 돌리고 모두 지웠다.

### 최종 재시험(보고서 절 포함 커밋 `631e418` 이후)

- 이미지 재빌드 후 전체 pytest 1회: `614 passed, 2 deselected in 121.44s`(exit 0).
- `uv run python sim/make_vectors.py --check`: exit 0.

## 독립 확인 r2

새 사본($HOME/tmp/ 아래 사본, 끝 `27d7ef9`, 기준 `bc21e32`)에서 실측한 2차 확인
결과다. 판정은 **APPROVE**다.

### 수정 1 확인

- 지정 뮤턴트 m7(`tests/test_vectors.py`의 `BLAS_KERNEL_ENVS`를 Prescott에서
  Haswell로 바꾼 사본): `1 failed`(exit 1). `test_check_survives_blas_kernel_env`의
  `assert saw_diff`(103행)가 실패했다. m7은 죽었다.
- 수정 1의 판별 단언(`_recomputed_attention_under_kernel`)은 수정 전 공식 사본의
  계산 결과가 기본 커널과 다른지 비교한다. 앞선 확인 r1의 다른 뮤턴트도 모두 다시
  넣어 돌렸고 모두 죽었다(아래 표).
- 공개 문서 시험 `tests/test_public_docs.py`: `197 passed`(exit 0).
- 컨테이너 이미지 `mie:lab-F79-check-2`를 새 사본에서 다시 빌드했다(exit 0).
- 10개 BLAS 설정에서 `make_vectors --check` exit 0:
  native·Haswell·SkylakeX·Zen·Prescott × 스레드 1·4 모두 exit 0.
  기본 설정도 exit 0.
- 컨테이너 전체 시험 2회(기본 CMD `uv run pytest -m "not gpu"`):
  - 1회: `614 passed, 2 deselected in 114.10s`(exit 0)
  - 2회: `614 passed, 2 deselected in 103.57s`(exit 0)

### 뮤턴트 표 (r2)

고친 판 사본에 뮤턴트를 넣고 `tests/test_vectors.py`,
`tests/test_ch02_attention_matrix.py`, `tests/test_ch02_attention.py`를 돌렸다.

| 번호 | 뮤턴트 | 대상 함수 | 결과 | 걸린 시험 수 |
|---|---|---|---|---|
| m1 | 지정: 두 `fsum`을 옛 `np.repeat` + `@`로 되돌리기 | `scaled_dot_scores`·`attention_output` | exit 1 | 5 failed |
| m2 | 인과 마스크 `-inf` 대입 제거 | `apply_causal_mask` | exit 1 | 8 failed |
| m3 | 스케일 나누기 제거 | `scaled_dot_scores` | exit 1 | 8 failed |
| m4 | softmax 안정화 `x - x.max(...)` 제거 | `softmax_rows` | exit 1 | 5 failed |
| m5 | `attention_output` GQA 매핑 `%`로 바꿈 | `attention_output` | exit 1 | 7 failed |
| m6 | `group_kv_heads` 매핑 `%`로 바꿈 | `group_kv_heads` | exit 1 | 1 failed |
| m7 | 지정: `BLAS_KERNEL_ENVS`의 Prescott을 Haswell로 바꿈 | 시험 목록 | exit 1 | 1 failed (`assert saw_diff`) |

### 메모 대조와 범위

- 메모 4.2의 함수 5개 시그니처(`scaled_dot_scores`, `apply_causal_mask`,
  `softmax_rows`, `attention_output`, `group_kv_heads`)와 반환 의미가 실제
  `sim/attention_matrix.py`와 같다.
- 메모 4.3의 시험 이름 2개(`test_attention_matrix_vectors_match`,
  `test_sim_attention_matrix_matches_numpy_ref`)와 단언이
  `tests/test_ch02_attention_matrix.py`에 그대로 있다.
- `bc21e32..27d7ef9`에서 바뀐 파일은 `sim/attention_matrix.py`,
  `tests/test_vectors.py`, `vectors/attention_matrix.json`,
  `docs/reviews/lab-vec.md` 넷뿐이고 허용 경로 밖 변경은 0이다. 각 커밋의 변경
  파일도 이 넷 안에 있다.
