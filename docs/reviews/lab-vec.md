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

### kb 사이트가 이 벡터를 쓰는 곳(grep 결과, kb는 고치지 않음)

- `scripts/sync-vectors.ts`는 `--lab <lab>`로 lab의 `vectors/` 디렉터리를
  `test-vectors/<lab>/`에 통째로 복사한다. 파일 이름별 특례는 없다.
- 현재 `test-vectors/mini-inference-engine/`에는 `kv_cache.json`, `prng.json`만
  있고(출처 `6165d9c`, 다른 lab 저장소 커밋), `attention_matrix.json`은 아직
  동기화되지 않았다.
- 사이트의 어텐션 계산기(`src/sim/attention.ts`의 `attentionMatrix`)는 벡터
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