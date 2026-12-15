# F80 보고서: attention_matrix 벡터가 러너에서 다른 문제 (NumPy SIMD exp·sum)

- 브랜치: `lab-vec2` (시작 `d1d9c1a`)
- 끝 SHA: `7145755` (RED `53269d1` → GREEN `7145755`)
- 이미지: `mie:lab-vec2` (`docker build -t mie:lab-vec2 -f Dockerfile .`, 단계마다 재빌드)
- 시험 로그: 작성자 임시 폴더 `$HOME/tmp/kb-F80-ci/` (저장소 밖)

## 저자 절

GitHub Actions run 49602926132(커밋 `d1d9c1a`)에서 `tests/test_vectors.py`가
`vectors mismatch: attention_matrix.json`으로 여전히 실패했다. F79는 원인(OpenBLAS
행렬곱)을 고쳤지만 러너 실패는 남았다. 원인을 로컬에서 확정하고, 생성 경로에 남은
마지막 CPU 의존인 `softmax_rows`의 NumPy 유니버설 함수(`np.exp`·`np.sum`)를
고정 순서 파이썬 계산(`math.exp`·내장 `max`·`math.fsum`)으로 바꿨다.

## F79 판단이 틀린 이유

F79의 결론은 「원인(OpenBLAS 행렬곱)은 일부였다」가 아니라 **러너 실패의 주범이
아니었다**는 쪽에 가깝다.

- F79의 스윕 표(로컬 컨테이너, 수정 전 코드)는 사실이다. `OPENBLAS_CORETYPE=Prescott`
  에서 옛 BLAS 행렬곱 공식이 158개 성분의 마지막 비트를 바꿨고, 그 공식은 실제로
  생성 경로에 있었다.
- 그러나 F79의 fsum 수정 후에도 CI가 실패했다면, 그 실패를 만든 것은 BLAS가
  아니었다. F79 수정 뒤 생성 경로에 남은 CPU 의존은 `softmax_rows`의
  `x.max`·`np.exp`·`exp.sum`뿐이었고, 이 중 `np.exp`와 `np.sum`이 CPU/SIMD 분기에
  따라 마지막 비트가 바뀐다(아래 실측). 즉 F79는 «남은 후보»로 지시서에 적힌
  (a)·(b)를 아직 건드리지 않은 상태였고, «원인은 BLAS»라는 서술은 불완전했다.
- F79의 Prescott 시험(`test_check_survives_blas_kernel_env`)이 CI에서 실패한 것도
  같은 이유다. 그 시험의 하위 프로세스가 도는 `make_vectors --check`는 러너에서
  이미 깨져 있었으므로(원인: NumPy SIMD), 커널과 무관하게 exit 1이 났을 것이다.
  이 시험의 판별 단언(옛 BLAS 공식이 커널별로 다른 결과를 낸다)은 여전히 사실이지만,
  «러너 실패를 이 시험이 잡는다»는 기대는 성립하지 않았다.
- PL의 `NPY_DISABLE_CPU_FEATURES="AVX512F"` 재현 실패도 설명된다. 설치본 numpy
  2.5.5에서 SIMD 분기 단위는 `X86_V3`·`X86_V4`·`AVX512_ICL`·`AVX512_SPR` 네 개이고
  (`__cpu_dispatch__`로 확인), `AVX512F`는 분기 대상이 아니어서 꺼져도 분기에
  영향이 없다.

## 1. 원인 확정(로컬 재현)

분기를 실제로 끄는 환경변수와 증명:

```
NPY_DISABLE_CPU_FEATURES="X86_V3,X86_V4,AVX512_ICL,AVX512_SPR"
```

- 켜짐(기본): `__cpu_features__`의 `X86_V3=True, X86_V4=True, AVX512_ICL=True, AVX512_SPR=True`
- 끔(위 환경변수): 같은 네 값이 모두 `False` (probe 출력, RED 시험의
  `test_check_survives_numpy_simd_disable`이 매번 증명을 단언으로 포함)

컨테이너 `mie:lab-vec2`(F80 수정 전 `softmax_rows`, NumPy 2.5.5)에서
`vectors/attention_matrix.json`의 세 case에 대해 `scaled_dot_scores →
apply_causal_mask → softmax_rows → attention_output`을 돌려 비교한 결과:

| 조건 | np.exp 대 math.exp | np.sum 대 math.fsum | probs+output 바이트 해시(앞) |
|---|---|---|---|
| 기본(SIMD 켬) | 4개 성분 다름, 최대 1.1102230246251565e-16 | 4행 다름, 최대 4.440892098500626e-16 | `edd23b99…` |
| 브랜치 끔 | 차이 0 | 4행 다름, 최대 4.440892098500626e-16 | `3879dc3a…` |

- NumPy의 벡터 exp는 AVX512 경로에서 다항식 근사를 써서 기저(libm) 경로와
  1 ulp가 다르다. 브랜치를 끄면 `np.exp`가 `math.exp`와 비트 단위로 같아진다.
  이것이 러너(CPU 분기가 다른)에서 재생성 바이트가 달라지는 메커니즘이다.
- `np.sum`(페어웨어/SIMD 묶음 합산)은 fsum과 항상 4행에서 차이를 냈다. 분기를
  껐을 때도 두 조건 해시가 다르므로 exp 차이와 합산 차이가 함께 작용한다. 두 연산 모두 생성 경로에
  남아 있으면 바이트 대조가 CPU에 의존한다.
- `x.max`는 비교 연산이라 정확하다. 내적·가중합은 F79에서 이미 fsum이다.

## 2. 고침

- `sim/attention_matrix.py` `softmax_rows`: 행마다 내장 `max`로 최댓값을 구하고
  `math.exp`(기저 libm)로 원소별 지수를 계산한 뒤 `math.fsum`으로 합하고 원소별
  나눗셈으로 확률을 낸다. `-inf` 성분은 `math.exp(-inf) == 0.0`으로 정확히 0이다.
  시그니처(NDArray float64 입력·출력), 의미(마스크 행의 확률, 행 합 1)는 그대로다.
- `vectors/attention_matrix.json` 재생성: 옛 기대값과 비교해 510개 성분 중
  46개가 다르고 최대 절대차는 1.1102230246251565e-16(1 ulp)이다. 허용 오차
  1e-12 안쪽이다.
- 생성 경로에 float NumPy 유니버설 함수가 없음을 고정한다.
  - grep: `grep -nE "np\.(exp|sum|max|min|sqrt|add|subtract|multiply|divide|true_divide|mean|prod|log|tanh|power|dot|matmul)\(" sim/attention_matrix.py` → 결과 없음(exit 1).
  - 시험: `test_attention_generation_source_has_no_numpy_float_ufuncs`(생성 함수
    네 개의 AST에서 `np.<float ufunc>` 호출 금지), `test_softmax_rows_matches_python_fsum_exp_bitwise`(비트 단위 동등).
- F79 Prescott 시험의 설명을 사실대로 고쳤다(이름 `test_check_survives_blas_kernel_env`는
  그대로 둔다. 이 시험은 실제로 BLAS 커널 환경에서 --check가 살아남음을 보는
  회귀 방지 가드이고, 그 설명이 사실이기 때문이다). 주석에 «러너 실패의 남은
  원인은 BLAS가 아니라 NumPy SIMD»를 적고 새 시험을 교차 참조로 연결했다.

## 3. 검증

컨테이너 `mie:lab-vec2`(GREEN 빌드), 로그 `$HOME/tmp/kb-F80-ci/`:

| 명령 | 결과 |
|---|---|
| `uv run pytest -m "not gpu"` (1회, `mie-labvec2-finalA`) | `617 passed, 2 deselected`, exit 0 |
| `uv run pytest -m "not gpu"` (2회, `mie-labvec2-finalB`) | `617 passed, 2 deselected`, exit 0 |
| `uv run python sim/make_vectors.py --check` (기본) | exit 0 |
| `uv run python sim/make_vectors.py --check` (`NPY_DISABLE_CPU_FEATURES` 전부 끔) | exit 0 |

- RED 확인: 최종 시험 내용을 수정 전 구현(`git show HEAD~2`의 sim·vectors)에
  넣어 `3 failed, 14 deselected`(`redverify.log`, 이미지 `mie:lab-vec2-redcheck`).
  세 시험 모두 수정 전에서 실패하고 수정 후 통과한다.
- 베이스라인(시작 커밋 `d1d9c1a`, 컨테이너 `mie-labvec2-test1`):
  `614 passed, 2 deselected`, exit 0. 로컬 컨테이너(Xeon Gold 6526Y, AVX512)에서는
  시작 커밋도 통과한다. 실패는 러너의 다른 CPU 분기에서만 난다(지시서와 같음).
- `mie/` 엔진은 고치지 않았다. 벡터 비교 허용 오차는 느슨하게 바꾸지 않았다.

## 4. 넘길 것

- `x.max`를 내장으로 바꿨지만 NumPy `max`와의 차이는 없다(비교 연산). 이 부분은
  변경 이유가 정확성보다 «생성 경로에 NumPy float ufunc를 남기지 않기 위함»이다.
- `softmax_rows`가 입력을 `reshape(-1, seq)`로 펴므로 비연속 배열에서도 동작한다.
  기존 시그니처·의미는 그대로다.
- 시범 평가용 로그 전체는 `$HOME/tmp/kb-F80-ci/`에 있다(저장소 밖, 공개 저장소
  규칙대로 lab 파일·커밋에는 홈 경로를 쓰지 않았다).

## 5. 질문

없다. 원인 확정을 로컬에서 완료했고(지시서 목표 1의 첫 방법), CI 진단 단계는
추가하지 않았다.

## 6. merge 때 겹칠 파일

- `sim/attention_matrix.py`, `tests/test_vectors.py`, `vectors/attention_matrix.json`,
  `docs/reviews/lab-vec2.md`(신규). 다른 브랜치가 `softmax_rows`나 벡터 파일을
  만졌다면 충돌 후보이다.

## 7. 속도 기록

- 시작: 2026-12-15 17:4x UTC(첫 이미지 빌드 시작, 정확한 시작 시각은 기록하지 않음)
- 끝: 2026-12-15 18:0x UTC(최종 보고서 커밋)
- 끊긴 턴 수: 0(백그라운드 작업은 턴 안에서 기다리고 이어 받았다)
- 컨테이너: `mie-labvec2-{test1..5,finalA,finalB,checkA,checkB,probe*,gen,redverify,redcheck,red1,vec2}`,
  로그는 `$HOME/tmp/kb-F80-ci/*.log`

## 독립 확인 r1

이 절은 저자가 커밋한 `d1d9c1a..a3be553`판을 지시서 절차대로 별개 클론에서 실측·뮤턴트로 다시 확인한 결과다. 확인은 저자 트리를 건드리지 않고 `$HOME/tmp/` 아래에 만든 새 사본(HEAD `a3be553`, 저자와 동일)과 별도 이미지(`mie:lab-F80-check-1`)를 컨테이너 안에서 돌렸다.

**범위.** `git diff --name-only d1d9c1a a3be553`은 네 파일(`docs/reviews/lab-vec2.md`, `sim/attention_matrix.py`, `tests/test_vectors.py`, `vectors/attention_matrix.json`)이고 `d1d9c1a`는 `a3be553`의 조상이다. 허용 경로 밖 변경은 없다. `mie/` 엔진은 건드리지 않았다.

**시그니처·시험 이름·단언.** 수정판 `softmax_rows`는 입력과 출력이 모두 `float64` ndarray이고, 의미(마스크 행의 확률, 행 합 1)도 그대로다. 새 시험 세 개(`test_check_survives_numpy_simd_disable`, `test_softmax_rows_matches_python_fsum_exp_bitwise`, `test_attention_generation_source_has_no_numpy_float_ufuncs`)가 가리키는 함수·상수·경로가 실제 코드와 맞는다.

**RED→GREEN.** 옛 코드(`d1d9c1a`의 `sim/attention_matrix.py`)에 새 시험 세 개를 넣어 컨테이너에서 돌리면 `3 failed`다(AST-ufunc 단언이 `np.exp`를 잡는 등). 수정판에서는 세 개가 모두 통과한다.

**뮤턴트 5개.** `sim/attention_matrix.py`에 고의 버그를 넣어 컨테이너에서 `pytest -m "not gpu"`를 돌렸다.

| 뮤턴트 | 변경 | 결과 |
|---|---|---|
| M1 | `math.exp`를 `np.exp`로 | 7 실패(죽음) |
| M2 | `math.fsum`을 내장 `sum`으로 | 17 통과(생존) |
| M3 | `max(row)` 차감 제거 | 7 실패(죽음) |
| M4 | 마스크 `-inf`를 `0.0`으로 | 6 실패(죽음) |
| M5 | 시험의 `NPY_SIMD_DISPATCH`에서 `X86_V4` 제거 | 17 통과(생존) |

세 개가 죽고 M2·M5 두 개가 살아남았다. 살아남은 두 개는 수정에 버그가 아니라, 시험이 «합에 반드시 `fsum`일 것»(M2)와 «SIMD 네 개를 반드시 전부 꺼야 할 것»(M5)을 엄격히 강제하지는 못한다는 뜻이다. advisory 지적으로 남긴다.

**컨테이너 시험.** 수정판에서 `uv run pytest -m "not gpu"`를 두 번 돌리고 둘 다 `617 passed, 2 deselected`(exit 0)를 확인했다. `make_vectors --check`는 SIMD 기본과 `NPY_DISABLE_CPU_FEATURES="X86_V3,X86_V4,AVX512_ICL,AVX512_SPR"`(네 개 전부 끔, `__cpu_features__`의 네 값이 모두 `False`)에서 exit 0이다.

**원인 재현과 수정의 결정성.** 옛 코드에서 `attention_matrix.json`을 SIMD 기본과 전부 끔으로 각각 만들면 바이트 해시가 달라진다(재현 확인). 수정 코드에서는 두 조건 모두 `--check`가 exit 0으로, 생성 경로가 CPU의 SIMD 분기에 무관함을 직접 보였다.

**결론.** 승인(APPROVE). blocker는 없다. «러너에서도 통과» 주장의 근거(수정이 순수 파이썬 결정적 생성이라 CPU SIMD와 무관)는 실측·뮤턴트·RED→GREEN으로 충분하다. M2·M5의 생존은 개선 권고로만 둔다.