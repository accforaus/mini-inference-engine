# F115 보고서: prefill·decode_step 설명 고치기 (doc-logits 브랜치)

티켓: F115. 기준 커밋 `191c3a3`(lab main). 브랜치 `doc-logits`.
구현과 저자 확인까지만 하고, 리뷰 판정은 하지 않는다(리뷰는 PL이 다른 창에 맡긴다).
태그는 만들거나 옮기지 않았다(대표 결정). push하지 않았다.

## 저자 절

고친 것은 `mie/generate.py`의 독스트링 두 줄(55·60행)과 신규 시험 파일
`tests/test_ch04_generate_shape.py`(시험 3개)뿐이다. 코드 동작은 바꾸지 않았다.

| 항목 | 내용 |
|---|---|
| 사실 확인 | `Transformer.forward`는 넣은 위치 전부의 로짓을 그대로 돌려준다(`mie/model/transformer.py`의 52~55행: `logits = F.linear(x, self.lm_head_weight)` 뒤 `return logits`). `prefill`과 `decode_step`은 이 반환을 자르지 않고 그대로 반환한다(각각 `model(ids, cache=cache, start_pos=0)`, `model(ids, cache=cache, start_pos=cache.seq_len)`). 그래서 실제 반환 모양은 prefill `(1, S, V)`, decode_step `(1, 1, V)`이고, 예전 설명 「마지막 위치 로짓을 돌려준다」는 실제 반환값과 맞지 않았다. 호출자(`_generate_cached`, `teacher_forced_logits`)는 이미 `logits[0, -1]`로 마지막 위치를 골아 쓰므로 동작에 차이는 없다. |
| 수정 | 독스트링을 「넣은 위치 전부의 로짓 [1, S, V]을 돌려준다」(prefill), 「그 한 위치의 로짓 [1, 1, V]을 돌려준다」(decode_step)로 고쳤다. |
| 시험 | `tests/test_ch04_generate_shape.py` 신규. 가짜 모델(넣은 위치 전부 로짓을 그대로 반환)로 prefill `(1, 5, 16)`, decode_step `(1, 1, 16)` 모양을 단언하고, 독스트링에 실제 모양 표기가 있는지·예전 표현 「마지막 위치」가 남아 있지 않은지를 본다. |

### grep 결과(「마지막 위치 로짓」·「마지막 위치」·「로짓을 돌려」 표현)

`grep -rn "마지막 위치\|마지막 로짓"`와 `grep -rn "로짓을 돌려"` 결과를 전부 적는다.

| 위치 | 판정 |
|---|---|
| `mie/generate.py:55, 60` | 이 티켓에서 고친 두 곳. |
| `tests/test_ch04_kv_equivalence.py:120` | 「마지막 위치 로짓과 같다」는 teacher forcing의 행 t가 전체 문맥 순전파(`whole[0, -1]`)의 마지막 위치 로짓과 같다는 성질 설명이다. 정확하므로 고치지 않았다. |
| `tests/test_ch04_device.py:463` | 「prefill 마지막 위치 argmax」는 `[0, -1]` 비교용법의 설명이다. 정확하므로 고치지 않았다. |
| `tests/test_ch04_cache_impl.py:87` | 「로짓은 마지막 위치에 one-hot」은 가짜 모델의 생성 방식 설명이다. 정확하므로 고치지 않았다. |
| `docs/reviews/lab-tol.md:112, 350, 561` | 과거 리뷰의 K 캐시 뮤턴트 기록으로, prefill·decode_step 반환 설명과 무관하다. 과거 보고서는 기록이므로 고치지 않았다. |
| README.md, docs/ 의 그 밖 문서 | prefill·decode_step을 언급한 공개 문서가 없다(과거 리뷰 외 `*.md`에서 「prefill」「decode_step」 검색 결과 없음). |

## 시험 출력 줄

컨테이너 시험은 `docker build -t mie:doc-logits -f Dockerfile .` 이미지로 돌렸다
(빌드 로그 `kb-F115-build-red.log`, `kb-F115-build-mut.log`, `kb-F115-build-green.log`, 모두 rc=0).
긴 로그는 `$HOME/tmp/kb-F115-*.log`에 두었다.

- RED(`6354e0e`): `uv run pytest tests/test_ch04_generate_shape.py` → `1 failed, 2 passed`(rc=1).
  실패는 `test_docstrings_match_actual_return_shapes` 하나이고, 실패 원인은 예전 독스트링
  (「마지막 위치 로짓을 돌려준다」, `[1, S, V]` 표기 없음). 모양 시험 2개는 수정 전에도
  통과했다: 실제 반환값은 이미 위치 전부 로짓이라 버그는 설명에만 있었기 때문이다.
  로그: `kb-F115-red.log`.
- 뮤턴트 1개(작업 트리에 적용, 미커밋): prefill·decode_step의 반환을
  `model(...)[0, -1]`로 바꿔 마지막 위치만 잘라 돌려주게 했다.
  같은 명령 → `2 failed, 1 passed`(rc=1). 실패한 두 모양 시험의 단언 메시지는
  `assert torch.Size([16]) == (1, 5, 16)`, `assert torch.Size([16]) == (1, 1, 16)`이다.
  뮤턴트를 잡았다. 복원은 `git show HEAD:mie/generate.py > mie/generate.py`로 했고
  그 뒤 `git status --short`는 비어 있다. 로그: `kb-F115-mut.log`.
- GREEN(`eeb8c25`): 컨테이너에서 `uv run pytest -m "not gpu"` 2회.
  - 1회차: `664 passed, 5 deselected`(rc=0, 141.70s) — `kb-F115-full1.log`
  - 2회차: `664 passed, 5 deselected`(rc=0, 131.67s) — `kb-F115-full2.log`
  - 시험 수: F86 기준(`661 passed, 5 deselected`)에 신규 파일 3개를 보탠 664다.
    실패·오류·건너뜀은 없다.

## 커밋

- `6354e0e` test(F115): RED - prefill·decode_step 반환 모양과 설명 일치 시험
- `eeb8c25` fix(F115): prefill·decode_step 설명을 위치 전부 로짓 반환에 맞게 고친다
- 보고서 커밋은 이 파일(docs(F115))이다.

## merge 때 겹칠 파일

- `mie/generate.py`(독스트링 두 줄)
- `tests/test_ch04_generate_shape.py`(신규)
- `docs/reviews/lab-doc-logits.md`(신규, 이 보고서)

## 안 한 것·검증하지 못한 것

- 리뷰 판정을 하지 않았다(PL이 다른 창에 맡긴다).
- 코드 동작을 바꾸지 않는 설명 수정이라 GPU 시험은 돌리지 않았다(GPU 없는 이미지의
  `-m "not gpu"` 선택에는 어차피 들어가지 않는다).
- RED 커밋 시점에는 전체 시험을 돌리지 않고 새 시험 파일만 컨테이너에서 돌렸다
  (전체 2회 녹색은 GREEN 커밋 이후 실측).
- 보고서 커밋 이후에도 공개 문서 규칙을 확인하기 위해 컨테이너에서 전체 시험을
  한 번 더 돌렸다(결과는 하트비트 보고서와 커밋 메시지에 남긴다).

## 질문

- 없음.