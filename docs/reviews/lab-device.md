# F86 보고서: `mie generate --device`와 GPU 할당 측정 진입점 (lab-device 브랜치)

티켓: F86. 시작 커밋 `a0e8912`(lab main). 브랜치 `lab-device`.
구현과 저자 확인까지만 하고, 리뷰 판정은 하지 않는다(리뷰는 PL이 다른 창에 맡긴다).

## 저자 절

고친 것은 `mie/weights.py`, `mie/model/layers.py`, `mie/model/transformer.py`,
`mie/kv/contiguous.py`, `mie/generate.py`, `mie/cli.py`, `bench/run_ch04_alloc_delta.py`,
`bench/records.toml`, `README.md` 한 줄, 시험 두 파일(`tests/test_ch04_device.py` 신규,
`tests/test_ch04_cache_impl.py`·`tests/test_ch04_qwen3_min.py` 소폭)이다.
`Dockerfile`, `Dockerfile.gpu`, `pyproject.toml`, `uv.lock`, CI 파일은 바꾸지 않았다.

| 항목 | 내용 |
|---|---|
| 목표 1 `load_weights` | `device` 인자를 더했다(기본 `"cpu"`이라 기존 호출자는 그대로 돈다). 텐서는 `get_tensor(key).to(dtype).to(device)`로 올린다. 묶인 임베딩은 올린 뒤에도 같은 객체를 그대로 공유한다(공유 대입은 변환 뒤에 있다). `Transformer.device` 읽기 전용 속성을 `embed_weight.device`로 더했다. 가중치는 Parameter·버퍼로 바꾸지 않았다. |
| 목표 2 `rope_cos_sin` | `inv_freq`는 예전처럼 CPU float32로 계산한 뒤 `inv_freq.to(positions.device)`로 옮긴다. CPU에서는 `.to(같은 장치)`가 무동이어서 비트 그대로다. 고정값 시험(`test_rope_cpu_values_bit_identical`)이 수정 전 구현(a0e8912)의 CPU 출력 32개 값을 박아 이 계약을 지킨다. |
| 목표 3 `ContiguousKVCache` | `device` 인자(기본 `"cpu"`)와 `device` 속성을 더했다. prealloc 저장소는 `torch.empty(..., device=self._device)`로 잡는다. cat은 들어온 K, V를 그대로 저장하므로 입력 장치를 따른다. `append`의 장치 불일치는 dtype 검사와 같은 자리에서 `ValueError`(k·v 모두 검사)다. |
| 목표 4 `mie/generate.py` | `generate(..., device="cpu")`를 더하고 입력 id 텐서를 그 장치에 만든다. `decode_step`은 `cache.device`, `run_interleaved`와 `teacher_forced_logits`는 `model.device`를 쓴다(캐시 생성과 입력 텐서 모두). cuda면 시작 시각과 끝 시각을 읽기 **직전에 각각** `torch.cuda.synchronize()`를 부른다(기존에는 끝에서만, 그리고 텐서 장치를 보고 판단했다). 순서는 「동기화 → 시계 → 순전파 → 동기화 → 시계」이고, 표본 추출은 끝 시계 뒤에 둔다(측정 구간을 순전파로 좁힌다). CPU에서는 동기화를 부르지 않는다(기존 동작). |
| 목표 5 CLI | `mie generate --device cpu|cuda`(기본 `cpu`)를 추가했다. `_cmd_generate` 맨 앞에서 `cuda`인데 `torch.cuda.is_available()`이 거짓이면 이유 한 줄을 stderr로 내고 1로 끝낸다. `_resolve_generate_modes`보다도 앞이라 `--engine mie`/`hf`, 모든 캐시 판, `--timing`, `--report-kv` 조합에 똑같이 적용되고, 모델 적재 함수보다 앞이라 적재가 일어나지 않는다(시험이 적재 함수 미호출까지 단언). `_load_engine_and_tokenizer`·`_load_model_and_tokenizer`가 `device`를 받아 우리 엔진은 `load_weights(device=...)`, HF는 `.to(device)`로 올린다. |
| 목표 6 alloc delta | 반복마다 `before` 읽고, `ContiguousKVCache(impl="prealloc", max_seq=seq, device="cuda")`를 만들어 seq 토큰을 prefill하고, 로짓을 놓고(`del logits`), 동기화하고, `after` 읽고, 캐시는 다음 `before` 전에 `del cache`로 놓는다. 워밍업도 같은 판을 쓴다. 모델은 `load_weights(..., device="cuda")`로 올린다(`.to("cuda")`는 무동기라 제거). 명령 인자와 stdout 형식은 바꾸지 않았다. 파일 머리 설명을 실제 동작에 맞게 고쳤다. |
| 목표 7 레코드·README | `ch04-step-latency-qwen3-8b-cache-gpu`의 `command`에 메모 6.6절 명령을 넣고 `note`를 고쳤다. `ch04-kv-alloc-delta-qwen3-8b-gpu`의 `note`는 재는 것이 바뀐 만큼만(prealloc 캐시 포함 prefill 전후) 고쳤다. README 챕터 태그 표 뒤에 `--device` 한 줄을 더했다. |
| 기존 GPU 시험 | `test_alloc_delta_close_to_formula_gpu`의 `assert record["value"] >= 0`을 `>= KV 공식값`으로 바꿨다. 이 티켓에서는 실행하지 않는다(Qwen3-8B 가중치를 받지 않는다). |

### 배경 표 A·B·C 재현 확인 (고치기 전)

- A(가중치가 Parameter·버퍼가 아니라 `.to()`가 무동): **재현했다.** meta로 올린 가중치로 `Transformer`를 만들어 `.to("cpu")`를 호출해도 embed·q 가중치가 meta 그대로이고 `named_parameters()`·`named_buffers()`가 모두 0개라는 것을 컨테이너에서 실측했다(스크립트 `$HOME/tmp/kb-F86-repro-a.py`). RED 시험에서 `load_weights`에 `device` 인자가 없는 것이 실패로 잡혔다.
- B(`rope_cos_sin`의 `inv_freq`가 항상 CPU): **재현했다.** `rope_cos_sin(torch.arange(4, device="meta"), ...)`가 RED에서 장치 불일치로 실패했다.
- C(할당 측정이 캐시 없이 `model(ids)`만 부름): **코드 확인으로 재현했다.** 수정 전 `bench/run_ch04_alloc_delta.py`의 `run()`은 캐시를 만들지 않고 로짓만 반환하며 버렸다(파일 머리 설명도 임시 동작이라고 적혀 있다). GPU 할당 증가량의 실측 판정은 다음 티켓이므로 이 티켓의 GPU 시험은 smollm2-135m로 새 동작(캐시 포함)만 확인한다.

### meta로 확인할 수 없는 항목과 다른 방법

- 동기화 횟수와 순서는 meta 장치로 볼 수 없다(meta에는 실행이 없다). 그래서 `torch.cuda.synchronize`와 `time.perf_counter_ns`를 가짜로 바꾸고 입력 텐서 생성의 cuda 장치를 cpu로 우회하는 방식으로 「동기화 → 시계 → 순전파 → 동기화 → 시계」 순서를 확인했다(`tests/test_ch04_device.py`의 `_install_timing_fakes`).
- 실제 CUDA 커널과의 상호 동작은 meta·가짜로 못 보므로 GPU 시험 세 개(smollm2-135m)로 확인한다.

## 시험 출력 줄

컨테이너 시험은 `docker build -t mie:lab-device -f Dockerfile .` 이미지로 돌렸다(README 「재현」 절 명령 + `OMP_NUM_THREADS`). 긴 로그는 `$HOME/tmp/kb-F86-*.log`에 두었다.

- RED(`4837319`): `pytest tests/test_ch04_device.py` → `20 failed, 3 passed, 3 deselected`(exit 1). 실패 20개는 모두 미구현 기능(device 인자 부재, `--device` 옵션 부재, 동기화 부재)이고, 통과 3개는 수정 전에도 참인 단언(기본 cpu, CPU RoPE 고정값, CPU 무동기화)이다. 로그: `kb-F86-red.log`.
- GREEN 검증(`mie:lab-device`, 최종 커밋 `02acf04`에서 재빌드):
  - `uv run pytest -m "not gpu"` (`OMP_NUM_THREADS=1`): `661 passed, 5 deselected`(exit 0, 134.94s) — `kb-F86-full-omp1.log`
  - `uv run pytest -m "not gpu"` (`OMP_NUM_THREADS=4`): `661 passed, 5 deselected`(exit 0, 118.79s) — `kb-F86-full-omp4.log`
  - `uv run python sim/make_vectors.py --check`: exit 0 — `kb-F86-vectors.log`
  - 시험 수는 시작 커밋 `a0e8912`의 `638 passed, 2 deselected`에서 `+23 passed, +3 deselected`이다. `a0e8912`의 기준 수는 lab-gpu 보고서의 `637 passed, 2 deselected`에 lab-tok merge가 더한 tokenize 시험 1개(`test_ci_step4_runs_ch01_tokenize`)를 보탠 값이다(시작 커밋에서 직접 재지 않고 시험 파일 diff로 확인했다). 새 `tests/test_ch04_device.py`가 CPU 단언 23개(RED의 failed 20 + passed 3)와 gpu 표시 3개를 더했다(661 = 638 + 23). 전체 수집 수는 컨테이너 `pytest --collect-only -q -m "not gpu"`로 `661/666 collected (5 deselected)`임을 확인했고, 666 - 26(새 파일) = 640 = 638 + 2로 맞는다.
  - CPU 이미지에서 `mie generate --device cuda --cache --max-new-tokens 8`: exit 1, stderr 한 줄「cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)」 — `kb-F86-cpu-cuda-reject.log`

### GPU 이미지 (GPU 2번만)

`docker build -t mie:lab-device-gpu -f Dockerfile.gpu .`(exit 0). 컨테이너에는 GPU 2번만 `--device nvidia.com/gpu=2`로 넣고, 모델 캐시는 `-e HF_HOME=/hf -v $HOME/tmp/kb-hf:/hf`로 붙였다. 2번 사용량은 실행 전후 모두 0~1 MiB, 0·1·3번은 전후 같았다(0·1번 42099/42103 MiB, 3번 30045 MiB 그대로).

- `uv run pytest -m gpu tests/test_ch03_gpu.py tests/test_ch04_device.py -v`: `4 passed, 23 deselected`(exit 0, 7.97s) — `kb-F86-gpu-tests3.log`. ch03 GPU 1개 + 새 GPU 시험 3개 모두 통과.
- 새 GPU 시험의 출력만 보는 값(`-s` 재실행, exit 0): prefill 뒤 decode 8토큰이 CPU와 cuda 토큰열이 일치(`match=True`, 단언은 티켓대로 출력만). 할당 증가량 중앙값 1474560.0 B, KV 공식값 1474560 B, 비 1.000(공식값 이상 단언 통과) — `kb-F86-gpu-prints.log`.
- 같은 이미지에서 `--device` 없이 `uv run pytest -m gpu tests/test_ch04_device.py`: `3 skipped, 23 deselected`(exit 0)로 통과가 아니라 skipped다 — `kb-F86-gpu-noskip.log`.
- GPU 이미지에서 `mie generate --device cuda --cache --max-new-tokens 8`: exit 0, 생성문 출력 — `kb-F86-gpu-generate.log`. CPU 이미지에서 같은 명령은 exit 1과 이유 한 줄(위 참고).

### GPU 실측이 잡아 낸 것 (저자 확인 중 수정)

1. `device="cuda"`(번호 없는 문자열)로 만든 캐시의 장치 비교가 깨졌다: 저장소는 cuda:0에 잡히는데 `self._device`는 `cuda`라 `append`의 검사가 `cuda:0 != cuda`로 실패했다. `ContiguousKVCache` 생성 시 `torch.cuda.current_device()`로 번호를 박는 수정을 올렸다(`03b2931`). CPU 시험으로는 못 잡던 버그로, GPU 시험 2개가 실패로 드러냈다(`kb-F86-gpu-tests.log`).
2. 새 alloc delta GPU 시험의 `--repeat 3`이 `summarize`의 표본 하한(10) 아래라 진입점이 exit 1로 끝났다. repeat을 10으로 올렸다(`02acf04`, `kb-F86-gpu-tests2.log`).

## 넘길 것

- GREEN 커밋(`7d2683c`) 메시지 20행에 일본어 «までに» 오타가 하나 있다. 커밋 메시지 수정은 amend 금지 규칙 때문에 새 커밋만으로는 못 고친다. 리뷰 창에서 처리할지 PL이 정한다.
- README에는 `mie generate` 옵션 표 절이 없어서, 「챕터 태그」 표 뒤에 `--device` 설명 한 줄을 추가하는 선으로 지키였다(지시서 「옵션 설명에 한 줄」의 가장 보수적 해석).
- `--engine hf`의 장치 전달(`_load_model_and_tokenizer`의 `.to(device)`)는 CPU CI 시험이 hf 경로를 장치 인자 없이 타기만 하고, cuda hf 경로의 실측은 GPU 시험 범위에 없다(GPU 시험은 우리 엔진만 단언한다).
- 지시서 목표 6의 「로짓을 놓은 뒤」를 「로짓 참조를 놓아 준 뒤」로 해석했다(캐시는 after를 읽을 때까지 살린다는 명과 대조된다). 이 해석이면 뮤턴트 7(캐시 빼고 `model(ids)`만)의 할당 증가량은 0에 가까워서 죽는다. 「로짓을 붙여 둔다」는 해석이면 로짓 메모리(SmolLM2 seq 64면 KV 공식의 4배)가 증가량에 섞여 뮤턴트 7이 살 수 있다. 리뷰어가 이 해석을 뒤집으면 `bench/run_ch04_alloc_delta.py`의 `del logits` 위치가 바뀐 자리다.
- `ContiguousKVCache.append`의 장치 검사는 dtype 검사와 같은 자리에 두되, k뿐 아니라 k·v 둘을 본다(지시서는 「dtype 검사와 같은 방식」만 적었다).
- 새 alloc delta GPU 시험은 smollm2-135m로 돈다. Qwen3-8B로 도는 기존 시험(`test_alloc_delta_close_to_formula_gpu`)의 새 단언(`>= 공식값`)은 이 티켓에서 실행하지 않았다(다음 티켓의 측정에서 처음 돈다).

## 질문

(없으면 비운다)

## 속도 기록

- 시작: 2026-12-16 02:00 UTC 전후(첫 로그 `kb-F86-red.log` 02:05 UTC).
- 끝: 2026-12-16 02:50 UTC 전후(보고서 커밋 시각).
- 끊긴 턴 수: 0
- 커밋: `4837319`(RED), `7d2683c`(GREEN), `03b2931`(fix: cuda 장치 번호), `02acf04`(test: repeat 10), 보고서 커밋(이 문서).

## merge 때 겹칠 파일

- `mie/cli.py`, `mie/generate.py`, `mie/kv/contiguous.py`, `mie/model/layers.py`, `mie/model/transformer.py`, `mie/weights.py`, `bench/run_ch04_alloc_delta.py`, `bench/records.toml`, `README.md`, `tests/test_ch04_cache_impl.py`, `tests/test_ch04_qwen3_min.py`, `tests/test_ch04_device.py`(신규), `docs/reviews/lab-device.md`(신규).
- `mie/generate.py`의 시각 측정 순서와 `mie/cli.py`의 generate 해석기는 ch05 이후 장치 티켓(`mie bench --device`)과 붙을 일이 많은 파일이다.
## 독립 확인 r1

- 확인한 끝 SHA는 `9378775`이고, 새 사본을 `$HOME/tmp/` 아래에 만들어 확인했다. 대상 작업 트리는 이 보고서를 커밋하기 전까지 고치지 않았다.
- 시작 `a0e8912`부터 끝 `9378775`까지 바뀐 파일은 13개이며 모두 티켓이 다루라고 한 파일이다. `Dockerfile`, `Dockerfile.gpu`, `pyproject.toml`, `uv.lock`, CI 파일은 바뀌지 않았다(0개).
- 기존 CPU 시험의 허용 오차와 기대값은 바뀌지 않았다(`tests/test_ch04_cache_impl.py`는 적재 함수 가짜 인자와 `device` 속성만 더했고, `tests/test_ch04_qwen3_min.py`는 티켓이 시킨 GPU 단언만 바꿨다).
- RED 재현: `a0e8912`에 RED 커밋 `4837319`의 `tests/test_ch04_device.py`만 얹어 컨테이너에서 돌린 결과 `20 failed, 3 passed, 3 deselected`로 저자 기록과 같았다.
- 배경 A 재현: meta로 올린 가중치로 만든 모델에 `.to("cpu")`를 불러도 `embed_weight`와 `blocks[0].q_weight`가 meta 그대로이고 `named_parameters()`·`named_buffers()`가 모두 0개였다. 배경 B 재현: `rope_cos_sin(torch.arange(4, device="meta"), 8, 10000.0, ...)`가 장치 불일치 오류(`RuntimeError`)를 냈다. 배경 C 확인: 기준 `bench/run_ch04_alloc_delta.py`의 `run()`이 캐시 없이 `model(ids)`만 부르고 결과를 버리는 것을 diff로 확인했다.
- CPU 이미지(Dockerfile로 새로 빌드): `pytest -m "not gpu"`를 `OMP_NUM_THREADS=1`로 `661 passed, 5 deselected`(exit 0, 144초), `OMP_NUM_THREADS=4`로 `661 passed, 5 deselected`(exit 0, 123초) 확인했다. `python sim/make_vectors.py --check`는 exit 0이었다.
- GPU 이미지(Dockerfile.gpu로 새로 빌드, `--device nvidia.com/gpu=2`만 사용, 모델 캐시 `-e HF_HOME=/hf -v $HOME/tmp/kb-hf:/hf`): 실행 전후 2번 사용량이 모두 0 MiB였고 0·1·3번 사용량은 전후 그대로였다.
  - `pytest -m gpu tests/test_ch03_gpu.py tests/test_ch04_device.py -v`: `4 passed, 23 deselected`(exit 0). CPU fp32와 prefill argmax가 일치했고 decode 8토큰 출력도 일치했다. 할당 증가량 중앙값은 1474560 B, KV 공식값은 1474560 B, 비는 1.000이었다.
  - `--device` 없이 `pytest -m gpu tests/test_ch04_device.py`: `3 skipped, 23 deselected`(exit 0)로 skipped였다.
  - GPU 이미지에서 `mie generate --model smollm2-135m --device cuda --cache --max-new-tokens 8`은 exit 0이었다. CPU 이미지에서 같은 명령은 exit 1과 stderr 한 줄「cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)」을 냈다.
- 기존 Qwen3-8B GPU 시험(`test_alloc_delta_close_to_formula_gpu`)은 티켓 지시대로 실행하지 않았다.

### 지정 뮤턴트 8개

새 사본에 직접 넣고 컨테이너에서 돌린 뒤 매번 되돌렸다. 8개 모두 죽었다.

| # | 뮤턴트 | 결과 |
|---|---|---|
| 1 | `load_weights`가 `device`를 무시(`.to(device)` 제거) | 죽음 — `test_load_weights_moves_to_meta_and_shares_tied_embedding` 실패, `1 failed, 22 passed, 3 deselected` |
| 2 | `rope_cos_sin`에서 `inv_freq.to(positions.device)` 제거 | 죽음 — `test_rope_cos_sin_follows_positions_device` 실패, `1 failed, 22 passed, 3 deselected` |
| 3 | prealloc 저장소의 `device=self._device` 제거 | 죽음 — `test_prealloc_cache_on_meta` 실패, `1 failed, 22 passed, 3 deselected` |
| 4 | cuda 불가일 때 CPU로 바꿔 계속 | 죽음 — cuda 불가 시험 8조합 실패, `8 failed, 15 passed, 3 deselected` |
| 5 | 시작 시각 앞 동기화 삭제 | 죽음 — 동기화 순서 시험 2개 실패, `2 failed, 21 passed, 3 deselected` |
| 6 | 사용 가능 검사를 모델 적재 뒤로 이동 | 죽음 — 적재 미호출·이유 한 줄 단언 실패(`test_cli_generate_device_cuda_unavailable_errors` 8조합), `8 failed, 15 passed, 3 deselected` |
| 7 | 할당 측정 `run()`에서 캐시를 빼고 `model(ids)`만 부름 | 죽음 — GPU 시험 실패, `할당 증가량 0.0 B < KV 공식값 1474560 B` |
| 8 | 묶인 임베딩을 `.clone()`으로 따로 올림 | 죽음 — `test_load_weights_moves_to_meta_and_shares_tied_embedding`·`test_load_weights_default_device_cpu` 실패, `2 failed, 21 passed, 3 deselected` |

### 자체 뮤턴트 6개

| # | 뮤턴트 | 결과 |
|---|---|---|
| 9 | `decode_step`이 `cache.device` 대신 cpu 사용 | 죽음 — `test_decode_step_uses_cache_device` 실패, `1 failed` |
| 10 | `run_interleaved`가 `model.device` 대신 cpu 사용 | 죽음 — `test_run_interleaved_uses_model_device` 실패, `1 failed` |
| 11 | `teacher_forced_logits`가 `model.device` 대신 cpu 사용 | 죽음 — `test_teacher_forced_logits_uses_model_device` 실패, `1 failed` |
| 12 | `append`의 장치 불일치 검사 삭제 | 죽음 — `test_cache_append_device_mismatch_errors` 실패, `1 failed` |
| 13 | 끝 시각 앞 동기화 삭제 | 죽음 — 동기화 순서 시험 2개 실패, `2 failed` |
| 14 | CLI `--device` 기본값을 cuda로 | 죽음 — `test_cli_generate_device_default_cpu` 실패, `1 failed` |

### 고칠 점

- 높음: 없음.
- 중간: 없음.
- 낮음:
  1. 메모 6.3절은 `test_cli_generate_device_default_cpu`와 `test_cli_generate_device_cuda_unavailable_errors`를 `tests/test_ch04_qwen3_min.py`에 두도록 적었는데 저자는 새 `tests/test_ch04_device.py`에 두었다. 시험 이름과 단언은 메모와 같고 기존 `test_alloc_delta_cuda_unavailable_errors`도 그대로 있으므로 동작 영향은 없다.
  2. 저자 보고의 「넘길 것」에 있던 뮤턴트 7 해석은 실측으로 정리됐다. 「로짓을 놓은 뒤」를 로짓 참조를 놓는 뜻으로 구현했고, 그 상태에서 뮤턴트 7은 `0.0 B`로 죽었다. 이 해석을 그대로 두면 된다.
- 「넘길 것」의 나머지 항목(GREEN 커밋 메시지의 일본어 «までに» 오타, README `--device` 위치, `--engine hf` cuda 경로 시험 범위, Qwen3-8B GPU 시험 미실행, `append`의 k·v 모두 검사, 메모 6.2절의 `device` 인자 추가)은 티켓 범위 안의 처리로 확인했다.
