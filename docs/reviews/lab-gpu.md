# F83 보고서: lab GPU 컨테이너 이미지와 `pytest -m gpu` 실행 경로 (lab-gpu 브랜치)

티켓: F83. 시작 커밋 `04a2464`(lab main). 브랜치 `lab-gpu`.
구현과 저자 확인까지만 하고, 리뷰 판정은 하지 않는다(리뷰는 PL이 다른 창에 맡긴다).

## 저자 절

고친 것은 의존성 선언(`pyproject.toml`), lock(`uv.lock`), 신규 `Dockerfile.gpu`, README 두 곳, 시험 세 파일이다.
`mie/`, `sim/`, `bench/`, CI(`.github/workflows/ci.yml`), 기존 `Dockerfile`, `Dockerfile.rec`, 녹화 스크립트는 건드리지 않았다.

| 항목 | 내용 |
|---|---|
| lock 나누기 | 의존성 그룹 충돌 선언. torch를 본 의존성에서 빼고 `[dependency-groups]`의 `cpu`·`gpu` 그룹(둘 다 `torch==2.15.0`)으로 옮기고, `tool.uv.conflicts = [[{ group = "cpu" }, { group = "gpu" }]]`로 충돌을 선언했다. `tool.uv.default-groups = ["dev", "cpu"]`라 기존 `Dockerfile`의 `uv sync --locked` 한 줄도 CI도 바뀌지 않고 같은 CPU 환경이 나온다. |
| CUDA 색인 | `https://download.pytorch.org/whl/cu132`(explicit). 이유: 호스트 드라이버가 CUDA 13.2를 보고하고, 이 색인에 `torch-2.15.0+cu132-cp312-cp312-manylinux_2_28_{x86_64,aarch64}.whl`이 있는 것을 2026-12-16에 직접 확인했다(파일 목록과 sha256은 아래 「CUDA 색인 고르기」 절). cu131은 403으로 막혀 있었다. |
| GPU 이미지 | `Dockerfile.gpu`는 CPU `Dockerfile`의 미러다. 베이스(python:3.12-slim)와 uv(0.13.15) digest가 같은 값을 쓰고, 두 `uv sync` 줄만 `--no-default-groups --group dev --group gpu`로 바꿨다. |
| README | 「GPU 이미지」 절을 추가했다(빌드·실행 명령, GPU 번호는 `N`). 「시험」 절의 「GPU 시험은 아직 없습니다」 문장은 실제와 달라져 있었으므로 GPU 이미지 안내로 바꾸었다. |
| 시험 | `tests/test_gpu_image.py`(신규, 파일 내용 단언 7개), `tests/test_devcontainer.py`와 `tests/test_public_docs.py`의 Dockerfile 목록에 `Dockerfile.gpu`를 추가했다. |

### lock 나누기 방법을 고른 이유

- 조건은 「기존 `Dockerfile`로 만든 이미지의 패키지 목록이 수정 전과 같고, CI는 계속 CPU 이미지만 만든다」이다.
- 「별도 lock」 안은 uv에 프로젝트별 lockfile 경로 옵션이 없어(실측: `uv sync --help`에 lockfile 경로 인자가 없다) pyproject·lock 두 벌을 저장소에 두고 Dockerfile.gpu가 복사·교체하는 방식이 되어 변경이 더 크다.
- uv 공식 PyTorch 안내의 「Configuring accelerators with optional dependencies」 절은 extras + 충돌 선언 패턴을 문서로 제시한다. 이 저장소는 그룹도 쓸 수 있고(`tool.uv.default-groups`), 그룹 방식은 기본 환경이 CPU 그대로라서 `Dockerfile`과 CI를 한 줄도 안 바꿔도 된다. 그래서 그룹 충돌 선언을 골랐다.
- 스크래치 실측(저장소 밖 `$HOME/tmp/kb-F83-research/scratchB/`, uv 0.10.10): 충돌 선언 + `default-groups = ["dev", "cpu"]`에서 단일 lock에 `torch 2.15.0+cpu`와 `2.15.0+cu132` 변형이 모두 기록되고, `uv sync --locked`는 CPU 휠을 설치하며, `cpu`+`gpu`를 함께 고르면 충돌 오류가 난다. 최종 lock은 이미지와 같은 uv 0.13.15(컨테이너)로 재생성했다.

### CUDA 색인 고르기 (출처와 확인 명령)

- 출처 1: uv 공식 안내 <https://docs.astral.sh/uv/guides/integration/pytorch/>의 「Using a PyTorch index」·「Configuring accelerators with optional dependencies」. explicit 색인과 그룹·extras 키 방식은 이 페이지에서 옮겼다.
- 출처 2: PyTorch 색인 직접 확인(2026-12-16, `curl`):
  - `https://download.pytorch.org/whl/cu132/torch/`에 `torch-2.15.0+cu132-cp312-cp312-manylinux_2_28_x86_64.whl`(sha256 `84936484ed0a2e55fc89f29c7e580be2eff4fb4c9c2c46c88849cf8062281f96`), `...manylinux_2_28_aarch64.whl`(sha256 `b72cf81b4700684763b9439416b6cb70c0c1f1ded371a16add93349e45d81019`)이 있다.
  - 색인별 HTTP 상태: cpu 200, cu126 200, cu128 200, cu129 200, cu130 200, cu131 403, cu132 200.
- 고른 이유: 드라이버가 CUDA 13.2를 보고하므로 휠 접미사도 cu132가 정확히 맞고, cp312 linux(x86_64·aarch64) 휠이 있다. cu130도 후보였지만 드라이버와 같은 cu132를 골랐다.

## CPU 이미지 패키지 목록 비교 (수정 전과 같음)

- 수정 전: `04a2464` 트리를 `$HOME/tmp/kb-F83-research/before/`에 `git archive`로 뽑아 `docker build -t mie:lab-gpu-before -f Dockerfile`로 빌드.
- 수정 후: 이 트리에서 `docker build -t mie:lab-gpu-cpu -f Dockerfile`로 빌드.
- 비교: 두 이미지에서 `uv pip list`를 받아 `diff`했다. 출력 차이 0줄(각 46행), `torch 2.15.0+cpu` 그대로. 로그: `$HOME/tmp/kb-F83-research/pip-before.txt`, `pip-after.txt`.

## 시험 출력 줄

컨테이너 시험은 이미지 `mie:lab-gpu-cpu`(CPU)와 `mie:lab-gpu-gpu`(GPU)로 돌렸다. 컨테이너 이름에 브랜치 이름을 넣었다(`kb-F83-lab-gpu-pytest1` 등). 긴 로그는 `$HOME/tmp/kb-F83-research/`에 두었다.

- RED(`487bbd6`, 수정 전): `uv run pytest tests/test_gpu_image.py tests/test_devcontainer.py::test_apt_packages_not_version_pinned_but_recorded` → `6 failed, 2 passed`(exit 1). 실패 6개는 모두 새 단언(Dockerfile.gpu 부재, pyproject 미분리, lock 변형 부재, README 문장)이고, 통과 2개(CPU Dockerfile 불변, CI 단언)는 원래 참인 단언이다. 로그: `red-test.log`.
- GREEN 검증(`mie:lab-gpu-cpu`):
  - `uv run pytest -m "not gpu"` 1회: `637 passed, 2 deselected`(exit 0, 106.63s) — `pytest1.log`
  - `uv run pytest -m "not gpu"` 2회: `637 passed, 2 deselected`(exit 0, 101.98s) — `pytest2.log`
  - `uv run python sim/make_vectors.py --check`: exit 0 — `vectors.log`
  - 시험 수는 이전 보고서(lab-low)의 `630 passed, 2 deselected`에서 `+7`: 새 `tests/test_gpu_image.py`의 단언 7개가 더해졌다(637 = 630 + 7).
- GPU 확인(`mie:lab-gpu-gpu`, 컨테이너에 GPU 2번만 `--device nvidia.com/gpu=2`로 넣음):
  - `uv run python -c "import torch; torch.cuda.is_available() …"`: `cuda_available: True`, `cuda_version: 13.2`, 장치 `NVIDIA L40S`, 4096×4096 matmul까지 계산 성공(exit 0) — `gpu-cuda-check.log`
  - `uv run pytest tests/test_ch03_gpu.py -m gpu`(GPU 2번): `1 passed`(exit 0, 1.69s) — `gpu-pytest.log`
  - 같은 명령을 `--device` 없이: `1 skipped`(`SKIPPED … CUDA 장치 없음`, exit 0) — GPU가 없으면 조용히 통과하지 않고 스킵으로 보인다는 것을 `-rs` 출력으로 확인 — `gpu-nogpu-skip.log`
  - GREEN 트리에서 단언 시험 재확인(`mie:lab-gpu-cpu`): `uv run pytest tests/test_gpu_image.py tests/test_devcontainer.py tests/test_public_docs.py` → `286 passed`(exit 0)

## GPU 2번 사용량 (nvidia-smi)

- 시작 전(2026-12-16 00:13 UTC): 2번 0 MiB / 0%(비어 있음). 0·1·3번은 다른 서비스가 쓰고 있어 만지지 않았다.
- 끝(2026-12-16 00:40 UTC 전후): 2번 0 MiB / 0%(시험 후 자원 반환). 0·1·3번 사용량은 전후 같았다(42103/42099/30021 MiB 수준, 만지지 않음). 로그: `gpu2-before.txt`, `gpu2-after.txt`.

## 안 한 것

- Qwen3-8B 가중치를 받지 않았다. 그래서 `tests/test_ch04_qwen3_min.py::test_alloc_delta_close_to_formula_gpu`(GPU 표시)는 실행하지 않았다. 이 시험은 `bench/run_ch04_alloc_delta.py`로 Qwen3-8B를 적재하므로 가중치 없이는 돌릴 수 없다.
- `mie generate --device`는 다음 티켓이다. `mie/`, `sim/`, `bench/`는 바꾸지 않았다.
- 증거 레코드를 만들지 않았다. 측정값은 보고서에도 성능 결과로 적지 않았다(시험 통과 여부만).
- 태그는 건드리지 않았다.
- GPU 이미지 빌드는 x86_64 linux에서만 했다. aarch64 휠은 색인에 존재를 확인했으나 빌드하지 않았다(메모 U-4와 같은 한계).
- CI는 계속 CPU 이미지만 만든다. GPU 이미지는 CI에 올리지 않았다(티켓 조건).

## 질문

(없음 — 필요하면 여기에 적는다)

## 속도 기록

- 시작: 2026-12-16 00:12 UTC 전후(작업 트리 확인 시각).
- 끝: 2026-12-16 00:40 UTC 전후(보고서 커밋 시각).
- 끊긴 턴 수: 1(작업 중 서버 재시작으로 빌드 폴링이 한 번 끊김. docker 빌드는 이어졌다).
- 커밋: `487bbd6`(RED), `b6b48c5`(GREEN), 보고서 커밋(이 문서).

## merge 때 겹칠 파일

- `pyproject.toml`, `uv.lock`, `README.md`, `tests/test_devcontainer.py`, `tests/test_public_docs.py`, `tests/test_gpu_image.py`(신규), `Dockerfile.gpu`(신규), `docs/reviews/lab-gpu.md`(신규).
- 다른 브랜치가 의존성 버전이나 README 「시험」·「재현」 절을 만졌다면 충돌 후보이다. `uv.lock`은 그룹 충돌 재생성이라 줄 단위로 크게 바뀐다.