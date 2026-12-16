"""GPU 이미지(Dockerfile.gpu)와 CPU/GPU torch lock 분리(의존성 그룹 충돌) 고정(티켓 F83).

조건(티켓 F83):
- CPU 쪽은 그대로다. 기존 Dockerfile로 만든 이미지의 패키지 목록이 수정 전과 같아야 하고,
  CI는 계속 CPU 이미지만 만든다.
- torch 버전은 CPU와 같은 2.15.0. CUDA 휠은 uv 공식 PyTorch 안내의 색인 방식대로
  PyTorch 색인에서 받는다.
- 베이스와 uv는 digest로 고정한다.

이 파일은 파일 내용만 검사한다. 실제 설치와 시험 실행은 컨테이너에서 하고
그 결과(패키지 목록 비교, GPU 시험)는 docs/reviews/lab-gpu.md에 적는다.
"""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read(name: str) -> str:
    return (ROOT / name).read_text()


BASE_RE = re.compile(r"^FROM (python:3\.12-slim@sha256:[0-9a-f]{64})$", re.M)
UV_RE = re.compile(r"^COPY --from=(ghcr\.io/astral-sh/uv:[0-9.]+@sha256:[0-9a-f]{64}) ", re.M)

# GPU 이미지의 sync 줄. 기본 그룹(cpu)을 빼고 dev와 gpu 그룹만 넣는다.
GPU_SYNC = "uv sync --locked --no-default-groups --group dev --group gpu"


def test_gpu_dockerfile_pins_the_same_base_and_uv_as_cpu():
    cpu = _read("Dockerfile")
    gpu = _read("Dockerfile.gpu")
    base_cpu, base_gpu = BASE_RE.search(cpu), BASE_RE.search(gpu)
    uv_cpu, uv_gpu = UV_RE.search(cpu), UV_RE.search(gpu)
    assert base_cpu and base_gpu, "베이스 digest 고정 줄이 없다"
    assert uv_cpu and uv_gpu, "uv digest 고정 줄이 없다"
    assert base_cpu.group(1) == base_gpu.group(1), "베이스 digest가 CPU 이미지와 다르다"
    assert uv_cpu.group(1) == uv_gpu.group(1), "uv digest가 CPU 이미지와 다르다"


def test_gpu_dockerfile_syncs_the_gpu_group():
    gpu = _read("Dockerfile.gpu")
    # 의존성 층은 두 번 sync한다(CPU Dockerfile과 같은 구조): 프로젝트 없이 한 번, 소스 뒤 한 번.
    assert f"RUN {GPU_SYNC} --no-install-project" in gpu
    assert re.search(rf"^RUN {re.escape(GPU_SYNC)}$", gpu, re.M), "gpu 그룹 sync 줄이 없다"
    # cpu 그룹은 gpu 그룹과 충돌하므로 GPU 이미지에 섞지 않는다.
    assert "--group cpu" not in gpu
    assert "--all-groups" not in gpu


def test_cpu_dockerfile_sync_lines_are_unchanged():
    # CPU 이미지는 기존 Dockerfile 그대로: sync 줄에 그룹·extra 플래그가 없다.
    cpu = _read("Dockerfile")
    assert "RUN uv sync --locked --no-install-project" in cpu
    assert "RUN uv sync --locked" in cpu
    assert "--group" not in cpu and "--extra" not in cpu


def test_pyproject_splits_torch_into_cpu_and_gpu_groups():
    doc = tomllib.loads(_read("pyproject.toml"))
    project = doc["project"]
    # torch는 본 의존성에 없다(cpu·gpu 그룹이 제공한다).
    assert not any(name.startswith("torch") for name in project["dependencies"]), project["dependencies"]
    groups = doc["dependency-groups"]
    assert groups["cpu"] == ["torch==2.15.0"]
    assert groups["gpu"] == ["torch==2.15.0"]
    assert groups["dev"] == ["pytest==9.2.0"]
    uv = doc["tool"]["uv"]
    # 기본 그룹은 dev와 cpu라서 기존 Dockerfile의 `uv sync --locked`가 그대로 CPU 환경을 만든다.
    assert set(uv["default-groups"]) == {"dev", "cpu"}
    # cpu와 gpu는 충돌 선언이 없으면 함께 설치할 수 없다.
    assert uv["conflicts"] == [[{"group": "cpu"}, {"group": "gpu"}]]
    indexes = {index["name"]: index for index in uv["index"]}
    assert indexes["pytorch-cpu"]["url"] == "https://download.pytorch.org/whl/cpu"
    assert indexes["pytorch-cpu"]["explicit"] is True
    assert indexes["pytorch-cu132"]["url"] == "https://download.pytorch.org/whl/cu132"
    assert indexes["pytorch-cu132"]["explicit"] is True
    sources = uv["sources"]["torch"]
    assert sources == [
        {"index": "pytorch-cpu", "group": "cpu"},
        {"index": "pytorch-cu132", "group": "gpu"},
    ]


def test_lock_records_both_torch_variants():
    lock = _read("uv.lock")
    # 한 lock에 CPU 휠과 CUDA 휠 변형이 모두 있어야 한다(그룹 충돌 분해 결과).
    assert 'version = "2.15.0+cpu"' in lock
    assert 'version = "2.15.0+cu132"' in lock
    assert 'registry = "https://download.pytorch.org/whl/cu132"' in lock
    assert 'specifier = "==2.15.0", index = "https://download.pytorch.org/whl/cu132"' in lock


def test_ci_still_builds_only_the_cpu_image():
    ci = _read(".github/workflows/ci.yml")
    assert "docker build -t mie:ci -f Dockerfile ." in ci
    assert "Dockerfile.gpu" not in ci


def test_readme_documents_the_gpu_image():
    readme = _read("README.md")
    assert "Dockerfile.gpu" in readme
    # GPU 번호는 고정 숫자가 아니라 N으로 쓴다(티켓 F83).
    assert "nvidia.com/gpu=N" in readme
    assert "GPU 시험은 아직 없습니다" not in readme