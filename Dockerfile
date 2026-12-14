# CPU 이미지. 같은 태그에서 같은 이미지를 다시 만들 수 있도록 베이스와 uv는 digest로 고정한다.
# python:3.12-slim (Docker Hub, 2026-12-14 조회)
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# ghcr.io/astral-sh/uv:0.13.15 (설치 방법: uv 문서 guides/integration/docker)
COPY --from=ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 /uv /uvx /bin/

# 이미지의 Python만 쓰고 uv가 따로 받지 않게 한다.
ENV UV_PYTHON_DOWNLOADS=0 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1

# evidence run이 컨테이너 안에서 git으로 lab 커밋과 작업 트리 상태를 읽는다.
# apt 버전은 고정하지 않는다. Debian 미러는 현재 버전만 제공해 고정하면 옛 태그를 다시 빌드할 수 없다.
# 대신 설치 목록(dpkg-query -W)을 이미지에 남기고 mie env가 그 sha256을 출력한다.
# safe.directory는 실제로 쓰는 경로만 연다: /app(이미지 소스), /workspace(dev container 작업 경로).
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory /app \
    && git config --system --add safe.directory /workspace \
    && mkdir -p /etc/mie \
    && dpkg-query -W > /etc/mie/apt-manifest.txt

WORKDIR /app

# dev container용 비root 사용자. 기본 USER는 root로 두어 CI와 docker run 동작은 그대로다.
# HF 캐시 디렉터리를 미리 만들어 named volume이 dev 소유로 초기화되게 한다.
RUN useradd --create-home --uid 1000 --shell /bin/bash dev \
    && install -d -o dev -g dev /home/dev/.cache /home/dev/.cache/huggingface

# 의존성 층을 소스와 분리해 캐시를 살린다.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --locked --no-install-project

COPY . .
RUN uv sync --locked

# 레이어로 굳으면서 파일 mtime의 나노초가 사라져 uv run이 매번 프로젝트를 다시 빌드한다.
# 환경은 위에서 --locked로 맞췄으므로 실행 때는 동기화하지 않는다(오프라인 실행도 가능).
ENV UV_NO_SYNC=1

CMD ["uv", "run", "pytest", "-m", "not gpu"]
