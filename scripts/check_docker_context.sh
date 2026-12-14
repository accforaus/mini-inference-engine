#!/usr/bin/env bash
# 빌드 컨텍스트 사본에 비밀 더미 파일을 넣고 빌드해, 이미지에 들어가지 않는지 확인한다.
# 저장소 작업 트리는 건드리지 않는다(사본은 임시 디렉터리).
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
tar -C "$src" --exclude=./.git --exclude=./.venv -cf - . | tar -C "$work" -xf -
mkdir -p "$work/secrets" "$work/.venv" "$work/sub/secrets"
echo "DUMMY=probe" > "$work/.env"
echo "DUMMY=probe" > "$work/.env.probe"
echo "probe" > "$work/secrets/probe.txt"
echo "probe" > "$work/.venv/probe.txt"
echo "DUMMY=probe" > "$work/sub/.env"
echo "DUMMY=probe" > "$work/sub/.env.local"
echo "probe" > "$work/sub/secrets/probe.txt"
docker build -q -t mie:context-probe -f "$work/Dockerfile" "$work" > /dev/null
docker run --rm --network none mie:context-probe sh -c '
  for f in /app/.env /app/.env.probe /app/secrets /app/.venv/probe.txt \
           /app/sub/.env /app/sub/.env.local /app/sub/secrets; do
    if [ -e "$f" ]; then echo "leaked into image: $f"; exit 1; fi
  done
  echo "context probe ok"'
