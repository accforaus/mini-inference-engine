#!/usr/bin/env bash
# 사용: scripts/record.sh recordings/chNN-<장면>.tape
# 이미지를 빌드하고, 컨테이너 안에서 vhs 를 돌린 뒤 meta.json 을 만들고 영상 크기를 검사한다.
set -euo pipefail

tape="${1:?usage: scripts/record.sh recordings/<scene>.tape}"
cd "$(git rev-parse --show-toplevel)"
[ -f "$tape" ] || { echo "tape 없음: $tape" >&2; exit 2; }

image="mie-rec:local"
docker build -q -f Dockerfile.rec -t "$image" . >/dev/null
# 로컬 빌드 이미지는 레지스트리 digest 가 없으므로 이미지 ID(config digest)를 기록한다.
image_digest="$(docker image inspect --format '{{.Id}}' "$image")"

lab_sha="$(git rev-parse HEAD)"
lab_tag="$(git describe --tags --exact-match 2>/dev/null || true)"
lab_dirty=0
[ -z "$(git status --porcelain -- . ':!recordings/out' ':!recordings/*.meta.json')" ] || lab_dirty=1

run=(docker run --rm --hostname lab -u "$(id -u):$(id -g)" -e HOME=/tmp/lab-home
     -e "LAB_SHA=$lab_sha" -e "LAB_TAG=$lab_tag" -e "LAB_DIRTY=$lab_dirty" -e "IMAGE_DIGEST=$image_digest"
     -v "$PWD:/work" "$image")

mkdir -p "$(dirname "$(sed -n 's/^Output //p' "$tape" | head -n1)")"
"${run[@]}" vhs "$tape"
"${run[@]}" python3 -I recordings/meta.py make "$tape"
"${run[@]}" python3 -I recordings/meta.py check "$tape"
