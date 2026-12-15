#!/usr/bin/env bash
# 사용: scripts/build-rec-image.sh <태그>
# 녹화 이미지를 빌드한다. --provenance=false 가 필요하다: 없으면 빌드마다 attestation 이 붙어
# 이미지 ID 가 매번 달라진다(containerd 이미지 저장소). record.sh 와 verify-image-id.sh 가 함께 쓴다.
set -euo pipefail
tag="${1:?usage: scripts/build-rec-image.sh <tag>}"
cd "$(git rev-parse --show-toplevel)"
docker build --provenance=false -q -f Dockerfile.rec -t "$tag" . >/dev/null
docker image inspect --format '{{.Id}}' "$tag"
