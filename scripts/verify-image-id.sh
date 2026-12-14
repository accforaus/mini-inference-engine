#!/usr/bin/env bash
# 같은 Dockerfile.rec 를 캐시로 두 번 빌드했을 때 이미지 ID 가 같은지 확인한다. 다르면 exit 1.
# 실제 docker 가 필요해서 pytest 가 아니라 호스트에서 따로 돌린다.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
t1="mie-rec:verify-$$-1"; t2="mie-rec:verify-$$-2"
trap 'docker rmi "$t1" "$t2" >/dev/null 2>&1 || true' EXIT
id1="$(scripts/build-rec-image.sh "$t1")"
id2="$(scripts/build-rec-image.sh "$t2")"
echo "$id1"; echo "$id2"
[ "$id1" = "$id2" ] || { echo "FAIL: 이미지 ID 가 다르다" >&2; exit 1; }
echo "OK: 같은 ID"
