#!/usr/bin/env bash
# 사용: scripts/record.sh recordings/<장면>.tape   (어느 디렉터리에서 불러도 된다. 경로는 호출 위치 기준)
# 이미지를 빌드하고, 컨테이너 안에서 vhs 를 돌린 뒤 영상 크기를 검사하고 meta.json 을 만든다.
# 한도 초과면 meta.json 을 쓰지 않고 exit 1 로 끝난다.
set -euo pipefail

arg="${1:?usage: scripts/record.sh recordings/<scene>.tape}"
abs="$(realpath -m -- "$arg")"
top="$(git rev-parse --show-toplevel)"
case "$abs" in
  "$top"/recordings/*.tape) ;;
  *) echo "저장소의 recordings/ 안 .tape 만 받는다: $arg" >&2; exit 2 ;;
esac
[ -f "$abs" ] || { echo "tape 없음: $arg" >&2; exit 2; }
cd "$top"
tape="${abs#"$top"/}"

lab_sha="$(git rev-parse HEAD)"
lab_tag="$(git describe --tags --exact-match 2>/dev/null || true)"
lab_dirty=0
[ -z "$(git status --porcelain -- . ':!recordings/out' ':!recordings/*.meta.json' ':!recordings/*.apt-manifest.txt')" ] || lab_dirty=1

# 실행마다 고유 태그를 써서 다른 worktree 의 빌드와 섞이지 않게 하고, 끝나면 이 태그만 지운다.
image="mie-rec:$(git rev-parse --short=12 HEAD)-$$"
cname="mie-rec-run-$(git rev-parse --short=12 HEAD)-$$"
# 종료(SIGTERM 포함)할 때 이 실행의 컨테이너와 이미지 태그만 지운다.
trap 'docker rm -f "$cname" >/dev/null 2>&1 || true; docker rmi "$image" >/dev/null 2>&1 || true' EXIT
# 로컬 빌드 이미지는 레지스트리 digest 가 없다. 이미지 ID(image_id)를 기록한다.
image_id="$(scripts/build-rec-image.sh "$image")"

# 녹화 컨테이너는 네트워크 없이, recordings/ 만 쓰기 가능하게 마운트한다.
run=(docker run --rm --name "$cname" --network none --hostname lab -u "$(id -u):$(id -g)" -e HOME=/tmp/lab-home
     -e "LAB_SHA=$lab_sha" -e "LAB_TAG=$lab_tag" -e "LAB_DIRTY=$lab_dirty" -e "IMAGE_ID=$image_id"
     -v "$PWD/recordings:/work/recordings" "$image")

while read -r out; do mkdir -p "$(dirname "$out")"; done < <(sed -n 's/^Output //p' "$tape")
"${run[@]}" vhs "$tape"
"${run[@]}" python3 -I recordings/meta.py check "$tape"
# 추적되는 apt 목록은 크기 검사를 통과한 뒤에만 덮어쓴다.
manifest="${tape%.tape}.apt-manifest.txt"
"${run[@]}" sh -c "dpkg-query -W > '$manifest'"
"${run[@]}" python3 -I recordings/meta.py make "$tape"
