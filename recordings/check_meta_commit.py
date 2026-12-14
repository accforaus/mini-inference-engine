"""커밋된 recordings/*.meta.json 이 불변식을 지키는지 git 이력으로 검사한다. 표준 라이브러리만 쓴다.

불변식: meta.json 을 바꾼 비머지 커밋 C 마다
  1. C 의 부모가 meta.json 의 lab_ref.sha(녹화한 코드 커밋)와 같다.
  2. C 가 바꾼 파일은 recordings/*.meta.json 과 recordings/*.apt-manifest.txt 뿐이다(meta 삭제도 같다).
  3. lab_ref.dirty 가 false 다.
  4. 짝인 <장면>.apt-manifest.txt 의 sha256 이 meta.json 의 apt_manifest_sha256 과 같다(LEGACY 커밋은 4번만 면제).
  5. 짝 meta.json 이 없는 apt-manifest.txt 를 남기지 않는다.
머지 커밋은 meta.json 과 apt-manifest.txt 의 새 내용을 만들 수 없다. 머지 결과(없음 포함)는 부모 중 하나의 것과 같아야 한다.
또 머지 결과가 첫 부모와 달라진 (meta, 목록) 쌍에는 4번을, 결과 트리 전체에는 5번을 적용한다
(meta 는 한쪽 부모에서, 목록은 다른 쪽 부모에서 가져오는 해소를 잡는다).
모든 ref(--all)의 모든 커밋을 본다. 이력을 rebase·squash 하면 SHA 가 바뀌어 1번이 깨지므로 하지 않는다.

사용: python3 recordings/check_meta_commit.py [저장소 경로]   (위반이 있으면 종료 코드 1)
"""
import fnmatch
import hashlib
import json
import subprocess
import sys

META = "recordings/*.meta.json"
APT = "recordings/*.apt-manifest.txt"
ALLOWED = (META, APT)
# apt-manifest 를 커밋하기 전의 녹화 커밋(r1 시점의 0c2da28, 1d982ee). 이 커밋들은 4번을 건너뛴다.
LEGACY = {
    "0c2da28462d3d41cdb03fc88724373767dd64205",
    "1d982ee9f98ae04cd28b5fa7faf7805db06e40dc",
}


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout


def _is_meta(path):
    return fnmatch.fnmatch(path, META)


def _is_apt(path):
    return fnmatch.fnmatch(path, APT)


def _show(repo, rev, path):
    r = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=repo, capture_output=True)
    return r.stdout if r.returncode == 0 else None


def _meta_blobs(repo, rev):
    """rev 의 meta.json 과 apt-manifest.txt 의 blob id."""
    blobs = {}
    for line in _git(repo, "ls-tree", "-r", rev).splitlines():
        info, path = line.split("\t", 1)
        if _is_meta(path) or _is_apt(path):
            blobs[path] = info.split()[2]
    return blobs


def _meta_of(apt):
    return apt[: -len(".apt-manifest.txt")] + ".meta.json"


def _apt_of(meta):
    return meta[: -len(".meta.json")] + ".apt-manifest.txt"


def _check_pair(repo, c, name):
    """c 에서 meta(name)가 적은 apt_manifest_sha256 이 짝 목록의 sha256 과 같은지 본다. meta 가 없으면 건너뛴다."""
    blob = _show(repo, c, name)
    if blob is None:
        return []
    want = json.loads(blob).get("apt_manifest_sha256")
    if want is None:
        return [f"{name} @ {c[:12]}: apt_manifest_sha256 필드가 없다"]
    apt = _show(repo, c, _apt_of(name))
    if apt is None:
        return [f"{name} @ {c[:12]}: 짝인 apt-manifest.txt 가 없다"]
    if hashlib.sha256(apt).hexdigest() != want:
        return [f"{name} @ {c[:12]}: apt-manifest.txt 의 sha256 이 apt_manifest_sha256 과 다르다"]
    return []


def _check_merge(repo, c, parents, legacy):
    errs = []
    merged = _meta_blobs(repo, c)
    theirs = [_meta_blobs(repo, p) for p in parents]
    for name in sorted(set(merged).union(*theirs)):
        if all(merged.get(name) != t.get(name) for t in theirs):
            errs.append(f"{name} @ {c[:12]}: merge 커밋이 meta.json/apt-manifest.txt 의 새 내용(또는 삭제)을 만들었다. meta 는 merge 가 아닌 커밋으로만 바꾼다")
    if c in legacy:
        return errs
    first = theirs[0]
    pairs = {n if _is_meta(n) else _meta_of(n) for n in merged if merged.get(n) != first.get(n)}
    for name in sorted(pairs):
        errs += _check_pair(repo, c, name)
    for n in sorted(merged):
        if _is_apt(n) and _meta_of(n) not in merged:
            errs.append(f"{n} @ {c[:12]}: 짝인 meta.json 이 없는 apt-manifest.txt 다")
    return errs


def _check_plain(repo, c, parents, legacy):
    changed = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", "--root", c).splitlines()
    metas = [f for f in changed if _is_meta(f)]
    apts = [f for f in changed if _is_apt(f)]
    errs = []
    if not metas and not apts:
        return errs
    first = (metas or apts)[0]
    extra = [f for f in changed if not any(fnmatch.fnmatch(f, a) for a in ALLOWED)]
    if extra:
        errs.append(f"{first} @ {c[:12]}: meta.json/apt-manifest.txt 와 함께 다른 파일을 바꿨다: {extra}")
    for name in metas:
        blob = _show(repo, c, name)
        if blob is None:
            continue  # 이 커밋에서 파일을 지웠다
        ref = json.loads(blob).get("lab_ref", {})
        if parents != [ref.get("sha")]:
            errs.append(f"{name} @ {c[:12]}: 부모 {parents} 가 lab_ref.sha {ref.get('sha')} 와 다르다")
        if ref.get("dirty"):
            errs.append(f"{name} @ {c[:12]}: lab_ref.dirty 가 true 다")
    if c in legacy:
        return errs
    pairs = {f for f in metas} | {_meta_of(f) for f in apts}
    for name in sorted(pairs):
        errs += _check_pair(repo, c, name)
    for f in apts:
        if _show(repo, c, f) is not None and _show(repo, c, _meta_of(f)) is None:
            errs.append(f"{f} @ {c[:12]}: 짝인 meta.json 이 없는 apt-manifest.txt 다")
    for name in metas:
        if _show(repo, c, name) is None and _show(repo, c, _apt_of(name)) is not None:
            errs.append(f"{_apt_of(name)} @ {c[:12]}: meta.json 을 지우면서 짝인 apt-manifest.txt 를 남겼다")
    return errs


def check(repo=".", legacy=LEGACY):
    errs = []
    for c in _git(repo, "rev-list", "--all").split():
        parents = _git(repo, "rev-list", "--parents", "-n", "1", c).split()[1:]
        errs += _check_merge(repo, c, parents, legacy) if len(parents) > 1 else _check_plain(repo, c, parents, legacy)
    return errs


def main(argv):
    errs = check(argv[1] if len(argv) > 1 else ".")
    for e in errs:
        print(e, file=sys.stderr)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
