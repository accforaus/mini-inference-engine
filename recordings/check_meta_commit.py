"""커밋된 recordings/*.meta.json 이 불변식을 지키는지 git 이력으로 검사한다. 표준 라이브러리만 쓴다.

불변식: meta.json 을 바꾼 비머지 커밋 C 마다
  1. C 의 부모가 meta.json 의 lab_ref.sha(녹화한 코드 커밋)와 같다.
  2. C 가 바꾼 파일은 recordings/*.meta.json 과 recordings/*.apt-manifest.txt 뿐이다(meta 삭제도 같다).
  3. lab_ref.dirty 가 false 다.
머지 커밋은 meta.json 의 새 내용을 만들 수 없다. 머지 결과의 meta.json(없음 포함)은 부모 중 하나의 것과 같아야 한다.
모든 ref(--all)의 모든 커밋을 본다. 이력을 rebase·squash 하면 SHA 가 바뀌어 1번이 깨지므로 하지 않는다.

사용: python3 recordings/check_meta_commit.py [저장소 경로]   (위반이 있으면 종료 코드 1)
"""
import fnmatch
import json
import subprocess
import sys

META = "recordings/*.meta.json"
ALLOWED = (META, "recordings/*.apt-manifest.txt")


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout


def _is_meta(path):
    return fnmatch.fnmatch(path, META)


def _meta_blobs(repo, rev):
    blobs = {}
    for line in _git(repo, "ls-tree", "-r", rev).splitlines():
        info, path = line.split("\t", 1)
        if _is_meta(path):
            blobs[path] = info.split()[2]
    return blobs


def _check_merge(repo, c, parents):
    errs = []
    merged = _meta_blobs(repo, c)
    theirs = [_meta_blobs(repo, p) for p in parents]
    for name in sorted(set(merged).union(*theirs)):
        if all(merged.get(name) != t.get(name) for t in theirs):
            errs.append(f"{name} @ {c[:12]}: merge 커밋이 meta.json 의 새 내용(또는 삭제)을 만들었다. meta 는 merge 가 아닌 커밋으로만 바꾼다")
    return errs


def _check_plain(repo, c, parents):
    changed = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", "--root", c).splitlines()
    metas = [f for f in changed if _is_meta(f)]
    errs = []
    if not metas:
        return errs
    extra = [f for f in changed if not any(fnmatch.fnmatch(f, a) for a in ALLOWED)]
    if extra:
        errs.append(f"{metas[0]} @ {c[:12]}: meta.json 과 함께 다른 파일을 바꿨다: {extra}")
    for name in metas:
        try:
            meta = json.loads(_git(repo, "show", f"{c}:{name}"))
        except subprocess.CalledProcessError:
            continue  # 이 커밋에서 파일을 지웠다
        ref = meta.get("lab_ref", {})
        if parents != [ref.get("sha")]:
            errs.append(f"{name} @ {c[:12]}: 부모 {parents} 가 lab_ref.sha {ref.get('sha')} 와 다르다")
        if ref.get("dirty"):
            errs.append(f"{name} @ {c[:12]}: lab_ref.dirty 가 true 다")
    return errs


def check(repo="."):
    errs = []
    for c in _git(repo, "rev-list", "--all").split():
        parents = _git(repo, "rev-list", "--parents", "-n", "1", c).split()[1:]
        errs += _check_merge(repo, c, parents) if len(parents) > 1 else _check_plain(repo, c, parents)
    return errs


def main(argv):
    errs = check(argv[1] if len(argv) > 1 else ".")
    for e in errs:
        print(e, file=sys.stderr)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
