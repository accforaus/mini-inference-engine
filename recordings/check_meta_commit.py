"""커밋된 recordings/*.meta.json 이 불변식을 지키는지 git 이력으로 검사한다. 표준 라이브러리만 쓴다.

불변식: meta.json 을 바꾼 커밋 C 마다
  1. C 의 부모가 meta.json 의 lab_ref.sha(녹화한 코드 커밋)와 같다.
  2. C 가 바꾼 파일은 recordings/*.meta.json 뿐이다.
  3. lab_ref.dirty 가 false 다.
머지 커밋은 건너뛴다. 이력을 rebase·squash 하면 SHA 가 바뀌어 1번이 깨지므로 하지 않는다.

사용: python3 recordings/check_meta_commit.py [저장소 경로]   (위반이 있으면 종료 코드 1)
"""
import fnmatch
import json
import subprocess
import sys
from pathlib import Path


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout


def check(repo="."):
    errs = []
    names = set(_git(repo, "log", "--no-merges", "--name-only", "--format=", "--", "recordings/*.meta.json").split())
    for name in sorted(names):
        for c in _git(repo, "log", "--no-merges", "--format=%H", "--", name).split():
            try:
                meta = json.loads(_git(repo, "show", f"{c}:{name}"))
            except subprocess.CalledProcessError:
                continue  # 이 커밋에서 파일을 지웠다
            ref = meta.get("lab_ref", {})
            parents = _git(repo, "rev-list", "--parents", "-n", "1", c).split()[1:]
            if parents != [ref.get("sha")]:
                errs.append(f"{name} @ {c[:12]}: 부모 {parents} 가 lab_ref.sha {ref.get('sha')} 와 다르다")
            changed = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", c).split()
            extra = [f for f in changed if not fnmatch.fnmatch(f, "recordings/*.meta.json")]
            if extra:
                errs.append(f"{name} @ {c[:12]}: meta.json 외 파일을 함께 바꿨다: {extra}")
            if ref.get("dirty"):
                errs.append(f"{name} @ {c[:12]}: lab_ref.dirty 가 true 다")
    return errs


def main(argv):
    errs = check(argv[1] if len(argv) > 1 else ".")
    for e in errs:
        print(e, file=sys.stderr)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
