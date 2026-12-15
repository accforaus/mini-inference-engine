# F49 보고서 — lab 첫 공개 push 준비: 병합과 이름 해시 목록 갱신

브랜치 `lab-publish`, 기준 `6165d9c`. 지시서: 티켓 F49.

## 저자 절

커밋(새 커밋만, 경로 지정 add):

- `0b6c1ef` merge: 공개 준비 브랜치(F28)를 `--no-ff`로 합침
- `960bd2b` test: 이름 해시 목록을 현재 목록 출력으로 다시 씀 (RED, 기대값은 아직 옛 값)
- `e73d14a` test: 이름 해시 기대값을 새 목록 출력으로 올림 (GREEN, count 784)

병합 충돌과 해결(2곳, 파일·줄 단위):

1. `mie/cli.py:96-103`(`--json` 출력 직전의 주석 줄과 params 딕셔너리):
   - 이 쪽: params 딕셔너리를 명시적 키-값(해상된 지역 변수 사용)으로 바꾼 변경.
   - 다른 쪽: 주석의 낱말을 공개 가능한 표현으로 바꾼 변경(비공개 도구 이름 하나 제거).
   - 해결: 다른 쪽 주석 + 이 쪽 params 딕셔너리. params는 지역 변수를 써야 한다(`--config` 방식에서 layers 등은 인자가 아니라 config에서 오므로, 다른 쪽의 인자 속성 일람 형태는 `--config` 방식을 깨뜨린다). 두 변경이 인접 줄이라 충돌로 겹쳤다.
2. `tests/test_vectors.py:118-124`(values 목록과 주석):
   - 이 쪽: bytes가 있는 case만 보도록 필터를 추가한 변경(이후 티켓이 added한 토큰당·최대 문맥 case에는 bytes가 없다).
   - 다른 쪽: 주석의 낱말을 공개 가능한 표현으로 바꾼 변경.
   - 해결: 이 쪽 필터 + 다른 쪽 주석. 두 쪽 시험을 모두 살렸다.

자동 병합된 파일: `Dockerfile`, `README.md`, `pyproject.toml`, `scripts/build-rec-image.sh`, `sim/kv_cache.py`, `sim/prng.py`, `tests/test_ci_and_docs.py`, `tests/test_cli.py`, `tests/test_container_tools.py`, `tests/test_devcontainer.py`, `tests/test_public_docs.py`, `tests/private_name_hashes.txt`(신규).

이름 해시 목록 갱신(목표 1):

- 비공개 저장소의 이름을 해시 목록으로 바꾸는 스크립트를 컨테이너에서 돌렸다(tools에서 uv sync 먼저, tools 가상환경 파이썬 사용). 출력: count=784, sha256 `fafdd8c87384029a594e740166bdb0004cd7415e08a6c7b74617ca13c6806e3f`.
- 해시 파일은 12줄이 늘었다(772 → 784). 늘어난 해시 12줄의 출처는 비공개 저장소 문서 이름 목록의 갱신이며, 평문 이름은 확인하지 않았다(필요 없었음).
- `tests/test_public_docs.py:476-477`의 `EXPECTED_NAME_HASH_COUNT = 784`, `EXPECTED_NAME_HASH_DIGEST`(위 sha256) 두 줄만 시험 파일에 옮겼다.
- RED 확인: `960bd2b` 트리(해시 파일은 새 것, 기대값은 옛 값)에서 컨테이너로 `test_name_hash_file_is_hex_sorted_unique_and_pinned`를 돌려 1 failed(784 ≠ 772), exit 1을 실측했다.
- 평문 비공개 이름은 보고서·커밋 메시지·채팅 어디에도 쓰지 않았다. 개수와 sha256만 적었다.

이름 검사가 `docs/reviews/*.md`의 줄을 잡은 곳이 없다(공개 문서 시험 전체 통과). 고친 줄은 없다.

## 시험 출력

컨테이너: `docker build -t mie:lab-publish -f Dockerfile .` → exit 0(RED 트리 1회, GREEN 트리 1회, 두 번째는 의존성 레이어 캐시 활용). 시험은 컨테이너에서만 돌렸다.

- RED 확인(`960bd2b` 트리): `uv run pytest tests/test_public_docs.py -k name_hash -m "not gpu"` → exit 1, `1 failed, 196 deselected`.
- 최종(`e73d14a` 트리) `uv run pytest -m "not gpu"` 2회:
  - run1: `============================= 448 passed in 20.18s =============================`, exit 0
  - run2: `============================= 448 passed in 20.95s =============================`, exit 0
  - skip 0건(출력에 skipped 없음), deselected 0건.
- `uv run python sim/make_vectors.py --check` → exit 0(출력 없음).

## 이력 검사(배포 런북 2.1절)

이 worktree에서 네 명령을 돌린 결과:

1. 작성자·커미터 신원(`git log --all`의 이름/이메일 형식, `sort -u`): 고유 줄 1개, 그중 noreply 주소 줄 1개, 다른 주소 0개. → 기대와 같다.
2. 커밋 메시지 일치 개수(AI 공동 저자 표기 패턴, `grep -i -c`): 0. grep 종료 코드는 1(일치 없음)이고, 출력 숫자 0으로 판정했다. → 기대와 같다.
3. 태그 작성자(`git for-each-ref refs/tags`의 tagger 형식, `sort -u`): 0줄. 저장소에 태그가 하나도 없다.
4. 태그 본문 일치 개수(같은 패턴): 0. → 기대와 같다.

참고: 3·4번 명령어는 태그가 없어 출력이 비어 있다(「질문」 1번 참고).

## 비밀 검사

- 지시서 원문 명령(`-v <이 worktree>:/repo` 마운트): exit 0이지만 `0 commits scanned`였다. 이 트리는 연결 worktree라서 `.git` 파일이 상위 저장소의 절대 경로를 가리키고, 그 경로가 컨테이너에 마운트되지 않아 git이 저장소를 못 찾았다(`fatal: not a git repository`). 이 실행은 이력이 스캔되지 않은 무효한 결과다.
- 마운트를 고친 실행(이 worktree와 상위 저장소 `.git`을 모두 원래 절대 경로로 읽기 전용 마운트, safe.directory 추가, 같은 gitleaks 이미지 v8.30.1, 같은 인자): `114 commits scanned`, `no leaks found`, 종료 코드 `0`.
- 스캔 개수 114가 ref 전체 커밋 수(135)와 다른 이유: gitleaks v8.30.1의 `git` 명령은 소스로 `git log -p -U0 --full-history --all --diff-filter=tuxdb`를 실행한다(업스트림 `sources/git.go`에서 확인). `--all`이라 모든 ref를 보되, 내용이 다른 커밋만 세므로 머지 커밋·빈 커밋이 카운트에서 빠진다. 호스트에서 같은 필터를 치면 116, 전체는 137(`git log --all` 기준)이고, 컨테이너 git과 호스트 git의 버전 차이로 1~2가 어긋난다.

## 넘길 것

- 병합 해결 2곳은 두 쪽 시험을 모두 살렸지만, 확인 수단은 448건 통과뿐이다. 독립 확인에서 `--config` 방식의 `--json` 출력 경로와 bytes 필터 시험을 따로 확인해 보면 좋다.
- gitleaks 원문 명령은 연결 worktree 구조 때문에 이력 0건 스캔이 된다. push 환경에서 다시 돌릴 때는 worktree와 상위 저장소 `.git`을 모두 마운트해야 한다(아래 질문 2).
- `docs/reviews/lab-publish.md`는 신규 파일이다. 다른 티켓이 같은 경로에 보고서를 쓰면 충돌한다.

## 질문

1. 저장소에 태그가 하나도 없어서 런북 2.1의 태그 검사 두 명령(3·4번)의 출력이 비어 있다. 첫 push 전에 태그를 만들어야 하는지는 PL 판단으로 두었다. 나는 태그를 만들지 않았다.
2. gitleaks 원문 명령이 worktree 구조상 0건 스캔이 되는 문제를 마운트 조정으로 우회했다. 우회 실행의 결과(114건 스캔, 누출 0, exit 0)로 게이트를 통과한 것으로 판정했는데, 이 판정이 수용 기준 밖이라고 판단되면 PL이 재확인이 필요하다.
3. gitleaks 스캔 범위 판정(`--all` 포함, content diff 커밋만 카운트)은 업스트림 소스 확인에 근거한 것이고, 스캔된 커밋 114개를 커밋 단위로 대조해 실측하지는 않았다.

## merge 때 겹칠 파일

- `docs/reviews/lab-publish.md`(신규): 다른 티켓이 같은 경로의 보고서를 만들면 충돌한다.
- `tests/test_public_docs.py`, `tests/private_name_hashes.txt`: 이번 브랜치가 둘을 크게 바꿨다. 다른 공개 준비 계열 티켓이 같은 파일을 건드리면 충돌이 확실하다.
- `mie/cli.py`, `tests/test_vectors.py`: 이번 병합의 충돌 지점이다. `--config` 방식 작업(다른 브랜치)과 공개 안전 낱말 작업이 다시 겹칠 수 있다.

## 속도 기록

- 시작: 2026-12-15 03:04 UTC 전후(첫 병합 명령 직전, 근사치)
- 끝: 2026-12-15 03:22 UTC(보고서 커밋 직전, 보고서 포함 트리 3차 시험 448 passed 확인 후)
- 끊긴 턴 수: 0(셸 호출 1회가 권한 거부로 실패했고 재시도했다)
- 임시 로그: 저장소 밖 개인 임시 디렉터리(F49 접두)에 빌드·시험·스캔 로그만 두었다.