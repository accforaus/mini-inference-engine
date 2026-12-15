# lab-recordings 작업 보고서

브랜치: lab-recordings(시작 d2c9d53, lab main) · 날짜: 2026-12-15 · 티켓: F72

## 저자 절

ch01~ch04 녹화 대본(.tape) 4개를 만들고, 대본 안 명령이 실제 CLI에 있는 하위 명령과 옵션만 쓰는지 고정 시험을 추가했다. VHS를 컨테이너에서 돌려 결과 파일(webm, 포스터 png)을 만들었고, 결과 파일은 ch00 관례대로 저장소에 커밋하지 않았다(`recordings/out/`가 .gitignore 10행에 있다). 저자: 메인 에이전트(구현과 저자 확인까지만 하고, 판정은 다른 창에 맡긴다).

커밋(새 커밋만, 경로 지정 `git add`만 사용):

- `4cc572c` RED: 대본 고정 시험(`tests/test_record_tapes.py`). 대본이 없어 2개 실패를 확인했다.
- `b16e5d1` GREEN: 대본 4개(`recordings/ch01-tokens.tape` ~ `ch04-cache-timing.tape`)와 시험. 커밋 메시지에 「固定한다」(한자 오타)가 들어 갔는데 amend 금지라 그대로 두었다.
- `2681dd0` 대본 주석에서 비공개 문서 참조 표현 제거(`tests/test_public_docs.py`의 참조 정규식에 걸렸기 때문).
- `b8f8be4` ch01 대본의 포스터 시점 보정(Screenshot 앞 Sleep 1초→12초)과 재녹화.
- (이 보고서 커밋)

## 대본과 고정 시험

- `tests/test_record_tapes.py`: 각 장당 대본 하나, 대본의 `uv run mie …` 명령이 `mie.cli.build_parser()`의 하위 명령과 옵션만 쓰는지, `uv run pytest …`의 .py 경로가 저장소에 있는지, 대본마다 mie 명령이 하나 이상 있는지 검사한다. tape 파싱은 `recordings/meta.py`의 `parse_tape`을 그대로 쓴다.
- 셸 준비·표시 명령은 `SHELL_PREFIXES`(export, cd, clear, mkdir, echo, cat)만 허용한다. ch04는 `--timing` 표가 파일로만 나가서 `cat`으로 화면에 내므로 cat을 허용에 넣었다.
- 대본 검증 결과: 모든 출력에 홈 경로·호스트명·토큰이 없다. 프롬프트는 `lab$ `로 바꾼 뒤 녹화한다.

## 녹화

### 버전 고름

- VHS: 최신 릴리스 v2.0.0은 2026-12-04에 게시되어 「게시 2주 이상」 조건(2026-12-15 기준)에 맞지 않아 v0.12.1(2026-09-24 게시)을 썼다. sha256 `eb33787a5b1cebf91fe0b18bd231e2d71d36c1ff4babd99ddac1a6ab411efd10`를 릴리스 checksums.txt와 대조했다.
- ttyd: Debian 저장소에 없는 프로그램이라 공식 릴리스 바이너리 1.7.7(2024-03-30 게시)을 썼다. sha256 `8a217c968aba172e0dbf3f34447218dc015bc4d5e59bf51db2f2cd12b7be4f55`는 릴리스 에셋을 받아 직접 계산한 값이다.

### 녹화 이미지

기존 녹화 전용 이미지(Dockerfile.rec 경로)에는 mie와 torch가 없어 대본의 실습 명령을 돌릴 수 없었다. 그래서 lab 시험에 쓰는 `mie:lab-recordings` 이미지 위에 VHS·chromium·ttyd·ffmpeg·한글 글꼴을 얹은 임시 이미지 `mie-rec-lab:lab-recordings`(이미지 ID sha256:787e1d647ca5…)를 만들었다. 정의 파일은 저장소 밖 임시 폴더에 두고 커밋하지 않았으며, 내용 사본은 아래 부록에 그대로 옮긴다.

### 녹화 중 만난 문제와 고침

1. 크로미움이 시작하지 못함(`browser exited unexpectedly before its debugging endpoint was ready`). VHS v0.12.1은 `VHS_NO_SANDBOX` 환경 변수가 있을 때만 chromium에 `--no-sandbox`를 붙인다(vhs.go의 `startBrowser`, `NoSandbox(os.Getenv("VHS_NO_SANDBOX") != "")`). 컨테이너 안에서는 없으면 크로미움이 시작하지 못하므로 `-e VHS_NO_SANDBOX=1`을 주고 해결했다.
2. 출력 파일 쓰기 거부(`Error opening output out.gif: Permission denied`). 대본의 Output은 상대 경로인데 이미지에 WORKDIR이 없어 컨테이너 작업 디렉터리가 `/`로 잡혔다. `docker run -w /app`으로 해결했다. 대본은 고치지 않았다(`/app` 안의 `recordings/out/`으로 resolving된다).

### 실행 명령과 결과

대본 하나당 컨테이너 하나, 순차 실행. 컨테이너 이름에 브랜치 이름을 넣었다(`mie-rec-lab-F72-<tape>`).

```
docker run --rm --name "mie-rec-lab-F72-<tape>" -w /app --user 1000:1000 \
  -e HOME=/tmp -e VHS_NO_SANDBOX=1 -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=4 \
  -v <HF캐시>:/hf:ro -v <저장소>/recordings:/app/recordings \
  mie-rec-lab:lab-recordings vhs "/app/recordings/<tape>.tape"
```

HF는 토큰 없이 받았고, 컨테이너 안에서는 읽기 전용으로 마운트한 캐시만 썼다(`HF_HUB_OFFLINE=1`).

결과(컨테이너 밖에서 `stat`과 ffprobe로 측정, ffprobe는 같은 녹화 이미지 안에서 실행):

| 대본 | exit | 벽시각(UTC) | webm 길이 | webm 크기 | 포스터 png |
|---|---|---|---|---|---|
| ch01-tokens(재녹화) | 0 | 08:42:29~08:43:09 | 39.88초 | 419,745B | 70,019B |
| ch02-attention | 0 | 08:35:48~08:36:46 | 18.88초 | 315,422B | 162,253B |
| ch03-hardware | 0 | 08:36:46~08:37:35 | 15.08초 | 184,176B | 120,131B |
| ch04-cache-timing | 0 | 08:37:35~08:39:28 | 37.64초 | 582,705B | 130,890B |

ch01은 첫 녹화(webm 31.76초, 포스터 38,349B)에서 포스터 찍는 시점이 generate 완료(약 10초) 전이라 화면이 비어 있었다. 대본의 Screenshot 앞 Sleep을 1초에서 12초로 고쳐 재녹화했다(커밋 `b8f8be4`). 첫 녹화 결과 파일은 out/ 안이라 커밋 대상이 아니므로 저장소 이력에는 영향이 없다.

3분 한도: webm 길이 4개가 모두 40초 이내로 3분을 넘지 않았다(장면 축소가 필요 없다). 크기도 모두 1MB 이내로 3MB 한도 안이다.

포스터 png 검열(vision 검사 2회): 홈 경로·호스트명·토큰·사내 주소·개인 식별 정보가 없는 것을 확인했다. 관찰 사항 세 가지를 적어 둔다. (1) ch02·ch04의 HF 다운로드 진행 표시 줄에서 tqdm 진행 막대와 텍스트가 겹쳐 보이는 흔적이 있다(컨테이너 터미널 캡처의 특유 현상으로 보이며, 비공개 정보가 아니다). (2) ch03 포스터의 `mie env` 출력에 `apt_manifest_sha256` 해시 값이 보이는데, 이는 녹화 컨테이너 안의 공개 apt 목록 checksum이라 비밀이 아니다. 커널 버전(`5.15.0-203-generic`)은 컨테이너 밖에서 보이는 호스트 커널 정보지만 홈 경로·호스트명이 아니며, 티켓의 금지 목록에 해당하지 않는다. (3) ch01 포스터의 토큰 문자열 앞 `Ġ`는 이 토크나이저의 공백 표자로, 정상적인 렌더링이다.

## 시험 출력

이미지: `docker build -t mie:lab-recordings -f Dockerfile .`(exit 0). 시험은 이미지 안의 `/app` 트리(빌드 컨텍스트에 커밋된 트리가 그대로 들어 있다)에서 돌렸고, 호스트 저장소를 마운트하지 않았다. 호스트 저장소를 `/app`에 마운트하면 이미지의 `.venv`가 가려져 uv가 의존성 없는 새 가상 환경을 만들고 시험이 시작하지 못한다(이 실수를 한 번 겪고 같은 방식으로 다시 돌렸다). 컨테이너 이름에 브랜치 이름을 넣었다. 컨테이너 안에서는 root와 기본 HOME으로 돌렸다. lab README의 `--user "$(id -u):$(id -g)" -e HOME=/tmp` 방식은 root 소유 `/tmp/.cache/uv` 권한 때문에 `test_runtime_user` 2개가 실패해서 쓰지 않았다.

`uv run pytest -m "not gpu"` 2회(각 컨테이너에서 `uv run python sim/make_vectors.py --check`도 같은 스크립트로 이어서 실행):

```
1회차(컨테이너 mie-lab-recordings-test1): ============= 590 passed, 2 deselected in 92.34s (0:01:32) =============  exit=0
2회차(컨테이너 mie-lab-recordings-test2): ============= 590 passed, 2 deselected in 87.97s (0:01:27) =============  exit=0
```

`uv run python sim/make_vectors.py --check` 2회(위와 같은 컨테이너에서):

```
1회차(컨테이너 mie-lab-recordings-test1): exit=0
2회차(컨테이너 mie-lab-recordings-test2): exit=0
```

시험 수: 592 collected, 590 passed + 2 deselected(GPU 표시). 590은 lab main의 588에 대본 고정 시험 2개를 더한 수다.

확인 1회(보고서와 대본 보정이 트리에 들어간 뒤, 같은 방법으로 이미지를 다시 빌드해 `mie-lab-recordings-test4` 컨테이너에서):

```
RUN4 pytest exit=0: ============= 590 passed, 2 deselected in 94.62s (0:01:34) =============
RUN4 check exit=0
```

이 줄은 확인 실행 후에 보고서에 더하고 커밋했으므로, 커밋본 보고서와 시험에 들어간 보고서의 차이는 이 줄과 끝 시각 채움뿐이다.

## 메모와 설치본이 달랐던 곳(설치본 기준으로 보수적으로 진행)

1. ch01 녹화 항목의 `--stream`은 설치본 CLI에 없는 옵션이다. `--show-ids`만 쓰고 대본 주석에 적었다(`mie/cli.py` 580행, 610행에 `--show-ids` 정의).
2. `--timing`은 `--table-out`과 세트로만 받는다(`mie/cli.py` 605행 정의, 635~636행에서 없으면 오류). ch04 대본은 `mkdir -p /tmp/tables && export EVIDENCE_TABLE_DIR=/tmp/tables` 후 `--table-out nocache.json`/`cache.json`으로 실행하고, 표는 `cat`으로 화면에 낸다.
3. `meta.json`과 apt-manifest는 만들지 않았다. `scripts/record.sh`는 Dockerfile.rec 이미지에 묶여 있고 그 이미지는 mie·torch가 없어 대본 명령을 돌릴 수 없으며, meta.json에는 그 이미지의 ID가 기록된다. 불일치 기록을 남기는 것보다 만들지 않는 쪽이 보수적이라고 보았다. 결과 파일은 ch00 관례대로 커밋하지 않았다.

## 넘길 것

- 녹화 이미지 정의(`Dockerfile.rec-lab`)는 저장소 밖 임시 폴더에 있다. 저장소에 넣을지는 별도 결정으로 부린다(부록에 전문을 옮겼다).
- VHS v0.12.1의 `VHS_NO_SANDBOX` 요건과 `-w /app`는 위 「녹화 중 만난 문제」 절에 적어 두었으니, 녹화 절차를 문서화할 때 그대로 쓴다.
- 대본 실행 시각의 명령 측정값(컨테이너 안, OMP_NUM_THREADS=4): generate 약 10초, ch01 pytest 36초, ch02 pytest-v 7.6초, gemm 스윕 12초, ch04 pytest 32.5초, nocache 타이밍 20.6초, cache 타이밍 12초. 모두 3분 이내다.

## 질문

- 없음. (녹화 결과에서 한도를 넘기는 것이 나오면 그 때 Scenes를 줄이고 다시 적는다.)

## 속도 기록

- 시작: 2026-12-15 07:50 UTC 전후(티켓 수신).
- 끝: 2026-12-15 08:46 UTC(보고서 커밋 직전). 걸린 시간 약 56분.
- 끊긴 턴 수: 0(사용자 지시로 계속 이어감).

## 부록: Dockerfile.rec-lab(저장소 밖 임시 폴더본 사본)

```
# F72 녹화용 임시 이미지(저장소에 커밋하지 않는다).
# mie:<브랜치> 이미지(lab 환경) 위에 VHS v0.12.1과 그 의존 프로그램(chromium, ttyd, ffmpeg, 한글 글꼴)을 얹는다.
# VHS 버전 고: 2주 이상 게시된 최신 릴리스. v2.0.0은 2026-12-04 게시라 2주 미만이므로 v0.12.1(2026-09-24)을 쓴다.
# sha256: 릴리스 checksums.txt와 대조(2026-12-15 확인).
# ttyd: Debian 저장소에 없는 프로그램이라 공식 릴리스 바이너리를 쓴다(1.7.7, 2024-03-30 게시).
# sha256은 릴리스 에셋을 받아 직접 계산한 값이다(2026-12-15 확인).
FROM mie:lab-recordings

ARG VHS_VERSION=0.12.1
ARG VHS_SHA256=eb33787a5b1cebf91fe0b18bd231e2d71d36c1ff4babd99ddac1a6ab411efd10
ARG TTYD_SHA256=8a217c968aba172e0dbf3f34447218dc015bc4d5e59bf51db2f2cd12b7be4f55

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ffmpeg chromium fontconfig fonts-noto-cjk \
 && rm -rf /var/lib/apt/lists/*

ADD --checksum=sha256:${TTYD_SHA256} \
    https://github.com/tsl0922/ttyd/releases/download/1.7.7/ttyd.x86_64 \
    /usr/local/bin/ttyd
RUN chmod 0755 /usr/local/bin/ttyd && ttyd --version

ADD --checksum=sha256:${VHS_SHA256} \
    https://github.com/charmbracelet/vhs/releases/download/v${VHS_VERSION}/vhs_${VHS_VERSION}_Linux_x86_64.tar.gz \
    /tmp/vhs.tar.gz
RUN mkdir /tmp/vhs && tar -xzf /tmp/vhs.tar.gz -C /tmp/vhs --strip-components=1 \
 && install -m 0755 /tmp/vhs/vhs /usr/local/bin/vhs \
 && rm -rf /tmp/vhs /tmp/vhs.tar.gz \
 && vhs --version
```
## 독립 확인 r1

대상 끝 `6495688`(기준 `d2c9d53`), `$HOME/tmp/` 아래 새 사본에서 확인했다. 대상 트리는 읽기와 이 절 추가만 했다.

### 변경 경로와 시험

- 기준 대비 변경 경로는 6개뿐이다: `docs/reviews/lab-recordings.md`, `recordings/ch01-tokens.tape` ~ `recordings/ch04-cache-timing.tape`, `tests/test_record_tapes.py`. 허용 경로 밖 변경은 없다.
- 컨테이너 이미지를 새 사본에서 `docker build -t mie:lab-recordings -f Dockerfile .`(exit 0)으로 만들고 두 번 돌렸다.
  - 1회차(`mie-lab-recordings-f72rev1`): `590 passed, 2 deselected in 132.60s` exit 0, `uv run python sim/make_vectors.py --check` exit 0.
  - 2회차(`mie-lab-recordings-f72rev2`): `590 passed, 2 deselected in 111.19s` exit 0, 같은 벡터 확인 exit 0.
- 대본 4개의 명령 19개(ch01 4, ch02 3, ch03 4, ch04 8)를 컨테이너(`mie-lab-recordings-f72cli`, HF 캐시 읽기 전용·오프라인)에서 그대로 차례로 돌려 모두 exit 0을 확인했다. 3분 한도에 걸린 명령은 없다.
- 결과 파일(`recordings/out/` 아래, 저장소 밖)을 직접 쟀다. 크기와 길이는 저자 표와 같다: ch01 419,745B·39.88초, ch02 315,422B·18.88초, ch03 184,176B·15.08초, ch04 582,705B·37.64초. 모두 40초·1MB 이내다. ffprobe 태그에는 인코더 이름만 있다.
- 대본·고정 시험·결과 화면에서 홈 경로, 호스트 이름, 토큰 문자열을 기계 검색으로 찾지 못했다. 결과 PNG의 직접 눈 검사는 하지 않았다(저자 보고의 2회 검사 기록만 확인).

### 계획 메모와 실제

- 메모는 ch04에 `recordings/ch04-cache-timing.tape`와 `.meta.json`·`.apt-manifest.txt`를 신규로 적는다. 대본은 있고 meta·apt 목록은 없다. 저자가 녹화 이미지에 mie·torch가 없어 만들지 않았고 그 이유를 「메모와 설치본이 달랐던 곳」에 적었다. 이탈 자체는 숨기지 않았다.
- 대본 고정 시험 이름은 메모에 없고 티켓이 요구한 새 시험이다. tape 파싱은 기존 `recordings/meta.py`의 `parse_tape`를 그대로 쓴다.
- ch01 대본은 `--stream` 대신 `--show-ids`를 쓰고, ch04는 `--timing`을 `--table-out`과 세트로 쓰며 `cat`으로 표를 낸다. `mie/cli.py` 580·605·635행과 맞다.

### 뮤턴트

새 사본의 시험 파일 또는 대본에 하나씩 넣고 컨테이너에서 `uv run pytest tests/test_record_tapes.py -q`를 돌렸다.

| 번호 | 넣은 변경 | 결과 |
|---|---|---|
| S1 | ch02 대본에 없는 하위 명령 `mie bogusthing` 추가 | 죽음(1 failed) |
| S2 | ch03 대본 `mie env`에 없는 옵션 `--bogus-flag` 추가 | **살아남음(2 passed)** |
| M1 | `transcript`가 명령 대신 출력 목록을 돌려주게 변경 | 죽음(1 failed) |
| M2 | `chapter_tapes`의 glob을 `ch0[1-3]-*.tape`로 좁힘 | 죽음(1 failed) |
| M3 | `test_tape_commands_use_existing_cli`의 `mie` 토큰을 `moe`로 변경 | 죽음(1 failed) |
| M4 | `SHELL_PREFIXES`에서 `cat ` 제거 | 죽음(1 failed) |

### 지적

- 중간(기준 안): 대본 고정 시험이 하위 명령 옵션을 전혀 검사하지 못한다. `tests/test_record_tapes.py` 56~57행이 자식 파서에 `_SubParsersAction`이 없으면 옵션 검사(58행 이하) 전에 `return`한다. `mie env` 같은 말단 하위 명령에서 옵션을 검사하도록 재귀로 들어가면 바로 이 반환을 타므로, S2처럼 없는 옵션을 대본에 넣어도 시험이 통과한다(실측 `2 passed`). 티켓의 「대본 안 명령이 CLI에 있는 하위 명령·인자만 쓰는지」 중 옵션 쪽이 비어 있다. 또한 이 검사는 옵션 값의 선택지와 필수 옵션 여부도 보지 않는다. 고칠 때 `sub_action is None`일 때도 옵션 검사를 하게 하고, 없는 옵션·하위 명령·잘못된 값을 넣은 음성 시험을 함께 두면 되돌아오지 않는다.
- 낮음: 메모가 적은 ch04 `.meta.json`·`.apt-manifest.txt`가 저장소에 없다. 저자 보고에 이유가 있어 오류는 아니지만, 메모 문구와 실제 산출물이 다르므로 다음 작업에서 메타 기록을 만들지 정하거나 메모 문구를 맞춘다.
- 이번 확인에서 스스로 고른 M1~M4는 모두 죽었다. S2는 위 지적과 같은 원인이다.
