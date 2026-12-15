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

## 수정 1(F72-fix1)

브랜치 lab-recordings(시작 `d5057e1`). 독립 확인 r1의 중간 지적(대본 고정 시험이 말단 하위 명령의 옵션을 검사하지 못함)과 낮음 지적(ch01~ch04 메타 기록 없음)을 고치고 저자 확인까지 했다. 판정은 PL이 맡는다. 저자: 메인 에이전트.

커밋(새 커밋만, 경로 지정 `git add`만 사용):

- `ec21a6b` RED: 말단 하위 명령 옵션 검사 회귀 시험 추가(수정 전 실패 확인)
- `fc62f0f` GREEN: `_validate_mie`의 조기 return을 없애 말단 하위 명령도 옵션을 검사(S2 뮤턴트 죽음 확인)
- `1c7bf76` rec: ch01~ch04 `.meta.json`·`.apt-manifest.txt` 추가
- `4786564` 회귀 시험 설명의 문서 참조 표현을 공개 문서 검사에 맞게 순화(첫 컨테이너 시험 실패 원인, 아래 「시험 출력」)
- (이 보고서 커밋)

### 중간: 말단 하위 명령 옵션 검사

- 원인: `tests/test_record_tapes.py` 56~57행이 자식 파서에 `_SubParsersAction`이 없으면 옵션 검사 전에 조기 return 했다. `mie env` 같은 말단 하위 명령에서 재귀로 들어가면 바로 이 반환을 타서 없는 옵션이 통과했다(독립 확인 r1 뮤턴트 S2 실측 생존).
- 고침: 조기 return을 없애고 하위 명령 분기 조건을 `sub_action is not None and tok in sub_action.choices`로 바꿨다. 말단(하위 하위 명령이 없는) 파서에서도 옵션 검사가 돈다. `mie/` 코드와 대본 내용은 바꾸지 않았다.
- RED 기록(수정 전, 기존 `mie:lab-recordings` 이미지에 파일 하나만 마운트):
  - S2 뮤턴트(ch03 대본 `mie env`에 `--bogus-flag` 추가), 컨테이너 `mie-lab-recordings-f72fix1-red-s2`: `2 passed in 0.18s`, exit 0(생존, r1과 같음).
  - 새 회귀 시험, 컨테이너 `mie-lab-recordings-f72fix1-red-unit`: `1 failed, 2 passed in 0.25s`, exit 1.
- GREEN 기록(수정 후):
  - 깨끗한 트리: `3 passed in 0.21s`, exit 0(컨테이너 `mie-lab-recordings-f72fix1-green2`, 당시는 고친 시험 파일을 옛 이미지에 마운트해 돌렸다).
  - 뮤턴트 표(고친 트리에서 이미지를 다시 빌드해 `mie:lab-recordings`로 태그하고, 파일 하나를 마운트해 `uv run pytest tests/test_record_tapes.py -q`로 각각 돌렸다. 컨테이너 이름 `mie-lab-recordings-f72fix1-<번호>`):

| 번호 | 넣은 변경 | 결과 |
|---|---|---|
| S1 | ch02 대본에 없는 하위 명령 `mie bogusthing` 추가 | 죽음(1 failed, 2 passed, exit 1) |
| S2 | ch03 대본 `mie env`에 없는 옵션 `--bogus-flag` 추가 | 죽음(1 failed, 2 passed, exit 1) |
| M1 | `transcript`가 명령 대신 출력 목록을 돌려주게 변경 | 죽음(1 failed, 2 passed, exit 1) |
| M2 | `chapter_tapes`의 glob을 `ch0[1-3]-*.tape`로 좁힘 | 죽음(1 failed, 2 passed, exit 1) |
| M3 | 시험의 `mie` 토큰을 `moe`로 변경 | 죽음(1 failed, 2 passed, exit 1) |
| M4 | `SHELL_PREFIXES`에서 `cat ` 제거 | 죽음(1 failed, 2 passed, exit 1) |

- 스스로 고친 실수 기록: 뮤턴트 첫 실행에서 `-v "$src:$dst:ro"`를 썼는데 셸(zsh)이 `$dst:ro`의 `:r`을 zsh의 접미사 제거 표기로 해석해 대상 경로의 끝을 잘라 내면, 마운트가 엉뚱한 경로로 잡혀 뮤턴트 6개가 모두 살아 있는 것처럼 보였다. `md5sum`으로 마운트 전후 파일을 대조해 원인을 확정하고 `-v "${src}:${dst}:ro"`로 고친 뒤 위 표대로 다시 돌려 전부 죽는 것을 확인했다.

### 낮음: ch01~ch04 메타 기록

- ch00에 `.meta.json`과 `.apt-manifest.txt`가 있으므로 티켓대로 ch01~ch04도 같은 방식으로 만들었다(파일 8개, 커밋 `1c7bf76`는 이 8개 파일만 바꾼다).
- 방식: `scripts/record.sh`의 절차를 따라 실제 녹화에 쓴 이미지 `mie-rec-lab:lab-recordings`(ID `sha256:787e1d647ca5…`) 안에서 돌렸다.
  - `python3 -I recordings/meta.py check <tape>`: 대본 4개 모두 exit 0.
  - apt-manifest: 녹화 이미지 안에서 `dpkg-query -W`(368행).
  - `python3 -I recordings/meta.py make <tape>`: `LAB_SHA=fc62f0f31259b59438b76d39a7d89110a6142ad5`(메타 커밋의 부모 커밋), `LAB_DIRTY=0`, `IMAGE_ID=sha256:787e1d647ca5083821795393c981b8fe0b4f282088584982ea5691efc1f1f97d`.
- `python3 -I recordings/check_meta_commit.py` exit 0(끝 커밋 `4786564` 뒤에도 다시 확인).
- 원래 녹화와의 차이(있는 그대로 적는다):
  - `recorded_at`은 생성 시각(2026-12-15T09:06:50Z)이다. 원래 녹화 시각(08:35~08:43 UTC, 위 「녹화」 절 표)이 아니다. meta.py의 명령 줄은 시각 덮어쓰기를 받지 않아 생성 파일을 손으로 고치지 않았다.
  - apt-manifest는 녹화에 쓴 것과 같은 이미지(원래 녹화 이후 손대지 않은 이미지)에서 사후에 받았다. 원래 녹화 순간의 목록이 아니라 이미지 내용의 목록이다.
  - 원래 저자가 메타를 만들지 않은 이유(녹화 전용 경로 이미지에 mie·torch가 없음)는 실제 녹화에 쓴 `mie-rec-lab` 이미지에서 생성하므로 풀어졌다. `image_id`도 그 이미지의 ID라 이미지 불일치가 없다.
  - 메모는 ch04에만 메타 기록을 적었으나, 티켓 문구(ch01~ch04도 같은 방식으로)대로 ch01~ch04 전부에 만들었다.

### 시험 출력

- 첫 컨테이너 시험(트리 `1c7bf76`, 그때 빌드한 이미지): `1 failed, 590 passed, 2 deselected in 207.39s` exit 1, `1 failed, 590 passed, 2 deselected in 97.03s` exit 1, 벡터 확인 2회 모두 exit 0. 실패 1건은 `test_public_docs`로, 회귀 시험 설명에 r1 확인 문구를 「리뷰」 낱말과 함께 적어 비공개 문서 참조 검사 정규식에 걸린 것이다. `4786564`에서 문구를 순화해 고쳤다.
- 공식 시험(트리 `4786564`에서 `docker build -t mie:lab-recordings -f Dockerfile .` exit 0, 컨테이너 이름에 브랜치 이름을 넣음):
  - 1회차(컨테이너 `mie-lab-recordings-f72fix1-final1`): `591 passed, 2 deselected in 90.46s` exit 0.
  - 2회차(컨테이너 `mie-lab-recordings-f72fix1-final2`): `591 passed, 2 deselected in 106.17s` exit 0.
  - `uv run python sim/make_vectors.py --check`: 1회차(컨테이너 `mie-lab-recordings-f72fix1-finalvec1`) exit 0, 2회차(컨테이너 `mie-lab-recordings-f72fix1-finalvec2`) exit 0.
- 시험 수: 593 collected, 591 passed + 2 deselected(GPU 표시). 591은 F72 본문의 590에 회귀 시험 1개를 더한 수다.
- 시험은 이미지 안 `/app` 트리에서 돌렸다(호스트 저장소를 마운트하지 않음). 뮤턴트 표만 파일 하나를 읽기 전용으로 마운트했다.

### 넘길 것

- 옵션 값의 선택지(`--dtype` 등)와 필수 옵션 검사는 하지 않았다. 독립 확인 r1이 언급했지만 이 티켓 범위(조기 return 수정) 밖이다.
- 녹화 이미지 정의 파일(`Dockerfile.rec-lab`)은 여전히 저장소 밖 임시 폴더에 있다(F72에서 넘김). ch01~ch04 메타 기록을 그 이미지로 만들었으니 다음 작업에서 커밋할 것을 권한다.
- ch01~ch04 메타의 `recorded_at`을 원래 녹화 시각으로 맞추려면 재녹화나 meta.py의 시각 인수 추가가 필요하다. 이번에는 생성 시각으로 두고 위 절에 적었다.

### 질문

- 하트비트 파일 이름을 지시서(`F72-ready-fix1.md`)와 작업 지시 메시지(`F72-fix1-ready.md`)가 다르게 적었어서 두 경로에 같은 내용으로 썼다.

### 속도 기록

- 시작: 2026-12-15 08:55 UTC 전후(티켓 수신, 정확 시각은 기록하지 않았다).
- 끝: 2026-12-15 09:2x UTC(보고서 커밋 직전). 걸린 시간 약 30분.
- 끊긴 턴 수: 0(사용자 지시로 계속 이어감).

## 독립 확인 r2

대상 끝 `3d068e1`(기준 `d2c9d53`), `$HOME/tmp/` 아래 새 사본에서 확인했다. 대상 트리는 읽기와 이 절 추가만 했다.

### 변경 경로와 시험

- 기준 대비 변경 경로는 14개다: `docs/reviews/lab-recordings.md`, `recordings/ch01-tokens.tape` ~ `recordings/ch04-cache-timing.tape`, `recordings/ch01-tokens.meta.json` ~ `recordings/ch04-cache-timing.meta.json`, 같은 이름의 `.apt-manifest.txt` 4개, `tests/test_record_tapes.py`. 허용 경로 밖 변경은 없다.
- 새 사본에서 `docker build` exit 0으로 이미지를 만들고 두 번 돌렸다.
  - 1회차(컨테이너 `mie-lab-recordings-F72-check2-t1`): `591 passed, 2 deselected in 79.62s` exit 0, `uv run python sim/make_vectors.py --check` exit 0.
  - 2회차(컨테이너 `mie-lab-recordings-F72-check2-t2`): `591 passed, 2 deselected in 83.34s` exit 0, 같은 벡터 확인 exit 0.
- `python3 -I recordings/check_meta_commit.py` exit 0. ch01~ch04 `.meta.json` 4개의 `lab_ref.sha`는 `fc62f0f`(메타 커밋 `1c7bf76`의 부모), `dirty`는 false이고, 산출물 크기·sha256은 `recordings/out/`의 실제 파일과 같으며 `apt_manifest_sha256`은 짝 목록 파일의 sha256과 같다. 메타 커밋 `1c7bf76`은 `.meta.json`·`.apt-manifest.txt` 8개만 바꾼다.
- 메모의 ch04 녹화 항목(`recordings/ch04-cache-timing.tape`, `.meta.json`, `.apt-manifest.txt`)이 모두 저장소에 있다. 대본 명령은 설치본 CLI와 맞다(`--stream` 대신 `--show-ids`, `--timing`은 `--table-out`과 세트). 고정 시험 이름은 메모에 없고 티켓이 요구한 새 시험이며, `transcript`는 `recordings/meta.py`의 `parse_tape`를 그대로 쓴다.

### 앞선 확인 지적 해소

- 중간(해소): `_validate_mie`의 조기 return이 없어졌고(하위 명령 분기 `sub_action is not None and tok in sub_action.choices`), 말단 하위 명령에서도 옵션을 검사한다. 말단 옵션 회귀 시험 `test_validate_mie_checks_leaf_subcommand_options`가 추가됐고, 아래 S2 뮤턴트가 죽는다.
- 낮음(해소): ch00 관례대로 ch01~ch04에 `.meta.json`과 `.apt-manifest.txt`가 추가됐다(위 대조 결과). `recorded_at`이 생성 시각이고 apt 목록을 사후에 받았다는 차이는 보고서에 적혀 있다.
- 이번 확인에서 스스로 고른 M5~M7도 모두 죽었다.

### 뮤턴트

새 사본의 시험 파일 또는 대본에 하나씩 넣고 컨테이너에서 `uv run pytest tests/test_record_tapes.py -q`를 돌렸다. 마운트 직후 컨테이너 안 `md5sum`으로 바뀐 파일이 들어간 것을 확인했다.

| 번호 | 넣은 변경 | 결과 |
|---|---|---|
| S1 | ch02 대본에 없는 하위 명령 `mie bogusthing` 추가 | 죽음(1 failed, 2 passed, exit 1) |
| S2 | ch03 대본 `mie env`에 없는 옵션 `--bogus-flag` 추가 | 죽음(1 failed, 2 passed, exit 1) |
| M1 | `transcript`가 명령 대신 출력 목록을 돌려주게 변경 | 죽음(1 failed, 2 passed, exit 1) |
| M2 | `chapter_tapes`의 glob을 `ch0[1-3]-*.tape`로 좁힘 | 죽음(1 failed, 2 passed, exit 1) |
| M3 | `test_tape_commands_use_existing_cli`의 `mie` 토큰을 `moe`로 변경 | 죽음(1 failed, 2 passed, exit 1) |
| M4 | `SHELL_PREFIXES`에서 `cat ` 제거 | 죽음(1 failed, 2 passed, exit 1) |
| M5 | `_validate_mie`에 `sub_action is None`일 때 조기 return을 다시 넣어 고치기 전 동작으로 복귀 | 죽음(1 failed, 2 passed, exit 1) |
| M6 | `_validate_mie`의 하위 명령 재귀 분기를 `elif False:`로 막음 | 죽음(2 failed, 1 passed, exit 1) |
| M7 | `_validate_mie`의 없는 옵션 오류 조건을 `if False:`로 막음 | 죽음(1 failed, 2 passed, exit 1) |

### 지적

- 없음. 중간·낮음 지적 0건이다. 옵션 값 선택지와 필수 옵션 검사는 이번 범위 밖이며 앞선 보고서의 「넘길 것」에 남아 있다.
