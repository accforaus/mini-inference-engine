# mini-inference-engine

kclee.dev Series 01 (LLM Inference Engineering) lab 저장소. 챕터마다 태그 `ch01`~`ch12`를 건다.

## 녹화

터미널 장면은 VHS(`.tape` 스크립트)로 컨테이너 안에서 녹화한다(ADR-0011). 호스트에는 vhs나 ffmpeg를 설치하지 않는다.

```bash
scripts/record.sh recordings/ch00-hello.tape
```

이 명령은 `Dockerfile.rec`로 녹화 이미지를 빌드하고, 컨테이너 안에서 `vhs`를 실행한 뒤 `recordings/<장면>.meta.json`을 만든다. 영상 하나라도 3MB(3,000,000바이트)를 넘으면 exit 1로 끝난다. 시험은 `docker run --rm -v "$PWD:/work" mie-rec:local python3 -m pytest recordings`로 돌린다(`scripts/record.sh`를 한 번 실행하면 이미지가 만들어진다).

규칙:

- 영상 하나는 3MB 이하다. 넘으면 장면을 나눈다.
- 프롬프트는 녹화 전용 값(`lab$`)으로 바꾸고, 호스트명은 `lab`, 작업 디렉터리는 `/work`다. 회사 이름, 사내 호스트명, 개인 경로가 화면에 나오면 안 된다. 포스터 PNG를 열어 확인한다.
- 사이트에는 WebM/MP4와 포스터 PNG를 쓴다. GIF는 이 README용으로만 만든다.
- 녹화 화면의 수치는 증거가 아니다. 본문 수치는 증거 레코드(`<Measured>`)로만 쓴다.

산출물:

| 경로 | 내용 | git |
|---|---|---|
| `recordings/<장면>.tape` | 녹화 스크립트 | 커밋 |
| `recordings/<장면>.meta.json` | lab ref, 이미지 digest, 녹화 시각, 스크립트, 산출물 크기·sha256, 실행 명령 | 커밋 |
| `recordings/out/<장면>.webm`, `.mp4`, `.png` | 영상과 포스터 | 무시(`recordings/out/`) |

`image_digest`는 로컬에서 빌드한 이미지의 ID(config digest)다. 레지스트리에 올리지 않았으므로 레지스트리 digest가 아니다. `lab_ref.dirty`가 `true`이면 작업 트리에 커밋되지 않은 변경이 있는 상태에서 녹화했다는 뜻이다.
