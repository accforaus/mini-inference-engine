# mini-inference-engine

kclee.dev Series 01 (LLM Inference Engineering)의 lab 저장소입니다. 글에 나오는 코드와 실험은 이 저장소의 챕터 태그에서 인용하고 실행합니다.

- 기준 구현은 NumPy, 엔진은 PyTorch(ch01부터 추가)로 만듭니다.
- `sim/`은 사이트 브라우저 시뮬레이터의 Python 기준 구현이고, `vectors/`는 사이트와 대조하는 시험 벡터입니다.
- 모든 명령은 컨테이너 안에서 실행합니다.

## 챕터 태그

| 태그 | 장 | 실습 명령 |
|---|---|---|
| (아직 없음) | | |

## 재현

```bash
docker build -t mie:stage0 -f Dockerfile .
mkdir -p "$HOME/.cache/huggingface" bench/traces
```

`bench/traces`는 트레이스를 쓰는 장(ch08~)의 명령에서만 `-v "$PWD/bench/traces:/app/bench/traces"`로 마운트합니다. 아래 명령은 마운트하지 않습니다. 폴더를 미리 만들어 두는 것은 마운트할 때 Docker가 root 소유 폴더를 만들지 않게 하려는 것입니다. 실행은 호스트 사용자의 uid로 합니다. 이미지 안의 HOME은 쓸 수 있는 `/tmp`로 두고, Hugging Face 캐시는 호스트 디렉터리를 `/hf`에 마운트해 재사용합니다.

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf \
  -v "$HOME/.cache/huggingface:/hf" mie:stage0 \
  uv run pytest -m "not gpu"

docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf \
  -v "$HOME/.cache/huggingface:/hf" mie:stage0 \
  uv run python sim/make_vectors.py --check

docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf \
  -v "$HOME/.cache/huggingface:/hf" mie:stage0 \
  uv run mie env

docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf \
  -v "$HOME/.cache/huggingface:/hf" mie:stage0 \
  uv run mie kv-bytes --layers 30 --kv-heads 3 --head-dim 64 --seq 2048 --batch 1 --dtype bf16
```

버전은 `uv.lock`, `Dockerfile`의 이미지 digest, `models.toml`의 Hugging Face revision으로 고정합니다. apt 패키지는 버전을 고정하지 않고, 빌드 때 남긴 설치 목록(`/etc/mie/apt-manifest.txt`)의 sha256을 `mie env`의 `apt_manifest_sha256`으로 기록합니다.

apt 버전 고정 여부는 시험(`tests/_dockerfile.py`)이 Dockerfile을 정적으로 읽어 확인합니다. 정적 검사로 막지 못하는 형태는 `eval`로 감싼 명령, `ONBUILD RUN`, `xargs`로 인자를 받는 설치, 셸 함수로 감싼 설치, 그리고 `env -S`, `stdbuf`, `ionice`, `nohup` 같은 범위 밖 래퍼, `apt-get ${I:-install} -y git=1`처럼 하위 명령을 변수로 숨긴 설치입니다. 반대로 `./` 없이 쓴 로컬 패키지 경로(`pkgs/x.deb`)는 고정으로 잘못 잡힙니다. heredoc 데이터 본문에 `Don't apt-get install here` 같은 문장이 있으면 따옴표가 닫히지 않은 apt 줄로 보고 잘못 잡습니다. 이런 형태로 apt를 설치하지 않습니다.

저장소를 컨테이너에 마운트해 git이나 증거 수집(`evidence run`)을 쓸 때는 둘 중 하나로 실행합니다. 이미지의 git은 소유자 검사(`safe.directory`)를 `/app`과 `/workspace`에만 열어 두었기 때문에, root로 다른 경로에 마운트하면 git이 거부합니다.

```bash
# 1) 호스트 uid로 실행 (마운트 경로는 자유)
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/lab" -w /lab mie:stage0 git status
# 2) root로 실행할 때는 /workspace에 읽기 전용으로 마운트(호스트에 root 소유 파일을 남기지 않는다)
docker run --rm -v "$PWD:/workspace:ro" -w /workspace mie:stage0 git status
```

## 태그 규칙

| 규칙 | 내용 |
|---|---|
| 태그 시점 | lab CI를 통과한 커밋에만 annotated tag `chNN`을 건다. 그 챕터의 시험, 실험 진입점, 실습 명령이 그 커밋에서 돈다 |
| 태그 이후 수정 | 태그는 옮기지 않는다. 고친 커밋에 `ch05.1`처럼 새 태그를 건다 |
| 순서 | `chNN` 태그는 번호 순서대로 선형 이력 위에 건다. 글을 쓰는 순서와는 관계없다 |
| 증거와의 연결 | 글에 쓰는 측정값은 그 글이 인용한 태그의 커밋에서 낸다 |

## 시험

- `@pytest.mark.gpu`가 붙은 시험은 기본 선택(`-m "not gpu"`)에서 빠집니다. 이 시험을 돌릴 GPU 이미지(`Dockerfile.gpu`)는 아직 없고 ch04 이후 추가 예정입니다.

## 녹화

터미널 장면은 VHS(`.tape` 스크립트)로 컨테이너 안에서 녹화한다. 호스트에는 vhs나 ffmpeg를 설치하지 않는다.

```bash
scripts/record.sh recordings/ch00-hello.tape   # 호출 위치 기준 경로, 저장소의 recordings/ 안 .tape 만 받는다
```

이 명령은 `Dockerfile.rec`로 녹화 이미지를 빌드하고(실행마다 고유 태그 `mie-rec:<sha12>-<pid>`와 컨테이너 이름 `mie-rec-run-<sha12>-<pid>`를 쓰고, 끝나거나 SIGTERM을 받으면 그 이름의 컨테이너와 태그만 삭제), 네트워크 없는 컨테이너 안에서 `vhs`를 실행한다. 이어서 영상 크기를 검사하고, 통과하면 `recordings/<장면>.meta.json`을 만든다. 영상 하나라도 3MB(3,000,000바이트)를 넘으면 meta.json과 apt-manifest.txt를 쓰지 않고 exit 1로 끝난다.

시험과 검사:

```bash
scripts/build-rec-image.sh mie-rec:dev
docker run --rm -v "$PWD:/work" mie-rec:dev python3 -m pytest -o cache_dir=/tmp/pytest-cache recordings   # 컨테이너 안 시험
scripts/verify-image-id.sh                  # 같은 Dockerfile 을 두 번 빌드해 image_id 가 같은지(호스트의 docker 필요)
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/workspace:ro" -w /workspace \
  mie:stage0 python3 -I recordings/check_meta_commit.py   # 커밋된 meta.json 의 불변식(아래)
```

규칙:

- 영상 하나는 3MB 이하다. 넘으면 장면을 나눈다.
- 프롬프트는 녹화 전용 값(`lab$`)으로 바꾸고, 호스트명은 `lab`, 작업 디렉터리는 `/work`다. 회사 이름, 사내 호스트명, 개인 경로가 화면에 나오면 안 된다. 포스터 PNG를 열어 확인한다.
- 사이트에는 WebM/MP4와 포스터 PNG를 쓴다. GIF는 만들지 않는다.
- 녹화 화면의 수치는 증거가 아니다. 본문 수치는 증거 레코드(`<Measured>`)로만 쓴다.
- `transcript`에는 실행한 명령만 담긴다. 핵심 출력은 사이트의 대본 쪽에서 채운다.

산출물:

| 경로 | 내용 | git |
|---|---|---|
| `recordings/<장면>.tape` | 녹화 스크립트 | 커밋 |
| `recordings/<장면>.meta.json` | lab_ref, image_id, apt_manifest_sha256, 녹화 시각, 스크립트, 산출물 크기·sha256, 실행 명령 | 커밋 |
| `recordings/out/<장면>.webm`, `.mp4`, `.png` | 영상과 포스터 | 무시(`recordings/out/`) |
| `recordings/<장면>.apt-manifest.txt` | 이미지 안 `dpkg-query -W` 전체 목록(약 10KB) | 커밋 |

### meta.json의 의미

- `image_id`: 로컬에서 빌드한 이미지의 `docker image inspect --format '{{.Id}}'` 값이다. 이 docker는 containerd 이미지 저장소를 쓰며, 이 저장소에서 `.Id`는 **이미지 config의 digest가 아니라 이미지 manifest의 digest**다(`.Descriptor.digest`와 같고 mediaType은 manifest.v2+json, config digest는 `.Descriptor.annotations."config.digest"`에 따로 있다. 2026-12-14 실측). 레지스트리에 올린 digest도 아니다. 같은 Dockerfile과 같은 빌드 캐시라면 같은 값이 나오도록 `--provenance=false`로 빌드한다. 캐시가 없는 장비에서 다시 빌드하면 값이 달라질 수 있고, 다른 이미지 저장소를 쓰는 docker에서는 `.Id`의 의미가 다를 수 있다.
- `apt_manifest_sha256`: apt 패키지 버전은 고정하지 않고 기록한다. 빌드 시점의 `dpkg-query -W` 목록의 sha256이고, 전체 목록은 `recordings/<장면>.apt-manifest.txt`에 있다(meta.json과 함께 커밋한다). 베이스 이미지와 VHS 바이너리는 digest와 sha256으로 고정한다.
- `lab_ref.sha`는 녹화한 코드 커밋이다. `lab_ref.dirty`는 녹화할 때 `recordings/out/`, `recordings/*.meta.json`, `recordings/*.apt-manifest.txt` 밖에 커밋되지 않은 변경이 있었는지 나타낸다.

### 커밋 불변식

meta.json은 자기 커밋의 SHA를 담을 수 없다. 그래서 다음 순서를 지킨다.

1. 코드 커밋 X를 만든다. 장 태그(`chNN`)는 이 커밋 X에 건다.
2. X에서 `scripts/record.sh`를 돌린다(`lab_ref.sha` = X, `lab_ref.tag` = X에 걸린 태그).
3. meta.json과 apt-manifest.txt만 바꾼 커밋 X+1을 올린다.

즉 meta.json의 `lab_ref.sha`는 녹화한 코드 커밋이고, meta.json을 담은 커밋은 그 바로 다음 커밋이며, 그 커밋의 변경은 `recordings/*.meta.json`(과 짝인 `recordings/*.apt-manifest.txt`)뿐이다. meta.json은 merge가 아닌 커밋으로만 바꾼다. merge 커밋은 meta.json을 부모 중 하나의 것 그대로 가져올 수만 있고(없는 상태 포함), 충돌을 손으로 해소해 새 내용을 만들면 위반이다. 충돌하면 한쪽 부모의 meta.json을 택한 뒤 다시 녹화해서 새 커밋으로 올린다. `recordings/check_meta_commit.py`가 모든 ref의 모든 커밋을 검사한다(비머지 커밋: 부모 = `lab_ref.sha`, 변경 파일은 meta.json과 apt-manifest.txt뿐, meta를 지우는 커밋도 같다, `dirty`는 false, 짝인 apt-manifest.txt의 sha256 = meta의 `apt_manifest_sha256`. 머지 커밋: meta.json과 apt-manifest.txt가 부모 중 하나의 것 그대로여야 하고, 첫 부모와 달라진 쌍에는 해시 대조를 적용한다. 짝 meta.json이 없는 apt-manifest.txt는 모든 커밋에서 위반이다). apt-manifest를 커밋하기 전의 첫 두 녹화 커밋(`49d72e6`, `7a33a2d`)만 해시 대조에서 면제하며, 목록은 `check_meta_commit.py`의 `LEGACY`에 있다. 이력을 rebase하거나 squash하면 SHA가 바뀌어 불변식이 깨지므로 하지 않는다. 공개 전 한 번 이력을 정리했다(작성자 주소와 도구 표기). 그때 meta.json과 `LEGACY`의 SHA도 새 이력에 맞춰 함께 고쳤다.

## 라이선스

MIT. 전문은 [`LICENSE`](LICENSE)에 있습니다.
