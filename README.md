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

`bench/traces`는 트레이스를 쓰는 장(ch08~)의 명령에서만 `-v "$PWD/bench/traces:/app/bench/traces"`로 마운트합니다. 아래 단계 0 명령은 마운트하지 않습니다. 폴더를 미리 만들어 두는 것은 마운트할 때 Docker가 root 소유 폴더를 만들지 않게 하려는 것입니다. 실행은 호스트 사용자의 uid로 합니다. 이미지 안의 HOME은 쓸 수 있는 `/tmp`로 두고, Hugging Face 캐시는 호스트 디렉터리를 `/hf`에 마운트해 재사용합니다.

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

버전은 `uv.lock`, `Dockerfile`의 이미지 digest, `models.toml`의 Hugging Face revision으로 고정합니다.

## 태그 규칙

| 규칙 | 내용 |
|---|---|
| 태그 시점 | lab CI를 통과한 커밋에만 annotated tag `chNN`을 건다. 그 챕터의 시험, 실험 진입점, 실습 명령이 그 커밋에서 돈다 |
| 태그 이후 수정 | 태그는 옮기지 않는다. 고친 커밋에 `ch05.1`처럼 새 태그를 건다 |
| 순서 | `chNN` 태그는 번호 순서대로 선형 이력 위에 건다. 글을 쓰는 순서와는 관계없다 |
| 증거와의 연결 | 글에 쓰는 측정값은 그 글이 인용한 태그의 커밋에서 낸다 |

## 시험

- `@pytest.mark.gpu`가 붙은 시험은 기본 선택(`-m "not gpu"`)에서 빠지고, GPU 이미지에서 따로 돌립니다.

## 라이선스

미정.
