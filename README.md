# mini-inference-engine

kclee.dev 연재 01(LLM 추론)의 lab 저장소입니다. 챕터 태그가 생기면 글에 나오는 코드와 실험은 그 태그에서 인용하고 실행합니다. 첫 태그는 ch01 글과 함께 겁니다.

- 기준 구현은 NumPy, 엔진은 PyTorch(ch01부터 추가)로 만듭니다.
- `sim/`은 kclee.dev 글의 브라우저 계산기와 같은 결과를 내는 Python 기준 구현이고, `vectors/`는 그 계산기와 대조하는 시험 벡터입니다.
- 실험과 시험은 컨테이너 안에서 실행합니다. 녹화 스크립트(`scripts/record.sh` 등)처럼 호스트에서 docker를 부르는 명령은 예외입니다.
- `mie kv-bytes --json`의 출력은 kclee.dev 글의 증거 수집 도구가 읽는 형식입니다. 그 도구는 이 저장소에 없습니다.

## 챕터 태그

아래 표는 각 장의 준비 상태를 모은 것입니다. 태그는 아직 없으므로 태그 칸은 모두 「태그 전」입니다. 태그를 거는 때는 태그 규칙 절을 따르고 이 표의 태그 칸을 함께 고칩니다.

| 태그 | 장 | 실습 명령 | 녹화 스크립트 |
|---|---|---|---|
| 태그 전 | ch00 hello(골격 확인 장면) | 없음(책 장이 아니라 mie 명령을 쓰지 않습니다) | `recordings/ch00-hello.tape` |
| 태그 전 | ch01 토큰 생성 과정 | `mie generate --model HuggingFaceTB/SmolLM2-135M --prompt "<예문>" --temperature 0 --seed 0 --show-ids`<br>`mie generate --model HuggingFaceTB/SmolLM2-135M --prompt "<예문>" --temperature 1 --seed 0 --show-ids`, `mie generate --model HuggingFaceTB/SmolLM2-135M --prompt "<예문>" --temperature 0 --seed 1 --show-ids`<br>`pytest tests/test_ch01_sampling.py tests/test_ch01_generate.py` | `recordings/ch01-tokens.tape` |
| 태그 전 | ch02 Self-Attention 수학과 구현 | `pytest tests/test_ch02_model_vs_hf.py -v`<br>`mie generate --engine mie --model HuggingFaceTB/SmolLM2-135M --prompt "<예문>" --temperature 0`<br>`mie attn-dump --model HuggingFaceTB/SmolLM2-135M --prompt "<짧은 예문>" --layer 0 --head 0` | `recordings/ch02-attention.tape` |
| 태그 전 | ch03 CPU와 GPU 연산 구조 | `mie env`<br>`mie bench bandwidth`<br>`mie bench gemm --sweep --size-mode llc`<br>`pytest tests/test_ch03_cost.py tests/test_ch03_harness.py` | `recordings/ch03-hardware.tape` |
| 태그 전 | ch04 KV 캐시 구현 | `mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --seq 1024 --batch 1 --dtype bf16`<br>`mie generate --model HuggingFaceTB/SmolLM2-135M --cache --max-new-tokens 64 --report-kv`<br>`mie generate --no-cache --timing` 과 `mie generate --cache --timing`<br>`pytest tests/test_ch04_kv_equivalence.py tests/test_ch04_kv_bytes.py` | `recordings/ch04-cache-timing.tape` |
| 태그 전 | ch08 연속 배칭 | `mie trace make --seed 0 --rate 2 --n 64 --len-dist lognormal --out bench/traces/ch08.jsonl`<br>`mie serve --offline --trace bench/traces/ch08.jsonl --scheduler static --max-batch 8`<br>`mie serve --offline --trace bench/traces/ch08.jsonl --scheduler continuous --max-batch 8`<br>`pytest tests/test_ch08_scheduler.py tests/test_ch08_equivalence.py tests/test_ch08_traces.py` | `recordings/ch08-offline-serving.tape`<br>`recordings/ch08-scheduler-compare.tape` |
| 태그 전 | ch05 P/D | `mie bench phases --model HuggingFaceTB/SmolLM2-135M --prompt-lens 32,128,512 --max-new-tokens 32`<br>`mie bench phases --batch 1,2,4,8 --prompt-lens 128`<br>`mie cost phases --model HuggingFaceTB/SmolLM2-135M --prompt-len 128`<br>`pytest tests/test_ch05_metrics.py` | `recordings/ch05-p.tape` |
| 태그 전 | ch06 FlashAttention | `mie attn-check --seq 256 --block 32 --causal`<br>`mie bench attn-memory --seq 256,512,1024,2048 --impl naive,tiled`<br>`mie attn-trace --seq 8 --block 2`<br>`pytest tests/test_ch06_tiled.py` | `recordings/ch06-tiled-attention.tape` |
| 태그 전 | ch07 메모리 모델 | `mie plan --model Qwen/Qwen3-8B --budget 24GiB --util 0.9 --dtype bf16 --config-only`<br>`mie plan --model HuggingFaceTB/SmolLM2-135M --budget 2GiB`<br>`mie bench memory --model HuggingFaceTB/SmolLM2-135M --seq 1024`<br>`pytest tests/test_ch07_memory.py` | `recordings/ch07-memory.tape` |
| 태그 전 | ch10 prefix 적중 | `mie trace make --seed 0 --shared-prefix-ratio 0.8 --n 64 --out bench/traces/ch10-prefix.jsonl`<br>`mie serve --offline --trace bench/traces/ch10-prefix.jsonl --kv paged --replay-max-batch 1 --prefix-cache` | `recordings/ch10-prefix-cache.tape` |
| 태그 전 | ch10 chunked prefill | `python bench/run_ch10_chunked.py --mode budget-combined --table-kind itl --budgets 512,256,64 --trials 5 --trace bench/traces/ch10-long-mixed.jsonl --utilization 0.6 --table-out ch10_itl_budget.json`<br>`python bench/run_ch10_chunked.py --mode budget-combined --table-kind ttft --budgets 512,256,64 --trials 5 --trace bench/traces/ch10-long-mixed.jsonl --utilization 0.6 --table-out ch10_ttft_long.json`<br>`python bench/run_ch10_chunked.py --mode prefix-chunked --trials 5 --trace bench/traces/ch10-long-shared.jsonl --utilization 0.6 --table-out ch10_prefix_chunked.json` | `recordings/ch10-chunked-prefill.tape` |
| 태그 전 | ch10 시험 | `pytest tests/test_ch10_prefix.py tests/test_ch10_chunked.py tests/test_ch10_scheduling_metrics.py tests/test_ch08_traces.py` | `recordings/ch10-chunked-prefill.tape` |
| 태그 전 | ch11 투기적 디코딩 | `mie generate --model HuggingFaceTB/SmolLM2-360M --draft-model HuggingFaceTB/SmolLM2-135M --gamma 4 --temperature 0 --stats`<br>`mie generate ... --temperature 1 --seed 0 --gamma 2,4,8 --stats`<br>`python bench/run_ch11_spec.py --gammas 1,2,4,8 --temps 0,1 --json --main speedup --trials 5 --table-out ch11_speedup.json`<br>`pytest tests/test_ch11_distribution.py tests/test_ch11_engine_distribution.py tests/test_ch11_greedy.py` | `recordings/ch11-spec-decode.tape` |
| 태그 전 | ch12 추론 엔진 통합 | 2.5절 사전 단계(`mkdir -p "$HOME/.cache/huggingface" bench/traces`) 뒤 `docker run --rm --init -p 8000:8000 <2.5절의 사용자·환경·마운트 옵션> mie:ch12 uv run mie serve --http --host 0.0.0.0 --port 8000 --kv paged --prefix-cache --chunked-prefill`<br>`curl -N http://localhost:8000/v1/generate -d '{"prompt": "...", "max_tokens": 32, "stream": true}'`<br>`uv run mie bench ablation --trace bench/traces/ch08.jsonl --steps nocache,kv,static,continuous,paged,prefix,chunked`<br>`uv run pytest tests/test_ch12_flags.py tests/test_ch12_http_smoke.py` | 없음(GPU 후속 작업) |
| 태그 전 | ch13 양자화 | `mie quantize --scheme int8-rtn --group-size 128`<br>`mie generate --weights int8 --timing`<br>`mie eval ppl --weights fp32\|bf16\|int8`<br>`mie generate --kv-dtype int8 --report-kv` | `recordings/ch13-quant.tape` |
| 태그 전 | ch13 시험 | `mie eval ppl --kv-dtype int8`<br>`mie plan --kv-dtype int8 --config-only`<br>`pytest tests/test_ch13_quantization.py tests/test_ch13_memory_budget.py` | `recordings/ch13-quant.tape` |
| 태그 전 | ch14 구조화 출력 | `mie generate --regex '<패턴>'`<br>`pytest tests/test_ch14_fsm.py`<br>`mie serve --http`에 `"schema"` 필드를 추가한 뒤 `curl -d '{"prompt": "...", "max_tokens": 32, "schema": {"type": "object"}}' http://localhost:8000/v1/generate`<br>`mie bench structured --trace bench/traces/ch08.jsonl`<br>`pytest tests/test_ch14_api.py` | `recordings/ch14-structured-output.tape` |
| 태그 전 | ch16 서빙 관측 | `mie serve --http --metrics --host 0.0.0.0 --port 8000`<br>`curl http://localhost:8000/metrics`<br>`pytest tests/test_ch16_metrics.py`<br>`mie loadgen --trace bench/traces/ch08.jsonl --url http://localhost:8000`<br>`docker compose -f observe/compose.yml up --detach`<br>`docker compose -f observe/compose.yml down`<br>`pytest tests/test_ch16_loadgen.py`<br>`python bench/run_ch16_overhead.py --trace bench/traces/ch08.jsonl --trials 5 --table-out ch16_overhead.json`<br>`python bench/run_ch16_saturation.py --table-out ch16_metrics_vs_log.json`<br>`python bench/run_ch16_saturation.py --trials 5 --table-out ch16_saturation.json`<br>`python bench/run_ch16_kv_pressure.py --trace bench/traces/ch08.jsonl --rates 1,2,4 --kv-budget 16MiB --trials 5 --table-out ch16_kv_pressure.json` | `recordings/ch16-observe.tape` |
| 태그 전 | ch15 긴 문맥 | `mie eval passkey --lengths ... --rope-scaling none\|linear\|yarn`<br>`mie generate --kv-policy full\|window\|sink-window --window 512 --sinks 4` | `recordings/ch15-longctx-passkey.tape` |
| 태그 전 | ch15 긴 문맥 | `mie eval ppl --kv-policy ...`<br>`pytest tests/test_ch15_rope.py tests/test_ch15_kv_policy.py` | `recordings/ch15-kv-policy.tape` |
| 태그 전 | ch09 PagedAttention 연속·paged | `mie serve --offline --trace bench/traces/ch08.jsonl --kv contiguous --kv-budget 256MiB`<br>`mie serve --offline --trace bench/traces/ch08.jsonl --kv paged --block-size 16 --kv-budget 256MiB`<br>`mie serve --offline --trace bench/traces/ch08.jsonl --kv contiguous --kv paged --block-size 4 --block-size 8 --block-size 16 --kv-budget 256MiB --step-latency --warmup 1 --repeat 3 --trials 5 --table-out ch09_step_latency.json` | `recordings/ch09-paged-kv.tape` |
| 태그 전 | ch09 PagedAttention fork·시험 | `mie kv-sim --scenario fork --samples 4`<br>`pytest tests/test_ch09_allocator.py tests/test_ch09_paged_equivalence.py` | `recordings/ch09-paged-kv.tape` |

ch11 표에서 `tokens_per_verify`는 prefill 첫 토큰을 뺀 N-1개를 라운드 수로 나눈 값이며, 추측이 0개인 마지막 라운드도 포함합니다. `speedup`과 `decode_speedup`은 `(prompt, trial)` 짝별 비의 중앙값이고 `speedup_min/max`, `decode_speedup_min/max`는 각 짝의 최솟값과 최댓값입니다. 분포 표의 `gamma`는 추측 길이이고 `min_expected`는 카이제곱 계산에서 범주별 최소 기대 횟수이며 5 이상을 확인합니다.

ch15의 `yarn`은 전체 YaRN 알고리즘을 재현하지 않는 개관용 스케일입니다. `sink-window`와 prefix cache는 함께 켜지 않습니다.

`mie generate --device cpu|cuda`는 모델·캐시·입력 텐서의 장치를 고릅니다(기본 `cpu`). `cuda`인데 CUDA를 못 쓰면 CPU로 바꾸지 않고 이유 한 줄과 0이 아닌 종료 코드로 끝냅니다.

## 재현

```bash
docker build -t mie:dev -f Dockerfile .
mkdir -p "$HOME/.cache/huggingface" bench/traces
```

`bench/traces`는 트레이스를 쓰는 장(ch08~)의 명령에서만 `-v "$PWD/bench/traces:/app/bench/traces"`로 마운트합니다. 아래 명령은 마운트하지 않습니다. 폴더를 미리 만들어 두는 것은 마운트할 때 Docker가 root 소유 폴더를 만들지 않게 하려는 것입니다.

실행은 호스트 사용자의 uid로 합니다. 이미지 안의 HOME은 쓸 수 있는 `/tmp`로 두고, Hugging Face 캐시는 호스트 디렉터리를 `/hf`에 마운트해 재사용합니다.

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf \
  -v "$HOME/.cache/huggingface:/hf" mie:dev \
  uv run pytest -m "not gpu"

docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf \
  -v "$HOME/.cache/huggingface:/hf" mie:dev \
  uv run python sim/make_vectors.py --check

docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf \
  -v "$HOME/.cache/huggingface:/hf" mie:dev \
  uv run mie env

docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf \
  -v "$HOME/.cache/huggingface:/hf" mie:dev \
  uv run mie kv-bytes --layers 30 --kv-heads 3 --head-dim 64 --seq 2048 --batch 1 --dtype bf16
```

`mie kv-bytes`의 `--layers 30 --kv-heads 3 --head-dim 64`는 SmolLM2-135M 설정입니다.

버전은 `uv.lock`, `Dockerfile`의 이미지 digest, `models.toml`의 Hugging Face revision으로 고정합니다. apt 패키지는 버전을 고정하지 않습니다. 대신 빌드 때 남긴 설치 목록(`/etc/mie/apt-manifest.txt`)의 sha256을 `mie env`의 `apt_manifest_sha256`으로 기록합니다.

apt 버전을 고정하지 않았는지는 시험(`tests/_dockerfile.py`)이 Dockerfile을 정적으로 읽어 확인합니다. 이 검사가 놓치는 형태와 잘못 잡는 형태는 그 파일의 머리 주석에 적었습니다.

저장소를 컨테이너에 마운트해 git을 쓸 때는 둘 중 하나로 실행합니다. 이미지의 git은 소유자 검사(`safe.directory`)를 `/app`과 `/workspace`에만 열어 두었습니다. 그래서 root로 다른 경로에 마운트하면 git이 거부합니다.

```bash
# 1) 호스트 uid로 실행 (마운트 경로는 자유)
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/lab" -w /lab mie:dev git status
# 2) root로 실행할 때는 /workspace에 읽기 전용으로 마운트(호스트에 root 소유 파일을 남기지 않는다)
docker run --rm -v "$PWD:/workspace:ro" -w /workspace mie:dev git status
```

## GPU 이미지

GPU 시험(`@pytest.mark.gpu`)은 CUDA가 있어야 돌므로 CPU 이미지에서는 선택하지 않습니다. GPU 이미지는 CPU 이미지와 같은 torch 2.15.0을 쓰되 PyTorch 색인에서 CUDA 휠(cu132)을 받습니다. 베이스와 uv는 CPU 이미지와 같은 digest로 고정합니다.

```bash
docker build -t mie:gpu -f Dockerfile.gpu .

# GPU 번호는 N으로 씁니다. N번 GPU 하나만 컨테이너에 넣습니다.
docker run --rm --device nvidia.com/gpu=N mie:gpu \
  uv run pytest tests/test_ch03_gpu.py -m gpu
```

GPU 없이 같은 이미지를 띄우면 GPU 시험은 통과가 아니라 skipped로 끝납니다. 시험이 조용히 통과한 것으로 보이지 않습니다.

CPU 이미지와 CI는 항상 `Dockerfile`만 빌드합니다. torch는 `cpu`·`gpu` 의존성 그룹으로 나뉘고 기본 그룹은 `cpu`이므로, CPU 이미지의 패키지는 이 절의 변경 전과 같습니다.

## 태그 규칙

| 규칙 | 내용 |
|---|---|
| 태그 시점 | lab CI를 통과한 커밋에만 annotated tag `chNN`을 겁니다. 그 챕터의 시험, 실험 진입점, 실습 명령이 그 커밋에서 돕니다. |
| 태그 이후 수정 | 태그는 옮기지 않습니다. 고친 커밋에 `ch05.1`처럼 새 태그를 겁니다. |
| 순서 | `chNN` 태그는 번호 순서대로 선형 이력 위에 겁니다. 글을 쓰는 순서와는 관계없습니다. |
| 증거와의 연결 | 글에 쓰는 측정값은 그 글이 인용한 태그의 커밋에서 냅니다. |

## 시험

- `@pytest.mark.gpu`가 붙은 시험은 기본 선택(`-m "not gpu"`)에서 빠집니다. GPU 이미지에서 돌리며 명령은 「GPU 이미지」 절에 적었습니다.

## 녹화

터미널 장면은 VHS(`.tape` 스크립트)로 컨테이너 안에서 녹화합니다. 호스트에는 vhs나 ffmpeg를 설치하지 않습니다.

```bash
scripts/record.sh recordings/ch00-hello.tape   # 호출 위치 기준 경로, 저장소의 recordings/ 안 .tape 만 받는다
```

이 명령은 다음 순서로 동작합니다.

1. `Dockerfile.rec`로 녹화 이미지를 빌드합니다. 실행마다 고유 태그 `mie-rec:<sha12>-<pid>`와 컨테이너 이름 `mie-rec-run-<sha12>-<pid>`를 쓰고, 끝나거나 SIGTERM을 받으면 그 이름의 컨테이너와 태그만 삭제합니다.
2. 네트워크 없는 컨테이너 안에서 `vhs`를 실행합니다.
3. 영상 크기를 검사합니다. 영상 하나라도 3MB(3,000,000바이트)를 넘으면 meta.json과 apt-manifest.txt를 쓰지 않고 exit 1로 끝납니다.
4. 통과하면 `recordings/<장면>.meta.json`을 만듭니다.

시험과 검사:

```bash
scripts/build-rec-image.sh mie-rec:dev
docker run --rm -v "$PWD:/work" mie-rec:dev python3 -m pytest -o cache_dir=/tmp/pytest-cache recordings   # 컨테이너 안 시험
scripts/verify-image-id.sh                  # 같은 Dockerfile 을 두 번 빌드해 image_id 가 같은지(호스트의 docker 필요)
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/workspace:ro" -w /workspace \
  mie:dev python3 -I recordings/check_meta_commit.py   # 커밋된 meta.json 의 불변식(아래)
```

규칙:

- 영상 하나는 3MB 이하입니다. 넘으면 장면을 나눕니다.
- 프롬프트는 녹화 전용 값(`lab$`)으로 바꾸고, 호스트명은 `lab`, 작업 디렉터리는 `/work`로 둡니다. 사용자 이름, 호스트 이름, 개인 경로가 화면에 나오면 안 됩니다. 포스터 PNG를 열어 확인합니다.
- 웹에는 WebM/MP4와 포스터 PNG를 씁니다. GIF는 만들지 않습니다.
- 녹화 화면의 수치는 증거가 아닙니다. 본문 수치는 증거 레코드에서만 가져옵니다.
- `transcript`에는 실행한 명령만 담깁니다. 핵심 출력은 글에서 채웁니다.

산출물:

| 경로 | 내용 | git |
|---|---|---|
| `recordings/<장면>.tape` | 녹화 스크립트 | 커밋 |
| `recordings/<장면>.meta.json` | lab_ref, image_id, apt_manifest_sha256, 녹화 시각, 스크립트, 산출물 크기·sha256, 실행 명령 | 커밋 |
| `recordings/out/<장면>.webm`, `.mp4`, `.png` | 영상과 포스터 | 무시(`recordings/out/`) |
| `recordings/<장면>.apt-manifest.txt` | 이미지 안 `dpkg-query -W` 전체 목록(약 10KB) | 커밋 |

### meta.json의 의미

- `image_id`는 로컬에서 빌드한 이미지의 `docker image inspect --format '{{.Id}}'` 값입니다.
  - 이 docker는 containerd 이미지 저장소를 씁니다. 이 저장소에서 `.Id`는 이미지 config의 digest가 아니라 이미지 manifest의 digest입니다.
  - `.Id`는 `.Descriptor.digest`와 같고, config digest는 `.Descriptor.annotations."config.digest"`에 따로 있습니다.
  - 레지스트리에 올린 digest와도 다릅니다.
  - 같은 Dockerfile과 같은 빌드 캐시라면 같은 값이 나오도록 `--provenance=false`로 빌드합니다.
  - 캐시가 없는 장비에서 다시 빌드하면 값이 달라질 수 있습니다. 다른 이미지 저장소를 쓰는 docker에서는 `.Id`의 의미가 다를 수 있습니다.
- `apt_manifest_sha256`은 빌드 시점의 `dpkg-query -W` 목록의 sha256입니다. apt 패키지 버전은 고정하지 않고 기록합니다.
  - 전체 목록은 `recordings/<장면>.apt-manifest.txt`에 있고, meta.json과 함께 커밋합니다.
  - 베이스 이미지와 VHS 바이너리는 digest와 sha256으로 고정합니다.
- `lab_ref.sha`는 녹화한 코드 커밋입니다.
- `lab_ref.dirty`는 녹화할 때 `recordings/out/`, `recordings/*.meta.json`, `recordings/*.apt-manifest.txt` 밖에 커밋되지 않은 변경이 있었는지 나타냅니다.

### 커밋 불변식

meta.json은 자기 커밋의 SHA를 담을 수 없습니다. 그래서 다음 순서를 지킵니다.

1. 코드 커밋 X를 만듭니다. 장 태그(`chNN`)는 이 커밋 X에 겁니다.
2. X에서 `scripts/record.sh`를 돌립니다(`lab_ref.sha`는 X, `lab_ref.tag`는 X에 걸린 태그).
3. meta.json과 apt-manifest.txt만 바꾼 커밋 X+1을 올립니다.

meta.json의 `lab_ref.sha`는 녹화한 코드 커밋입니다. meta.json을 담은 커밋은 그 바로 다음 커밋이고, 그 커밋의 변경은 `recordings/*.meta.json`과 짝인 `recordings/*.apt-manifest.txt`뿐입니다.

meta.json은 merge가 아닌 커밋으로만 바꿉니다. merge 커밋은 meta.json을 부모 중 하나의 것 그대로 가져올 수만 있습니다(없는 상태도 포함). 충돌을 손으로 해소해 새 내용을 만들면 위반입니다. 충돌하면 한쪽 부모의 meta.json을 택한 뒤 다시 녹화해서 새 커밋으로 올립니다.

`recordings/check_meta_commit.py`가 모든 ref의 모든 커밋을 검사합니다.

- 비머지 커밋은 부모가 `lab_ref.sha`와 같아야 하고, 변경 파일은 meta.json과 apt-manifest.txt뿐이어야 합니다. meta를 지우는 커밋도 같습니다. `dirty`는 false이고, 짝인 apt-manifest.txt의 sha256은 meta의 `apt_manifest_sha256`과 같아야 합니다.
- 머지 커밋은 meta.json과 apt-manifest.txt가 부모 중 하나의 것 그대로여야 합니다. 첫 부모와 달라진 쌍에는 해시 대조를 적용합니다.
- 짝 meta.json이 없는 apt-manifest.txt는 모든 커밋에서 위반입니다.
- apt-manifest를 커밋하기 전의 첫 두 녹화 커밋(`49d72e6`, `7a33a2d`)만 해시 대조에서 면제합니다. 목록은 `check_meta_commit.py`의 `LEGACY`에 있습니다.

이력을 rebase하거나 squash하면 SHA가 바뀌어 불변식이 깨지므로 하지 않습니다.

## 라이선스

MIT. 전문은 [`LICENSE`](LICENSE)에 있습니다.
