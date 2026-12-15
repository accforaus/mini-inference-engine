# F42 보고서: lab 공통 선행 작업 A (브랜치 lab-a)

- 티켓: F42 (메모 2절 전부: 2.1 의존성 고정, 2.2 파일과 RED 시험 7개)
- 브랜치: lab-a, 기준 `d010423`
- 커밋: RED `394216f`, GREEN `4ca947f`, 이 보고서 커밋
- 완료 기준(메모 7.1 A): 이미지에서 `uv run python -c "import torch, transformers, tokenizers, safetensors, huggingface_hub"` 종료 코드 0. 실측 rc=0.

## 저자 절

메모 2.1절과 2.2절만 수행했다. ch01 이후 파일(`tokenizer.py`, `sampling.py`, `stats.py`, `cost/flops.py`, `config.py` 등)은 만들지 않았고 `mie/cli.py`는 고치지 않았다. 다른 병렬 창이 맡을 범위다.

### 2.1 의존성 고정 (PyPI JSON API, 2026-12-15 조회)

티켓 기준은 "게시 2주 이상 지난 정확한 버전"이다. 메모(2026-12-14 작성)의 버전 두 개가 게시 2주 미만이라 더 낮은 Stable로 내렸다. 조회 시각 2026-12-15(UTC) 기준 경과 일수다.

| 패키지 | 메모 권장 | 고른 버전 | 게시일 | 경과 | 비고 |
|---|---|---|---|---|---|
| `torch` | 2.15.0 | 2.15.0 | 2026-10-28 | 48일 | 메모와 같음 |
| `transformers` | 5.27.1 | 5.25.0 | 2026-12-01 | 14일 | 5.27.1은 2026-12-11 게시(4일)라 기준 미달. dev 그룹 |
| `tokenizers` | 0.23.3 | 0.23.3 | 2026-10-09 | 67일 | Stable. 2주 이상 지난 최신 비프리릴스는 1.0.0rc5지만 프리릴스라 채택하지 않음 |
| `safetensors` | 0.8.0 | 0.8.0 | 2026-06-09 | 189일 | Stable. 0.9.0rc1(프리릴스)은 채택하지 않음 |
| `huggingface-hub` | 2.7.0 | 2.5.0 | 2026-11-26 | 19일 | 2.7.0은 2026-12-10 게시(5일)라 기준 미달 |

- transformers 5.25.0의 `requires_dist`(PyPI): `huggingface-hub<3.0,>=2.4.0`, `tokenizers<0.24.0,>=0.23.1`, `safetensors>=0.8.0`, `torch>=2.6`(extra). 고른 네 버전이 모두 범위 안이다.
- torch CPU 휠 색인 방식은 uv 공식 안내(https://docs.astral.sh/uv/guides/integration/pytorch/)에서 그대로 옮겼다: `[[tool.uv.index]] name = "pytorch-cpu"`, `explicit = true`와 `[tool.uv.sources] torch = [{ index = "pytorch-cpu" }]`.
- CPU 휠 실재 확인: `https://download.pytorch.org/whl/cpu/torch/` 색인에 `torch-2.15.0+cpu-cp312-cp312-manylinux_2_28_x86_64.whl`과 `..._aarch64.whl`이 있다(2026-12-15 조회).
- `uv.lock`은 Dockerfile과 같은 uv 0.13.15로 재생성했다(호스트 uv는 0.10.10이라 쓰지 않았고, 컨테이너에서 `uv lock` 실행). lock의 torch는 리눅스에서 `2.15.0+cpu`, macOS에서 `2.15.0`이며 모두 pytorch-cpu 색인 출처다.
- transformers를 dev 그룹에 둔 것은 메모 권장안대로다(엔진은 HF 구현에 기대지 않고, HF는 기준 구현 대조에만 씀). ch01에서 본 의존성으로 옮길지는 ch01 티켓 결정 사항(메모 Q3)이다.

### 2.2 파일

- `tests/test_models.py`(신규, 4개), `tests/test_report.py`(신규, 3개): 메모 2.2절 표의 RED 시험 7개. 단언은 메모 표를 그대로 따랐다. 시험은 `mie.models.snapshot_download`를 가짜로 바꿔 호출 인자를 확인하므로 네트워크가 없다.
- `mie/models.py`(신규): 메모 시그니처 그대로. `ModelSpec`(key, repo, revision, config_only), `load_specs`, `resolve`(키 또는 repo 이름), `snapshot`(고정 revision만, `config_only`이면 `config.json`만, 토큰 없이).
- `mie/report.py`(신규): `table_path`, `write_table`. `$EVIDENCE_TABLE_DIR/<이름>`에 `columns`와 `rows`만 쓴다. 환경 변수가 없거나 이름에 경로 구분자가 있으면 `ValueError`.
- `pyproject.toml`: 본 의존성에 위 네 패키지, dev 그룹에 transformers, pytorch-cpu 색인과 sources 추가.
- `uv.lock`: 재생성.
- `.github/workflows/ci.yml`: 2단계 앞에 1c(HF 캐시 재사용, `actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9` # v6.1.0, SHA 고정)와 1d(모델 내려받기) 추가. 1d는 `mie.models.snapshot`을 호출하므로 revision을 models.toml에서 읽는다(ci.yml에 하드코딩하지 않음). 캐시 키는 `hashFiles('models.toml')`이라 models.toml이 바뀌면 새로 받는다.
  - actions/cache SHA 확인: GitHub API로 `repos/actions/cache`의 태그 v6.1.0(2026-06-26 게시)이 가리키는 커밋이 `55cc8345863c7cc4c66a329aec7e433d2d1c52a9`임을 확인했다(2026-12-15 조회).
- `Dockerfile`: 변경 없음. 이미 HF 캐시를 이미지에 넣지 않고 실행 서식의 `HF_HOME=/hf` 마운트를 쓰는 형태라서 메모 2.2절 요구를 지금 상태로 만족한다고 확인했다.

### 모델 내려받기 실측(추가 검증)

티켓 범위는 아니지만 `snapshot`의 실제 동작을 확인했다. 컨테이너(`mie:lab-a`)에서 토큰 없이 `snapshot('smollm2-135m')`을 실행해 rc=0, 10개 파일을 받았고, 스냅샷 경로가 models.toml의 revision(`93efa2f...`) 아래로 잡혔다. HF API의 저장소 sha도 같은 값이다(2026-12-15 조회).

## 시험 출력 줄

이미지: RED는 `mie:lab-a-red`, GREEN은 `mie:lab-a`(`docker build -t mie:<브랜치> -f Dockerfile .`). 시험 명령은 README 재현 절 서식(`--user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf` 마운트)과 같다. 컨테이너 이름에 브랜치 이름을 넣었다(`mie-lab-a-t1` 등).

RED(1회, 신규 시험 실패 확인):

```
ERROR tests/test_models.py
ERROR tests/test_report.py
!!!!!!!!!!!!!!! Interrupted: 2 errors during collection !!!!!!!!!!!!!!!
=========================== 2 errors in 0.60s ===========================
pytest rc=2
```

GREEN 1회차:

```
uv run pytest -m "not gpu": rc=0, "238 passed in 10.09s"
uv run python sim/make_vectors.py --check: rc=0
uv run python -c "import torch, transformers, tokenizers, safetensors, huggingface_hub": rc=0
```

GREEN 2회차:

```
uv run pytest -m "not gpu": rc=0, "238 passed in 10.93s"
uv run python sim/make_vectors.py --check: rc=0
```

238개 중 7개가 이 티켓의 신규 시험이다(`tests/test_models.py ....`, `tests/test_report.py ...`). 보고서는 GREEN 커밋 뒤에 들어오므로, 보고서 커밋 직전에 같은 이미지를 다시 빌드해 3회차로 전체 시험을 한 번 더 돌렸다(아래 「보고서 검증」).

## 안 한 것, 검증하지 못한 것

- CI를 실제로 돌리지 못했다. push 금지라 GitHub Actions를 트리거할 수 없으므로 ci.yml은 `test_ci_downloads_pinned_model` 시험(정적)으로만 확인했다. 확인한 것: 내려받기 단계가 `from mie.models import snapshot`을 쓰고, models.toml의 revision 문자열이 ci.yml에 하드코딩되어 있지 않으며, 캐시 키에 `hashFiles('models.toml')`이 있고, 내려받기 단계가 pytest 단계보다 앞에 있다. 확인하지 못한 것: 러너에서 actions/cache 동작과 실제 HF 내려받기.
- arm64 이미지를 빌드하지 않았다(메모도 빌드하지 않았다고 적었다).
- aarch64 CPU 휠은 색인 존재만 확인하고 설치해 보지 않았다.
- macOS(darwin) 해석은 lock에 기록된 것만 확인했고 실행해 보지 않았다.

## 보고서 검증

보고서 커밋 직전, 보고서 파일을 포함한 트리에서 이미지를 다시 빌드해 `uv run pytest -m "not gpu"`를 3회차로 돌렸다.

```
uv run pytest -m "not gpu": rc=0, "238 passed in 10.78s"
```

이 시험에 공개 문서 검사(`tests/test_public_docs.py`)가 포함되어 있으므로 이 보고서 파일도 같은 검사를 통과했다.

## 넘길 것

- ch01 티켓에서 transformers를 본 의존성으로 옮길지(메모 Q3)와 `mie/cli.py`에 `--table-out`을 연결할 때 `mie.report.write_table`을 쓰면 된다.
- ci.yml 1c의 캐시 키는 models.toml 전체 해시를 쓴다. ch04에서 Qwen 항목을 models.toml에 추가하면 그 커밋에서 캐시가 한 번 새로 만들어진다(의도된 동작).
- `mie/models.py`의 `config_only` 처리는 ch04의 Qwen3 항목(`config_only = true`)을 위한 것이다. 지금 models.toml에는 config_only 항목이 없다.
- 메모 2.1절 버전 표(transformers 5.27.1, huggingface-hub 2.7.0)는 이 티켓의 "게시 2주 이상" 기준을 만족하지 않는다. 메모를 고칠지는 PL 결정이다(아래 질문).

## 질문

- 메모 2.1절의 버전 표를 이 티켓에서 고른 버전(transformers 5.25.0, huggingface-hub 2.5.0)과 일치하도록 갱신할지, 아니면 "최신 고정" 원칙을 유지할지 정해 달라. 이 보고서는 티켓 기준(2주 이상)을 따라 보수적으로 진행했다.

## 속도 기록

- 시작: 2026-12-15 02:35 UTC 경(가장 이른 작업 산물인 PyPI 조회 파일이 02:37 UTC).
- 끝: 2026-12-15 02:44 UTC 경, 보고서 커밋 직전. 하트비트는 커밋 뒤에 한 번 쓴다.
- 끊긴 턴 수: 0.

## 독립 확인 r1 (적대적 확인)

- 확인자: 모델 Ornith 1.5 122B. 기준 `d010423` → 끝 `03732c1`. 새 clone은 `$HOME/tmp/lab-F42-check-1`에서 만들고 저자 트리는 읽기만 했다. 시험과 뮤턴트는 모두 컨테이너 `mie:lab-a`에서 돌렸다.
- 판정: **APPROVE**. HIGH 없음, 기준 안 MEDIUM 없음. 아래 LOW/INFO는 지적이 아니라 기록이다.

### (1) 메모 2.2절 RED 시험 7개 — 단언 대조 (통과)

7개 모두 메모 2.2절 표의 이름과 단언대로 존재하고, GREEN 이미지에서 전부 통과한다.

| 시험 | 메모 단언 | 구현 확인 |
|---|---|---|
| test_resolve_accepts_key_and_repo | 키와 repo 이름이 같은 ModelSpec을 돌려준다 | by_key==by_repo와 key·repo·revision·config_only를 단언 (test_models.py:25) |
| test_snapshot_uses_pinned_revision | huggingface_hub 호출에 models.toml revision이 그대로 넘어간다 | snapshot_download를 가짜로 바꿔 calls[0]["revision"]을 단언 (:35) |
| test_unknown_model_is_error | 목록에 없는 모델은 내려받지 않고 실패한다 | resolve·snapshot 모두 ValueError, download 시도를 AssertionError로 잡음 (:51) |
| test_write_table_has_only_columns_and_rows | 쓴 JSON의 키가 {"columns","rows"}뿐 | set(doc)=={"columns","rows"} (test_report.py:30) |
| test_table_path_uses_evidence_table_dir | EVIDENCE_TABLE_DIR 아래 이름 그대로 쓴다 | table_path==tmp_path/이름 (:14) |
| test_table_path_rejects_separator_or_missing_env | 이름에 /가 있거나 환경 변수가 없으면 오류 | "a/b.json"·"../a.json"·env 제거 (:19) |
| test_ci_downloads_pinned_model | ci.yml에 내려받기 단계가 있고 models.toml revision을 쓴다 | snapshot import·revision 미하드코딩·hashFiles('models.toml')·pytest보다 앞 (:63) |

RED 커밋 `394216f`는 시험 파일 두 개만 추가했고(구현 미추가라 수집 오류), GREEN 커밋 `4ca947f`가 mie/models.py·mie/report.py와 ci.yml·pyproject.toml·uv.lock을 더해 통과시켰다. RED→GREEN 순서가 맞다. 실측으로 `uv run pytest tests/test_models.py tests/test_report.py -v`를 돌려 7개 모두 PASSED를 확인했다.

### (2) 뮤턴트 5종 — 전부 죽는다 (rc=1)

각 뮤턴트를 이미지 파일 위에 마운트해 대상 시험만 돌렸다. 다섯 모두 죽는다.

| 뮤턴트 | 변경 | 대상 시험 | 실패 사유 |
|---|---|---|---|
| M1 | snapshot이 revision을 넘기지 않음 | test_snapshot_uses_pinned_revision | KeyError: 'revision' |
| M2 | resolve가 raise하지 않아 모르는 모델도 내려받음 | test_unknown_model_is_error | DID NOT RAISE ValueError |
| M3 | write_table이 다른 키(schema)를 더 씀 | test_write_table_has_only_columns_and_rows | {'columns','rows','schema'} != {'columns','rows'} |
| M4 | table_path가 구분자를 허용함 | test_table_path_rejects_separator_or_missing_env | DID NOT RAISE ValueError |
| M5 | ci.yml 내려받기 단계(1d)를 지움 | test_ci_downloads_pinned_model | 'from mie.models import snapshot' not in ci |

실측은 명시적 리터럴 마운트로만 신뢰할 수 있었다. 셸 함수로 `-v "$host:$ctpath:ro"`를 연결하면 zsh가 `$ctpath` 뒤의 `.py:ro`를 망가뜨려(마운트 목적경로가 `/app/mie/modelso`가 됨) 원본으로 돌아간 것처럼 "passed"가 나왔다. 리터럴 경로로 다시 돌리니 다섯 모두 rc=1로 죽었다. 시험 자체는 뮤턴트를 잡는다.

### (3) 이미지 import + torch CPU 휠 — 통과

`docker run mie:lab-a uv run python -c "import torch, transformers, tokenizers, safetensors, huggingface_hub"`은 rc=0으로 메모 7.1 A 완료 기준을 충족한다. torch는 `2.15.0+cpu`이고 `torch.version.cuda`는 `None`이라 CPU 휠임을 확인했다. transformers 5.25.0과 huggingface_hub 2.5.0도 이미지에서 설치되어 import에 성공한다.

### (4) 결정 Q3 — transformers dev 그룹 (기준 안에서 다룸, 지적 아님)

transformers는 pyproject.toml:27에서 dev 그룹에 있다. 메모 2.1절은 ch01 태그에서는 본 의존성이어야 한다고 하고, 이것은 결정 Q3·ch01 티켓의 사안이라 F42 범위(메모 2절) 밖이다. 저자 보고서「넘릴 것」에도 정확히 적혀 있다. dev 그룹은 `uv sync`가 기본으로 설치하므로 이미지 import 검사에 지장이 없다((3)에서 확인). 그러므로 F42 시점의 dev 그룹 배치는 메모 권장안대로고 기준 안이다.

### (5) 고정 버전의 PyPI 게시 경과 — 전부 2주 이상, 그리고 적격 중 최신

PyPI JSON API로 2026-12-15에 다시 확인했다. 저자는 각 패키지마다 게시 2주 이상 남은 최신 비프리릴스를 골랐다.

| 패키지 | 고정 | 게시일 | 경과 | 비고 |
|---|---|---|---|---|
| torch | 2.15.0 | 2026-10-28 | 48일 | 메모와 같음, cpu 색인 |
| transformers | 5.25.0 | 2026-12-01 | 14일 | 5.25.1(12-02, 13일)은 2주 미만이므로 제외 — 적격 중 최신 |
| tokenizers | 0.23.3 | 2026-10-09 | 67일 | 1.0.0rc5는 프리릴스라 제외 |
| safetensors | 0.8.0 | 2026-06-09 | 189일 | 0.9.0rc1은 프리릴스라 제외 |
| huggingface-hub | 2.5.0 | 2026-11-26 | 19일 | 2.6.0(12-04, 11일)은 2주 미만이므로 제외 — 적격 중 최신 |

메모와 설치본의 버전 차이(티켓 규칙대로 기록): 메모 2.1은 transformers 5.27.1·huggingface-hub 2.7.0을 권장했으나, 둘 다 게시 2주 미만(5.27.1은 12-11, 2.7.0은 12-10)이라 티켓 기준을 어긴다. 설치본(pyproject.toml:27·:16)의 5.25.0·2.5.0이 더 보수적이고 티켓 기준을 맞춘다. 그래서 설치본이 옳고 지적 대상이 아니다. 네 고정 버전이 transformers 요구 범위(tokenizers<0.24,>=0.23.1·safetensors>=0.8.0·huggingface-hub>=2.4.0) 안에 있음도 확인했다.

### (6) pytest 2회 + make_vectors --check — 통과

이미지 `mie:lab-a`, README 재현 서식(`--user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf`):

- `uv run pytest -m "not gpu"` 1회차: rc=0, 238 passed (10.53s)
- `uv run pytest -m "not gpu"` 2회차: rc=0, 238 passed (10.85s)
- `uv run python sim/make_vectors.py --check`: rc=0
- 전체 238개 중 7개가 이 티켓의 신규 시험이다.

### LOW / INFO (지적 아님, 기록)

- INFO: transformers 5.25.0은 경과가 정확히 14일(2주)로 기준의 경계선에 있다. 기준은 충족하고 가장 빠른 적격판이라 적절하다.
- INFO: 저자 보고서「질문」의 메모 버전표 갱신 여부는 PL 결정 사안이지 코드 결함이 아니다.

### 넘릴 것

- ch01 태그에서 transformers를 본 의존성으로 옮길지(메모 Q3), `--table-out`에 write_table을 연결할지, config_only 처리는 ch04 Qwen 항목용 — 모두 저자 보고서와 같다.

### merge 시 겹칠 파일

- docs/reviews/lab-a.md: 이 독립 확인 r1 절을 더해 커밋한다(여기서만).
- 그 밖의 변경 파일(ci.yml, mie/models.py, mie/report.py, pyproject.toml, uv.lock, tests/test_models.py, tests/test_report.py)은 F42 범위라 ch01 등 다른 창과 겹치지 않는다.

### 안 한 것 / 검증하지 못한 것

- CI를 실제로 실행하지 못했다(push 금지). ci.yml은 test_ci_downloads_pinned_model(정적)과 M5 뮤턴트로만 확인했다. actions/cache·checkout의 SHA 고정 유효성은 태그 대조 보고서를 신뢰했다.
- arm64/aarch64 CPU 휠은 색인 존재만 확인하고 설치·실행하지 않았다. macOS 해석은 lock 기록만 확인했다.