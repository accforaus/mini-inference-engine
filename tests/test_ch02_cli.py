"""ch02 CLI 시험: mie generate --engine, mie attn-dump.

- mie/cli.py: generate의 --engine mie|hf 선택, attn-dump 하위 명령.
- 메모 4.3절 시험 중 이 범위의 것: test_generate_engine_mie_matches_ch01,
  test_cli_attn_dump_rows_sum_to_one, test_cli_attn_dump_matches_hf_attentions.

모델을 받는 시험은 SmolLM2-135M(models.toml 고정 revision, 토큰 없이 내려받는다)을 쓴다.
CPU 조건: 스레드 4(CPU_THREADS), fp32. attn-dump 대조 허용 오차는 F73 규칙을 따른다
(tests/test_ch04_kv_equivalence.py의 CACHE_LOGIT_TOL과 같은 모양, 상세는 docs/reviews/lab-tol.md).
"""

import pytest
import torch

import mie.cli as cli
from mie.models import snapshot
from mie.tokenizer import Tokenizer


def _generate_ids(capsys, engine):
    """generate --engine <엔진>을 greedy로 돌려받고 뽑힌 토큰 id 목록을 반환한다."""
    rc = cli.main(["generate", "--engine", engine, "--max-new-tokens", "16", "--show-ids"])
    assert rc == 0
    lines = capsys.readouterr().out.strip().splitlines()
    ids = []
    for line in lines:
        if line.startswith("new_tokens:"):
            assert int(line.split(": ", 1)[1]) == 16
            continue
        token_id, token_str = line.split("\t")
        assert token_str
        ids.append(int(token_id))
    assert len(ids) == 16
    return ids


def test_generate_engine_mie_matches_ch01(capsys):
    # --engine mie(우리 엔진)와 --engine hf(기존 경로)의 greedy 토큰열이 같다(fp32).
    mie_ids = _generate_ids(capsys, "mie")
    hf_ids = _generate_ids(capsys, "hf")
    assert mie_ids == hf_ids


def test_cli_attn_dump_rows_sum_to_one(capsys):
    # attn-dump 표의 행 합이 1. 표는 프롬프트 토큰 수 × 프롬프트 토큰 수(full matrix,
    # vectors/attention_matrix.json의 expected.probs와 같은 형식)이고, causal이라
    # 위치 pos의 행에서 pos+1 이후 키는 정확히 0이다.
    rc = cli.main(["attn-dump", "--layer", "0", "--head", "0",
                   "--prompt", "KV caching speeds up decoding"])
    assert rc == 0
    lines = capsys.readouterr().out.strip().splitlines()
    header = lines[0].split("\t")
    assert header == ["layer", "0", "head", "0"]
    rows = [line.split("\t") for line in lines[1:]]
    assert rows  # 행이 하나도 없으면 시험할 것이 없다
    seq = len(rows)
    for pos, row in enumerate(rows):
        assert int(row[0]) == pos
        values = [float(v) for v in row[1].split()]
        assert len(values) == seq
        assert all(v == 0.0 for v in values[pos + 1:])
        assert abs(sum(values) - 1.0) <= 1e-9


# attn-dump 값과 HF 어텐션 확률의 대조 허용 오차는 F73 규칙을 따른다
# (결정 Q6 「첫 실측 값을 그대로」를 대체한다, test_ch04_kv_equivalence.py의
# CACHE_LOGIT_TOL과 같은 모양): (a) eps_fp32 × 확률 크기 × 레이어 수, (b) 2 × 스캔
# 실측 최댓값 중 큰 쪽. (a) 근거: 각 레이어의 어텐션 확률은 이전 레이어까지 쌓인
# fp32 섭동에 의존하고, softmax 출력은 [0, 1]이라 크기는 1.0으로 둔다. (b)는 기계
# 간 변이를 실측 분포의 2배 여유로 덮는다.
# 스캔(2026-12-15, 컨테이너 mie:lab-tol, torch 2.15.0+cpu, 시험과 같은 흐름, 설정당 2회):
# attn-dump 확률 행렬과 HF eager 어텐션의 최대 절대 오차, 쌍 (0,0)·(0,1)·(17,5) 중 최댓값.
#   threads=1:  1.665770787973031e-07    threads=2:  1.1754367534866361e-07
#   threads=4:  1.1754367534866361e-07   threads=32: 1.1754367534866361e-07
# 같은 설정의 2회 값은 모두 동일하다. 기존 값(1.175437e-07)은 스레드 4 첫 실측
# 그대로라 스레드 1에서 실패했다(run A). 뮤턴트(마스크 한 칸 밀기 0.94, 스케일에
# 제곱근 빠뜨리기 0.65)는 새 상한보다 5자릿수 이상 커서 여전히 잡힌다.
# 상세는 docs/reviews/lab-tol.md에 적는다.
ATT_EPS_F32 = 2.0 ** -23  # torch.finfo(torch.float32).eps
ATT_PROB_SCALE = 1.0  # softmax 출력은 [0, 1]에 묶인다
ATT_N_LAYERS = 30  # SmolLM2-135M num_hidden_layers
ATT_LOCAL_SCAN_WORST = 1.665770787973031e-07  # 스레드 1·2·4·32 스캔 최댓값(threads=1)
HF_ATTN_TOL = max(ATT_EPS_F32 * ATT_PROB_SCALE * ATT_N_LAYERS, 2 * ATT_LOCAL_SCAN_WORST)
assert HF_ATTN_TOL == 3.5762786865234375e-06  # 계산값을 상수로 고정했는지 확인


def test_hf_attn_tol_follows_f73_rule():
    # F73 규칙: 허용 오차 = (a) eps_fp32 × 확률 크기 × 레이어 수, (b) 2 × 스캔 실측
    # 최댓값 중 큰 쪽. 스캔 표의 모든 값이 허용 오차 안에 들어야 한다.
    # == 단언은 CACHE_LOGIT_TOL 쪽과 같은 이유로 넣었다: 계수만 바꾸고 모듈 고정
    # 단언까지 같이 고치면 >= 단언만으로는 상한을 키운 뮤턴트를 못 잡는다.
    bound = max(ATT_EPS_F32 * ATT_PROB_SCALE * ATT_N_LAYERS, 2 * ATT_LOCAL_SCAN_WORST)
    assert HF_ATTN_TOL >= bound, f"HF_ATTN_TOL {HF_ATTN_TOL}가 규칙 상한 {bound} 미만"
    assert HF_ATTN_TOL == bound, (
        f"HF_ATTN_TOL {HF_ATTN_TOL}가 규칙 값 max(a, b) {bound}과 다름"
        " — 상한을 키우거나 줄이는 방향 모두 금지")

# 대조할 (layer, head) 쌍. SmolLM2-135M은 q 헤드 9개, kv 헤드 3개(그룹 크기 3)라
# 헤드 0·1은 kv 헤드 0을 공유하고, 헤드 5는 kv 헤드 1을 본다.
ATTN_DUMP_PROMPT = "KV caching speeds up decoding"
ATTN_DUMP_PAIRS = [(0, 0), (0, 1), (17, 5)]


def _run_attn_dump(capsys, layer, head):
    """attn-dump을 돌려받고 표준 출력의 확률 행렬을 float64 텐서로 받는다."""
    rc = cli.main(["attn-dump", "--layer", str(layer), "--head", str(head),
                   "--prompt", ATTN_DUMP_PROMPT])
    assert rc == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].split("\t") == ["layer", str(layer), "head", str(head)]
    rows = [line.split("\t") for line in lines[1:]]
    assert rows
    seq = len(rows)
    matrix = []
    for pos, row in enumerate(rows):
        assert int(row[0]) == pos
        values = [float(v) for v in row[1].split()]
        assert len(values) == seq
        matrix.append(values)
    return torch.tensor(matrix, dtype=torch.float64)


@pytest.fixture(scope="module")
def hf_attention_model():
    path = snapshot("smollm2-135m")
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(path, attn_implementation="eager").float().eval()


def test_cli_attn_dump_matches_hf_attentions(capsys, hf_attention_model):
    # attn-dump이 요청한 층·헤드의 확률 행렬이 HF eager 모델의 attentions[L][0, H]와
    # 같은 입력에서 허용 오차 안에서 같다. 행 합만 보는 시험은 층·헤드를 미는 구현도
    # 통과하므로, 요청한 값인지 근원(HF)까지 대조한다. (0, 0)과 (0, 1)은 같은 kv
    # 그룹(헤드 0·1 → kv 헤드 0) 안의 다른 q 헤드이고, (17, 5)는 다른 kv 그룹(헤드 5
    # → kv 헤드 1)이라 kv 헤드가 틀리면 값이 어긋난다.
    path = snapshot("smollm2-135m")
    tokenizer = Tokenizer.from_pretrained(path)
    ids = torch.tensor([tokenizer.encode(ATTN_DUMP_PROMPT)])
    with torch.no_grad():
        attentions = hf_attention_model(ids, output_attentions=True).attentions
    matrices = {}
    for layer, head in ATTN_DUMP_PAIRS:
        got = _run_attn_dump(capsys, layer, head)
        want = attentions[layer][0, head].double()
        assert want.shape == got.shape
        diff = float((want - got).abs().max())
        assert diff <= HF_ATTN_TOL, f"layer {layer} head {head}: max_abs={diff} > {HF_ATTN_TOL}"
        matrices[(layer, head)] = got
    # 같은 kv 그룹 안의 헤드 0·1도 q 투영이 달라 분포가 다르다. 두 행렬이 우연히 같으면
    # 헤드를 미는 구현을 이 시험이 잡지 못하므로, 값이 실제로 갈린다는 것을 함께 고정한다.
    same_group_diff = float((matrices[(0, 0)] - matrices[(0, 1)]).abs().max())
    assert same_group_diff > 1e-3, f"헤드 0·1의 행렬이 너무 비슷하다: {same_group_diff}"


def test_generate_engine_rejects_unknown_choice(capsys):
    # --engine은 mie, hf 외 값을 받으면 종료 코드 0이 아니다.
    with pytest.raises(SystemExit) as exc:
        cli.main(["generate", "--engine", "other", "--max-new-tokens", "1"])
    assert exc.value.code != 0
    assert "invalid choice" in capsys.readouterr().err


def test_engine_hf_with_cache_is_error(capsys):
    # --engine hf는 캐시 없는 생성만 받는다. 캐시 판·--timing·--report-kv는 우리 엔진이다.
    with pytest.raises(SystemExit) as exc:
        cli.main(["generate", "--engine", "hf", "--cache", "--max-new-tokens", "1"])
    assert exc.value.code != 0
    assert "캐시 없는 생성" in capsys.readouterr().err