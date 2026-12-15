"""ch02 엔진 순전파와 HF 기준 구현의 대조(fp32, SmolLM2-135M).

HF: transformers 5.25.0 AutoModelForCausalLM, attn_implementation="eager", output_hidden_states=True.
비교 위치: 임베딩 출력, 각 블록 출력, 최종 norm 뒤(=h.hidden_states 전체), 최종 로짓.
허용 오차는 결정 Q6: 첫 실측 값을 상수로 박는다(손으로 정한 상한 아님).
첫 실측 기록: kb 보고서 docs/reviews/lab-ch02.md 「HF 레이어별 첫 실측」.
"""

from pathlib import Path

import pytest
import torch

from mie.config import ModelConfig
from mie.model.transformer import Transformer
from mie.models import snapshot
from mie.weights import load_weights

# 결정 Q6: 첫 실측 최대 절대 오차(레이어별 최대는 hidden, 로짓은 logits).
# 고정 입력 IDS, fp32, transformers 5.25.0 eager. 값이 바뀌면 보고서에 새 실측을 적고 리뷰에서 다시 승인받는다.
HF_HIDDEN_TOL = 1e-5
HF_LOGITS_TOL = 1e-5

# 고정 입력. 어휘 목록에 없는 임의의 토큰 번호라도 무관하다(8토큰, vocab_size=49152 안).
IDS = torch.tensor([[1, 499, 29892, 3189, 492, 960, 29892, 311]])


@pytest.fixture(scope="module")
def engines():
    path = snapshot("smollm2-135m")
    cfg = ModelConfig.from_hf(path)
    ours = Transformer(cfg, load_weights(path, cfg, dtype=torch.float32)).eval()
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(path, attn_implementation="eager").float().eval()
    return cfg, ours, hf


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    assert a.shape == b.shape, f"shape 불일치: {a.shape} vs {b.shape}"
    return torch.max(torch.abs(a - b)).item()


def test_model_vs_hf_hidden_per_layer_fp32(engines):
    # 레이어마다 hidden state 최대 절대 오차가 허용 오차 이하. 레이어별 값을 출력한다(실습 1단계).
    cfg, ours, hf = engines
    with torch.no_grad():
        logits, hidden = ours(IDS, return_hidden=True)
        hf_out = hf(IDS, output_hidden_states=True)
    # hidden_states: 임베딩 출력 + 블록 출력 30개 + 최종 norm 뒤 = 32개
    assert len(hidden) == cfg.num_hidden_layers + 2
    assert len(hidden) == len(hf_out.hidden_states)
    worst = 0.0
    for i, (ours_h, hf_h) in enumerate(zip(hidden, hf_out.hidden_states)):
        value = _max_abs(ours_h, hf_h)
        worst = max(worst, value)
        print(f"layer {i}: max_abs={value:.3e}")
    assert worst <= HF_HIDDEN_TOL, f"레이어별 최대 오차 {worst} > {HF_HIDDEN_TOL}"


def test_model_vs_hf_logits_fp32(engines):
    # 최종 로짓 최대 절대 오차가 허용 오차 이하.
    cfg, ours, hf = engines
    with torch.no_grad():
        logits = ours(IDS)
        hf_logits = hf(IDS).logits
    value = _max_abs(logits, hf_logits)
    print(f"logits: max_abs={value:.3e}")
    assert value <= HF_LOGITS_TOL