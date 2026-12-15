"""ch02 엔진 순전파와 HF 기준 구현의 대조(fp32, SmolLM2-135M).

HF: transformers 5.25.0 AutoModelForCausalLM, attn_implementation="eager", output_hidden_states=True.
비교 위치(메모 4.5절): 임베딩 출력, 각 블록 출력, 최종 norm 뒤, 최종 로짓.

transformers 5.25.0의 hidden_states는 길이가 num_hidden_layers + 1이다.
실측(2026-12-15, 고정 입력): hidden_states[i]는 우리 hidden[i](i <= 29, 임베딩+블록 0~28 출력)와
:last는 최종 norm 뒤 값이고, 마지막 블록(29)의 블록 출력은 기록하지 않는다.
그래서 우리 hidden[0..29]를 hidden_states[0..29]와, 우리 hidden[31]을 hidden_states[30]과 대조한다.

허용 오차는 결정 Q6: 첫 실측 값을 상수로 박는다. 첫 실측(2026-12-15, fp32, transformers 5.25.0 eager,
이 파일의 고정 입력)은 hidden·logits 모두 최대 절대 오차 0.0(비트 단위 일치)이었다.
상세가 바뀌면 보고서 docs/reviews/lab-ch02.md에 새 실측을 적고 다시 승인을 받는다.
"""

from pathlib import Path

import pytest
import torch

from mie.config import ModelConfig
from mie.model.transformer import Transformer
from mie.models import snapshot
from mie.weights import load_weights

# 결정 Q6 첫 실측: hidden·logits 모두 0.0. 손으로 정한 상한이 아니라 측정값 그대로다.
HF_HIDDEN_TOL = 0.0
HF_LOGITS_TOL = 0.0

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
    # 우리 hidden: 임베딩 + 블록 30개 + 최종 norm 뒤 = 32개
    assert len(hidden) == cfg.num_hidden_layers + 2
    # HF hidden_states: 임베딩 + 블록 0~28 출력 + 최종 norm 뒤 = 31개(마지막 블록 출력은 생략)
    assert len(hf_out.hidden_states) == cfg.num_hidden_layers + 1
    worst = 0.0
    for i in range(cfg.num_hidden_layers):
        # ours[0] = 임베딩, ours[i] = 블록 i-1 출력(i = 1..29) ↔ hf[i]
        value = _max_abs(hidden[i], hf_out.hidden_states[i])
        worst = max(worst, value)
        print(f"layer {i}: max_abs={value:.3e}")
    final = _max_abs(hidden[cfg.num_hidden_layers + 1], hf_out.hidden_states[cfg.num_hidden_layers])
    worst = max(worst, final)
    print(f"final_norm: max_abs={final:.3e}")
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