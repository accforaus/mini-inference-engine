"""ch04 Qwen3 최소 지원과 GPU 진입점 시험(메모 6.3, 티켓 F55).

test_qwen3_tiny_random_matches_hf: 작은 무작위 Qwen3 config으로 HF eager와 레이어별 대조.
가중치를 받지 않는다. HF 쪽도 같은 무작위 가중치로 만든다(같은 seed, 같은 state dict를 우리 모델에 넣는다).
허용 오차는 결정 Q6: 첫 실측 값을 상수로 박는다. 손으로 정한 상한이 아니다.
첫 실측 상세는 docs/reviews/lab-ch04-qwen.md에 적는다.

alloc delta 시험은 CPU에서 돈다(cuda unavailable과 record 모양).
test_alloc_delta_close_to_formula_gpu는 @pytest.mark.gpu라 기본 선택(-m "not gpu")에서 빠진다.
"""

import json
import re
import sys
from pathlib import Path

import pytest
import torch

from mie.config import ModelConfig
from mie.model.transformer import Transformer

ROOT = Path(__file__).resolve().parent.parent
QWEN3_8B_FIXTURE = ROOT / "tests" / "fixtures" / "configs" / "qwen3-8b"

# 결정 Q6 첫 실측: fp32 로짓 최대 절대 오차 0.0(비트 단위 일치, 2026-12-15, transformers 5.25.0 eager).
# 손으로 정한 상한이 아니라 측정값 그대로다. 상세는 docs/reviews/lab-ch04-qwen.md에 적는다.
QWEN3_TINY_LOGITS_TOL = 0.0
# 결정 Q6 첫 실측(수정 1에서 추가): 레이어별 hidden 최대 절대 오차. 측정값 그대로다.
QWEN3_TINY_HIDDEN_TOL = 0.0

IDS = torch.tensor([[3, 17, 42, 5, 60, 1]])


def _tiny_engines(tmp_path: Path, *, seed: int = 0):
    """작은 무작위 Qwen3 모델 하나를 우리 엔진과 HF eager 두 판으로 만든다.

    config은 메모 6.3 그대로: 레이어 2, 명시 head_dim이 hidden/heads(16)와 다르고(24),
    rope_parameters로 θ를 10000이 아닌 값(1000000)으로 명시한다.
    q_norm/k_norm은 HF 기본값(모두 1)이 아닌 무작위 값으로 둔다.
    """
    from transformers.models.qwen3 import Qwen3ForCausalLM
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    config = Qwen3Config(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=24,
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0},
        tie_word_embeddings=False,  # 묶이지 않은 LM head(Qwen3-8B와 같다)
        attention_bias=False,       # Qwen3-8B fixture와 같다
    )
    config._attn_implementation = "eager"
    torch.manual_seed(seed)
    hf = Qwen3ForCausalLM(config).float().eval()
    with torch.no_grad():
        for name, param in hf.named_parameters():
            if name.endswith(("self_attn.q_norm.weight", "self_attn.k_norm.weight")):
                param.normal_(0.0, 0.5)
    config.save_pretrained(tmp_path)
    cfg = ModelConfig.from_hf(tmp_path)
    weights = {key: value.detach().clone() for key, value in hf.state_dict().items()}
    ours = Transformer(cfg, weights).float().eval()
    return cfg, ours, hf


def test_qwen3_tiny_random_matches_hf(tmp_path):
    cfg, ours, hf = _tiny_engines(tmp_path)
    assert cfg.qk_norm is True
    assert cfg.head_dim == 24
    with torch.no_grad():
        logits, hidden = ours(IDS, return_hidden=True)
        hf_out = hf(IDS, output_hidden_states=True)
    assert logits.shape == hf_out.logits.shape == (1, IDS.shape[1], cfg.vocab_size)
    value = torch.max(torch.abs(logits - hf_out.logits)).item()
    print(f"qwen3-tiny logits: max_abs={value:.3e}")
    assert value <= QWEN3_TINY_LOGITS_TOL, f"max_abs {value} > 허용 오차 {QWEN3_TINY_LOGITS_TOL}"
    # 레이어별 대조(메모 6.3). ch02의 test_model_vs_hf_hidden_per_layer_fp32와 같은 자리 대응.
    # 우리 hidden: 임베딩 + 블록 2개 + 최종 norm 뒤 = L+2개.
    # HF hidden_states: 임베딩 + 블록 0 출력 + 최종 norm 뒤 = L+1개(마지막 블록 출력은 생략).
    assert len(hidden) == cfg.num_hidden_layers + 2
    assert len(hf_out.hidden_states) == cfg.num_hidden_layers + 1
    worst = 0.0
    for i in range(cfg.num_hidden_layers):
        # ours[0] = 임베딩, ours[i] = 블록 i-1 출력(i = 1..L-1) ↔ hf[i]
        layer = torch.max(torch.abs(hidden[i] - hf_out.hidden_states[i])).item()
        worst = max(worst, layer)
        print(f"qwen3-tiny layer {i}: max_abs={layer:.3e}")
    final = torch.max(
        torch.abs(hidden[cfg.num_hidden_layers + 1] - hf_out.hidden_states[cfg.num_hidden_layers])
    ).item()
    worst = max(worst, final)
    print(f"qwen3-tiny final_norm: max_abs={final:.3e}")
    assert worst <= QWEN3_TINY_HIDDEN_TOL, f"레이어별 최대 오차 {worst} > 허용 오차 {QWEN3_TINY_HIDDEN_TOL}"


def test_qwen3_qk_norm_before_rope(tmp_path):
    cfg, ours, hf = _tiny_engines(tmp_path)
    with torch.no_grad():
        random_logits = ours(IDS)
        hf_logits = hf(IDS).logits
    # q_norm/k_norm을 HF 기본 초기값(모두 1)으로 바꾼 두 번째 우리 모델.
    ones_weights = {
        key: (torch.ones_like(value) if key.endswith(("self_attn.q_norm.weight", "self_attn.k_norm.weight")) else value)
        for key, value in hf.state_dict().items()
    }
    ones_model = Transformer(cfg, dict(ones_weights)).float().eval()
    with torch.no_grad():
        ones_logits = ones_model(IDS)
    # (1) 항등이 아닌 q_norm이면 출력이 바뀌어야 한다.
    changed = torch.max(torch.abs(random_logits - ones_logits)).item()
    print(f"qk_norm non-identity: max_abs change={changed:.3e}")
    assert changed > 0.0
    # (2) 적용 위치가 RoPE 앞이다. HF는 RoPE 앞에 q_norm을 적용하므로,
    # 무작위 q_norm에서도 우리 출력이 HF와 맞으면 같은 순서라는 실측이다.
    # (RoPE 뒤에 적용하면 이 일치가 깨진다.)
    value = torch.max(torch.abs(random_logits - hf_logits)).item()
    print(f"qk_norm before rope vs HF: max_abs={value:.3e}")
    assert value <= QWEN3_TINY_LOGITS_TOL


# 우리 엔진이 읽는 HF 이름. mie/model/transformer.py의 _Block과 같은 집합이어야 한다.
TOP_LEVEL_KEYS = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
BLOCK_KEYS = {
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
    "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
    "input_layernorm.weight", "post_attention_layernorm.weight",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
}


def test_qwen3_8b_weight_names_cover_index():
    index = json.loads((QWEN3_8B_FIXTURE / "model.safetensors.index.json").read_text())
    cfg = ModelConfig.from_hf(QWEN3_8B_FIXTURE)
    unknown = []
    for key in index["weight_map"]:
        if key in TOP_LEVEL_KEYS:
            continue
        match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", key)
        if match is None or int(match.group(1)) >= cfg.num_hidden_layers or match.group(2) not in BLOCK_KEYS:
            unknown.append(key)
    assert unknown == [], f"우리 이름 대응에 없는 키: {unknown[:5]}"


def test_alloc_delta_cuda_unavailable_errors(monkeypatch, capsys):
    import mie.models

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _no_snapshot(*args, **kwargs):
        raise AssertionError("장치 확인 전에 모델을 읽으면 안 된다")

    monkeypatch.setattr(mie.models, "snapshot", _no_snapshot)

    from bench.run_ch04_alloc_delta import main

    rc = main(["--model", "qwen3-8b", "--device", "cuda", "--seq", "8", "--json"])
    captured = capsys.readouterr()
    assert rc != 0
    lines = captured.err.strip().splitlines()
    assert len(lines) == 1 and "cuda" in lines[0], f"이유 한 줄이 아니다: {captured.err!r}"
    assert captured.out == ""


def test_alloc_delta_record_shape():
    from bench.run_ch04_alloc_delta import alloc_delta_record

    # 등차수열 29개에 뾰족한 하나: 평균(약 34394.7)과 중앙값(1101.5)이 다르다.
    # 등차수열은 평균과 중앙값이 같아서 value에 평균을 넣어도 통과하므로,
    # 평균·중앙값이 다른 표본으로 중앙값 계약을 고정한다.
    deltas = [1000 + 7 * i for i in range(29)] + [1_000_000]
    record = alloc_delta_record(deltas)
    assert set(record) == {"value", "stats"}
    stats = record["stats"]
    assert stats["n"] == 30
    assert {"min", "max", "p50", "p95"} <= set(stats)
    assert stats["p50"] == record["value"]
    assert record["value"] != sum(deltas) / len(deltas), "value가 평균이면 중앙값 계약이 깨진다"
    line = json.dumps(record, ensure_ascii=False)
    assert "\n" not in line
    assert json.loads(line) == record


def test_attention_bias_checkpoint_errors(tmp_path):
    # .bias 가드는 목표 목록 밖 추가 코드지만 이 시험으로 고정한다.
    # attention_bias=true 체크포인트의 투영 바이어스를 조용히 빼고 계산하면
    # HF와 어긋난 값이 나오므로, 블록 생성에서 명시 오류로 끝나야 한다.
    cfg, _, hf = _tiny_engines(tmp_path)
    weights = {key: value.detach().clone() for key, value in hf.state_dict().items()}
    weights["model.layers.0.self_attn.q_proj.bias"] = torch.zeros(
        cfg.num_attention_heads * cfg.head_dim
    )
    with pytest.raises(NotImplementedError):
        Transformer(cfg, weights)


@pytest.mark.gpu
def test_alloc_delta_close_to_formula_gpu():
    """GPU 전용(메모 6.4). 첫 글은 미측정이라 공식과의 근접 기준을 정하지 않는다.

    진입점을 Qwen3-8B로 돌려 record 모양과 값의 부호만 확인하고,
    KV 공식(mie.cost.memory.kv_bytes)과의 비를 출력한다. 근접 상한은
    첫 GPU 실측 뒤에 정한다(F55는 CPU만 돌린다).
    """
    import subprocess

    from mie.cost.memory import kv_bytes

    if not torch.cuda.is_available():
        pytest.skip("CUDA 장치 없음")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "bench" / "run_ch04_alloc_delta.py"),
         "--model", "qwen3-8b", "--device", "cuda", "--dtype", "bf16",
         "--seq", "1024", "--warmup", "3", "--repeat", "30", "--json"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    record = json.loads(proc.stdout.strip().splitlines()[-1])
    formula = kv_bytes(layers=36, kv_heads=8, head_dim=128, seq=1024, batch=1, dtype="bf16")
    # F86: 할당 측정에는 prealloc KV 캐시가 포함된다. 증가량은 KV 공식값 이상이다.
    # 공식과의 비는 출력만 하고 상한은 정하지 않는다(첫 GPU 실측 뒤에 정한다).
    assert record["value"] >= formula, (
        f"할당 증가량 {record['value']} B < KV 공식값 {formula} B")
    assert record["stats"]["n"] == 30
    print(f"alloc delta median={record['value']} B, KV formula={formula} B, ratio={record['value'] / formula:.3f}")