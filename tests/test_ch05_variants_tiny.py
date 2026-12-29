"""ch05 모델 분기와 배치 prefill/decode를 축소 구성으로 대조한다."""

from pathlib import Path

import pytest
import torch

from mie.config import ModelConfig
from mie.generate import decode_step, prefill
from mie.kv.contiguous import ContiguousKVCache
from mie.model.variants import build_model


IDS = torch.tensor([[3, 17, 42, 5], [8, 21, 34, 55]])


def _tiny_engines(tmp_path: Path, model_type: str, *, seed: int = 0):
    """같은 seed의 HF 가중치를 우리 variants.py 모델과 HF eager에 넣는다."""
    if model_type == "qwen2":
        from transformers.models.qwen2 import Qwen2ForCausalLM
        from transformers.models.qwen2.configuration_qwen2 import Qwen2Config

        config = Qwen2Config(
            vocab_size=67,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-6,
            max_position_embeddings=64,
            rope_theta=10000.0,
            tie_word_embeddings=False,
            attention_bias=True,
        )
    elif model_type == "qwen3":
        from transformers.models.qwen3 import Qwen3ForCausalLM
        from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

        config = Qwen3Config(
            vocab_size=67,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=12,
            rms_norm_eps=1e-6,
            max_position_embeddings=64,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
            tie_word_embeddings=False,
            attention_bias=False,
        )
    else:
        raise ValueError(model_type)
    config._attn_implementation = "eager"
    torch.manual_seed(seed)
    hf = (Qwen2ForCausalLM if model_type == "qwen2" else Qwen3ForCausalLM)(config).float().eval()
    with torch.no_grad():
        for name, param in hf.named_parameters():
            if name.endswith("bias") or name.endswith(("self_attn.q_norm.weight", "self_attn.k_norm.weight")):
                param.normal_(0.0, 0.2)
    config.save_pretrained(tmp_path)
    cfg = ModelConfig.from_hf(tmp_path)
    weights = {key: value.detach().clone() for key, value in hf.state_dict().items()}
    ours = build_model(cfg, weights, model_type=model_type).float().eval()
    return cfg, ours, hf


@pytest.mark.parametrize("model_type", ["qwen2", "qwen3"])
def test_tiny_variant_logits_match_hf(tmp_path, model_type):
    cfg, ours, hf = _tiny_engines(tmp_path, model_type)
    ids = IDS[:1]
    with torch.no_grad():
        actual = ours(ids)
        expected = hf(ids).logits
    assert actual.shape == expected.shape == (1, ids.shape[1], cfg.vocab_size)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


def test_qwen2_projection_inputs_are_captured(tmp_path):
    cfg, ours, _hf = _tiny_engines(tmp_path, "qwen2")
    ids = IDS[:1]
    with torch.no_grad():
        logits, captured = ours(ids, return_projection_inputs=True)

    assert logits.shape == (1, ids.shape[1], cfg.vocab_size)
    assert len(captured) == cfg.num_hidden_layers
    for layer_inputs in captured:
        assert len(layer_inputs) == 3
        assert layer_inputs[0].shape == (1, ids.shape[1], cfg.hidden_size)
        assert layer_inputs[1].shape == (1, ids.shape[1], cfg.hidden_size)
        assert layer_inputs[2].shape == (1, ids.shape[1], cfg.hidden_size)


def test_batch_prefill_and_decode_match_full_hf_forward(tmp_path):
    cfg, ours, hf = _tiny_engines(tmp_path, "qwen3")
    cache = ContiguousKVCache(
        cfg, batch=2, dtype=torch.float32, impl="prealloc", max_seq=IDS.shape[1] + 1
    )
    with torch.no_grad():
        actual_prefill = prefill(ours, IDS, cache)
        expected_prefill = torch.cat([hf(IDS[i : i + 1]).logits for i in range(2)], dim=0)
        torch.testing.assert_close(actual_prefill, expected_prefill, rtol=1e-4, atol=1e-5)

        next_tokens = torch.tensor([6, 9])
        actual_decode = decode_step(ours, next_tokens, cache)
        full_ids = torch.cat([IDS, next_tokens[:, None]], dim=1)
        expected_decode = torch.cat(
            [hf(full_ids[i : i + 1]).logits[:, -1:] for i in range(2)], dim=0
        )
        torch.testing.assert_close(actual_decode, expected_decode, rtol=1e-4, atol=1e-5)


def test_batch_decode_rejects_a_different_batch_size(tmp_path):
    cfg, ours, _hf = _tiny_engines(tmp_path, "qwen3")
    cache = ContiguousKVCache(
        cfg, batch=2, dtype=torch.float32, impl="prealloc", max_seq=16
    )
    with pytest.raises(ValueError):
        prefill(ours, IDS[:1], cache)
    with pytest.raises(ValueError):
        decode_step(ours, torch.tensor([1]), cache)
