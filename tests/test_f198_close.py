"""F198 PL 결정이 요구하는 순전파 비변경 계약을 고정한다."""

import gc
import inspect
import weakref

import pytest
import torch
import torch.nn.functional as F

from mie.config import ModelConfig
from mie.model.attention import attention_naive
from mie.model.layers import apply_rope, rope_cos_sin
from mie.model.variants import build_model


IDS = torch.tensor([[3, 17, 42, 5], [8, 21, 34, 55]])
MODEL_TYPES = ("llama", "qwen2", "qwen3")


def _config(model_type):
    return ModelConfig(
        vocab_size=67,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        max_position_embeddings=64,
        qk_norm=model_type == "qwen3",
        attention_bias=model_type == "qwen2",
    )


def _weights(cfg, model_type, seed):
    torch.manual_seed(seed)
    weights = {
        "model.embed_tokens.weight": torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.1,
        "model.norm.weight": torch.randn(cfg.hidden_size) * 0.1 + 1.0,
        "lm_head.weight": torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.1,
    }
    for layer in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{layer}."
        weights[prefix + "input_layernorm.weight"] = torch.randn(cfg.hidden_size) * 0.1 + 1.0
        weights[prefix + "post_attention_layernorm.weight"] = torch.randn(cfg.hidden_size) * 0.1 + 1.0
        weights[prefix + "self_attn.q_proj.weight"] = torch.randn(
            cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size) * 0.1
        weights[prefix + "self_attn.k_proj.weight"] = torch.randn(
            cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size) * 0.1
        weights[prefix + "self_attn.v_proj.weight"] = torch.randn(
            cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size) * 0.1
        weights[prefix + "self_attn.o_proj.weight"] = torch.randn(
            cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim) * 0.1
        weights[prefix + "mlp.gate_proj.weight"] = torch.randn(
            cfg.intermediate_size, cfg.hidden_size) * 0.1
        weights[prefix + "mlp.up_proj.weight"] = torch.randn(
            cfg.intermediate_size, cfg.hidden_size) * 0.1
        weights[prefix + "mlp.down_proj.weight"] = torch.randn(
            cfg.hidden_size, cfg.intermediate_size) * 0.1
        if cfg.attention_bias:
            for name, size in (("q", cfg.num_attention_heads * cfg.head_dim),
                               ("k", cfg.num_key_value_heads * cfg.head_dim),
                               ("v", cfg.num_key_value_heads * cfg.head_dim)):
                weights[prefix + f"self_attn.{name}_proj.bias"] = torch.randn(size) * 0.1
        if cfg.qk_norm:
            weights[prefix + "self_attn.q_norm.weight"] = torch.randn(cfg.head_dim) * 0.1 + 1.0
            weights[prefix + "self_attn.k_norm.weight"] = torch.randn(cfg.head_dim) * 0.1 + 1.0
    return weights


def _model(model_type):
    cfg = _config(model_type)
    seed = 7300 + MODEL_TYPES.index(model_type)
    return build_model(cfg, _weights(cfg, model_type, seed), model_type=model_type).float().eval()


def _reference_block_forward(block, x, cos, sin):
    """수집 인자 없이 기준 블록 순전파를 다시 적은 참조 구현."""
    batch, seq, _ = x.shape
    cfg = block.cfg
    h = block.input_norm(x)
    q = F.linear(h, block.q_weight, getattr(block, "q_bias", None)).view(
        batch, seq, cfg.num_attention_heads, cfg.head_dim
    ).transpose(1, 2)
    k = F.linear(h, block.k_weight, getattr(block, "k_bias", None)).view(
        batch, seq, cfg.num_key_value_heads, cfg.head_dim
    ).transpose(1, 2)
    v = F.linear(h, block.v_weight, getattr(block, "v_bias", None)).view(
        batch, seq, cfg.num_key_value_heads, cfg.head_dim
    ).transpose(1, 2)
    if cfg.qk_norm:
        q = block.q_norm(q)
        k = block.k_norm(k)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)
    attn = attention_naive(q, k, v, causal=True)
    attn = attn.transpose(1, 2).reshape(
        batch, seq, cfg.num_attention_heads * cfg.head_dim
    )
    x = x + F.linear(attn, block.o_weight)
    ffn_input = block.post_norm(x)
    return x + block.mlp(ffn_input)


def _reference_forward(model, ids):
    cfg = model.cfg
    x = model.embed_weight[ids]
    positions = torch.arange(ids.shape[1], device=x.device)
    cos, sin = rope_cos_sin(
        positions, cfg.head_dim, cfg.rope_theta, dtype=x.dtype,
    )
    for block in model.blocks:
        x = _reference_block_forward(block, x, cos, sin)
    x = model.final_norm(x)
    return F.linear(x, model.lm_head_weight)


def test_projection_collection_baseline_test_does_not_pin_float_hash():
    source = inspect.getsource(test_projection_collection_off_matches_baseline_bitwise)
    assert ".hexdigest()" not in source
    assert "torch.equal" in source


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_projection_collection_off_matches_baseline_bitwise(model_type):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = _model(model_type)
        with torch.no_grad():
            without_collection = model(IDS)
            with_collection, _projection_inputs = model(
                IDS, return_projection_inputs=True,
            )
    finally:
        torch.set_num_threads(previous_threads)
    assert torch.equal(without_collection, with_collection)


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_projection_collection_off_matches_reference_block_forward(model_type):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = _model(model_type)
        with torch.no_grad():
            actual = model(IDS)
            expected = _reference_forward(model, IDS)
    finally:
        torch.set_num_threads(previous_threads)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_projection_collection_off_does_not_retain_block_outputs(model_type):
    model = _model(model_type)
    refs = []
    handles = []

    def capture_output(_module, _args, output):
        refs.append(weakref.ref(output))

    for block in model.blocks:
        handles.append(block.register_forward_hook(capture_output))
    try:
        for _ in range(2):
            with torch.no_grad():
                logits = model(IDS)
            del logits
            gc.collect()
    finally:
        for handle in handles:
            handle.remove()
    gc.collect()
    assert not [ref for ref in refs if ref() is not None]
