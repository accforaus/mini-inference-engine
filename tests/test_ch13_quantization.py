"""ch13 양자화 시험: RTN 정의, 그룹·축, 역양자화 위치, eval, CLI.

sim/quantization.py의 순수 Python 기준 구현과 mie/quantization.py(torch)를 대조하고,
K/V 스케일 축 바꾸기 대조, QuantizedTransformer의 int8 저장과 순전파 역양자화,
QuantizedKVCache의 int8 저장·실제 바이트 보고, mie quantize·eval ppl·
generate 확장(--weights, --kv-dtype)의 성공·실패 경로를 고정한다.
"""

import gc
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import mie.cli as cli
from mie.config import ModelConfig
from mie.cost.memory import kv_bytes_for
from mie.model.transformer import Transformer

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "configs"
SMOLLM2 = FIXTURES / "smollm2-135m" / "config.json"


def run_cli(*args, env=None):
    return subprocess.run(
        [sys.executable, "-m", "mie.cli", *args], capture_output=True, text=True, cwd=ROOT, env=env
    )


def tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=64, qk_norm=False, attention_bias=False,
    )


def tiny_weights(cfg: ModelConfig, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32) * 0.2

    embed = rand(cfg.vocab_size, cfg.hidden_size)
    weights = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": embed,  # 묶인 임베딩
    }
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        weights[p + "input_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[p + "post_attention_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[p + "self_attn.q_proj.weight"] = rand(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "self_attn.k_proj.weight"] = rand(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "self_attn.v_proj.weight"] = rand(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "self_attn.o_proj.weight"] = rand(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim)
        weights[p + "mlp.gate_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        weights[p + "mlp.up_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        weights[p + "mlp.down_proj.weight"] = rand(cfg.hidden_size, cfg.intermediate_size)
    return weights


def tiny_model(seed: int = 0) -> Transformer:
    cfg = tiny_cfg()
    return Transformer(cfg, tiny_weights(cfg, seed=seed)).eval()


class FakeTokenizer:
    """고정 토큰 열을 내는 가짜 토크나이저. encode가 text를 인자로 받아 정해진 목록을 낸다."""

    bos_id = 0
    eos_id = 2

    def __init__(self, ids=(1, 3, 4, 5, 6)):
        self._ids = list(ids)

    def encode(self, text):
        return list(self._ids)

    def decode(self, ids):
        return " ".join(f"t{t}" for t in ids)

    def token_strings(self, ids):
        return [f"t{t}" for t in ids]


# --- sim/quantization.py (순수 Python 기준 구현) ---


def test_sim_symmetric_rtn_definition_and_rounding_error():
    from sim.quantization import dequantize, quantize_rtn, quant_error

    values = [-1.0, -0.25, 0.0, 0.25, 0.5, 1.0]
    out = quantize_rtn(values, bits=8, group_size=128, scheme="symmetric")
    assert out["qmin"] == -127 and out["qmax"] == 127
    assert out["scale"] == [1.0 / 127.0]
    assert out["zero_point"] is None
    assert out["q"] == [-127, -32, 0, 32, 64, 127]
    assert out["dequantized"] == [q * out["scale"][0] for q in out["q"]]
    assert out["error"] == quant_error(values, out["dequantized"])
    assert out["error"][0] == out["dequantized"][0] - (-1.0)
    assert dequantize(out["q"], out["scale"], None, scheme="symmetric", group_size=128) == out["dequantized"]
    s = out["scale"][0]
    for original, reconstructed in zip(values, out["dequantized"]):
        assert abs(reconstructed - original) <= s / 2 + 1e-12


def test_sim_asymmetric_rtn_zero_point_sign_and_formula():
    from sim.quantization import dequantize, quantize_rtn

    out = quantize_rtn([-128.0, 0.0, 127.0], bits=8, group_size=128, scheme="asymmetric")
    assert out["qmin"] == -128 and out["qmax"] == 127
    assert out["scale"] == [1.0]
    assert out["zero_point"] == [0]
    assert out["q"] == [-128, 0, 127]
    assert out["dequantized"] == [-128.0, 0.0, 127.0]

    # 최솟값이 0이면 zero point는 음수다: z = round(-128 - xmin/s) = -128.
    out2 = quantize_rtn([0.0, 1.0, 2.0, 255.0], bits=8, group_size=128, scheme="asymmetric")
    assert out2["scale"] == [1.0]
    assert out2["zero_point"] == [-128]
    assert out2["q"][0] == -128 and out2["q"][-1] == 127
    for q, xhat in zip(out2["q"], out2["dequantized"]):
        assert xhat == (q - (-128)) * 1.0
    assert dequantize(out2["q"], out2["scale"], out2["zero_point"],
                      scheme="asymmetric", group_size=128) == out2["dequantized"]


def test_sim_group_boundary_partial_group_and_independent_scales():
    from sim.quantization import quantize_rtn

    values = [1.0, -1.0, 2.0, -2.0, 10.0, -10.0, 0.5, 0.25, 0.125, -0.125]
    out = quantize_rtn(values, bits=8, group_size=4, scheme="symmetric")
    assert len(out["scale"]) == 3
    assert out["scale"][0] == pytest.approx(2.0 / 127.0)
    assert out["scale"][1] == pytest.approx(10.0 / 127.0)
    # 마지막 부분 그룹(2개)은 그 두 값의 최댓값으로 스케일을 정한다.
    assert out["scale"][2] == pytest.approx(0.125 / 127.0)
    assert len(out["q"]) == len(values) == len(out["dequantized"])
    asym = quantize_rtn(values, bits=8, group_size=4, scheme="asymmetric")
    assert len(asym["scale"]) == 3 and len(asym["zero_point"]) == 3
    assert asym["scale"][0] == pytest.approx((2.0 - (-2.0)) / 255.0)
    assert asym["scale"][1] == pytest.approx((10.0 - (-10.0)) / 255.0)
    assert asym["scale"][2] == pytest.approx((0.125 - (-0.125)) / 255.0)


def test_sim_bits_parameter_changes_levels():
    from sim.quantization import quantize_rtn

    values = [-1.0, 0.5, 1.0]
    sym4 = quantize_rtn(values, bits=4, group_size=8, scheme="symmetric")
    assert sym4["qmax"] == 7 and sym4["qmin"] == -7
    assert max(abs(q) for q in sym4["q"]) == 7
    assert sym4["scale"] == [1.0 / 7.0]
    asym4 = quantize_rtn(values, bits=4, group_size=8, scheme="asymmetric")
    assert asym4["qmax"] == 7 and asym4["qmin"] == -8
    assert asym4["scale"][0] == pytest.approx(2.0 / 15.0)
    assert min(asym4["q"]) >= -8 and max(asym4["q"]) <= 7


def test_sim_zero_group_scale_is_one():
    from sim.quantization import quantize_rtn

    sym = quantize_rtn([0.0, 0.0, 0.0], bits=8, group_size=2, scheme="symmetric")
    assert sym["scale"] == [1.0, 1.0]
    assert sym["q"] == [0, 0, 0]
    asym = quantize_rtn([5.0, 5.0], bits=8, group_size=2, scheme="asymmetric")
    assert asym["scale"] == [1.0]
    assert asym["zero_point"] == [round(-128 - 5.0)]
    assert all(x == 5.0 for x in asym["dequantized"]) or all(
        abs(x - 5.0) <= 0.5 for x in asym["dequantized"])


def test_sim_histograms_and_distribution():
    from sim.quantization import error_histogram, quant_error, value_distribution

    edges = value_distribution([0.0, 1.0, 2.0, 3.0], bins=2)
    assert len(edges["edges"]) == 3 and edges["counts"] == [2, 2]
    assert edges["edges"][0] == 0.0 and edges["edges"][-1] == 3.0
    last = value_distribution([0.0, 1.0, 2.0], bins=2)
    assert sum(last["counts"]) == 3 and last["counts"][-1] >= 1  # 최댓값은 마지막 bin
    same = value_distribution([2.5, 2.5], bins=5)
    assert same == {"edges": [2.0, 3.0], "counts": [2]}
    errs = quant_error([1.0, 2.0, 3.0], [1.5, 1.0, 3.25])
    assert errs == [0.5, -1.0, 0.25]
    hist = error_histogram(errs, bins=3)
    assert len(hist["edges"]) == 4 and sum(hist["counts"]) == 3
    for bad in ([], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            value_distribution(bad)
        with pytest.raises(ValueError):
            error_histogram(bad)
    with pytest.raises(ValueError):
        value_distribution([1.0], bins=0)


def test_sim_rejects_bad_input():
    from sim.quantization import quantize_rtn

    for kwargs in (
        dict(bits=1), dict(bits=9), dict(bits=True), dict(group_size=0),
        dict(scheme="other"), dict(bits=8.0),
    ):
        args = dict(bits=8, group_size=4, scheme="symmetric")
        args.update(kwargs)
        with pytest.raises(ValueError):
            quantize_rtn([1.0, 2.0], **args)
    for vals in ([], [float("nan")], [float("inf")], [1, "2"]):
        with pytest.raises(ValueError):
            quantize_rtn(vals, bits=8, group_size=4, scheme="symmetric")


# --- mie/quantization.py (torch) ---


def test_torch_quantize_rtn_matches_sim_and_types():
    from mie.quantization import dequantize, quant_error, quantize_rtn
    from sim.quantization import quantize_rtn as sim_quantize

    values = [-1.0, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, -2.0]
    x = torch.tensor(values).reshape(2, 4)
    for scheme in ("symmetric", "asymmetric"):
        qt = quantize_rtn(x, group_size=4, scheme=scheme)
        sim = sim_quantize(values, bits=8, group_size=4, scheme=scheme)
        assert qt.q.dtype == torch.int8
        assert qt.scale.dtype == torch.float32
        assert qt.scheme == scheme and qt.group_size == 4 and qt.bits == 8
        assert tuple(qt.orig_shape) == (2, 4)
        assert qt.q.reshape(-1).tolist() == sim["q"]
        assert qt.scale.reshape(-1).tolist() == pytest.approx(sim["scale"])
        if scheme == "symmetric":
            assert qt.zero_point is None
        else:
            assert qt.zero_point.dtype == torch.int32
            assert qt.zero_point.reshape(-1).tolist() == sim["zero_point"]
        restored = dequantize(qt)
        assert restored.dtype == x.dtype and restored.shape == x.shape
        assert restored.reshape(-1).tolist() == pytest.approx(sim["dequantized"])
        err = quant_error(x, restored)
        # float32 역양자화 값을 기준으로 기대 오차를 계산한다(sim은 Python float64다).
        expected_err = restored.float() - x.float()
        assert torch.equal(err, expected_err)
        assert err.reshape(-1).tolist() == pytest.approx(
            expected_err.reshape(-1).tolist(), rel=1e-9, abs=1e-12)


def test_torch_and_sim_quant_error_exact_values_strict():
    from mie.quantization import quant_error
    from sim.quantization import quant_error as sim_quant_error

    original = [1.0, 2.0, 4.0]
    reconstructed = [1.5, 1.0, 3.25]
    expected = [0.5, -1.0, -0.75]
    assert sim_quant_error(original, reconstructed) == expected
    err = quant_error(torch.tensor(original), torch.tensor(reconstructed))
    assert err.tolist() == expected
    assert err.tolist() == pytest.approx(expected, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_torch_and_sim_reject_nonfinite_inputs(bad):
    from mie.quantization import quant_error, quantize_rtn
    from sim.quantization import quant_error as sim_quant_error
    from sim.quantization import quantize_rtn as sim_quantize

    for scheme in ("symmetric", "asymmetric"):
        with pytest.raises(ValueError):
            quantize_rtn(torch.tensor([1.0, bad, 2.0]), group_size=2, scheme=scheme)
        with pytest.raises(ValueError):
            sim_quantize([1.0, bad, 2.0], group_size=2, scheme=scheme)
    with pytest.raises(ValueError):
        quant_error(torch.tensor([1.0, bad]), torch.tensor([1.0, 2.0]))
    with pytest.raises(ValueError):
        quant_error(torch.tensor([1.0, 2.0]), torch.tensor([1.0, bad]))
    with pytest.raises(ValueError):
        sim_quant_error([1.0, bad], [1.0, 2.0])
    with pytest.raises(ValueError):
        sim_quant_error([1.0, 2.0], [1.0, bad])


def test_torch_asymmetric_zero_point_sign_and_boundaries():
    from mie.quantization import dequantize, quantize_rtn

    x = torch.tensor([[0.0, 1.0, 2.0, 255.0]])
    qt = quantize_rtn(x, group_size=128, scheme="asymmetric")
    assert qt.zero_point.tolist() == [[-128]]
    assert qt.scale.tolist() == [[1.0]]
    assert qt.q.tolist() == [[-128, -127, -126, 127]]
    restored = dequantize(qt)
    assert torch.allclose(restored, torch.tensor([[0.0, 1.0, 2.0, 255.0]]))
    # 대칭 경계는 ±127이다.
    sym = quantize_rtn(torch.tensor([[-1.0, 0.0, 1.0]]), group_size=128, scheme="symmetric")
    assert sym.q.tolist() == [[-127, 0, 127]]
    assert sym.scale.reshape(-1).tolist() == pytest.approx([1.0 / 127.0])
    # 양자화 dtype이 bf16이면 역양자화도 bf16으로 돌아온다.
    xb = torch.tensor([[-1.0, 0.5, 1.0]], dtype=torch.bfloat16)
    qb = quantize_rtn(xb, group_size=128, scheme="symmetric")
    assert qb.dtype == torch.bfloat16
    assert dequantize(qb).dtype == torch.bfloat16


def test_torch_error_bound_and_group_partial_last_dim():
    from mie.quantization import dequantize, quant_error, quantize_rtn

    x = torch.tensor([[i * 0.1 - 0.7 for i in range(130)], [0.0] * 128 + [400.0, 300.0]])
    qt = quantize_rtn(x, group_size=128, scheme="symmetric")
    assert qt.q.shape == (2, 130)
    assert qt.scale.shape == (2, 2)  # 각 행: 128 + 2(부분 그룹)
    restored = dequantize(qt)
    assert restored.shape == (2, 130)
    err = quant_error(x, restored)
    # 그룹별 스케일의 절반을 넘지 않는다(대칭·clip 없음).
    scale_expanded = qt.scale.repeat_interleave(128, dim=1)[:, :130]
    assert bool((err.abs() <= scale_expanded / 2 + 1e-5).all())
    # 마지막 부분 그룹(열 128,129)은 그 두 값만으로 스케일을 정한다.
    assert qt.scale[1, 1].item() == pytest.approx(400.0 / 127.0, rel=1e-6)
    assert qt.scale[0, 1].item() == pytest.approx(
        max(abs(x[0, 128].item()), abs(x[0, 129].item())) / 127.0, rel=1e-6)


def test_torch_zero_group_scale_one_and_invalid_inputs():
    from mie.quantization import dequantize, quantize_rtn

    qt = quantize_rtn(torch.zeros(2, 5), group_size=4, scheme="symmetric")
    assert torch.isfinite(qt.scale).all()
    assert qt.scale.tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert torch.equal(dequantize(qt), torch.zeros(2, 5))
    with pytest.raises(ValueError):
        quantize_rtn(torch.zeros(2, 2), group_size=0)
    with pytest.raises(ValueError):
        quantize_rtn(torch.zeros(2, 2), group_size=2, scheme="bad")
    with pytest.raises(ValueError):
        quantize_rtn(torch.zeros(0, 2), group_size=2)
    with pytest.raises(ValueError):
        from mie.quantization import quant_error
        quant_error(torch.zeros(2, 2), torch.zeros(3, 2))


# --- QuantizedTransformer / QuantizedTensor ---


def test_quantize_state_dict_preserves_shared_embedding_object():
    from mie.model.quantized import QuantizedTensor, dequantize_state_dict, quantize_state_dict

    cfg = tiny_cfg()
    weights = tiny_weights(cfg)
    q = quantize_state_dict(weights, scheme="symmetric", group_size=4)
    assert list(q) == list(weights)
    assert all(isinstance(v, QuantizedTensor) for v in q.values())
    assert q["lm_head.weight"] is q["model.embed_tokens.weight"]
    d = dequantize_state_dict(q)
    assert list(d) == list(weights)
    assert d["lm_head.weight"] is d["model.embed_tokens.weight"]
    assert d["lm_head.weight"].dtype == torch.float32
    assert d["lm_head.weight"].shape == weights["lm_head.weight"].shape


def _storage_bytes(tensors):
    seen = set()
    total = 0
    for tensor in tensors:
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        total += tensor.numel() * tensor.element_size()
    return total


def _quantized_tensors(state):
    for qt in state.values():
        yield qt.q
        yield qt.scale
        if qt.zero_point is not None:
            yield qt.zero_point


def test_quantized_transformer_stores_only_quantized_and_dequantizes_in_forward(monkeypatch):
    from mie.cost.memory import weight_bytes
    from mie.model import quantized as qmod
    from mie.quantization import quantized_weight_bytes

    cfg = tiny_cfg()
    weights = tiny_weights(cfg)
    unique = len({id(w) for w in weights.values()})
    reference_state = qmod.quantize_state_dict(weights, scheme="symmetric", group_size=4)
    reference = Transformer(
        cfg, qmod.dequantize_state_dict(reference_state)).eval()
    calls = {"n": 0}
    original = qmod.QuantizedTensor.dequantize

    def counting(self):
        calls["n"] += 1
        return original(self)

    monkeypatch.setattr(qmod.QuantizedTensor, "dequantize", counting)
    model = qmod.QuantizedTransformer(cfg, weights, scheme="symmetric", group_size=4).eval()
    assert calls["n"] == 0  # 초기화 때 역양자화하지 않는다
    del weights
    gc.collect()

    assert model.cfg == cfg and model.dtype == torch.float32 and model.device.type == "cpu"
    assert not hasattr(model, "model")
    assert list(model.parameters()) == [] and list(model.buffers()) == []
    state = model._quantized
    for qt in state.values():
        assert qt.q.dtype == torch.int8
        assert qt.scale.dtype == torch.float32
        assert qt.zero_point is None or qt.zero_point.dtype == torch.int32
    retained = _storage_bytes(_quantized_tensors(state))
    assert retained == quantized_weight_bytes(cfg, scheme="symmetric", group_size=4)
    assert retained < weight_bytes(cfg, dtype="fp32")

    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        a = model(ids)
        mid = _storage_bytes(_quantized_tensors(state))
        b = model.forward(ids)
        expected = reference(ids)
    assert calls["n"] == 2 * unique  # 순전파마다 임시로 역양자화한다
    assert mid == retained and _storage_bytes(_quantized_tensors(state)) == retained
    assert a.shape == (1, 3, cfg.vocab_size)
    assert torch.equal(a, b)
    assert torch.equal(a, expected)


# --- mie/kv_quant.py ---


def test_quantize_symmetric_axes_shapes_and_dtypes():
    from mie.kv_quant import dequantize_k, dequantize_symmetric, dequantize_v, quantize_k, quantize_symmetric, quantize_v

    x = torch.randn(2, 2, 3, 4)
    qc, sc = quantize_k(x)  # 기본 channel: dim=2
    assert qc.dtype == torch.int8 and sc.dtype == torch.float32
    assert sc.shape == (2, 2, 1, 4)
    qt, st = quantize_k(x, axis="token")  # dim=3
    assert st.shape == (2, 2, 3, 1)
    vq, vs = quantize_v(x)  # 기본 token: dim=3
    assert vs.shape == (2, 2, 3, 1)
    assert torch.equal(vq, qt) and torch.equal(vs, st)
    vc, vcs = quantize_v(x, axis="channel")
    assert vcs.shape == (2, 2, 1, 4)
    assert torch.equal(vc, qc) and torch.equal(vcs, sc)

    restored = dequantize_k(qc, sc)
    assert restored.dtype == torch.float32 and restored.shape == x.shape
    assert torch.equal(dequantize_v(vq, vs), dequantize_k(qt, st))
    bf = dequantize_symmetric(qc, sc, dtype=torch.bfloat16)
    assert bf.dtype == torch.bfloat16
    assert dequantize_k(qc, sc, axis="channel", dtype=torch.bfloat16).dtype == torch.bfloat16

    q0, s0 = quantize_symmetric(torch.zeros(1, 1, 2, 3), dim=2)
    assert torch.isfinite(s0).all() and (s0 == 1.0).all() and (q0 == 0).all()
    assert torch.equal(dequantize_symmetric(q0, s0), torch.zeros(1, 1, 2, 3))


def test_kv_axis_swap_changes_error():
    from mie.kv_quant import dequantize_k, dequantize_v, quantize_k, quantize_v

    # 토큰 0만 크고 나머지 토큰은 작다. K 기본(채널 축, 시퀀스 방향으로 스케일)은
    # 작은 토큰들의 오차가 크고, 토큰 축은 토큰마다 스케일이 작아 오차가 작다.
    x = torch.zeros(1, 1, 4, 2)
    x[0, 0, 0, :] = 100.0
    x[0, 0, 1:, 0] = 0.1
    x[0, 0, 1:, 1] = 0.2
    q_ch, s_ch = quantize_k(x, axis="channel")
    err_ch = (dequantize_k(q_ch, s_ch, axis="channel") - x).abs().max().item()
    q_tok, s_tok = quantize_k(x, axis="token")
    err_tok = (dequantize_k(q_tok, s_tok, axis="token") - x).abs().max().item()
    assert err_tok < err_ch
    # V 기본은 토큰 축이다.
    qv, sv = quantize_v(x)
    assert sv.shape == (1, 1, 4, 1)
    err_v_default = (dequantize_v(qv, sv) - x).abs().max().item()
    assert err_v_default == pytest.approx(err_tok)
    # 축을 바꾼 대조는 시험 전용이다(같은 입력에서 값이 달라야 한다).
    assert not torch.equal(q_ch, q_tok)


def test_error_bound_per_axis():
    from mie.kv_quant import dequantize_k, dequantize_v, quantize_k, quantize_v

    x = torch.randn(1, 2, 5, 4)
    for q, s, deq in (
        (*quantize_k(x), lambda q, s: dequantize_k(q, s)),
        (*quantize_v(x), lambda q, s: dequantize_v(q, s)),
    ):
        err = (deq(q, s) - x).abs()
        bound = s / 2 + 1e-5
        assert bool((err <= bound.expand_as(err)).all())


def _kv_cache_storage_tensors(cache):
    for chunks in (*cache._k, *cache._v):
        for q, scale in chunks:
            yield q
            yield scale
    for residual in cache._k_residual:
        if residual is not None:
            yield residual


def test_quantized_kv_cache_stores_int8_and_reports_actual_bytes():
    from mie.kv_quant import QuantizedKVCache, dequantize_k, dequantize_v, quantize_k, quantize_v

    cfg = tiny_cfg()
    cache = QuantizedKVCache(cfg, batch=1, dtype=torch.float32, impl="prealloc", max_seq=10)
    assert cache.impl == "prealloc"
    assert cache.seq_len == 0 and cache.device.type == "cpu"
    assert cache.nbytes == cache.allocated_bytes == 0

    k = torch.randn(1, cfg.num_key_value_heads, 3, cfg.head_dim)
    v = torch.randn(1, cfg.num_key_value_heads, 3, cfg.head_dim)
    out_k, out_v = cache.append(0, k, v)
    cache.append(1, k, v)
    assert out_k.shape == k.shape and out_v.shape == v.shape
    assert cache.seq_len == 3
    qv, sv = quantize_v(v, axis="token")
    # 3토큰은 아직 G=32 묶음을 채우지 못하므로 K는 compute dtype 잔여 버퍼다.
    torch.testing.assert_close(out_k, k)
    torch.testing.assert_close(out_v, dequantize_v(qv, sv, axis="token", dtype=torch.float32))

    k2 = torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim)
    v2 = torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim)
    out_k2, out_v2 = cache.append(0, k2, v2)
    cache.append(1, k2, v2)
    assert cache.seq_len == 4
    # append를 나누어 call해도 K 잔여 버퍼는 같은 토큰열을 유지하고 V만 토큰별로 양자화한다.
    torch.testing.assert_close(out_k2[:, :, :3], k)
    torch.testing.assert_close(out_k2[:, :, 3:], k2)
    torch.testing.assert_close(out_v2[:, :, :3], out_v)
    qv2, sv2 = quantize_v(v2, axis="token")
    torch.testing.assert_close(out_v2[:, :, 3:], dequantize_v(qv2, sv2, axis="token", dtype=torch.float32))

    stored = list(_kv_cache_storage_tensors(cache))
    assert stored
    assert all(t.dtype in (torch.int8, torch.float32) for t in stored)
    assert sum(t.dtype == torch.int8 for t in stored) == 2 * cfg.num_hidden_layers * 2
    total = sum(t.numel() * t.element_size() for t in stored)
    assert cache.nbytes == cache.allocated_bytes == total == 384
    formula = kv_bytes_for(cfg, seq=4, batch=1, dtype="int8")
    assert formula == 384
    assert cache.nbytes == formula
    assert not hasattr(cache, "_inner")

    cat = QuantizedKVCache(cfg, batch=1, dtype=torch.float32, impl="cat")
    cat.append(0, k, v)
    cat.append(1, k, v)
    assert cat.impl == "cat" and cat.seq_len == 3
    cat_total = sum(t.numel() * t.element_size() for t in _kv_cache_storage_tensors(cat))
    assert cat.nbytes == cat.allocated_bytes == cat_total == 288
    assert cat_total == kv_bytes_for(cfg, seq=3, batch=1, dtype="int8")

    over = QuantizedKVCache(cfg, batch=1, dtype=torch.float32, impl="prealloc", max_seq=3)
    over.append(0, k, v)
    over.append(1, k, v)
    with pytest.raises(ValueError):
        over.append(0, k2, v2)
    assert over.seq_len == 3 and over.nbytes == cat_total  # 실패한 append는 저장을 바꾸지 않는다

    with pytest.raises(ValueError):
        QuantizedKVCache(cfg, dtype=torch.float32, impl="prealloc", max_seq=4, k_axis="bad")
    with pytest.raises(ValueError):
        QuantizedKVCache(cfg, dtype=torch.float32, impl="prealloc", max_seq=4, v_axis="bad")

    # 축을 바꾼 캐시 대조(시험 전용): 같은 입력에서 뷰가 달라진다.
    # 묶음 크기를 1로 고정해야 잔여 버퍼가 축 비교를 가리지 않는다.
    swap = QuantizedKVCache(cfg, dtype=torch.float32, impl="prealloc", max_seq=10,
                            k_axis="token", v_axis="channel", group_size=1)
    channel = QuantizedKVCache(cfg, dtype=torch.float32, impl="prealloc", max_seq=10,
                               k_axis="channel", v_axis="token", group_size=1)
    swap_k, swap_v = swap.append(0, k, v)
    channel_k, channel_v = channel.append(0, k, v)
    assert not torch.equal(channel_k, swap_k)
    assert not torch.equal(channel_v, swap_v)


# --- mie/eval.py ---


def test_eval_perplexity_hand_and_kv_dtype():
    from mie.eval import EVAL_TEXT, perplexity

    model = tiny_model()
    tok = FakeTokenizer([1, 3, 4, 5, 6])
    ppl_full = perplexity(model, tok)
    assert isinstance(ppl_full, float) and math.isfinite(ppl_full) and ppl_full > 0
    assert perplexity(model, tok, kv_dtype="full") == pytest.approx(ppl_full, rel=2e-3, abs=2e-3)
    ppl_int8 = perplexity(model, tok, kv_dtype="int8", group_size=2)
    assert isinstance(ppl_int8, float) and math.isfinite(ppl_int8) and ppl_int8 > 0
    # 손계산: 전체 문맥 로짓의 cross entropy(위치 0..S-2 대 next token 1..S-1)
    ids = [1, 3, 4, 5, 6]
    with torch.no_grad():
        logits = model(torch.tensor([ids]))
    import torch.nn.functional as F
    loss = F.cross_entropy(logits[0, :-1].float(), torch.tensor(ids[1:]))
    assert ppl_full == pytest.approx(float(torch.exp(loss).item()))
    assert isinstance(EVAL_TEXT, str) and len(EVAL_TEXT.split()) >= 2
    with pytest.raises(ValueError):
        perplexity(model, FakeTokenizer([1]))
    with pytest.raises(ValueError):
        perplexity(model, tok, kv_dtype="int4")
    with pytest.raises(ValueError):
        perplexity(model, fake_empty_tokenizer())


def test_eval_int8_perplexity_uses_decode_steps_and_matches_whole_cache(monkeypatch):
    from mie.eval import perplexity
    from mie.kv_quant import QuantizedKVCache
    import torch.nn.functional as F

    model = tiny_model()
    tok = FakeTokenizer([1, 3, 4, 5, 6])
    ids = tok.encode("fixed")
    original_forward = model.forward
    cached_lengths = []

    def recording_forward(ids_t, **kwargs):
        if kwargs.get("cache") is not None:
            cached_lengths.append(ids_t.shape[1])
        return original_forward(ids_t, **kwargs)

    monkeypatch.setattr(model, "forward", recording_forward)
    actual = perplexity(model, tok, kv_dtype="int8", group_size=2)
    assert cached_lengths == [1] * len(ids)

    cache = QuantizedKVCache(
        model.cfg, batch=1, dtype=model.dtype, impl="prealloc",
        max_seq=len(ids), group_size=2,
    )
    with torch.no_grad():
        logits = original_forward(torch.tensor([ids]), cache=cache, start_pos=0)
    loss = F.cross_entropy(logits[0, :-1].float(), torch.tensor(ids[1:]))
    expected = float(torch.exp(loss).item())
    # 전체 청크와 1토큰 청크의 GEMM 축소 순서 차이가 int8 스케일에 증폭된다.
    assert actual == pytest.approx(expected, rel=2e-3, abs=2e-3)


def test_eval_text_resource_has_512_smolm2_tokens():
    from importlib.resources import files

    from mie.eval import EVAL_TEXT
    from mie.models import snapshot
    from mie.tokenizer import Tokenizer

    resource = files("mie").joinpath("data/eval.txt")
    assert resource.is_file(), "패키지 평가 문장 파일이 없다"
    text = resource.read_text(encoding="utf-8").strip()
    assert text == EVAL_TEXT
    tokenizer = Tokenizer.from_pretrained(snapshot("smollm2-135m"))
    assert len(tokenizer.encode(text)) >= 512


def test_eval_full_perplexity_uses_decode_steps(monkeypatch):
    from mie.eval import perplexity

    model = tiny_model()
    tok = FakeTokenizer([1, 3, 4, 5, 6])
    ids = tok.encode("fixed")
    original_forward = model.forward
    cached_lengths = []

    def recording_forward(ids_t, **kwargs):
        if kwargs.get("cache") is not None:
            cached_lengths.append(ids_t.shape[1])
        return original_forward(ids_t, **kwargs)

    monkeypatch.setattr(model, "forward", recording_forward)
    perplexity(model, tok, kv_dtype="full")
    assert cached_lengths == [1] * len(ids)


def test_eval_perplexity_details_counts_and_zero_groups():
    import mie.eval as eval_module

    details_fn = getattr(eval_module, "perplexity_details", None)
    assert callable(details_fn), "perplexity_details가 아직 없다"
    model = tiny_model()
    tok = FakeTokenizer([1, 3, 4, 5, 6])
    details = details_fn(model, tok, kv_dtype="int8", group_size=2)
    assert details["n_tokens"] == 5
    assert details["k_quantized_tokens"] == 4
    assert details["ppl"] == eval_module.perplexity(
        model, tok, kv_dtype="int8", group_size=2,
    )
    with pytest.raises(ValueError, match="완성된 K 묶음"):
        details_fn(model, tok, kv_dtype="int8", group_size=8)


def fake_empty_tokenizer():
    class EmptyTok(FakeTokenizer):
        def encode(self, text):
            return []
    return EmptyTok([])


def test_eval_greedy_agree_identity_and_errors():
    from mie.eval import greedy_agree

    model = tiny_model(seed=0)
    tok = FakeTokenizer([1, 3, 4])
    same = greedy_agree(model, model, tok, prompt="anything", max_new_tokens=5)
    assert set(same) == {"rate", "matches", "n", "ids_a", "ids_b"}
    assert same["rate"] == 1.0 and same["matches"] == same["n"] == 5
    assert same["ids_a"] == same["ids_b"] and len(same["ids_a"]) == 5
    # eos_id를 무시하고 항상 max_new_tokens개를 만든다(eos=2가 나와도 멈추지 않는다).
    other = tiny_model(seed=1)
    diff = greedy_agree(model, other, tok, prompt="anything", max_new_tokens=5)
    assert diff["n"] == 5 and len(diff["ids_a"]) == 5 and len(diff["ids_b"]) == 5
    assert diff["matches"] == sum(a == b for a, b in zip(diff["ids_a"], diff["ids_b"]))
    assert diff["rate"] == diff["matches"] / 5
    assert 0.0 <= diff["rate"] <= 1.0
    with pytest.raises(ValueError):
        greedy_agree(model, model, FakeTokenizer([]), prompt="", max_new_tokens=5)


def test_eval_kv_logits_maxabs_and_teacher_forcing_matches():
    from mie.eval import _teacher_forced_logits_with_cache, kv_logits_maxabs
    from mie.generate import teacher_forced_logits
    from mie.kv.contiguous import ContiguousKVCache

    model = tiny_model(seed=0)
    ids = [1, 3, 4, 5, 6, 7, 8]
    prompt_len = 4
    cache = ContiguousKVCache(model.cfg, batch=1, dtype=model.dtype, impl="prealloc", max_seq=len(ids))
    got = _teacher_forced_logits_with_cache(model, ids, prompt_len=prompt_len, cache=cache)
    expected = teacher_forced_logits(model, ids, prompt_len=prompt_len, mode="prealloc")
    torch.testing.assert_close(got, expected, rtol=0, atol=0)

    value = kv_logits_maxabs(model, ids, prompt_len=prompt_len, group_size=2)
    assert isinstance(value, float) and math.isfinite(value) and value >= 0
    swapped = kv_logits_maxabs(
        model, ids, prompt_len=prompt_len, k_axis="token", v_axis="channel", group_size=2,
    )
    assert isinstance(swapped, float) and swapped >= 0
    with pytest.raises(ValueError, match="완성된 K 묶음"):
        kv_logits_maxabs(model, ids, prompt_len=prompt_len, group_size=32)
    with pytest.raises(ValueError):
        kv_logits_maxabs(model, ids, prompt_len=prompt_len, kv_dtype="fp8")
    with pytest.raises(ValueError):
        kv_logits_maxabs(model, ids, prompt_len=0)
    with pytest.raises(ValueError):
        kv_logits_maxabs(model, ids, prompt_len=len(ids))
    with pytest.raises(ValueError):
        kv_logits_maxabs(model, [], prompt_len=1)


def test_eval_kv_logits_group_size_decode_matches_whole_cache():
    from mie.eval import kv_logits_maxabs
    from mie.kv.contiguous import ContiguousKVCache
    from mie.kv_quant import QuantizedKVCache

    model = tiny_model()
    ids = [1, 3, 4, 5, 6, 7, 8]
    prompt_len = 4
    full_cache = ContiguousKVCache(
        model.cfg, batch=1, dtype=model.dtype, impl="prealloc", max_seq=len(ids),
    )
    quant_cache = QuantizedKVCache(
        model.cfg, batch=1, dtype=model.dtype, impl="prealloc",
        max_seq=len(ids), group_size=2,
    )
    ids_t = torch.tensor([ids])
    with torch.no_grad():
        full_logits = model(ids_t, cache=full_cache, start_pos=0)[0, prompt_len - 1:-1]
        quant_logits = model(ids_t, cache=quant_cache, start_pos=0)[0, prompt_len - 1:-1]
    expected = float((full_logits.float() - quant_logits.float()).abs().max().item())

    actual = kv_logits_maxabs(
        model, ids, prompt_len=prompt_len, group_size=2,
    )
    # 전체 청크와 1토큰 청크의 GEMM 축소 순서 차이가 int8 스케일에 증폭된다.
    assert actual == pytest.approx(expected, rel=2e-3, abs=2e-3)


# --- mie quantize CLI ---


def test_cli_quantize_default_table_and_loader_once(monkeypatch, tmp_path, capsys):
    cfg = tiny_cfg()
    weights = tiny_weights(cfg)
    calls = []

    def fake_loader(name):
        calls.append(name)
        return cfg, weights

    monkeypatch.setattr(cli, "_load_weights_for_quantize", fake_loader)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main(["quantize", "--scheme", "int8-rtn", "--group-size", "4",
                   "--table-out", "quant.json"])
    assert rc == 0
    assert calls == ["smollm2-135m"]
    doc = json.loads((tmp_path / "quant.json").read_text(encoding="utf-8"))
    names = [c["name"] for c in doc["columns"]]
    assert names == ["tensor", "shape", "groups", "scale_min", "scale_max", "q_min", "q_max", "max_abs_error"]
    assert len(doc["rows"]) == len(weights)
    assert [row[0] for row in doc["rows"]] == sorted(weights)
    for row in doc["rows"]:
        tensor, shape, groups, smin, smax, qmin, qmax, err = row
        assert shape == "x".join(str(d) for d in weights[tensor].shape)
        assert err >= 0 and qmin >= -127 and qmax <= 127 and smin >= 0 and smax >= smin
    out = capsys.readouterr().out
    assert "tensor" in out and "max_abs_error" in out

    rc = cli.main(["quantize", "--scheme", "int8-rtn-asymmetric", "--group-size", "4"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "tensor" in out


def test_cli_quantize_weight_bytes_offline(tmp_path):
    env = {**__import__("os").environ, "EVIDENCE_TABLE_DIR": str(tmp_path)}
    r = run_cli("quantize", "--scheme", "int8-rtn", "--group-size", "128",
                "--config", str(SMOLLM2), "--weight-bytes", "--table-out", "weight_bytes.json", env=env)
    assert r.returncode == 0, r.stderr
    doc = json.loads((tmp_path / "weight_bytes.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in doc["columns"]] == ["dtype", "bytes"]
    rows = {row[0]: row[1] for row in doc["rows"]}
    assert list(rows) == ["fp32", "bf16", "int8-rtn"]
    assert rows["fp32"] == 2 * rows["bf16"]
    assert 0 < rows["int8-rtn"] < rows["bf16"]

    r = run_cli("quantize", "--scheme", "int8-rtn-asymmetric", "--config", str(SMOLLM2),
                "--weight-bytes", env=env)
    assert r.returncode == 0, r.stderr
    assert "int8-rtn-asymmetric" in r.stdout


@pytest.mark.parametrize("args", [
    ["quantize", "--scheme", "int8-rtn", "--group-size", "0"],
    ["quantize", "--scheme", "bad"],
    ["quantize", "--config", str(SMOLLM2)],
    ["quantize", "--config", str(SMOLLM2), "--model", "smollm2-135m", "--weight-bytes"],
    ["quantize", "--config", str(ROOT / "tests/fixtures/configs/nope/config.json"), "--weight-bytes"],
])
def test_cli_quantize_rejects_bad_input(args):
    r = run_cli(*args)
    assert r.returncode != 0
    assert r.stdout == ""
    assert r.stderr.strip()


# --- mie eval ppl CLI ---


def test_cli_eval_ppl_table_and_loader(monkeypatch, tmp_path, capsys):
    model = tiny_model()
    loads = []

    def fake_loader(name, weight_name, device="cpu", *, scheme="symmetric", group_size=128):
        loads.append(weight_name)
        return model, model.cfg, FakeTokenizer([1, 3, 4, 5, 6])

    monkeypatch.setattr(cli, "_load_weight_engine_and_tokenizer", fake_loader)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main(["eval", "ppl", "--weights", "fp32,bf16,int8", "--kv-dtype", "int8",
                   "--kv-group-size", "2", "--table-out", "ppl.json"])
    assert rc == 0
    assert loads == ["fp32", "bf16", "int8"]
    doc = json.loads((tmp_path / "ppl.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in doc["columns"]] == [
        "weights", "kv_dtype", "ppl", "n_tokens", "k_quantized_tokens",
    ]
    assert len(doc["rows"]) == 6
    for weight in ("fp32", "bf16", "int8"):
        group = [row for row in doc["rows"] if row[0] == weight]
        assert [row[1] for row in group] == ["full", "int8"]
        assert all(isinstance(row[2], float) and row[2] > 0 for row in group)
        assert [row[3] for row in group] == [5, 5]
        assert [row[4] for row in group] == [0, 4]
    out = capsys.readouterr().out
    assert "weights" in out and "ppl" in out


def test_cli_eval_ppl_default_single_full_row(monkeypatch, tmp_path):
    model = tiny_model()
    monkeypatch.setattr(cli, "_load_weight_engine_and_tokenizer",
                        lambda name, weight_name, device="cpu", *, scheme="symmetric", group_size=128:
                        (model, model.cfg, FakeTokenizer([1, 3, 4, 5, 6])))
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main(["eval", "ppl", "--table-out", "ppl.json"])
    assert rc == 0
    doc = json.loads((tmp_path / "ppl.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in doc["columns"]] == ["weights", "kv_dtype", "ppl", "n_tokens"]
    assert len(doc["rows"]) == 1
    assert doc["rows"][0][0] == "fp32" and doc["rows"][0][1] == "full"
    assert doc["rows"][0][3] == 5


@pytest.mark.parametrize("args", [
    ["eval", "ppl", "--weights", "fp32,,int8"],
    ["eval", "ppl", "--weights", "fp32,fp32"],
    ["eval", "ppl", "--weights", "int4"],
    ["eval", "ppl", "--weights", ""],
    ["eval", "ppl", "--kv-dtype", "fp8"],
])
def test_cli_eval_ppl_rejects_bad_input(args):
    r = run_cli(*args)
    assert r.returncode != 0
    assert r.stdout == ""
    assert r.stderr.strip()


# --- mie generate 확장: --weights, --kv-dtype ---


def test_cli_generate_weights_timing_stdout_and_loader_once(monkeypatch, capsys):
    cfg = tiny_cfg()
    models = {"fp32": tiny_model(seed=0), "int8": tiny_model(seed=1)}
    loads = []

    def fake_loader(name, weight_name, device="cpu", *, scheme="symmetric", group_size=128):
        loads.append(weight_name)
        return models[weight_name], cfg, FakeTokenizer([1, 2, 3, 4, 5])

    monkeypatch.setattr(cli, "_load_weight_engine_and_tokenizer", fake_loader)
    rc = cli.main(["generate", "--weights", "fp32,int8", "--timing",
                   "--warmup", "0", "--repeat", "2", "--max-new-tokens", "4"])
    assert rc == 0
    assert loads == ["fp32", "int8"]
    out = capsys.readouterr().out.splitlines()
    header = out[0].split()
    assert header[:4] == ["position", "mode", "n", "median"]
    assert header[4] in ("p95", "max")
    rows = [line.split() for line in out[1:]]
    assert {row[1] for row in rows} == {"fp32", "int8"}
    assert len(rows) == 2 * 3  # 위치 3개(max_new-1) x 가중치 2개
    assert all(int(row[2]) == 2 for row in rows)
    assert min(int(row[0]) for row in rows) == 6  # 프롬프트 5토큰 + 1


def test_cli_generate_weights_timing_table_out_silent_stdout(monkeypatch, tmp_path, capsys):
    cfg = tiny_cfg()
    model = tiny_model()
    loads = []

    def fake_loader(name, weight_name, device="cpu", *, scheme="symmetric", group_size=128):
        loads.append(weight_name)
        return model, cfg, FakeTokenizer([1, 2, 3, 4, 5])

    monkeypatch.setattr(cli, "_load_weight_engine_and_tokenizer", fake_loader)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main(["generate", "--weights", "fp32,bf16", "--timing", "--warmup", "0",
                   "--repeat", "2", "--max-new-tokens", "3", "--table-out", "w.json"])
    assert rc == 0
    assert capsys.readouterr().out == ""
    assert loads == ["fp32", "bf16"]
    doc = json.loads((tmp_path / "w.json").read_text(encoding="utf-8"))
    names = [c["name"] for c in doc["columns"]]
    assert names[:4] == ["position", "mode", "n", "median"]
    assert {row[1] for row in doc["rows"]} == {"fp32", "bf16"}
    units = {c["name"]: c.get("unit") for c in doc["columns"]}
    assert units["position"] == "token" and units["n"] == "count" and units["median"] == "ms"


@pytest.mark.parametrize("args", [
    ["generate", "--weights", "fp32", "--max-new-tokens", "2"],
    ["generate", "--weights", "fp32,int8", "--timing", "--engine", "hf"],
    ["generate", "--weights", "fp32", "--timing", "--no-cache"],
    ["generate", "--weights", "fp32", "--timing", "--cache"],
    ["generate", "--weights", "fp32", "--timing", "--cache-impl", "prealloc"],
    ["generate", "--weights", "fp32,int8", "--timing", "--interleave"],
    ["generate", "--weights", "fp32", "--timing", "--report-kv"],
    ["generate", "--weights", "fp32", "--timing", "--kv-dtype", "int8"],
    ["generate", "--weights", "fp32,fp32", "--timing"],
    ["generate", "--weights", "int4", "--timing"],
    ["generate", "--weights", "", "--timing"],
])
def test_cli_generate_weights_rejects_bad_combinations(args):
    r = run_cli(*args)
    assert r.returncode != 0
    assert r.stdout == ""
    assert r.stderr.strip()


def test_cli_generate_kv_dtype_report_kv_int8(monkeypatch, tmp_path, capsys):
    cfg = tiny_cfg()
    model = tiny_model()
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer",
                        lambda name, dtype, device="cpu": (model, cfg, FakeTokenizer([1, 2, 3, 4, 5])))
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main(["generate", "--kv-dtype", "int8", "--kv-group-size", "4", "--max-new-tokens", "8",
                   "--report-kv", "--seq-list", "6,7", "--table-out", "kv_int8.json"])
    assert rc == 0
    out = capsys.readouterr().out.splitlines()
    formula = [line for line in out if line.startswith("formula ")]
    nbytes = [line for line in out if line.startswith("nbytes ")]
    assert len(formula) == len(nbytes) == 2
    def actual_bytes(seq):
        groups, residual = divmod(seq, 4)
        base = cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim
        k_code = base * groups * 4
        k_scale = cfg.num_hidden_layers * cfg.num_key_value_heads * groups * cfg.head_dim * 4
        k_residual = base * residual * 4
        v_code = base * seq
        v_scale = cfg.num_hidden_layers * cfg.num_key_value_heads * seq * 4
        return k_code + k_scale + k_residual + v_code + v_scale

    for seq, f_line, n_line in zip((6, 7), formula, nbytes):
        formula_bytes = kv_bytes_for(cfg, seq=seq, batch=1, dtype="int8", group_size=4)
        expected = actual_bytes(seq)
        assert formula_bytes == expected
        assert f_line == f"formula seq={seq} bytes={expected}"
        assert n_line == f"nbytes seq={seq} bytes={expected}"
    assert "kv_axis k=channel v=token" in out
    logit_lines = [line for line in out if line.startswith("logits_maxabs ")]
    assert len(logit_lines) == 1
    assert "value=" in logit_lines[0] and "unit=logit" in logit_lines[0]
    value = float(logit_lines[0].split("value=")[1].split()[0])
    assert math.isfinite(value) and value >= 0
    doc = json.loads((tmp_path / "kv_int8.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in doc["columns"]] == ["seq", "nbytes"]
    assert [row[0] for row in doc["rows"]] == [6, 7]
    assert doc["rows"] == [[6, actual_bytes(6)], [7, actual_bytes(7)]]


def test_cli_generate_kv_dtype_without_report_runs(monkeypatch, capsys):
    cfg = tiny_cfg()
    model = tiny_model()
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer",
                        lambda name, dtype, device="cpu": (model, cfg, FakeTokenizer([1, 2, 3, 4, 5])))
    rc = cli.main(["generate", "--kv-dtype", "int8", "--max-new-tokens", "4", "--show-ids"])
    assert rc == 0
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "new_tokens: 4"


@pytest.mark.parametrize("args", [
    ["generate", "--kv-dtype", "int8", "--max-new-tokens", "2", "--engine", "hf"],
    ["generate", "--kv-dtype", "int8", "--max-new-tokens", "2", "--no-cache"],
    ["generate", "--kv-dtype", "int8", "--max-new-tokens", "2", "--cache-impl", "cat"],
    ["generate", "--kv-dtype", "int8", "--max-new-tokens", "2", "--timing"],
    ["generate", "--kv-dtype", "int8", "--max-new-tokens", "2", "--timing", "--table-out", "t.json"],
    ["generate", "--kv-dtype", "int4", "--max-new-tokens", "2"],
])
def test_cli_generate_kv_dtype_rejects_bad_combinations(args):
    r = run_cli(*args)
    assert r.returncode != 0
    assert r.stdout == ""
    assert r.stderr.strip()


def test_tiny_model_fixture_sanity():
    # 위 시험이 쓰는 작은 모델이 실제로 로짓을 내는지 확인한다(빈 모델로 헛통과 방지).
    model = tiny_model()
    with torch.no_grad():
        logits = model(torch.tensor([[1, 2, 3]]))
    assert logits.shape == (1, 3, 16)
