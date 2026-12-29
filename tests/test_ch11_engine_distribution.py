"""F212 whole-engine temperature-1 joint distribution tests (CPU only)."""

import itertools
import json
import math

import pytest
import torch

import mie.spec.spec_engine as spec_engine
import mie.spec.verify as verify
from mie.config import ModelConfig
from mie.kv.contiguous import ContiguousKVCache
from mie.model.transformer import Transformer
from mie.spec.spec_engine import spec_generate


CFG = ModelConfig(
    vocab_size=3, hidden_size=4, intermediate_size=8, num_hidden_layers=1,
    num_attention_heads=1, num_key_value_heads=1, head_dim=4,
    rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
    max_position_embeddings=32, qk_norm=False, attention_bias=False,
)
PROMPT_IDS = [1, 2]
SEED = 20261228
N = 5000
# Five output tokens leave four after prefill, so the first round can use
# one, two, or three draft tokens for gamma 1, 2, or 3.
TOKENS = 5


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _weights(seed):
    generator = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float32) * 0.2

    weights = {
        "model.embed_tokens.weight": randn(CFG.vocab_size, CFG.hidden_size),
        "model.norm.weight": torch.ones(CFG.hidden_size),
        "lm_head.weight": randn(CFG.vocab_size, CFG.hidden_size),
    }
    for layer in range(CFG.num_hidden_layers):
        prefix = f"model.layers.{layer}."
        weights[prefix + "input_layernorm.weight"] = torch.ones(CFG.hidden_size)
        weights[prefix + "post_attention_layernorm.weight"] = torch.ones(CFG.hidden_size)
        weights[prefix + "self_attn.q_proj.weight"] = randn(4, 4)
        weights[prefix + "self_attn.k_proj.weight"] = randn(4, 4)
        weights[prefix + "self_attn.v_proj.weight"] = randn(4, 4)
        weights[prefix + "self_attn.o_proj.weight"] = randn(4, 4)
        weights[prefix + "mlp.gate_proj.weight"] = randn(8, 4)
        weights[prefix + "mlp.up_proj.weight"] = randn(8, 4)
        weights[prefix + "mlp.down_proj.weight"] = randn(4, 8)
    return weights


def _models():
    target = Transformer(CFG, _weights(101)).eval()
    draft = Transformer(CFG, _weights(202)).eval()
    return target, draft


def _cache():
    return ContiguousKVCache(
        CFG, batch=1, dtype=torch.float32, impl="prealloc", max_seq=32,
    )


def _gamma_q(a, x):
    """Regularized upper incomplete gamma Q(a, x), using only the stdlib."""
    if x <= 0:
        return 1.0
    log_factor = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        # Series for P(a, x), then Q = 1-P.
        term = 1.0 / a
        total = term
        denominator = a
        for _ in range(10000):
            denominator += 1.0
            term *= x / denominator
            total += term
            if abs(term) <= abs(total) * 1e-14:
                break
        p = total * math.exp(log_factor)
        return min(1.0, max(0.0, 1.0 - p))
    # Continued fraction for Q(a, x).
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-14:
            break
    return min(1.0, max(0.0, math.exp(log_factor) * h))


def _chi2_sf(x, df):
    return _gamma_q(df / 2.0, x / 2.0)


def _exact_joint_probabilities(target):
    sequences = list(itertools.product(range(CFG.vocab_size), repeat=TOKENS))
    probabilities = []
    with torch.no_grad():
        for sequence in sequences:
            prefix = list(PROMPT_IDS)
            probability = 1.0
            for token in sequence:
                logits = target(torch.tensor([prefix], dtype=torch.long))
                probs = logits[0, -1].float().softmax(dim=-1)
                probability *= float(probs[token])
                prefix.append(token)
            probabilities.append(probability)
    assert sum(probabilities) == pytest.approx(1.0, abs=1e-6)
    return sequences, probabilities


def _engine_counts(target, draft, gamma):
    sequences = list(itertools.product(range(CFG.vocab_size), repeat=TOKENS))
    counts = {sequence: 0 for sequence in sequences}
    with torch.no_grad():
        for run_index in range(N):
            result = spec_generate(
                target, _cache(), draft, _cache(), PROMPT_IDS,
                gamma=gamma, temperature=1.0, seed=SEED + run_index,
                max_new_tokens=TOKENS, device="cpu",
            )
            counts[tuple(result.new_ids)] += 1
    return counts


@pytest.mark.parametrize("gamma", [1, 2, 3])
def test_first_round_uses_requested_draft_count(monkeypatch, gamma):
    target, draft = _models()
    original = spec_engine.propose_draft
    draft_counts = []

    def record_draft_count(*args, **kwargs):
        proposal = original(*args, **kwargs)
        draft_counts.append(len(proposal.tokens))
        return proposal

    monkeypatch.setattr(spec_engine, "propose_draft", record_draft_count)
    spec_engine.spec_generate(
        target, _cache(), draft, _cache(), PROMPT_IDS,
        gamma=gamma, temperature=1.0, seed=SEED,
        max_new_tokens=TOKENS, device="cpu",
    )

    assert draft_counts[0] == gamma


def _stats(counts, probabilities):
    observed = [counts[sequence] for sequence in counts]
    expected = [N * probability for probability in probabilities]
    chi2 = sum(
        (actual - wanted) ** 2 / wanted
        for actual, wanted in zip(observed, expected)
    )
    df = len(counts) - 1
    return {
        "chi2": chi2,
        "p_value": _chi2_sf(chi2, df),
        "df": df,
        "n": N,
        "min_expected": min(expected),
        "counts": observed,
    }


@pytest.mark.parametrize("gamma", [1, 2, 3])
def test_whole_engine_joint_distribution_matches_target(gamma):
    target, draft = _models()
    sequences, probabilities = _exact_joint_probabilities(target)
    counts = _engine_counts(target, draft, gamma)
    stats = _stats(counts, probabilities)
    print(json.dumps({"gamma": gamma, **stats}))
    assert len(sequences) == 243
    assert stats["df"] == 242
    assert stats["n"] == 5000
    assert stats["min_expected"] >= 5
    assert stats["p_value"] > 0.001, (gamma, stats)


def test_rejection_from_p_instead_of_residual_is_caught(monkeypatch):
    # Mutant: after a rejection, sample from p rather than norm(max(0, p-q)).
    monkeypatch.setattr(verify, "residual_distribution", lambda p, q: p / p.sum())
    target, draft = _models()
    sequences, probabilities = _exact_joint_probabilities(target)
    counts = _engine_counts(target, draft, gamma=2)
    stats = _stats(counts, probabilities)
    print(json.dumps({"gamma": 2, "mutant": "rejection_from_p", **stats}))
    assert stats["p_value"] <= 0.001, stats
