"""decode 한 단계 순전파 FLOPs(mie/cost/flops.py)의 시험.

식(모든 단항은 FLOPs, 곱셈-덧셈 하나를 2로 센다):
  N         = L·(h·H_q·d + 2·h·H_kv·d + H_q·d·h + 3·h·I)   # norm·임베딩·LM head 제외
  '2N'      = 2·N
  'lm_head' = 2·h·V                                        # 묶인 임베딩이어도 센다
  'attention' = 4·L·n_ctx·H_q·d                            # QKᵀ(2·L·n_ctx·H_q·d) + AV(같은 크기)
  'total'   = 세 항의 합
기대값은 식으로 계산하고 숫자를 손으로 적지 않는다.
"""

from dataclasses import dataclass

import pytest

from mie.cost.flops import model_forward_flops


@dataclass(frozen=True)
class SmolLM2_135MConfig:
    """SmolLM2-135M 공개 구성값(모델 저장소 config.json, revision 93efa2f의 값과 같다).

    config.json에는 head_dim 필드가 없어서 hidden_size / num_attention_heads = 576 / 9 = 64
    파생값을 적었다.
    """

    n_layers: int = 30
    hidden_size: int = 576
    num_attention_heads: int = 9
    num_key_value_heads: int = 3
    head_dim: int = 64
    intermediate_size: int = 1536
    vocab_size: int = 49152
    tie_word_embeddings: bool = True


@dataclass(frozen=True)
class Qwen3_0_6BConfig:
    """Qwen3-0.6B 공개 구성값. H_q·d = 16·128 = 2048로 h = 1024와 다르다."""

    n_layers: int = 28
    hidden_size: int = 1024
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 3072
    vocab_size: int = 151936
    tie_word_embeddings: bool = True


def _layer_weights(cfg) -> int:
    """레이어마다 q·k·v·o 투영과 MLP 3개의 가중치 수 합."""
    return cfg.n_layers * (
        cfg.hidden_size * cfg.num_attention_heads * cfg.head_dim
        + 2 * cfg.hidden_size * cfg.num_key_value_heads * cfg.head_dim
        + cfg.num_attention_heads * cfg.head_dim * cfg.hidden_size
        + 3 * cfg.hidden_size * cfg.intermediate_size
    )


def _expected(cfg, n_ctx: int) -> dict[str, int]:
    two_n = 2 * _layer_weights(cfg)
    lm_head = 2 * cfg.hidden_size * cfg.vocab_size
    attention = 4 * cfg.n_layers * n_ctx * cfg.num_attention_heads * cfg.head_dim
    return {"2N": two_n, "lm_head": lm_head, "attention": attention, "total": two_n + lm_head + attention}


@pytest.mark.parametrize("n_ctx", [1, 64])
def test_forward_flops_smollm2_by_hand(n_ctx):
    cfg = SmolLM2_135MConfig()
    assert model_forward_flops(cfg, n_ctx=n_ctx) == _expected(cfg, n_ctx)


def test_attention_term_counts_qk_and_av():
    # attention은 QKᵀ만 센 값(2·L·n_ctx·H_q·d)의 정확히 2배다.
    cfg = SmolLM2_135MConfig()
    L, H_q, d = cfg.n_layers, cfg.num_attention_heads, cfg.head_dim
    for n_ctx in (1, 8, 64):
        qk_only = 2 * L * n_ctx * H_q * d
        assert model_forward_flops(cfg, n_ctx=n_ctx)["attention"] == 2 * qk_only
    # n_ctx에 비례한다: n_ctx=2와 1의 차는 4·L·H_q·d다.
    delta = model_forward_flops(cfg, n_ctx=2)["attention"] - model_forward_flops(cfg, n_ctx=1)["attention"]
    assert delta == 4 * L * H_q * d


def test_forward_flops_n_excludes_norm():
    # 2N은 레이어 행렬곱 가중치 수의 2배와 같다.
    cfg = SmolLM2_135MConfig()
    weights = _layer_weights(cfg)
    r = model_forward_flops(cfg, n_ctx=1)
    assert r["2N"] == 2 * weights
    # norm 크기((2L+1)·h)를 더한 값과 다르다.
    assert r["2N"] != 2 * (weights + (2 * cfg.n_layers + 1) * cfg.hidden_size)
    # 임베딩(h·V)을 더한 값과도 다르다.
    assert r["2N"] != 2 * (weights + cfg.hidden_size * cfg.vocab_size)


def test_attention_uses_h_q_times_head_dim():
    # H_q·d = 2048 ≠ h = 1024인 구성에서 attention은 H_q·d로 센다.
    cfg = Qwen3_0_6BConfig()
    assert cfg.num_attention_heads * cfg.head_dim != cfg.hidden_size
    r = model_forward_flops(cfg, n_ctx=4)
    assert r["attention"] == 4 * cfg.n_layers * 4 * 2048
    assert r["attention"] != 4 * cfg.n_layers * 4 * cfg.hidden_size


def test_forward_flops_counts_lm_head_when_tied():
    # tie_word_embeddings가 참이어도 lm_head 항이 0이 아니다.
    cfg = SmolLM2_135MConfig()
    assert cfg.tie_word_embeddings is True
    r = model_forward_flops(cfg, n_ctx=1)
    assert r["lm_head"] == 2 * cfg.hidden_size * cfg.vocab_size
    assert r["lm_head"] != 0