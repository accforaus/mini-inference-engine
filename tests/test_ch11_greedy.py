"""ch11 greedy 모드 시험: 투기적 디코딩 출력 = 대상 모델 단독 greedy 출력.

Leviathan et al. 2022의 greedy 특수 사례: 초안 토큰과 대상 argmax가 같으면 수용하고,
다르면 거절 후 replacement는 대상 argmax의 점 질량이다. 따라서 어떤 수용률이든
최종 토큰열은 대상 모델 단독 greedy와 같은아야 한다.

작은 가상 Transformer(무작위 가중치, 시드 고정)로 대상·초안 모델을 만들고
엔진 수준(spec_generate)과 CLI 수준(실패 경로)을 함께 검사한다.
"""

import pytest
import torch

from mie.config import ModelConfig
from mie.generate import generate
from mie.kv.contiguous import ContiguousKVCache
from mie.model.transformer import Transformer
from mie.sampling import SamplingConfig
from mie.spec.spec_engine import spec_generate

# 작은 가상 모델: 어휘 32, 은닉 16, 2레이어. 헤드는 2개, head_dim 8.
CFG = ModelConfig(
    vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
    num_attention_heads=2, num_key_value_heads=2, head_dim=8,
    rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
    max_position_embeddings=64, qk_norm=False, attention_bias=False,
)
PROMPT_IDS = [1, 5, 9, 13]
MAX_NEW_TOKENS = 12


def _weights(cfg: ModelConfig, seed: int) -> dict[str, torch.Tensor]:
    """시드 고정 무작위 가중치. Transformer가 읽는 키 이름을 그대로 쓴다."""
    g = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32) * 0.2

    weights = {
        "model.embed_tokens.weight": randn(cfg.vocab_size, cfg.hidden_size),
        "model.norm.weight": torch.ones(cfg.hidden_size, dtype=torch.float32),
        "lm_head.weight": randn(cfg.vocab_size, cfg.hidden_size),
    }
    for i in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{i}."
        weights[prefix + "input_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[prefix + "post_attention_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[prefix + "self_attn.q_proj.weight"] = randn(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size)
        weights[prefix + "self_attn.k_proj.weight"] = randn(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size)
        weights[prefix + "self_attn.v_proj.weight"] = randn(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size)
        weights[prefix + "self_attn.o_proj.weight"] = randn(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim)
        weights[prefix + "mlp.gate_proj.weight"] = randn(cfg.intermediate_size, cfg.hidden_size)
        weights[prefix + "mlp.up_proj.weight"] = randn(cfg.intermediate_size, cfg.hidden_size)
        weights[prefix + "mlp.down_proj.weight"] = randn(cfg.hidden_size, cfg.intermediate_size)
    return weights


def _models():
    target = Transformer(CFG, _weights(CFG, seed=0)).eval()
    draft = Transformer(CFG, _weights(CFG, seed=1)).eval()
    return target, draft


def _cache():
    return ContiguousKVCache(CFG, batch=1, dtype=torch.float32, impl="prealloc", max_seq=64)


def test_greedy_spec_matches_target_only():
    # 투기적 디코딩(greedy)의 토큰열 = 대상 모델 단독 greedy의 토큰열.
    target, draft = _models()
    baseline_cache = _cache()
    with torch.no_grad():
        baseline = generate(
            target.forward, PROMPT_IDS, max_new_tokens=MAX_NEW_TOKENS,
            sampling=SamplingConfig(temperature=0.0),
            mode="prealloc", cache=baseline_cache, device="cpu",
        )
        result = spec_generate(
            target, _cache(), draft, _cache(), PROMPT_IDS,
            gamma=4, temperature=0.0, seed=0, max_new_tokens=MAX_NEW_TOKENS, device="cpu",
        )
    assert result.new_ids == baseline.new_ids
    assert len(result.new_ids) == MAX_NEW_TOKENS


@pytest.mark.parametrize("gamma,length", [
    (gamma, length)
    for gamma in (1, 2, 4, 8)
    for length in sorted({1, 2, gamma, gamma + 1, gamma + 2, 2 * gamma + 1})
])
def test_greedy_spec_matches_target_only_across_gammas_and_lengths(gamma, length):
    # γ와 남은 길이 경계를 포함한 모든 greedy 출력은 대상 단독 greedy와 같다.
    target, draft = _models()
    with torch.no_grad():
        baseline_cache = _cache()
        baseline = generate(
            target.forward, PROMPT_IDS, max_new_tokens=length,
            sampling=SamplingConfig(temperature=0.0),
            mode="prealloc", cache=baseline_cache, device="cpu",
        )
        result = spec_generate(
            target, _cache(), draft, _cache(), PROMPT_IDS,
            gamma=gamma, temperature=0.0, seed=0, max_new_tokens=length, device="cpu",
        )
        assert result.new_ids == baseline.new_ids, (gamma, length)


def test_same_model_draft_accepts_everything():
    # 초안 == 대상이면 greedy에서 모든 초안 토큰이 수용된다(수용률 1).
    target, _ = _models()
    with torch.no_grad():
        result = spec_generate(
            target, _cache(), target, _cache(), PROMPT_IDS,
            gamma=4, temperature=0.0, seed=0, max_new_tokens=MAX_NEW_TOKENS, device="cpu",
        )
    assert result.acceptance == 1.0
    assert result.proposed == result.accepted
    # prefill 1토큰과 두 완전 라운드(각 4+bonus), 마지막 대상-only 1토큰이다.
    # 첫 토큰을 제외한 검증당 토큰 수 = (12-1)/3 = 11/3이다.
    assert result.rounds == 3
    assert result.tokens_per_verify == pytest.approx(11 / 3)


def test_all_accepted_gamma_one_tokens_per_verify_matches_complete():
    target, _ = _models()
    with torch.no_grad():
        result = spec_generate(
            target, _cache(), target, _cache(), PROMPT_IDS,
            gamma=1, temperature=0.0, seed=0, max_new_tokens=3, device="cpu",
        )

    assert result.acceptance == 1.0
    assert result.rounds == 1
    assert result.complete_rounds == 1
    assert result.complete_tokens == 2
    # prefill 첫 토큰 다음에 추측 1개와 bonus 1개가 한 라운드에서 나왔다.
    # 따라서 tokens_per_verify와 complete_tokens_per_verify는 모두 2/1=2.0이다.
    assert result.tokens_per_verify == pytest.approx(2.0)
    assert result.complete_tokens_per_verify == pytest.approx(2.0)


def test_sampling_run_produces_valid_stats():
    # 온도 1 실행도 통한다. 토큰열 동일성은 분포 검정(test_ch11_distribution)이 담당한다.
    target, draft = _models()
    with torch.no_grad():
        result = spec_generate(
            target, _cache(), draft, _cache(), PROMPT_IDS,
            gamma=4, temperature=1.0, seed=0, max_new_tokens=MAX_NEW_TOKENS, device="cpu",
        )
    assert len(result.new_ids) == MAX_NEW_TOKENS
    assert 0.0 <= result.acceptance <= 1.0
    assert 1.0 <= result.tokens_per_verify <= 5.0
    assert result.rounds >= 1


def test_eos_stops_generation():
    # eos_id를 주면 eos에서 멈춘다. greedy에서는 대상 단독 실행과 같은 토큰열이 나온다.
    target, draft = _models()
    eos = result_first_token(target)
    baseline_cache = _cache()
    with torch.no_grad():
        baseline = generate(
            target.forward, PROMPT_IDS, max_new_tokens=MAX_NEW_TOKENS,
            sampling=SamplingConfig(temperature=0.0), eos_id=eos,
            mode="prealloc", cache=baseline_cache, device="cpu",
        )
        result = spec_generate(
            target, _cache(), draft, _cache(), PROMPT_IDS,
            gamma=4, temperature=0.0, seed=0, max_new_tokens=MAX_NEW_TOKENS,
            eos_id=eos, device="cpu",
        )
    assert result.new_ids == baseline.new_ids
    assert result.new_ids[-1] == eos


def result_first_token(target) -> int:
    cache = _cache()
    with torch.no_grad():
        out = generate(
            target.forward, PROMPT_IDS, max_new_tokens=1,
            sampling=SamplingConfig(temperature=0.0),
            mode="prealloc", cache=cache, device="cpu",
        )
    return out.new_ids[0]


def test_partial_acceptance_rewinds_cache_to_confirmed_prefix():
    # 초안 argmax가 한 번쯤 대상과 어긋나며 부분 수용(0 < accepted < gamma) 라운드가
    # 지나고 생성이 이어지는 구성(draft 시드 19). 되감기 뒤 두 캐시 길이는
    # 프롬프트+확정 토큰 수라야 한다. accepted=0뿐인 실행에서는 되감기 길이의
    # 부호가 틀려도 관측이 같으므로, 부분 수용이 이 시험의 전제다.
    target, _ = _models()
    draft = Transformer(CFG, _weights(CFG, seed=19)).eval()
    target_cache = _cache()
    draft_cache = _cache()
    with torch.no_grad():
        result = spec_generate(
            target, target_cache, draft, draft_cache, PROMPT_IDS,
            gamma=4, temperature=0.0, seed=0, max_new_tokens=MAX_NEW_TOKENS, device="cpu",
        )
    assert 0 < result.accepted < result.proposed
    # 마지막 확정 토큰은 다음 입력을 위해 캐시에 넣지 않는다. 전부 수용된
    # 직후 초안 캐시는 마지막 추측 하나가 빠져 있고, 마지막 0-추측 라운드가
    # 이어지면 그 차이가 두 토큰까지 될 수 있다.
    assert target_cache.seq_len == len(PROMPT_IDS) + len(result.new_ids) - 1
    assert 0 <= target_cache.seq_len - draft_cache.seq_len <= 2
    # 부분 수용이 있어도 greedy 출력은 대상 단독 greedy와 같다.
    baseline_cache = _cache()
    with torch.no_grad():
        baseline = generate(
            target.forward, PROMPT_IDS, max_new_tokens=MAX_NEW_TOKENS,
            sampling=SamplingConfig(temperature=0.0),
            mode="prealloc", cache=baseline_cache, device="cpu",
        )
    assert result.new_ids == baseline.new_ids


def test_invalid_gamma_or_temperature_raise():
    target, draft = _models()
    with torch.no_grad():
        with pytest.raises(ValueError):
            spec_generate(target, _cache(), draft, _cache(), PROMPT_IDS,
                          gamma=0, temperature=0.0, max_new_tokens=4)
        with pytest.raises(ValueError):
            spec_generate(target, _cache(), draft, _cache(), PROMPT_IDS,
                          gamma=-1, temperature=0.0, max_new_tokens=4)
        with pytest.raises(ValueError):
            spec_generate(target, _cache(), draft, _cache(), PROMPT_IDS,
                          gamma=4, temperature=-0.5, max_new_tokens=4)
        with pytest.raises(ValueError):
            spec_generate(target, _cache(), draft, _cache(), PROMPT_IDS,
                          gamma=4, temperature=0.0, max_new_tokens=0)


# ── 캐시 되감기(truncate) 단위 시험 ────────────────────────────────────────────
# 거절 후 되감기는 두 캐시 구현(cat·prealloc)에서 같은 앞 접두를 남겨야 한다.

def test_truncate_restores_previous_prefix():
    k0 = torch.arange(1 * 2 * 4 * 8, dtype=torch.float32).reshape(1, 2, 4, 8)
    v0 = k0 + 100
    k1 = torch.arange(1 * 2 * 2 * 8, dtype=torch.float32).reshape(1, 2, 2, 8) + 7
    v1 = k1 + 100
    for impl in ("cat", "prealloc"):
        cache = ContiguousKVCache(CFG, batch=1, dtype=torch.float32, impl=impl,
                                  max_seq=32 if impl == "prealloc" else None)
        # append 규약: 한 단계에서 레이어 0부터 순서대로 한 번씩. 단계는 k0, k1.
        for k, v in ((k0, v0), (k1, v1)):
            for layer in range(CFG.num_hidden_layers):
                cache.append(layer, k, v)
        assert cache.seq_len == 6, impl
        cache.truncate(4)
        assert cache.seq_len == 4, impl
        for layer in range(CFG.num_hidden_layers):
            k_view, v_view = cache.view(layer)
            assert torch.equal(k_view, k0), (impl, layer)
            assert torch.equal(v_view, v0), (impl, layer)


def test_truncate_rejects_invalid_length():
    cache = _cache()
    with pytest.raises(ValueError):
        cache.truncate(1)
    with pytest.raises(ValueError):
        cache.truncate(-1)


# ── CLI 실패 경로(mie generate --draft-model --gamma --stats) ────────────────────
# 모델은 읽지 않고 인자 검증에서 끝낸다. 모두 SystemExit(잘못된 인자)여야 한다.

def _cli_main(argv):
    from mie import cli
    return cli.main(argv)


def test_cli_gamma_without_draft_model_errors():
    with pytest.raises(SystemExit):
        _cli_main(["generate", "--gamma", "4"])


def test_cli_stats_without_draft_model_errors():
    with pytest.raises(SystemExit):
        _cli_main(["generate", "--stats"])


def test_cli_draft_model_without_gamma_errors():
    with pytest.raises(SystemExit):
        _cli_main(["generate", "--draft-model", "smollm2-135m"])


def test_cli_zero_gamma_errors():
    with pytest.raises(SystemExit):
        _cli_main(["generate", "--model", "smollm2-135m", "--draft-model", "smollm2-135m",
                   "--gamma", "0", "--temperature", "0"])


def test_cli_bad_gamma_list_errors():
    with pytest.raises(SystemExit):
        _cli_main(["generate", "--model", "smollm2-135m", "--draft-model", "smollm2-135m",
                   "--gamma", "2,abc", "--temperature", "0"])


def test_cli_top_k_with_draft_model_errors():
    # 분포 보존은 초안·대상에 같은 온도를 요구한다. top-k·top-p는 범위 밖이라 막는다.
    with pytest.raises(SystemExit):
        _cli_main(["generate", "--model", "smollm2-135m", "--draft-model", "smollm2-135m",
                   "--gamma", "4", "--top-k", "5"])


def test_cli_hf_engine_with_draft_model_errors():
    # 초안·검증 루프는 우리 엔진(KV 캐시)만 쓴다.
    with pytest.raises(SystemExit):
        _cli_main(["generate", "--model", "smollm2-135m", "--draft-model", "smollm2-135m",
                   "--gamma", "4", "--engine", "hf"])


def test_cli_negative_temperature_with_draft_model_errors():
    with pytest.raises(SystemExit):
        _cli_main(["generate", "--model", "smollm2-135m", "--draft-model", "smollm2-135m",
                   "--gamma", "4", "--temperature", "-1"])