"""ch04 동등성 시험: 캐시 판과 캐시 없는 판의 로짓·토큰열 대조.

메모 6.3절 test_ch04_kv_equivalence.py 표를 따른다. 동등성의 기준은 캐시 없는 우리 판이다.
HF와는 greedy 토큰열 하나만 대조한다(test_cached_matches_hf_use_cache).

로짓 일치 허용 오차는 F73 규칙(결정 Q6 「첫 실측 값을 그대로」을 대체한다):
CACHE_LOGIT_TOL = max(eps_fp32 × 로짓 크기 × 레이어 수, 스레드 설정별 실측
최댓값의 2배) 중 큰 쪽. 스캔 분포·근거·뮤턴트 확인은 docs/reviews/lab-tol.md에 적는다.
"""

from pathlib import Path

import pytest
import torch

from mie.config import ModelConfig
from mie.generate import teacher_forced_logits
from mie.kv.contiguous import ContiguousKVCache
from mie.model.attention import attention_cached, attention_naive
from mie.model.transformer import Transformer
from mie.models import snapshot
from mie.prompts import FIXED_PROMPT
from mie.weights import load_weights

# F73 스캔(2026-12-15, 컨테이너 mie:lab-tol, torch 2.15.0+cpu, 시험과 같은 흐름,
# 설정당 3회): 스레드 1/2/4/32 × mkldnn 켜짐·꺼짐에서 잰 최대 절대 오차.
# 결정 2: 「장비 전체」= torch 기본 스레드(32). 스레드 64 행은 참고(과부하)로만 둔다.
# 같은 설정의 3회 값은 모두 동일했고, 백엔드 켜짐·꺼짐도 같은 값이었다.
# 스레드 32 값은 독립 확인 r1의 스캔과 정확히 일치한다(수정 1에서 재스캔).
#   threads=1:  5.245208740234375e-05    threads=2: 5.4836273193359375e-05
#   threads=4:  5.4836273193359375e-05   threads=32: 6.389617919921875e-05
#   (참고, 과부하) threads=64: 4.8160552978515625e-05
# GitHub Actions run 49499874653의 실패 값은 로컬 분포 [5.245e-5, 6.390e-5] 안에
# 든다. 다른 CPU·BLAS에서는 행렬곱 축소 순서가 달라져 한 번의 실측만으로 덮으면
# 안 된다(실패가 난 러너에서는 분포 밖 값이 나온다).
LOCAL_SCAN_WORST = 6.389617919921875e-05  # 스레드 1·2·4·32 스캔 최악(threads=32)
CI_RUN_WORST = 5.626678466796875e-05
LOGIT_SCALE = 37.33180618286133  # 스레드 설정별 max |logit| 중 최대(threads=4·32)
N_LAYERS = 30  # SmolLM2-135M num_hidden_layers

# 결정 Q6 첫 실측(2026-12-15, fp32, SmolLM2-135M)은 5.4836273193359375e-05였다.
# 한 환경에서 한 번 잰 최대 오차를 여유 없이 그대로 쓴 값이라 CPU·BLAS가 다른
# 러너(GitHub Actions run 49499874653)에서 5.63e-5로 실패했다.
# F73 규칙: (a) eps_fp32 × 로짓 크기 × 레이어 수, (b) 2 × LOCAL_SCAN_WORST 중 큰 쪽.
# (a) 근거: none/prealloc 차이는 행렬곱 축소 순서 차이에서 오고, 레이어마다
# 섭동은 eps × 출력 크기에 비한다. 실측 최악(6.3896e-5)은 14.4×eps×scale이고
# 30레이어 상한 (a)은 그 값의 약 2.1배, CI 실패 값의 약 2.4배다. (b)는 기계 간
# 변이를 실측 분포의 2배 여유로 덮는다. 이번 스캔에서 (b)=1.277923583984375e-04
# 는 (a)보다 작아 규칙 값은 (a) = 1.3350894278119085e-04로 이전과 같다.
# 스캔 표의 모든 값과 CI 실패 값이 이 상한 안에 든다.
EPS_F32 = 2.0 ** -23  # torch.finfo(torch.float32).eps
CACHE_LOGIT_TOL = max(EPS_F32 * LOGIT_SCALE * N_LAYERS, 2 * LOCAL_SCAN_WORST)
assert CACHE_LOGIT_TOL == 1.3350894278119085e-04  # 계산값을 상수로 고정했는지 확인

ROOT = Path(__file__).resolve().parent.parent
N_TOKENS = 64


@pytest.fixture(scope="module")
def engine():
    """SmolLM2-135M fp32 우리 엔진과 토크나이저. 한 번만 읽는다."""
    torch.set_num_threads(4)
    path = snapshot("smollm2-135m")
    cfg = ModelConfig.from_hf(path)
    model = Transformer(cfg, load_weights(path, cfg, dtype=torch.float32)).eval()
    from mie.tokenizer import Tokenizer

    return cfg, model, Tokenizer.from_pretrained(path)


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    assert a.shape == b.shape, f"shape 불일치: {a.shape} vs {b.shape}"
    return torch.max(torch.abs(a - b)).item()


def test_cached_logits_match_nocache_fp32(engine):
    # teacher forcing으로 같은 토큰열을 넣었을 때 none과 prealloc의
    # 위치별 로짓 최대 절대 오차가 허용 오차 이하.
    cfg, model, tokenizer = engine
    prompt_ids = tokenizer.encode(FIXED_PROMPT)
    from mie.generate import generate
    from mie.sampling import SamplingConfig

    cache = ContiguousKVCache(cfg, batch=1, dtype=torch.float32, impl="prealloc",
                              max_seq=len(prompt_ids) + N_TOKENS)
    with torch.no_grad():
        result = generate(model.forward, prompt_ids, max_new_tokens=N_TOKENS,
                          sampling=SamplingConfig(temperature=0.0), eos_id=None,
                          mode="prealloc", cache=cache)
    ids = prompt_ids + result.new_ids
    with torch.no_grad():
        logits_none = teacher_forced_logits(model, ids, prompt_len=len(prompt_ids), mode="none")
        logits_pre = teacher_forced_logits(model, ids, prompt_len=len(prompt_ids), mode="prealloc")
    assert logits_none.shape == logits_pre.shape == (N_TOKENS, cfg.vocab_size)
    worst = _max_abs(logits_none, logits_pre)
    print(f"teacher forcing max_abs={worst:.3e}")
    assert worst <= CACHE_LOGIT_TOL


def test_cache_logit_tol_follows_f73_rule():
    # 허용 오차 상수는 F73 규칙을 따라야 하고 실측 분포를 전부 덮어야 한다.
    # 한 번 잰 값을 여유 없이 그대로 박는 실수(이 시험의 CI 실패 원인)를 여기서 막는다.
    # == 단언은 규칙 값을 넘어서 상한을 키우는 방향도 막는다: 계수만 바꾸고 모듈
    # 고정 단언까지 같이 고친 뮤턴트(m9b)가 >= 단언만으로는 살았다(독립 확인 r1
    # 지적 3), 규칙에서 다시 계산한 max(a, b)와 같은지 봐야 두 방향이 다 막힌다.
    eps = torch.finfo(torch.float32).eps
    bound_a = eps * LOGIT_SCALE * N_LAYERS
    bound_b = 2 * LOCAL_SCAN_WORST
    assert CACHE_LOGIT_TOL >= max(bound_a, bound_b), (
        f"허용 오차 {CACHE_LOGIT_TOL}가 규칙 상한 {max(bound_a, bound_b)} 미만")
    assert CACHE_LOGIT_TOL == max(bound_a, bound_b), (
        f"허용 오차 {CACHE_LOGIT_TOL}가 규칙 값 max(a, b) {max(bound_a, bound_b)}과 다름"
        " — 상한을 키우거나 줄이는 방향 모두 금지")
    assert LOCAL_SCAN_WORST <= CACHE_LOGIT_TOL
    assert CI_RUN_WORST <= CACHE_LOGIT_TOL


def test_teacher_forced_positions(engine):
    # 행 수가 고정 토큰 수와 같고, 행 t가 none 판에서 ids[:prompt_len+t]를 넣은
    # 마지막 위치 로짓과 같다.
    cfg, model, tokenizer = engine
    prompt_ids = tokenizer.encode(FIXED_PROMPT)
    fixed = [7, 100, 250, 300]
    ids = prompt_ids + fixed
    with torch.no_grad():
        rows = teacher_forced_logits(model, ids, prompt_len=len(prompt_ids), mode="prealloc")
    assert rows.shape[0] == len(fixed)
    for t in range(len(fixed)):
        with torch.no_grad():
            whole = model(torch.tensor([ids[:len(prompt_ids) + t]]))
        err = _max_abs(rows[t], whole[0, -1])
        assert err <= CACHE_LOGIT_TOL, f"행 {t}: 오차 {err}"


def test_teacher_forcing_survives_divergence(engine):
    # 고정 토큰열에 greedy가 아닌 토큰을 일부러 넣어도 두 판의 로짓 비교가 끝까지 진행된다.
    cfg, model, tokenizer = engine
    prompt_ids = tokenizer.encode(FIXED_PROMPT)
    fixed = [5, 6, 40000 % cfg.vocab_size, 8, 9, 40001 % cfg.vocab_size, 11]
    ids = prompt_ids + fixed
    with torch.no_grad():
        logits_none = teacher_forced_logits(model, ids, prompt_len=len(prompt_ids), mode="none")
        logits_pre = teacher_forced_logits(model, ids, prompt_len=len(prompt_ids), mode="prealloc")
    assert logits_none.shape == logits_pre.shape == (len(fixed), cfg.vocab_size)
    assert torch.isfinite(logits_none).all() and torch.isfinite(logits_pre).all()


def test_cached_greedy_tokens_identical(engine):
    # 두 판의 greedy 토큰열이 같다.
    cfg, model, tokenizer = engine
    prompt_ids = tokenizer.encode(FIXED_PROMPT)
    from mie.generate import generate
    from mie.sampling import SamplingConfig

    sampling = SamplingConfig(temperature=0.0)
    with torch.no_grad():
        plain = generate(model.forward, prompt_ids, max_new_tokens=N_TOKENS,
                         sampling=sampling, eos_id=None, mode="none")
        cache = ContiguousKVCache(cfg, batch=1, dtype=torch.float32, impl="prealloc",
                                  max_seq=len(prompt_ids) + N_TOKENS)
        cached = generate(model.forward, prompt_ids, max_new_tokens=N_TOKENS,
                          sampling=sampling, eos_id=None, mode="prealloc", cache=cache)
    assert plain.new_ids == cached.new_ids
    assert len(cached.new_ids) == N_TOKENS


def test_cached_matches_hf_use_cache(engine):
    # 우리 캐시 판 greedy 토큰열 = HF generate(use_cache=True, do_sample=False).
    cfg, model, tokenizer = engine
    prompt_ids = tokenizer.encode(FIXED_PROMPT)
    from mie.generate import generate
    from mie.sampling import SamplingConfig
    from transformers import AutoModelForCausalLM

    path = snapshot("smollm2-135m")
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32,
                                              attn_implementation="eager").eval()
    n = 32
    with torch.no_grad():
        cache = ContiguousKVCache(cfg, batch=1, dtype=torch.float32, impl="prealloc",
                                  max_seq=len(prompt_ids) + n)
        ours = generate(model.forward, prompt_ids, max_new_tokens=n,
                        sampling=SamplingConfig(temperature=0.0), eos_id=tokenizer.eos_id,
                        mode="prealloc", cache=cache)
        input_ids = torch.tensor([prompt_ids])
        hf_out = hf.generate(input_ids, do_sample=False, max_new_tokens=n,
                             eos_token_id=tokenizer.eos_id, use_cache=True)
    hf_tokens = hf_out[0].tolist()[len(prompt_ids):]
    assert ours.new_ids == hf_tokens


def test_attention_cached_mask_offset():
    # q_start가 있는 마스크가 같은 위치의 전체 계산 행과 같다.
    torch.manual_seed(0)
    q = torch.randn(1, 4, 6, 8)
    k = torch.randn(1, 2, 6, 8)
    v = torch.randn(1, 2, 6, 8)
    whole = attention_naive(q, k, v, causal=True)
    for p in range(6):
        cached = attention_cached(q[:, :, p:p + 1], k, v, q_start=p)
        torch.testing.assert_close(cached[0, :, 0], whole[0, :, p], rtol=0, atol=1e-6)


def test_cache_append_shapes():
    # append 뒤 view의 S축이 누적 길이다.
    cfg = ModelConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=64, qk_norm=False, attention_bias=False,
    )
    for impl in ("cat", "prealloc"):
        cache = ContiguousKVCache(cfg, batch=1, dtype=torch.float32, impl=impl, max_seq=8)
        assert cache.seq_len == 0
        k1 = torch.randn(1, 2, 3, 4)
        v1 = torch.randn(1, 2, 3, 4)
        k_out, v_out = cache.append(0, k1, v1)
        assert k_out.shape == (1, 2, 3, 4) and v_out.shape == (1, 2, 3, 4)
        assert cache.seq_len == 3
        cache.append(0, torch.randn(1, 2, 2, 4), torch.randn(1, 2, 2, 4))
        k_view, v_view = cache.view(0)
        assert k_view.shape[2] == 5 and v_view.shape[2] == 5
        assert cache.seq_len == 5