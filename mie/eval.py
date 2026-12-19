"""ch13 평가: 고정 텍스트 퍼플렉서티, greedy 일치율, KV int8 로짓 최대 절대 오차."""

import torch
import torch.nn.functional as F

from mie.generate import decode_step, generate, prefill
from mie.kv.contiguous import ContiguousKVCache
from mie.kv_quant import QuantizedKVCache
from mie.prompts import FIXED_PROMPT
from mie.sampling import SamplingConfig

__all__ = [
    "EVAL_TEXT",
    "greedy_agree",
    "kv_logits_maxabs",
    "perplexity",
]

# 고정 평가 문장. 가중치 방식과 KV dtype을 같은 입력으로 비교한다.
EVAL_TEXT = "The quick brown fox jumps over the lazy dog near the river bank."


def _ids_tensor(ids: list[int], device) -> torch.Tensor:
    return torch.tensor([list(ids)], dtype=torch.long, device=device)


def perplexity(model, tokenizer, *, text: str = EVAL_TEXT, kv_dtype=None) -> float:
    """고정 텍스트의 토큰별 next-token cross entropy를 exp한 퍼플렉서티(float)."""
    if kv_dtype not in (None, "full", "int8"):
        raise ValueError(f"kv_dtype은 None, full, int8 중 하나여야 한다: {kv_dtype!r}")
    ids = [int(t) for t in tokenizer.encode(text)]
    if len(ids) < 2:
        raise ValueError(f"퍼플렉서티에는 토큰이 2개 이상 필요하다(받은 것: {len(ids)})")
    ids_t = _ids_tensor(ids, model.device)
    with torch.no_grad():
        if kv_dtype == "int8":
            cache = QuantizedKVCache(
                model.cfg, batch=1, dtype=model.dtype, impl="prealloc",
                max_seq=len(ids), device=model.device,
            )
            logits = model(ids_t, cache=cache, start_pos=0)
        else:
            logits = model(ids_t)
        loss = F.cross_entropy(logits[0, :-1].float(), ids_t[0, 1:])
    return float(torch.exp(loss).item())


def greedy_agree(model_a, model_b, tokenizer, *, prompt: str = FIXED_PROMPT,
                 max_new_tokens: int = 64) -> dict:
    """두 모델의 greedy 토큰열을 캐시 없이 비교해 일치율을 돌려준다."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt가 비어 있다")
    prompt_ids = [int(t) for t in tokenizer.encode(prompt)]
    if not prompt_ids:
        raise ValueError("prompt의 토큰이 비어 있다")
    sampling = SamplingConfig(temperature=0.0)

    def run(model):
        def forward(ids):
            with torch.no_grad():
                return model(ids)
        return generate(
            forward, prompt_ids, max_new_tokens=max_new_tokens, sampling=sampling,
            eos_id=None, mode="none", device=model.device,
        ).new_ids

    ids_a = run(model_a)
    ids_b = run(model_b)
    matches = sum(1 for a, b in zip(ids_a, ids_b) if a == b)
    n = max_new_tokens
    return {
        "rate": matches / n,
        "matches": matches,
        "n": n,
        "ids_a": ids_a,
        "ids_b": ids_b,
    }


def _teacher_forced_logits_with_cache(model, ids, *, prompt_len: int, cache):
    """주어진 캐시로 고정 토큰열의 위치별 로짓을 teacher forcing으로 낸다."""
    ids = [int(t) for t in ids]
    if prompt_len < 1:
        raise ValueError(f"prompt_len은 1 이상이어야 한다: {prompt_len}")
    fixed = len(ids) - prompt_len
    if fixed < 1:
        raise ValueError(f"고정 토큰이 없다: ids {len(ids)}개, prompt_len {prompt_len}")
    with torch.no_grad():
        logits = prefill(model.forward, _ids_tensor(ids[:prompt_len], model.device), cache)
        rows = [logits[0, -1]]
        for t in range(1, fixed):
            rows.append(decode_step(model.forward, ids[prompt_len + t - 1], cache)[0, -1])
    return torch.stack(rows)


def kv_logits_maxabs(model, ids, *, prompt_len: int, kv_dtype: str = "int8",
                     k_axis: str = "channel", v_axis: str = "token") -> float:
    """full KV와 KV int8의 teacher forcing 로짓 최대 절대 오차."""
    if kv_dtype != "int8":
        raise ValueError(f"kv_dtype은 int8이어야 한다: {kv_dtype!r}")
    ids = [int(t) for t in ids]
    if prompt_len < 1:
        raise ValueError(f"prompt_len은 1 이상이어야 한다: {prompt_len}")
    if prompt_len >= len(ids):
        raise ValueError(
            f"고정 토큰이 없다: ids {len(ids)}개, prompt_len {prompt_len}")
    full_cache = ContiguousKVCache(
        model.cfg, batch=1, dtype=model.dtype, impl="prealloc",
        max_seq=len(ids), device=model.device,
    )
    quant_cache = QuantizedKVCache(
        model.cfg, batch=1, dtype=model.dtype, impl="prealloc",
        max_seq=len(ids), device=model.device, k_axis=k_axis, v_axis=v_axis,
    )
    full_logits = _teacher_forced_logits_with_cache(
        model, ids, prompt_len=prompt_len, cache=full_cache)
    quant_logits = _teacher_forced_logits_with_cache(
        model, ids, prompt_len=prompt_len, cache=quant_cache)
    return float((full_logits.float() - quant_logits.float()).abs().max().item())
