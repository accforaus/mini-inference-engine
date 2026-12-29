"""ch13 평가: 고정 텍스트 퍼플렉서티, greedy 일치율, KV int8 로짓 최대 절대 오차."""

import statistics
from importlib.resources import files

import torch
import torch.nn.functional as F

from mie.generate import decode_step, generate, prefill
from mie.kv.contiguous import ContiguousKVCache
from mie.kv_quant import QuantizedKVCache
from mie.prompts import FIXED_PROMPT
from mie.sampling import SamplingConfig

__all__ = [
    "EVAL_TEXT",
    "activation_outlier_table",
    "greedy_agree",
    "kv_logits_maxabs",
    "perplexity",
    "perplexity_details",
]

# 고정 평가 문장. 가중치 방식과 KV dtype을 같은 입력으로 비교한다.
EVAL_TEXT = files("mie").joinpath("data/eval.txt").read_text(encoding="utf-8").strip()

# LLM.int8() PDF 6쪽 §4.1의 이상치 정의. 비율은 부동소수점 대신 정수 비교로 적용한다.
OUTLIER_MAGNITUDE = 6.0
OUTLIER_LAYER_PERCENT = 25
OUTLIER_TOKEN_PERCENT = 6


def activation_outlier_table(hidden: list[torch.Tensor], *, n_tokens: int | None = None) -> dict:
    """디코더 블록 출력마다 절댓값 분포와 원문 기준의 이상치 특징 수를 낸다.

    각 텐서는 `[batch, sequence, feature]` 형태다. 특징은 한 개 이상의 값이
    크기 6.0 이상인 층이 전체 층의 25% 이상이면서, 그 특징이 6% 이상의
    전체 토큰 위치에 나타나는 경우에만 이상치로 센다. 비율 조건은 정수 비교로
    적용하므로 경계값에서 반올림 오차가 생기지 않는다. `n_tokens`는 평가 문장의
    토큰 수를 표에 남기는 값이며, 생략하면 첫 활성화의 시퀀스 길이를 사용한다.
    """
    if not hidden:
        raise ValueError("이상치 분석에는 층별 활성화가 필요하다")
    matrices = []
    for layer, tensor in enumerate(hidden):
        if tensor.ndim != 3:
            raise ValueError(f"층 {layer}의 활성화는 [batch, sequence, feature] 형태여야 한다")
        if any(size < 1 for size in tensor.shape):
            raise ValueError(f"층 {layer}의 활성화에 빈 축이 있다")
        matrices.append(tensor.float().abs().reshape(-1, tensor.shape[-1]))
    feature_count = matrices[0].shape[1]
    if any(matrix.shape[1] != feature_count for matrix in matrices):
        raise ValueError("층마다 특징 차원의 수가 다르다")
    if n_tokens is None:
        n_tokens = hidden[0].shape[1]
    if type(n_tokens) is not int or n_tokens < 1:
        raise ValueError(f"n_tokens는 1 이상의 정수여야 한다: {n_tokens!r}")

    layer_counts = torch.zeros(feature_count, dtype=torch.long)
    token_counts = torch.zeros(feature_count, dtype=torch.long)
    hit_matrices = []
    total_tokens = 0
    for matrix in matrices:
        hits = matrix >= OUTLIER_MAGNITUDE
        hit_matrices.append(hits)
        layer_counts += hits.any(dim=0).long()
        token_counts += hits.sum(dim=0)
        total_tokens += matrix.shape[0]

    # α≥6.0, 층 25% 이상, 토큰 6% 이상을 각각 그대로 적용한다.
    selected = (
        (layer_counts * 100 >= len(matrices) * OUTLIER_LAYER_PERCENT)
        & (token_counts * 100 >= total_tokens * OUTLIER_TOKEN_PERCENT)
    )
    rows = []
    for layer, (matrix, hits) in enumerate(zip(matrices, hit_matrices)):
        count = int((hits.any(dim=0) & selected).sum().item())
        rows.append([
            layer,
            float(matrix.max().item()),
            float(statistics.median(matrix.flatten().tolist())),
            count,
            n_tokens,
        ])
    return {
        "columns": [
            {"name": "layer"},
            {"name": "max_abs"},
            {"name": "median_abs"},
            {"name": "outlier_feature_dims", "unit": "count"},
            {"name": "n_tokens", "unit": "token"},
        ],
        "rows": rows,
    }


def _ids_tensor(ids: list[int], device) -> torch.Tensor:
    return torch.tensor([list(ids)], dtype=torch.long, device=device)


def _decode_logits(model, ids: list[int], cache) -> torch.Tensor:
    """첫 토큰은 prefill하고 나머지 토큰은 decode_step으로 처리한 로짓을 낸다."""
    logits = prefill(model.forward, _ids_tensor(ids[:1], model.device), cache)
    rows = [logits[0, -1]]
    for token in ids[1:]:
        logits = decode_step(model.forward, token, cache)
        rows.append(logits[0, -1])
    return torch.stack(rows).unsqueeze(0)


def perplexity_details(model, tokenizer, *, text: str = EVAL_TEXT, kv_dtype=None,
                       group_size: int = 32) -> dict:
    """퍼플렉서티와 측정에 사용한 토큰 수 및 양자화된 K 토큰 수를 돌려준다."""
    if kv_dtype not in (None, "full", "int8"):
        raise ValueError(f"kv_dtype은 None, full, int8 중 하나여야 한다: {kv_dtype!r}")
    ids = [int(t) for t in tokenizer.encode(text)]
    if len(ids) < 2:
        raise ValueError(f"퍼플렉서티에는 토큰이 2개 이상 필요하다(받은 것: {len(ids)})")
    if type(group_size) is not int or group_size < 1:
        raise ValueError(f"group_size는 1 이상의 정수여야 한다: {group_size!r}")

    k_quantized_tokens = 0
    if kv_dtype == "int8":
        k_quantized_tokens = (len(ids) // group_size) * group_size
        if k_quantized_tokens == 0:
            raise ValueError(
                f"완성된 K 묶음이 0개이므로 KV int8 측정을 할 수 없다: "
                f"tokens={len(ids)}, group_size={group_size}"
            )
        cache = QuantizedKVCache(
            model.cfg, batch=1, dtype=model.dtype, impl="prealloc",
            max_seq=len(ids), device=model.device, group_size=group_size,
        )
    else:
        cache = ContiguousKVCache(
            model.cfg, batch=1, dtype=model.dtype, impl="prealloc",
            max_seq=len(ids), device=model.device,
        )

    ids_t = _ids_tensor(ids, model.device)
    with torch.no_grad():
        logits = _decode_logits(model, ids, cache)
        loss = F.cross_entropy(logits[0, :-1].float(), ids_t[0, 1:])
    return {
        "ppl": float(torch.exp(loss).item()),
        "n_tokens": len(ids),
        "k_quantized_tokens": k_quantized_tokens,
    }


def perplexity(model, tokenizer, *, text: str = EVAL_TEXT, kv_dtype=None,
               group_size: int = 32) -> float:
    """고정 텍스트의 토큰별 next-token cross entropy를 exp한 퍼플렉서티(float)."""
    return perplexity_details(
        model, tokenizer, text=text, kv_dtype=kv_dtype, group_size=group_size,
    )["ppl"]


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
                     k_axis: str = "channel", v_axis: str = "token",
                     group_size: int = 32) -> float:
    """full KV와 KV int8의 teacher forcing 로짓 최대 절대 오차."""
    if kv_dtype != "int8":
        raise ValueError(f"kv_dtype은 int8이어야 한다: {kv_dtype!r}")
    ids = [int(t) for t in ids]
    if prompt_len < 1:
        raise ValueError(f"prompt_len은 1 이상이어야 한다: {prompt_len}")
    if prompt_len >= len(ids):
        raise ValueError(
            f"고정 토큰이 없다: ids {len(ids)}개, prompt_len {prompt_len}")
    if type(group_size) is not int or group_size < 1:
        raise ValueError(f"group_size는 1 이상의 정수여야 한다: {group_size!r}")
    if len(ids) // group_size == 0:
        raise ValueError(
            f"완성된 K 묶음이 0개이므로 KV int8 측정을 할 수 없다: "
            f"tokens={len(ids)}, group_size={group_size}"
        )
    full_cache = ContiguousKVCache(
        model.cfg, batch=1, dtype=model.dtype, impl="prealloc",
        max_seq=len(ids), device=model.device,
    )
    quant_cache = QuantizedKVCache(
        model.cfg, batch=1, dtype=model.dtype, impl="prealloc",
        max_seq=len(ids), device=model.device, k_axis=k_axis, v_axis=v_axis,
        group_size=group_size,
    )
    full_logits = _teacher_forced_logits_with_cache(
        model, ids, prompt_len=prompt_len, cache=full_cache)
    quant_logits = _teacher_forced_logits_with_cache(
        model, ids, prompt_len=prompt_len, cache=quant_cache)
    return float((full_logits.float() - quant_logits.float()).abs().max().item())
