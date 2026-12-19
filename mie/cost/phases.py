"""prefill과 decode 한 단계의 FLOPs·주 메모리 바이트·연산 강도.

가중치는 배치 전체가 한 번 읽는다는 단순 모델을 쓴다. 따라서 decode의 FLOPs는
배치에 비례하지만 가중치 바이트는 배치와 무관하게 한 번이다. KV 바이트는
배치와 문맥 길이에 비례한다. 활성화·임시 버퍼는 세지 않는다.
"""

from types import SimpleNamespace

from mie.cost.flops import model_forward_flops
from mie.cost.memory import weight_bytes
from mie.cost.roofline import operational_intensity
from sim.kv_cache import kv_bytes

__all__ = ["decode_step_cost", "prefill_cost"]


def _positive_int(name: str, value) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name}는 1 이상의 int여야 하다: {value!r}")
    return value


def _get(cfg, *names, default=None):
    for name in names:
        if hasattr(cfg, name):
            return getattr(cfg, name)
    if default is not None:
        return default
    raise AttributeError(f"cfg에 {names[0]}이(가) 없다")


def _flops_cfg(cfg):
    """model_forward_flops의 n_layers 이름만 다른 cfg도 받는다."""
    if hasattr(cfg, "n_layers"):
        return cfg
    return SimpleNamespace(
        n_layers=_get(cfg, "num_hidden_layers", "n_layers"),
        hidden_size=_get(cfg, "hidden_size"),
        num_attention_heads=_get(cfg, "num_attention_heads"),
        num_key_value_heads=_get(cfg, "num_key_value_heads"),
        head_dim=_get(cfg, "head_dim"),
        intermediate_size=_get(cfg, "intermediate_size"),
        vocab_size=_get(cfg, "vocab_size"),
    )


def _weight_cfg(cfg):
    return SimpleNamespace(
        hidden_size=_get(cfg, "hidden_size"),
        intermediate_size=_get(cfg, "intermediate_size"),
        num_hidden_layers=_get(cfg, "num_hidden_layers", "n_layers"),
        num_attention_heads=_get(cfg, "num_attention_heads"),
        num_key_value_heads=_get(cfg, "num_key_value_heads"),
        head_dim=_get(cfg, "head_dim"),
        vocab_size=_get(cfg, "vocab_size"),
        tie_word_embeddings=_get(cfg, "tie_word_embeddings", default=False),
        attention_bias=_get(cfg, "attention_bias", default=False),
        qk_norm=_get(cfg, "qk_norm", default=False),
    )


def _common(cfg, *, batch: int, dtype: str):
    batch = _positive_int("batch", batch)
    weights = weight_bytes(_weight_cfg(cfg), dtype=dtype)
    return batch, weights


def _kv(cfg, *, seq: int, batch: int, dtype: str) -> int:
    value = kv_bytes(
        layers=_get(cfg, "num_hidden_layers", "n_layers"),
        kv_heads=_get(cfg, "num_key_value_heads"),
        head_dim=_get(cfg, "head_dim"),
        seq=seq,
        batch=batch,
        dtype=dtype,
    )
    if int(value) != value:
        raise ValueError(f"KV 바이트가 정수가 아니다: {value}")
    return int(value)


def _result(*, flops_2n: int, lm_head: int, attention: int, weights: int, cache: int, **extra):
    total = flops_2n + lm_head + attention
    total_bytes = weights + cache
    return {
        "2N": flops_2n,
        "lm_head": lm_head,
        "attention": attention,
        "total": total,
        "flops": total,
        "weight_bytes": weights,
        "kv_bytes": cache,
        "bytes": total_bytes,
        "intensity": operational_intensity(total, total_bytes),
        **extra,
    }


def prefill_cost(
    cfg_like,
    *,
    prompt_len: int,
    batch: int = 1,
    dtype: str = "bf16",
    lm_head: str = "all",
) -> dict:
    """프롬프트 ``S``개와 배치 ``B``의 prefill 비용을 계산한다.

    어텐션은 인과 마스크의 위치 쌍 ``S(S+1)/2``를 센다. LM head는 기본값
    ``all``에서 모든 위치의 로짓을 계산하는 현재 prefill 반환 규약과 같다.
    마지막 위치만 필요하면 ``lm_head="last"``를 선택할 수 있다.
    """
    prompt_len = _positive_int("prompt_len", prompt_len)
    batch, weights = _common(cfg_like, batch=batch, dtype=dtype)
    if lm_head not in ("all", "last"):
        raise ValueError(f"lm_head는 all 또는 last여야 하다: {lm_head!r}")
    cfg = _flops_cfg(cfg_like)
    base = model_forward_flops(cfg, n_ctx=prompt_len)
    heads = _get(cfg_like, "num_attention_heads")
    dim = _get(cfg_like, "head_dim")
    layers = _get(cfg_like, "num_hidden_layers", "n_layers")
    # QK와 AV는 각 위치 쌍마다 2·H·d FLOPs를 쓴다.
    attention = batch * 2 * layers * heads * dim * prompt_len * (prompt_len + 1)
    lm_positions = prompt_len if lm_head == "all" else 1
    return _result(
        flops_2n=batch * prompt_len * base["2N"],
        lm_head=batch * lm_positions * base["lm_head"],
        attention=attention,
        weights=weights,
        cache=_kv(cfg_like, seq=prompt_len, batch=batch, dtype=dtype),
        batch=batch,
        prompt_len=prompt_len,
        dtype=dtype,
        lm_head_mode=lm_head,
    )


def decode_step_cost(
    cfg_like,
    *,
    n_ctx: int,
    batch: int = 1,
    dtype: str = "bf16",
) -> dict:
    """문맥 ``n_ctx``에서 새 토큰 하나를 배치 ``B``개와 함께 decode한다."""
    n_ctx = _positive_int("n_ctx", n_ctx)
    batch, weights = _common(cfg_like, batch=batch, dtype=dtype)
    cfg = _flops_cfg(cfg_like)
    base = model_forward_flops(cfg, n_ctx=n_ctx)
    return _result(
        flops_2n=batch * base["2N"],
        lm_head=batch * base["lm_head"],
        attention=batch * base["attention"],
        weights=weights,
        cache=_kv(cfg_like, seq=n_ctx, batch=batch, dtype=dtype),
        batch=batch,
        n_ctx=n_ctx,
        dtype=dtype,
    )
