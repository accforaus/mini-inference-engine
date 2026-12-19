"""메모리 비용. 계산식은 sim 기준 구현을 그대로 쓴다(두 구현이 어긋나지 않게).

ModelConfig를 받는 함수와 상수만 둔다. 가중치를 읽는 코드는 없다.
"""

from mie.config import ModelConfig
from sim.kv_cache import DTYPE_BYTES, MAX_SAFE_INTEGER, kv_bytes
from sim.kv_cache import kv_bytes_per_token as _sim_kv_bytes_per_token
from sim.kv_cache import max_context_for_budget as _sim_max_context_for_budget

__all__ = [
    "DTYPE_BYTES",
    "KV_REPORT_SEQS",
    "SEQ_QWEN3_8B",
    "kv_bytes",
    "kv_bytes_for",
    "kv_bytes_per_token",
    "max_context_for_budget",
    "memory_plan",
    "weight_bytes",
    "weight_tensor_shapes",
]

# 표·생성 레코드가 함께 쓰는 seq 목록. --seq-list를 주지 않으면 두 명령 모두 이 값을 쓴다.
KV_REPORT_SEQS: tuple[int, ...] = (16, 32, 48, 64)
# Qwen3-8B 계산 레코드의 seq 목록. 마지막 값은 config(revision b968826)의
# max_position_embeddings 40960이고, 나머지는 2의 거듭제곱이다.
SEQ_QWEN3_8B: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384, 32768, 40960)


def kv_bytes_for(cfg: ModelConfig, *, seq: int, batch: int, dtype: str) -> int:
    return kv_bytes(
        layers=cfg.num_hidden_layers,
        kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        seq=seq,
        batch=batch,
        dtype=dtype,
    )


def kv_bytes_per_token(cfg: ModelConfig, *, dtype: str) -> int | float:
    return _sim_kv_bytes_per_token(
        layers=cfg.num_hidden_layers,
        kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dtype=dtype,
    )


def max_context_for_budget(cfg: ModelConfig, *, budget_bytes: int, batch: int, dtype: str) -> int:
    return _sim_max_context_for_budget(
        layers=cfg.num_hidden_layers,
        kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        batch=batch,
        dtype=dtype,
        budget_bytes=budget_bytes,
        weight_bytes=weight_bytes(cfg, dtype=dtype),
    )


def weight_bytes(cfg: ModelConfig, *, dtype: str) -> int:
    """구성값으로 센 가중치 바이트. 묶인 임베딩은 한 번만 센다.

    항 목록은 HF transformers 5.27.1 modeling_qwen3.py로 확인했다:
    레이어마다 q/k/v/o 투영(bias는 config.attention_bias), q_norm·k_norm(크기 head_dim,
    qk_norm이면), 레이어 norm 2개, MLP 3개. 그리고 임베딩, 최종 norm,
    묶이지 않았을 때의 LM head. 이 항으로 센 Qwen3-8B의 bf16 바이트가
    model.safetensors.index.json의 metadata.total_size와 정수로 같다.
    """
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"알 수 없는 dtype: {dtype!r} (허용: {', '.join(DTYPE_BYTES)})")
    h = cfg.hidden_size
    v = cfg.vocab_size
    i = cfg.intermediate_size
    n_layers = cfg.num_hidden_layers
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    d = cfg.head_dim
    projection = h * n_heads * d + 2 * h * n_kv * d + n_heads * d * h
    bias = (n_heads * d + 2 * n_kv * d + n_heads * d) if cfg.attention_bias else 0
    qk_norm = 2 * d if cfg.qk_norm else 0
    per_layer = projection + bias + qk_norm + 2 * h + 3 * h * i
    elements = v * h + n_layers * per_layer + h
    if not cfg.tie_word_embeddings:
        elements += v * h
    total = elements * DTYPE_BYTES[dtype]
    if total > MAX_SAFE_INTEGER:
        raise ValueError(f"가중치 바이트가 2^53-1을 넘는다: {total}")
    if total.denominator != 1:
        raise ValueError(f"가중치 바이트가 정수가 아니다: {total}")
    return int(total)

def weight_tensor_shapes(cfg: ModelConfig) -> dict[str, tuple[int, ...]]:
    """HF 저장소 이름 그대로의 가중치 텐서 모양. 원소 수 합은 weight_bytes의 원소 수와 같다."""
    h = cfg.hidden_size
    v = cfg.vocab_size
    i = cfg.intermediate_size
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    d = cfg.head_dim
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (v, h),
        "model.norm.weight": (h,),
    }
    for layer in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{layer}."
        shapes[prefix + "self_attn.q_proj.weight"] = (n_heads * d, h)
        shapes[prefix + "self_attn.k_proj.weight"] = (n_kv * d, h)
        shapes[prefix + "self_attn.v_proj.weight"] = (n_kv * d, h)
        shapes[prefix + "self_attn.o_proj.weight"] = (h, n_heads * d)
        if cfg.attention_bias:
            shapes[prefix + "self_attn.q_proj.bias"] = (n_heads * d,)
            shapes[prefix + "self_attn.k_proj.bias"] = (n_kv * d,)
            shapes[prefix + "self_attn.v_proj.bias"] = (n_kv * d,)
            shapes[prefix + "self_attn.o_proj.bias"] = (n_heads * d,)
        if cfg.qk_norm:
            shapes[prefix + "self_attn.q_norm.weight"] = (d,)
            shapes[prefix + "self_attn.k_norm.weight"] = (d,)
        shapes[prefix + "input_layernorm.weight"] = (h,)
        shapes[prefix + "post_attention_layernorm.weight"] = (h,)
        shapes[prefix + "mlp.gate_proj.weight"] = (i, h)
        shapes[prefix + "mlp.up_proj.weight"] = (i, h)
        shapes[prefix + "mlp.down_proj.weight"] = (h, i)
    if not cfg.tie_word_embeddings:
        shapes["lm_head.weight"] = (v, h)
    return shapes


def memory_plan(cfg: ModelConfig, *, budget_bytes: int, util: float = 1.0,
                weights_dtype: str = "bf16", kv_dtype: str = "bf16") -> dict:
    """같은 메모리 예산에서 가중치를 뺀 나머지로 문맥과 동시 요청 수를 계산한다.

    usable = int(budget_bytes * util)이고 available = max(0, usable - weight_bytes)다.
    total_tokens = available // kv_bytes_per_token,
    max_context = min(max_position_embeddings, total_tokens),
    max_concurrent_requests = total_tokens // max_position_embeddings.
    활성값·오버헤드는 무시한다.
    """
    if type(budget_bytes) is not int:
        raise TypeError(f"budget_bytes는 int여야 한다: {budget_bytes!r}")
    if budget_bytes < 0:
        raise ValueError(f"budget_bytes는 0 이상이어야 한다: {budget_bytes}")
    if isinstance(util, bool) or not isinstance(util, (int, float)):
        raise TypeError(f"util은 숫자여야 한다: {util!r}")
    if not (0 < util <= 1):
        raise ValueError(f"util은 0보다 크고 1 이하여야 한다: {util}")
    if cfg.max_position_embeddings < 1:
        raise ValueError(f"max_position_embeddings는 1 이상이어야 한다: {cfg.max_position_embeddings}")
    weights_bytes = weight_bytes(cfg, dtype=weights_dtype)
    per_token = kv_bytes_per_token(cfg, dtype=kv_dtype)
    if isinstance(per_token, float):
        if per_token.denominator != 1:
            raise ValueError(f"토큰당 바이트가 정수가 아니다: {per_token}")
        per_token = int(per_token)
    usable = int(budget_bytes * util)
    available = max(0, usable - weights_bytes)
    total_tokens = available // per_token if available > 0 else 0
    if total_tokens <= 0:
        max_context = 0
        max_concurrent = 0
    else:
        max_context = min(cfg.max_position_embeddings, total_tokens)
        max_concurrent = total_tokens // cfg.max_position_embeddings
    return {
        "weights_dtype": weights_dtype,
        "kv_dtype": kv_dtype,
        "budget_bytes": budget_bytes,
        "util": util,
        "usable_bytes": usable,
        "weight_bytes": weights_bytes,
        "available_bytes": available,
        "per_token_bytes": per_token,
        "max_context": max_context,
        "max_concurrent_requests": max_concurrent,
    }
