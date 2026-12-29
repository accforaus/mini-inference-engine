"""메모리 비용. 계산식은 sim 기준 구현을 그대로 쓴다(두 구현이 어긋나지 않게).

ModelConfig를 받는 함수와 상수만 둔다. 가중치를 읽는 코드는 없다.
"""

from fractions import Fraction

from mie.config import ModelConfig
from sim.kv_cache import DTYPE_BYTES, MAX_SAFE_INTEGER, kv_bytes
from sim.kv_cache import kv_bytes_per_token as _sim_kv_bytes_per_token
from sim.kv_cache import max_context_for_budget as _sim_max_context_for_budget
from sim.memory_budget import RUNTIME_OVERHEAD_BYTES
from sim.memory_budget import max_concurrent_requests as _sim_max_concurrent_requests
from sim.memory_budget import max_concurrent_requests_int8 as _sim_max_concurrent_requests_int8
from sim.memory_budget import memory_breakdown as _sim_memory_breakdown
from sim.memory_budget import weight_bytes as _sim_weight_bytes

__all__ = [
    "DTYPE_BYTES",
    "KV_REPORT_SEQS",
    "PLAN_AVG_SEQS",
    "RUNTIME_OVERHEAD_BYTES",
    "SEQ_QWEN3_8B",
    "activation_peak_estimate",
    "kv_bytes",
    "kv_bytes_for",
    "kv_bytes_per_token",
    "max_context_for_budget",
    "max_concurrent_requests_int8",
    "memory_plan",
    "weight_bytes",
    "weight_tensor_shapes",
]

# 표·생성 레코드가 함께 쓰는 seq 목록. --seq-list를 주지 않으면 두 명령 모두 이 값을 쓴다.
KV_REPORT_SEQS: tuple[int, ...] = (16, 32, 48, 64)
# Qwen3-8B 계산 레코드의 seq 목록. 마지막 값은 config(revision b968826)의
# max_position_embeddings 40960이고, 나머지는 2의 거듭제곱이다.
SEQ_QWEN3_8B: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384, 32768, 40960)
# 메모리 계획 표가 평균 문맥 길이별 동시 요청 수를 내는 기준값이다.
PLAN_AVG_SEQS: tuple[int, ...] = (128, 512, 1024, 2048)


def kv_bytes_for(cfg: ModelConfig, *, seq: int, batch: int, dtype: str,
                 group_size: int = 32, compute_dtype: str = "fp32") -> int:
    return kv_bytes(
        layers=cfg.num_hidden_layers,
        kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        seq=seq,
        batch=batch,
        dtype=dtype,
        group_size=group_size,
        compute_dtype=compute_dtype,
    )


def kv_bytes_per_token(cfg: ModelConfig, *, dtype: str,
                       group_size: int = 32, compute_dtype: str = "fp32") -> int | float:
    return _sim_kv_bytes_per_token(
        layers=cfg.num_hidden_layers,
        kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dtype=dtype,
        group_size=group_size,
        compute_dtype=compute_dtype,
    )


def max_context_for_budget(cfg: ModelConfig, *, budget_bytes: int, batch: int, dtype: str,
                           group_size: int = 32, compute_dtype: str = "fp32") -> int:
    return _sim_max_context_for_budget(
        layers=cfg.num_hidden_layers,
        kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        batch=batch,
        dtype=dtype,
        budget_bytes=budget_bytes,
        weight_bytes=weight_bytes(cfg, dtype=dtype),
        group_size=group_size,
        compute_dtype=compute_dtype,
    )


def max_concurrent_requests_int8(
    cfg: ModelConfig,
    *,
    available_bytes: int,
    avg_seq: int,
    batch: int = 1,
    group_size: int = 32,
    compute_dtype: str = "fp32",
) -> int:
    """ModelConfig에 대한 요청별 int8 캐시 최대 바이트의 동시 요청 수."""
    return _sim_max_concurrent_requests_int8(
        available_bytes,
        avg_seq,
        layers=cfg.num_hidden_layers,
        kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        batch=batch,
        group_size=group_size,
        compute_dtype=compute_dtype,
    )


def weight_bytes(cfg: ModelConfig, *, dtype: str) -> int:
    """구성값으로 센 가중치 바이트. 묶인 임베딩은 한 번만 센다."""
    return _sim_weight_bytes(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        tie_word_embeddings=cfg.tie_word_embeddings,
        qk_norm=cfg.qk_norm,
        attention_bias=cfg.attention_bias,
        dtype=dtype,
    )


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
            shapes[prefix + "self_attn.o_proj.bias"] = (h,)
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


def activation_peak_estimate(
    cfg: ModelConfig, *, seq: int | None = None, batch: int = 1, dtype: str = "bf16"
) -> int:
    """활성값 최대 추정치: 2 * batch * seq * intermediate_size * dtype 바이트(가정 추정식).

    seq를 주지 않으면 cfg.max_position_embeddings를 쓴다.
    """
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"알 수 없는 dtype: {dtype!r} (허용: {', '.join(DTYPE_BYTES)})")
    if seq is None:
        seq = cfg.max_position_embeddings
    if type(seq) is not int:
        raise TypeError(f"seq는 int여야 한다: {seq!r}")
    if seq < 0:
        raise ValueError(f"seq는 0 이상이어야 한다: {seq}")
    if type(batch) is not int:
        raise TypeError(f"batch는 int여야 한다: {batch!r}")
    if batch < 1:
        raise ValueError(f"batch는 1 이상이어야 한다: {batch}")
    total = Fraction(2 * batch * seq * cfg.intermediate_size) * DTYPE_BYTES[dtype]
    if total > MAX_SAFE_INTEGER:
        raise ValueError(f"활성값 바이트가 2^53-1을 넘는다: {total}")
    if total.denominator != 1:
        raise ValueError(f"활성값 바이트가 정수가 아니다: {total}")
    return int(total)


def memory_plan(
    cfg: ModelConfig,
    budget: int,
    util: float | int | Fraction,
    *,
    dtype: str = "bf16",
    kv_dtype: str | None = None,
    seq: int | None = None,
    batch: int = 1,
    group_size: int = 32,
    compute_dtype: str = "fp32",
) -> dict:
    """예산·사용 비율에서 항목별 메모리와 평균 문맥 길이별 동시 요청 수를 계산한다.

    dtype은 가중치·활성값 dtype이고, kv_dtype은 KV 캐시 dtype이다.
    kv_dtype을 주지 않으면 dtype을 따른다(ch07 계약). int8 KV는 group_size와
    compute_dtype을 실제 저장 식에 반영한다.
    """
    activation = activation_peak_estimate(cfg, seq=seq, batch=batch, dtype=dtype)
    weights = weight_bytes(cfg, dtype=dtype)
    kv = dtype if kv_dtype is None else kv_dtype
    plan = _sim_memory_breakdown(
        budget_bytes=budget,
        util=util,
        weight_bytes=weights,
        activation_bytes=activation,
        runtime_overhead_bytes=RUNTIME_OVERHEAD_BYTES,
        layers=cfg.num_hidden_layers,
        kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dtype=kv,
        batch=batch,
        group_size=group_size,
        compute_dtype=compute_dtype,
    )
    if kv == "int8":
        available = max(
            0,
            plan["usable_bytes"] - plan["weights_bytes"]
            - plan["activation_bytes"] - plan["runtime_overhead_bytes"],
        )
        plan["requests_by_avg_seq"] = {
            avg_seq: max_concurrent_requests_int8(
                cfg, available_bytes=available, avg_seq=avg_seq, batch=batch,
                group_size=group_size, compute_dtype=compute_dtype,
            )
            for avg_seq in PLAN_AVG_SEQS
        }
    else:
        plan["requests_by_avg_seq"] = {
            avg_seq: _sim_max_concurrent_requests(plan["max_tokens"], avg_seq)
            for avg_seq in PLAN_AVG_SEQS
        }
    return plan
