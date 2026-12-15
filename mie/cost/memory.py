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
    "weight_bytes",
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