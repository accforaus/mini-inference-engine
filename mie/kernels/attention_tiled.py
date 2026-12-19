"""PyTorch CPU 타일 어텐션과 online softmax.

q는 [B, H, S, d], k·v는 [B, H_kv, S, d] 모양이다. 키를 block만큼
나누어 점수 타일을 만들고, 전체 S×S 점수 행렬을 만들지 않는다.
"""

import torch
from torch import Tensor

from mie.model.attention import repeat_kv

__all__ = ["online_softmax_attention"]


def _check_inputs(q: Tensor, k: Tensor, v: Tensor, block: int) -> None:
    if not all(isinstance(x, Tensor) for x in (q, k, v)):
        raise TypeError("q·k·v는 torch.Tensor여야 한다")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q·k·v는 [B, H, S, d] 4차원이어야 한다")
    if q.device.type != "cpu" or k.device != q.device or v.device != q.device:
        raise ValueError("이 커널은 같은 CPU 텐서만 받는다")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError("q·k·v는 부동소수점 dtype이어야 한다")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("q·k·v의 dtype이 같다")
    batch, n_heads, seq, dim = q.shape
    n_kv = k.shape[1]
    if batch < 1 or n_heads < 1 or seq < 1 or dim < 1:
        raise ValueError("q의 배·헤드·시퀀스·헤드 차원은 1 이상이어야 한다")
    if k.shape[0] != batch or k.shape[2:] != q.shape[2:] or v.shape != k.shape:
        raise ValueError(f"q·k·v의 모양 불일치: q {q.shape}, k {k.shape}, v {v.shape}")
    if n_kv == 0 or n_heads % n_kv != 0:
        raise ValueError(f"GQA 조건 불만족: H={n_heads}, H_kv={n_kv}")
    if type(block) is not int or block < 1:
        raise ValueError(f"block은 1 이상의 정수여야 한다: {block!r}")


def online_softmax_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    block: int,
    *,
    causal: bool = True,
) -> Tensor:
    """키 타일마다 최댓값·정규화합·가중합을 갱신해 어텐션을 계산한다.

    fp16·bf16 입력은 fp32로 누적하고 fp64 입력은 fp64로 누적한다.
    결과는 q의 dtype으로 되돌린다.
    """
    _check_inputs(q, k, v, block)
    compute_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    q_calc = q.to(compute_dtype)
    k_calc = k.to(compute_dtype)
    v_calc = v.to(compute_dtype)

    batch, n_heads, seq, dim = q_calc.shape
    group = n_heads // k_calc.shape[1]
    k_rep = repeat_kv(k_calc, group)
    v_rep = repeat_kv(v_calc, group)

    m = torch.full((batch, n_heads, seq), float("-inf"), dtype=compute_dtype, device=q.device)
    ell = torch.zeros((batch, n_heads, seq), dtype=compute_dtype, device=q.device)
    acc = torch.zeros((batch, n_heads, seq, dim), dtype=compute_dtype, device=q.device)
    scale = dim**-0.5
    query_pos = torch.arange(seq, device=q.device)[:, None]

    for start in range(0, seq, block):
        end = min(start + block, seq)
        scores = torch.matmul(q_calc, k_rep[:, :, start:end].transpose(-2, -1)) * scale
        if causal:
            key_pos = torch.arange(start, end, device=q.device)[None, :]
            scores = scores.masked_fill(key_pos > query_pos, float("-inf"))

        block_max = scores.max(dim=-1).values
        new_m = torch.maximum(m, block_max)
        # causal Mask가 전부 가린 행이 있을 수 있다. 그런 행은 safe_m=0으로
        # 두어 -inf - -inf에서 nan을 피하고 가중치도 0으로 만든다.
        safe_m = torch.where(torch.isfinite(new_m), new_m, torch.zeros_like(new_m))
        old_scale = torch.exp(m - safe_m)
        weights = torch.exp(scores - safe_m.unsqueeze(-1))
        ell = ell * old_scale + weights.sum(dim=-1)
        acc = acc * old_scale.unsqueeze(-1) + torch.matmul(weights, v_rep[:, :, start:end])
        m = new_m

    out = acc / ell.unsqueeze(-1)
    return out.to(q.dtype)
