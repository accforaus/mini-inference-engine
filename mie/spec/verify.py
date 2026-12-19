"""수용-거절 규칙(Leviathan et al. 2022, 2절).

accept_reject는 위치별 (대상 분포 p, 초안 분포 q, 초안 토큰 d)에서
min(1, p(d)/q(d)) 확률로 d를 수용하고, 첫 거절 위치에서 norm(max(0, p-q))로
replacement을 다시 뽑는다. 수용된 접두와 replacement 하나를 돌려주는 것이
투기적 디코딩 한 라운드에 필요한 전부다.

greedy 모드는 p와 q를 argmax의 점 질량(one-hot)으로 만들어 같은 규칙을 탄다.
초안 토큰이 대상 argmax와 같으면 수용하고, 다르면 replacement은 대상 argmax다.

분포 보존은 초안과 대상에 같은 온도를 적용하고 q의 지지 집단에 d가 놓이는
정상적인 실행에서 성립한다. q(d) = 0인 토큰은 0으로 나누지 않고 거절로 막는다.
"""

from collections.abc import Sequence

import torch
from torch import Tensor

from mie.sampling import sample_index
from sim.prng import Mulberry32

__all__ = ["accept_reject", "residual_distribution", "point_mass"]


def point_mass(index: int, size: int) -> Tensor:
    """index 위치의 원소만 1인 점 질량 분포. greedy 모드의 p·q에 쓴다."""
    if not 0 <= index < size:
        raise ValueError(f"index가 범위를 벗어났다: {index} (size {size})")
    out = torch.zeros(size)
    out[index] = 1.0
    return out


def _check_prob_vector(v: Tensor, name: str) -> None:
    if v.ndim != 1:
        raise ValueError(f"{name}는 1차원 확률 벡터여야 하다: {tuple(v.shape)}")
    if v.numel() == 0:
        raise ValueError(f"{name}가 비어 있다")
    if torch.any(v < 0):
        raise ValueError(f"{name}에 음수 확률이 있다")
    total = float(v.sum())
    # 합 검사의 목적은 정규화를 잊은 구조적 오용(합이 자릿수 단위로 어긋남)을 잡는 것이다.
    # float32 softmax는 어휘 약 5만에서 합이 1에서 ~1e-5 규모로 흔들린다
    # (관측값 1.0000088, SmolLM2 fp32, CPU). 드리프트의 100배 이상의 여유를 두고
    # 구조적 오용(1e-2 규모 이상)은 여전히 잡는 1e-3을 쓴다.
    if abs(total - 1.0) > 1e-3:
        raise ValueError(f"{name}의 합이 1이 아니다: {total}")


def residual_distribution(p: Tensor, q: Tensor) -> Tensor:
    """거절 후 다시 뽑는 분포 norm(max(0, p-q)).

    p <= q이고 p != q이면 잔여가 비어 있다. 이 함수에 도달하려면 거절이
    필요했다는 뜻이므로(수용 확률이 1이면 거절하지 않는다) 오류로 막는다.
    """
    _check_prob_vector(p, "p")
    _check_prob_vector(q, "q")
    if p.shape != q.shape:
        raise ValueError(f"p·q 차원 불일치: {tuple(p.shape)} vs {tuple(q.shape)}")
    r = torch.clamp(p - q, min=0.0)
    total = float(r.sum())
    if not total > 0:
        raise ValueError("잔여 분포 norm(max(0, p-q))가 비어 있다")
    return r / total


def accept_reject(
    p_rows: Sequence[Tensor],
    q_rows: Sequence[Tensor],
    draft_tokens: Sequence[int],
    rng: Mulberry32,
) -> tuple[list[int], int | None]:
    """초안 토큰들을 위치별로 수용-거절한다.

    p_rows[i], q_rows[i]는 위치 i의 대상·초안 분포(1차원 확률 벡터, 차원 모두 같아야 하다).
    draft_tokens[i]는 위치 i의 초안 토큰 id다.

    돌려준다: (수용된 접두 토큰 목록, replacement 또는 None).
    모든 위치를 수용하면 replacement는 None이고 접두는 전체 목록이다.
    첫 거절 위치에서 잔여 분포 norm(max(0, p-q))로 replacement을 뽑고
    그 뒤의 초안 토큰은 모두 버린다.

    draft_tokens가 비어 있으면 ([], None)을 돌려준다.
    """
    if len(p_rows) != len(q_rows):
        raise ValueError(f"행 개수 불일치: p {len(p_rows)}, q {len(q_rows)}")
    if draft_tokens and len(p_rows) != len(draft_tokens):
        raise ValueError(f"행 개수 불일치: draft {len(draft_tokens)}")
    accepted: list[int] = []
    for i, (p, q, d) in enumerate(zip(p_rows, q_rows, draft_tokens)):
        _check_prob_vector(p, f"p[{i}]")
        _check_prob_vector(q, f"q[{i}]")
        if p.shape != q.shape:
            raise ValueError(f"위치 {i}: p·q 차원 불일치: {tuple(p.shape)} vs {tuple(q.shape)}")
        if not isinstance(d, int) or not 0 <= d < p.numel():
            raise ValueError(f"위치 {i}: 토큰 id가 범위를 벗어났다: {d!r}")
        q_mass = float(q[d])
        if q_mass <= 0:
            # 초안이 확률 0인 토큰을 제안할 수는 없다. 들어오면 0으로 나누지 않고 거절한다.
            return accepted, sample_index(residual_distribution(p, q), rng.next_float())
        ratio = min(1.0, float(p[d]) / q_mass)
        if rng.next_float() < ratio:
            accepted.append(d)
            continue
        return accepted, sample_index(residual_distribution(p, q), rng.next_float())
    return accepted, None