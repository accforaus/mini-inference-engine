"""초안 모델의 γ 토큰 제안(ch11).

propose_draft는 초안 모델 자체의 KV 캐시를 쓰며 γ개를 순서대로 제안하고,
각 위치의 제안 분포 q_i를 함께 기록한다. 기록한 q는 검증 단계의
수용-거절(min(1, p/q))에 그대로 쓴다.

온도는 대상 모델과 같은 값을 쓴다. 분포 보존은 양쪽이 같은 온도의 분포를
볼 때 성립하므로, 초안만 다른 온도를 쓰면 결과가 대상 분포가 아니게 된다.
temperature가 0이면 greedy다: 제안 분포는 argmax의 점 질량이고
제안 토큰은 항상 argmax다.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from mie.sampling import sample_index
from sim.prng import Mulberry32

__all__ = ["DraftProposal", "draft_probabilities", "propose_draft"]


@dataclass
class DraftProposal:
    tokens: list[int]        # 제안한 γ개 토큰
    q_rows: list[Tensor]     # 각 위치의 제안 분포(softmax 후). tokens[i]의 제안에 쓴 것


def draft_probabilities(logits: Tensor, temperature: float) -> Tensor:
    """로짓 한 행을 확률 벡터로 바꾼다.

    temperature 0은 greedy(인자 argmax의 점 질량), 0보다 크면 로짓을 온도
    나눈 뒤 softmax다. 음의 온도는 없다. bf16 입력이라도 확률은 float32로
    낸다(수용-거절의 나눗셈 정밀도를 지킨다).
    """
    if logits.ndim != 1:
        raise ValueError(f"로짓은 1차원 한 행이어야 하다: {tuple(logits.shape)}")
    if temperature < 0:
        raise ValueError(f"온도는 0 이상이어야 하다: {temperature}")
    logits = logits.float()
    if temperature == 0:
        out = torch.zeros(logits.numel(), dtype=torch.float32)
        out[int(torch.argmax(logits))] = 1.0
        return out
    return (logits / temperature).softmax(dim=-1)


def propose_draft(
    draft_model,
    draft_cache,
    *,
    gamma: int,
    pending_q: Tensor,
    temperature: float,
    rng: Mulberry32,
    device,
) -> tuple[DraftProposal, Tensor]:
    """pending_q(현재 위치의 초안 분포)에서 γ개를 제안한다.

    매 단계: 제안 분포 q_i로 토큰을 뽑고, 그 토큰을 초안 캐시에 넣고
    순전파해 다음 위치의 분포를 pending_q로 갱신한다. 제안이 끝난 뒤의
    pending_q는 마지막 제안 토큰 다음 위치의 초안 분포다(다음 라운드의
    검증·제사에 쓴다).

    돌려준다: (DraftProposal, 다음 위치의 pending_q).
    """
    if gamma < 1:
        raise ValueError(f"gamma는 1 이상이어야 하다: {gamma}")
    tokens: list[int] = []
    q_rows: list[Tensor] = []
    for _ in range(gamma):
        q_rows.append(pending_q)
        token = sample_index(pending_q, rng.next_float())
        tokens.append(token)
        ids = torch.tensor([[token]], device=draft_cache.device)
        with torch.no_grad():
            logits = draft_model(ids, cache=draft_cache, start_pos=draft_cache.seq_len)
        pending_q = draft_probabilities(logits[0, -1], temperature)
    return DraftProposal(tokens=tokens, q_rows=q_rows), pending_q