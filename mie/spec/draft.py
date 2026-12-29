"""초안 모델의 γ 토큰 제안(ch11).

``propose_draft``는 라운드 시작에 아직 캐시에 넣지 않은 토큰을
``initial_tokens``로 받는다. 첫 호출은 이 토큰들을 한 번에 순전파하고, 이후
호출은 방금 제안한 토큰 하나를 넣는다. 따라서 γ번 호출 후 마지막 제안 토큰은
아직 초안 캐시에 들어가지 않는다. 이 상태는 다음 라운드의 첫 초안 입력에
사용한다.

각 위치의 제안 분포 q_i는 수용-거절(min(1, p/q))에 그대로 쓴다. 온도는 대상
모델과 같다. temperature 0이면 argmax의 점 질량이 되어 greedy 특수 사례를
같은 코드 경로로 처리한다.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from mie.sampling import sample_index
from mie.spec.verify import point_mass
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
        return point_mass(int(torch.argmax(logits)), logits.numel())
    return (logits / temperature).softmax(dim=-1)


def propose_draft(
    draft_model,
    draft_cache,
    *,
    gamma: int,
    initial_tokens: list[int],
    temperature: float,
    rng: Mulberry32,
    device,
) -> DraftProposal:
    """현재 입력 토큰에서 γ개를 제안하고 초안 캐시를 γ번 갱신한다.

    ``initial_tokens``는 라운드 시작에 캐시에 아직 없는 마지막 확정 토큰과,
    전부 수용 직후라면 그 앞에 필요한 마지막 제안 토큰이다. 첫 모델
    입력은 이 목록이고, 이후 입력은 직전 제안 토큰 하나다. 마지막으로
    뽑은 토큰은 다음 호출이 아니면 캐시에 넣지 않는다.
    """
    if gamma < 1:
        raise ValueError(f"gamma는 1 이상이어야 하다: {gamma}")
    if not initial_tokens:
        raise ValueError("initial_tokens는 비어 있을 수 없다")
    tokens: list[int] = []
    q_rows: list[Tensor] = []
    next_input = list(initial_tokens)
    for _ in range(gamma):
        ids = torch.tensor([next_input], device=device)
        with torch.no_grad():
            logits = draft_model(ids, cache=draft_cache, start_pos=draft_cache.seq_len)
        q = draft_probabilities(logits[0, -1], temperature)
        q_rows.append(q)
        token = sample_index(q, rng.next_float())
        tokens.append(token)
        next_input = [token]
    return DraftProposal(tokens=tokens, q_rows=q_rows)
