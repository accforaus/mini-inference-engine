"""ch10 chunked prefill 스케줄링 정책.

단계당 토큰 예산(token_budget) 안에서 decode 토큰을 먼저 넣고, 남은 자리에
prefill 조각을 FIFO로 넣는다. 대가는 긴 프롬프트의 TTFT 증가다: 조각으로 나뉜
prefill이 끝날 때까지 그 요청의 첫 토큰이 나오지 않는다. 대신 decode 중인
요청의 토큰 간격(ITL)은 큰 prefill 하나에 막히지 않는다.
"""

from dataclasses import dataclass

__all__ = ["ChunkedPrefillPolicy", "PrefillJob"]


@dataclass
class PrefillJob:
    """스케줄에 올라가는 요청 하나.

    - decoding: 이미 prefill이 끝내고 decode 중인지.
    - prefill_remaining: 아직 prefill하지 않은 토큰 수(decode 중이면 0).
    """

    id: int
    decoding: bool
    prefill_remaining: int


class ChunkedPrefillPolicy:
    """decode 우선·prefill FIFO의 단계당 토큰 예산 정책."""

    def __init__(self, token_budget: int):
        if token_budget < 1:
            raise ValueError(f"token_budget은 1 이상이어야 한다: {token_budget}")
        self.token_budget = token_budget

    def schedule(self, jobs: list[PrefillJob]) -> list[tuple[int, int]]:
        """이번 단계에 실행할 (요청 id, prefill 토큰 수) 목록.

        decode 중이면 (id, 0)(새 토큰 하나를 만든다), prefill 조각이면 (id, n).
        decode를 먼저 배치하고, 남은 예산으로 prefill을 요청 순서대로(FIFO) 채운다.
        예산에 못 오른 prefill 요청은 이번 목록에 없다.
        """
        actions: list[tuple[int, int]] = [(j.id, 0) for j in jobs if j.decoding]
        remaining = self.token_budget
        for j in jobs:
            if j.decoding:
                continue
            if remaining <= 0:
                break
            n = min(j.prefill_remaining, remaining)
            if n > 0:
                actions.append((j.id, n))
                remaining -= n
        return actions