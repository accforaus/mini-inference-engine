"""오프라인 재생에 넣는 요청 한 건과 상태 이름."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real

WAITING = "waiting"
RUNNING = "running"
FINISHED = "finished"

__all__ = ["FINISHED", "RUNNING", "WAITING", "Request"]


@dataclass
class Request:
    id: int
    arrival: float
    prompt_ids: list[int]
    output_len: int
    status: str = WAITING
    generated: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if type(self.id) is not int:
            raise ValueError(f"id는 정수여야 한다: {self.id!r}")
        if isinstance(self.arrival, bool) or not isinstance(self.arrival, Real) \
                or not math.isfinite(float(self.arrival)):
            raise ValueError(f"arrival은 유한한 실수여야 한다: {self.arrival!r}")
        self.arrival = float(self.arrival)
        if not self.prompt_ids:
            raise ValueError("prompt_ids가 비어 있다")
        if any(type(token) is not int or token < 0 for token in self.prompt_ids):
            raise ValueError("prompt_ids는 0 이상의 정수 목록이어야 한다")
        self.prompt_ids = list(self.prompt_ids)
        if type(self.output_len) is not int or self.output_len < 1:
            raise ValueError(f"output_len은 1 이상의 정수여야 한다: {self.output_len!r}")
        if self.status not in (WAITING, RUNNING, FINISHED):
            raise ValueError(f"알 수 없는 요청 상태다: {self.status!r}")
        if any(type(token) is not int or token < 0 for token in self.generated):
            raise ValueError("generated는 0 이상의 정수 목록이어야 한다")
        self.generated = list(self.generated)
