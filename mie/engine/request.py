"""서빙 요청 한 건과 상태 상수."""

from dataclasses import dataclass, field

WAITING = "waiting"
RUNNING = "running"
FINISHED = "finished"


@dataclass
class Request:
    id: int
    arrival: float
    prompt_ids: list[int]
    output_len: int
    status: str = WAITING
    generated: list[int] = field(default_factory=list)

    def __post_init__(self):
        if not isinstance(self.id, int) or isinstance(self.id, bool):
            raise ValueError(f"id는 정수여야 한다: {self.id!r}")
        if not self.prompt_ids:
            raise ValueError("prompt_ids가 비어 있다")
        if not isinstance(self.output_len, int) or isinstance(self.output_len, bool) \
                or self.output_len < 1:
            raise ValueError(f"output_len은 1 이상의 정수여야 한다: {self.output_len!r}")
        self.prompt_ids = list(self.prompt_ids)
