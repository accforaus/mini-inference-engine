"""정적 배칭과 반복 단위(연속) 배칭 스케줄러."""

from mie.engine.request import FINISHED, RUNNING, WAITING, Request


class _BaseScheduler:
    def __init__(self, max_batch: int, max_total_tokens: int | None = None):
        if not isinstance(max_batch, int) or isinstance(max_batch, bool) or max_batch < 1:
            raise ValueError(f"max_batch는 1 이상이어야 하다: {max_batch!r}")
        if max_total_tokens is not None and (
            not isinstance(max_total_tokens, int)
            or isinstance(max_total_tokens, bool)
            or max_total_tokens < 1
        ):
            raise ValueError(f"max_total_tokens는 1 이상이어야 하다: {max_total_tokens!r}")
        self.max_batch = max_batch
        self.max_total_tokens = max_total_tokens
        self.waiting: list[Request] = []
        self.running: list[Request] = []

    def submit(self, request: Request) -> None:
        if request.status != WAITING:
            raise ValueError(f"대기 상태 요청만 넣을 수 있다: {request.id} ({request.status})")
        if any(r.id == request.id for r in self.waiting) or any(r.id == request.id for r in self.running):
            raise ValueError(f"같은 id 요청이 이미 스케줄러에 있다: {request.id}")
        self.waiting.append(request)

    def _prune_finished(self) -> None:
        keep: list[Request] = []
        for r in self.running:
            if len(r.generated) >= r.output_len:
                r.status = FINISHED
            else:
                keep.append(r)
        self.running = keep

    def _admit(self) -> None:
        self.waiting.sort(key=lambda r: (r.arrival, r.id))
        reserved = sum(len(r.prompt_ids) + r.output_len for r in self.running)
        admitted = 0
        for r in list(self.waiting):
            if len(self.running) >= self.max_batch:
                break
            need = len(r.prompt_ids) + r.output_len
            if self.max_total_tokens is not None and reserved + need > self.max_total_tokens:
                break
            self.waiting.remove(r)
            r.status = RUNNING
            self.running.append(r)
            reserved += need
            admitted += 1
        return admitted

    def schedule(self) -> list[Request]:
        raise NotImplementedError


class StaticScheduler(_BaseScheduler):
    """배치가 끝날 때까지 새 요청을 넣지 않는다."""

    def schedule(self) -> list[Request]:
        self._prune_finished()
        if self.running:
            return list(self.running)
        self._admit()
        return list(self.running)


class ContinuousScheduler(_BaseScheduler):
    """매 iteration 끝난 요청을 빼고 대기열의 새 요청을 같은 iteration에 넣는다.

    Orca Algorithm 1의 입장 규칙: 도착 순서로 보고, max_batch에 닿거나
    새 요청의 KV 예약(max_total_tokens)이 안 되면 그 뒤 요청은 보지 않고 멈춘다.
    """

    def schedule(self) -> list[Request]:
        self._prune_finished()
        self._admit()
        return list(self.running)
