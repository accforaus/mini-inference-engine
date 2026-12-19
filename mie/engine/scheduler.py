"""요청 수와 KV 예산으로 입장을 조절하는 연속 스케줄러."""

from __future__ import annotations

import math
from numbers import Real

from mie.engine.request import FINISHED, RUNNING, WAITING, Request

__all__ = ["ContinuousScheduler"]


def _positive_int(value, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name}는 1 이상의 int여야 한다: {value!r}")
    return value


def _positive_number(value, name: str) -> Real:
    if isinstance(value, bool) or not isinstance(value, Real) \
            or not math.isfinite(float(value)) or value <= 0:
        raise ValueError(f"{name}는 양의 유한한 숫자여야 한다: {value!r}")
    return value


class ContinuousScheduler:
    """iteration마다입장하고, 필요하면 최신 실행 요청을 재계산 대상으로 돌린다.

    ``max_total_tokens``는 요청별 최대 문맥 길이의 합을 제한한다. ``kv_budget``은
    ``kv_bytes_per_token``과 함께 주면 바이트 예산이고, 둘을 함께 주지 않으면
    토큰 예산으로도 사용할 수 있다. paged 모드에서는 블록 경계까지 예약한다.
    """

    def __init__(
        self,
        max_batch: int,
        max_total_tokens: int | None = None,
        *,
        kv_budget: Real | None = None,
        kv_bytes_per_token: Real | None = None,
        block_size: int = 16,
        kv: str = "contiguous",
        preempt_on_pressure: bool = False,
        on_preempt=None,
    ):
        self.max_batch = _positive_int(max_batch, "max_batch")
        if max_total_tokens is not None:
            _positive_int(max_total_tokens, "max_total_tokens")
        self.max_total_tokens = max_total_tokens
        if kv not in ("contiguous", "paged"):
            raise ValueError(f"kv는 contiguous 또는 paged여야 한다: {kv!r}")
        self.kv = kv
        self.block_size = _positive_int(block_size, "block_size")
        if kv_budget is not None:
            _positive_number(kv_budget, "kv_budget")
        if kv_bytes_per_token is not None:
            _positive_number(kv_bytes_per_token, "kv_bytes_per_token")
        if kv_budget is None and kv_bytes_per_token is not None:
            raise ValueError("kv_bytes_per_token에는 kv_budget이 필요하다")
        self.kv_budget = kv_budget
        self.kv_bytes_per_token = kv_bytes_per_token
        self.preempt_on_pressure = bool(preempt_on_pressure)
        self._on_preempt = on_preempt
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.preemptions = 0
        self._known_ids: set[int] = set()

    @staticmethod
    def _need_tokens(request: Request) -> int:
        return len(request.prompt_ids) + request.output_len

    def _need_bytes(self, request: Request) -> Real:
        if self.kv_bytes_per_token is None:
            return 0
        tokens = self._need_tokens(request)
        if self.kv == "paged":
            blocks = (tokens + self.block_size - 1) // self.block_size
            return blocks * self.block_size * self.kv_bytes_per_token
        return tokens * self.kv_bytes_per_token

    def _reserved_tokens(self) -> int:
        return sum(self._need_tokens(request) for request in self.running)

    def _reserved_bytes(self) -> Real:
        return sum((self._need_bytes(request) for request in self.running), 0)

    def _fits(self, request: Request) -> bool:
        tokens = self._reserved_tokens() + self._need_tokens(request)
        if self.max_total_tokens is not None and tokens > self.max_total_tokens:
            return False
        if self.kv_budget is not None and self.kv_bytes_per_token is None \
                and tokens > self.kv_budget:
            return False
        if self.kv_budget is not None and self.kv_bytes_per_token is not None:
            used = self._reserved_bytes() + self._need_bytes(request)
            if used > self.kv_budget:
                return False
        return True

    def submit(self, request: Request) -> None:
        if not isinstance(request, Request):
            raise TypeError("request는 Request여야 한다")
        if request.status != WAITING:
            raise ValueError(f"대기 상태 요청만 넣을 수 있다: {request.id} ({request.status})")
        if request.id in self._known_ids:
            raise ValueError(f"같은 id 요청이 이미 스케줄러에 있다: {request.id}")
        self._known_ids.add(request.id)
        self.waiting.append(request)

    def _prune_finished(self) -> None:
        keep: list[Request] = []
        for request in self.running:
            if len(request.generated) >= request.output_len:
                request.status = FINISHED
            else:
                keep.append(request)
        self.running[:] = keep

    def _move_latest_to_waiting(self) -> Request | None:
        if not self.running:
            return None
        request = self.running.pop()
        request.status = WAITING
        self.waiting.append(request)
        self.waiting.sort(key=lambda item: (item.arrival, item.id))
        self.preemptions += 1
        return request

    def preempt_latest(self) -> Request | None:
        """가장 최근에 들어온 실행 요청을 대기열로 돌리고 캐시 해제 콜백을 부른다."""
        request = self._move_latest_to_waiting()
        if request is not None and self._on_preempt is not None:
            self._on_preempt(request)
        return request

    def _admit(self, skip: frozenset[int] = frozenset(),
               _preempted: list[Request] | None = None) -> int:
        owns_preemptions = _preempted is None
        if owns_preemptions:
            _preempted = []
        self.waiting.sort(key=lambda item: (item.arrival, item.id))
        admitted = 0
        for request in list(self.waiting):
            if request.id in skip:
                continue
            if len(self.running) >= self.max_batch:
                break
            if not self._fits(request):
                if self.preempt_on_pressure and self.running:
                    running_before = list(self.running)
                    waiting_before = list(self.waiting)
                    statuses = {
                        item.id: item.status for item in self.running + self.waiting
                    }
                    preemptions_before = self.preemptions
                    preempted_count = len(_preempted)
                    preempted = self._move_latest_to_waiting()
                    if preempted is not None:
                        _preempted.append(preempted)
                        recursive = self._admit(
                            skip | {preempted.id}, _preempted,
                        )
                        if recursive and request.status == RUNNING:
                            admitted += recursive
                            if owns_preemptions and self._on_preempt is not None:
                                for item in _preempted:
                                    self._on_preempt(item)
                            return admitted
                        # 재입장이 실패하면 콜백 전에 목록·상태· 참조 수를 복구한다.
                        self.running[:] = running_before
                        self.waiting[:] = waiting_before
                        for item in self.running + self.waiting:
                            item.status = statuses[item.id]
                        self.preemptions = preemptions_before
                        del _preempted[preempted_count:]
                # 예산에 못 들어가는 요청 뒤에 있는 요청을 건너뛰지 않는다.
                break
            self.waiting.remove(request)
            request.status = RUNNING
            self.running.append(request)
            admitted += 1
        if owns_preemptions and self._on_preempt is not None:
            for item in _preempted:
                self._on_preempt(item)
        return admitted

    def schedule(self, *, skip: frozenset[int] = frozenset()) -> list[Request]:
        """완료 요청을 정리하고 대기열을 입장시킨 뒤 실행 목록을 돌려준다.

        ``skip``은 재생 중 블록 할당 실패 직후 재계산 대상을 한 iteration 동안
        다시 구체화하지 않게 하는 내부 용도다. 일반 호출은 인자 없이 쓴다.
        """
        self._prune_finished()
        self._admit(frozenset(skip))
        return list(self.running)

    @property
    def reserved_tokens(self) -> int:
        return self._reserved_tokens()

    @property
    def reserved_bytes(self) -> Real:
        return self._reserved_bytes()
