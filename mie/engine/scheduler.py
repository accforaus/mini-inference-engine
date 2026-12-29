"""청크 prefill 정책과 요청 수·KV 예산 연속 스케줄러."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

from mie.engine.request import FINISHED, RUNNING, WAITING, Request

__all__ = ["ChunkedPrefillPolicy", "PrefillJob", "ContinuousScheduler", "StaticScheduler"]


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
        decode를 먼저 배치하고 그 토큰 수를 예산에서 먼저 차감한 뒤, 남은 예산으로
        prefill을 요청 순서대로(FIFO) 채운다. decode 한 건은 토큰 하나이므로
        decode·prefill가 섞인 단계의 총 토큰 수는 예산을 넘지 않는다.
        예산에 못 오른 prefill 요청과 예산보다 많은 decode 요청의 뒤쪽은
        이번 목록에 없다(다음 단계에서 다시 심사한다).
        """
        decoding = [j for j in jobs if j.decoding]
        # decode는 예산만큼만 이번 단계에 넣고, 초과분은 다음 단계로 이월한다
        # (설계 메모는 decode가 예산을 넘는 경우를 정하지 않았다).
        scheduled = decoding[:self.token_budget]
        actions: list[tuple[int, int]] = [(j.id, 0) for j in scheduled]
        remaining = self.token_budget - len(scheduled)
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
        slot_tokens: int | None = None,
        admission: str = "final",
    ):
        self.max_batch = _positive_int(max_batch, "max_batch")
        if max_total_tokens is not None:
            _positive_int(max_total_tokens, "max_total_tokens")
        self.max_total_tokens = max_total_tokens
        if kv not in ("contiguous", "paged"):
            raise ValueError(f"kv는 contiguous 또는 paged여야 한다: {kv!r}")
        if kv == "paged" and slot_tokens is not None:
            raise ValueError("paged KV 캐시에는 slot_tokens를 사용할 수 없다")
        if admission not in ("final", "current"):
            raise ValueError(f"admission은 final 또는 current여야 한다: {admission!r}")
        if admission == "current" and kv != "paged":
            raise ValueError("admission='current'은 paged KV 캐시에서만 사용할 수 있다")
        self.kv = kv
        self.admission = admission
        self.block_size = _positive_int(block_size, "block_size")
        if slot_tokens is not None:
            _positive_int(slot_tokens, "slot_tokens")
        self.slot_tokens = slot_tokens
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
        self.recomputed_tokens = 0
        self.blocked_by_budget = 0
        self.blocked_by_batch = 0
        self._known_ids: set[int] = set()

    def _validate_slot_request(self, request: Request) -> None:
        if self.kv == "paged" and self.slot_tokens is not None:
            raise ValueError("paged KV 캐시에는 slot_tokens를 사용할 수 없다")
        if self.slot_tokens is None:
            return
        length = len(request.prompt_ids) + request.output_len
        if length > self.slot_tokens:
            raise ValueError(
                f"요청 {request.id}의 최종 길이 {length}가 "
                f"slot_tokens {self.slot_tokens}보다 크다"
            )

    def _need_tokens(self, request: Request) -> int:
        self._validate_slot_request(request)
        current_length = len(request.prompt_ids) + len(request.generated)
        final_length = len(request.prompt_ids) + request.output_len
        if self.kv == "paged":
            length = current_length if self.admission == "current" else final_length
            return ((length + self.block_size - 1) // self.block_size) * self.block_size
        if self.slot_tokens is None:
            return final_length
        return self.slot_tokens

    def _need_bytes(self, request: Request) -> Real:
        tokens = self._need_tokens(request)
        if self.kv_bytes_per_token is None:
            return 0
        if self.kv == "paged":
            blocks = (tokens + self.block_size - 1) // self.block_size
            return blocks * self.block_size * self.kv_bytes_per_token
        return tokens * self.kv_bytes_per_token

    def _pressure_need_tokens(self, request: Request) -> int:
        if self.admission != "current":
            return self._need_tokens(request)
        final_length = len(request.prompt_ids) + request.output_len
        next_length = min(
            len(request.prompt_ids) + len(request.generated) + 1,
            final_length,
        )
        return ((next_length + self.block_size - 1) // self.block_size) * self.block_size

    def _pressure_need_bytes(self, request: Request) -> Real:
        tokens = self._pressure_need_tokens(request)
        if self.kv_bytes_per_token is None:
            return 0
        if self.kv == "paged":
            blocks = (tokens + self.block_size - 1) // self.block_size
            return blocks * self.block_size * self.kv_bytes_per_token
        return tokens * self.kv_bytes_per_token

    def _fits_empty(self, request: Request, *, pressure: bool = False) -> bool:
        running = self.running
        self.running = []
        try:
            return self._fits(request, pressure=pressure)
        finally:
            self.running = running

    def _reserved_tokens(self, *, pressure: bool = False) -> int:
        if pressure:
            return sum(self._pressure_need_tokens(request) for request in self.running)
        return sum(self._need_tokens(request) for request in self.running)

    def _reserved_bytes(self, *, pressure: bool = False) -> Real:
        if pressure:
            return sum((self._pressure_need_bytes(request) for request in self.running), 0)
        return sum((self._need_bytes(request) for request in self.running), 0)

    def _fits(self, request: Request, *, pressure: bool = False) -> bool:
        if pressure:
            tokens = self._reserved_tokens(pressure=True) + self._pressure_need_tokens(request)
            request_bytes = self._pressure_need_bytes(request)
            reserved_bytes = self._reserved_bytes(pressure=True)
        else:
            tokens = self._reserved_tokens() + self._need_tokens(request)
            request_bytes = self._need_bytes(request)
            reserved_bytes = self._reserved_bytes()
        if self.max_total_tokens is not None and tokens > self.max_total_tokens:
            return False
        if self.kv_budget is not None and self.kv_bytes_per_token is None \
                and tokens > self.kv_budget:
            return False
        if self.kv_budget is not None and self.kv_bytes_per_token is not None:
            if reserved_bytes + request_bytes > self.kv_budget:
                return False
        return True

    def _over_capacity(self) -> bool:
        if self.max_total_tokens is not None \
                and self._reserved_tokens(pressure=True) > self.max_total_tokens:
            return True
        if self.kv_budget is None:
            return False
        if self.kv_bytes_per_token is None:
            return self._reserved_tokens(pressure=True) > self.kv_budget
        return self._reserved_bytes(pressure=True) > self.kv_budget

    def submit(self, request: Request) -> None:
        if not isinstance(request, Request):
            raise TypeError("request는 Request여야 한다")
        if request.status != WAITING:
            raise ValueError(f"대기 상태 요청만 넣을 수 있다: {request.id} ({request.status})")
        if request.id in self._known_ids:
            raise ValueError(f"같은 id 요청이 이미 스케줄러에 있다: {request.id}")
        self._validate_slot_request(request)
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

    def _preempt_for_pressure(self) -> bool:
        if not self.preempt_on_pressure or not self.running or not self._over_capacity():
            return False
        for request in self.running:
            if not self._fits_empty(request, pressure=True):
                raise ValueError(
                    f"KV 예산이 부족해 요청을 끝낼 수 없다: "
                    f"실행 요청 {request.id}의 다음 토큰을 담을 수 없다"
                )
        preempted = False
        while self._over_capacity():
            if self.preempt_latest() is None:
                break
            preempted = True
        if self._over_capacity():
            raise ValueError("KV 예산이 부족해 요청을 끝낼 수 없다")
        return preempted

    def _admit_current(self, skip: frozenset[int] = frozenset(),
                       _preempted: list[Request] | None = None) -> int:
        del _preempted
        self.waiting.sort(key=lambda item: (item.arrival, item.id))
        admitted = 0
        for request in list(self.waiting):
            if request.id in skip:
                continue
            if not self._fits(request, pressure=self.preempt_on_pressure):
                self.blocked_by_budget += 1
                break
            if len(self.running) >= self.max_batch:
                self.blocked_by_batch += 1
                break
            self.waiting.remove(request)
            request.status = RUNNING
            self.running.append(request)
            admitted += 1
        return admitted

    def _admit(self, skip: frozenset[int] = frozenset(),
               _preempted: list[Request] | None = None) -> int:
        del _preempted
        if self.admission == "current":
            return self._admit_current(skip)
        self.waiting.sort(key=lambda item: (item.arrival, item.id))
        admitted = 0
        for request in list(self.waiting):
            if request.id in skip:
                continue
            if not self._fits(request):
                self.blocked_by_budget += 1
                # 예산에 못 들어가는 요청 뒤에 있는 요청을 건너뛰지 않는다.
                break
            if len(self.running) >= self.max_batch:
                self.blocked_by_batch += 1
                break
            self.waiting.remove(request)
            request.status = RUNNING
            self.running.append(request)
            admitted += 1
        return admitted

    def schedule(self, *, skip: frozenset[int] = frozenset()) -> list[Request]:
        """완료 요청을 정리하고 대기열을 입장시킨 뒤 실행 목록을 돌려준다.

        ``skip``은 재생 중 블록 할당 실패 직후 재계산 대상을 한 iteration 동안
        다시 구체화하지 않게 하는 내부 용도다. 일반 호출은 인자 없이 쓴다.
        """
        self._prune_finished()
        preempted = self._preempt_for_pressure()
        if not preempted:
            self._admit(frozenset(skip))
        return list(self.running)

    @property
    def reserved_tokens(self) -> int:
        return self._reserved_tokens()

    @property
    def reserved_bytes(self) -> Real:
        return self._reserved_bytes()


class StaticScheduler(ContinuousScheduler):
    """배치가 끝날 때까지 새 요청을 넣지 않는 정적 배칭 스케줄러."""

    def _admit(self, skip: frozenset[int] = frozenset(),
               _preempted: list[Request] | None = None) -> int:
        if self.running:
            return 0
        self.waiting.sort(key=lambda item: (item.arrival, item.id))
        admitted = 0
        for request in list(self.waiting):
            if request.id in skip:
                continue
            if not self._fits(request):
                self.blocked_by_budget += 1
                break
            if len(self.running) >= self.max_batch:
                self.blocked_by_batch += 1
                break
            self.waiting.remove(request)
            request.status = RUNNING
            self.running.append(request)
            admitted += 1
        return admitted

    def schedule(self, *, skip: frozenset[int] = frozenset()) -> list[Request]:
        self._prune_finished()
        if self.running:
            return list(self.running)
        self._admit(frozenset(skip))
        return list(self.running)
