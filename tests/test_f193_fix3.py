"""F193 fix3 pressure-preemption and reservation contracts."""

from types import SimpleNamespace

import pytest

from mie.engine import offline
from mie.engine.request import FINISHED, RUNNING, WAITING, Request
from mie.engine.scheduler import ContinuousScheduler


def _current_scheduler(budget, block_size=1, max_batch=4):
    return ContinuousScheduler(
        max_batch=max_batch,
        kv="paged",
        block_size=block_size,
        kv_budget=budget,
        kv_bytes_per_token=1,
        admission="current",
        preempt_on_pressure=True,
    )


def test_fix3_hand_calculated_three_request_steps():
    requests = [
        Request(0, 0.0, [1, 2], output_len=4),
        Request(1, 0.0, [3, 4], output_len=4),
        Request(2, 1.0, [5], output_len=1),
    ]
    scheduler = _current_scheduler(6)
    caches = {0, 1}
    recomputed = []

    def on_preempt(request):
        if request.id in caches:
            caches.remove(request.id)
            recomputed.append(
                (request.id, len(request.prompt_ids) + len(request.generated))
            )

    scheduler._on_preempt = on_preempt
    scheduler.submit(requests[0])
    scheduler.submit(requests[1])

    # block_size=1, 다음 토큰 포함 필요량은 각 3이다. 예산 6에 둘 다 들어간다.
    assert [request.id for request in scheduler.schedule()] == [0, 1]
    for request in requests[:2]:
        request.generated.append(9)
    scheduler.submit(requests[2])

    # 두 실행 요청의 다음 토큰 필요량은 각 4로 합 8이므로 최신 요청 1을 내보낸다.
    # 선점이 일어난 단계에는 대기 요청 1과 2를 다시 넣지 않는다.
    assert [request.id for request in scheduler.schedule()] == [0]
    assert scheduler.preemptions == 1
    assert recomputed == [(1, 3)]
    requests[0].generated.append(9)

    # 실행 요청 0의 다음 토큰 필요량은 5로 예산에 들어간다. 대기 요청이
    # 안 들어간다고 실행 요청을 다시 내보내면 안 된다.
    assert [request.id for request in scheduler.schedule()] == [0]
    assert scheduler.preemptions == 1
    assert recomputed == [(1, 3)]
    assert scheduler.blocked_by_budget == 1


def test_fix3_preemption_step_blocks_readmission_and_new_admission():
    requests = [
        Request(0, 0.0, [1, 2], output_len=4),
        Request(1, 2.0, [3, 4], output_len=4),
        Request(2, 1.0, [5], output_len=1),
    ]
    scheduler = _current_scheduler(6)
    scheduler.submit(requests[0])
    scheduler.submit(requests[1])

    # 다음 토큰 포함 필요량은 각 3이므로 예산 6에 두 요청이 들어갑니다.
    assert [request.id for request in scheduler.schedule()] == [0, 1]
    for request in requests[:2]:
        request.generated.append(9)
    scheduler.submit(requests[2])

    # 요청 1의 arrival은 2이고 다른 대기 요청 2의 arrival은 1입니다.
    # 실행 중 요청의 다음 토큰 필요량은 각 4로 합 8이므로 최신 요청 1을 내보냅니다.
    # 선점 단계에는 요청 1의 재입장과 다른 대기 요청 2의 새 입장도 모두 막혀야 합니다.
    assert [request.id for request in scheduler.schedule()] == [0]
    assert scheduler.preemptions == 1
    assert [request.id for request in scheduler.waiting] == [2, 1]
    assert requests[1].status == WAITING
    assert requests[2].status == WAITING


def test_fix3_waiting_request_that_does_not_fit_only_blocks():
    scheduler = _current_scheduler(6)
    running = Request(0, 0.0, [1, 2], output_len=4)
    running.generated = [8, 8]
    running.status = RUNNING
    waiting = Request(1, 1.0, [1] * 6, output_len=1)
    scheduler.running = [running]
    scheduler.waiting = [waiting]

    assert [request.id for request in scheduler.schedule()] == [0]
    assert scheduler.preemptions == 0
    assert scheduler.blocked_by_budget == 1
    assert [request.id for request in scheduler.waiting] == [1]


def test_fix3_impossible_running_request_raises_clear_error():
    scheduler = _current_scheduler(4)
    request = Request(0, 0.0, [1] * 4, output_len=2)
    request.status = RUNNING
    scheduler.running = [request]

    with pytest.raises(ValueError, match="다음 토큰") as exc:
        scheduler.schedule()
    assert "KV 예산이 부족해 요청을 끝낼 수 없다" in str(exc.value)
    assert scheduler.preemptions == 0


def _property_requests():
    return [
        Request(0, 0.0, [1] * 4, output_len=4),
        Request(1, 0.0, [2] * 3, output_len=4),
        Request(2, 0.0, [3] * 7, output_len=1),
    ]


def _run_property(preempt):
    requests = _property_requests()
    budget = 12 if preempt else 100
    scheduler = _current_scheduler(budget, block_size=4, max_batch=3)
    scheduler.preempt_on_pressure = preempt
    caches = set()
    events = []
    recomputed = []
    step = 0

    def on_preempt(request):
        events.append((step, request.id))
        if request.id in caches:
            caches.remove(request.id)
            recomputed.append(
                (step, request.id, len(request.prompt_ids) + len(request.generated))
            )

    scheduler._on_preempt = on_preempt
    for request in requests:
        scheduler.submit(request)

    for step in range(100):
        if not scheduler.waiting and not scheduler.running:
            break
        scheduler._prune_finished()
        if not scheduler.waiting and not scheduler.running:
            break
        pressure_before = scheduler._reserved_bytes(pressure=True) > budget
        event_start = len(events)
        batch = scheduler.schedule()
        batch_ids = {request.id for request in batch}
        new_events = events[event_start:]

        assert all(request_id not in batch_ids for _step, request_id in new_events)
        assert all(pressure_before for _step, _request_id in new_events)
        assert batch, (step, [request.id for request in scheduler.waiting])

        for request in batch:
            caches.add(request.id)
            request.generated.append((request.id * 17 + len(request.generated)) % 31)
            if len(request.generated) >= request.output_len:
                request.status = FINISHED
                caches.discard(request.id)

        active = [
            request for request in scheduler.running
            if len(request.generated) < request.output_len
        ]
        usage = sum(scheduler._need_bytes(request) for request in active)
        assert usage <= budget
    else:
        pytest.fail("요청이 100단계 안에 끝나지 않았다")

    assert all(len(request.generated) == request.output_len for request in requests)
    return requests, events, recomputed


def test_fix3_property_preserves_tokens_and_growth_only_preemption():
    pressure_requests, events, recomputed = _run_property(True)
    baseline_requests, baseline_events, _ = _run_property(False)

    assert events
    assert baseline_events == []
    assert [request.generated for request in pressure_requests] == [
        request.generated for request in baseline_requests
    ]
    # 요청 1은 생성 토큰 하나를 가진 상태에서 선점되므로 재계산에 3+1 토큰을 더한다.
    assert recomputed == [(1, 1, 4)]


def test_fix3_final_reservation_has_zero_pressure_preemptions():
    requests = _property_requests()
    scheduler = ContinuousScheduler(
        max_batch=3,
        kv="paged",
        block_size=4,
        kv_budget=12,
        kv_bytes_per_token=1,
        admission="final",
        preempt_on_pressure=True,
    )
    for request in requests:
        scheduler.submit(request)

    # 최종 길이 예약은 각 8토큰이다. 대기 요청이 안 들어간다고 실행 요청을
    # 내보내지 않고, 완료 후 다음 요청을 입장한다.
    assert [request.id for request in scheduler.schedule()] == [0]
    assert scheduler.preemptions == 0
    assert scheduler.blocked_by_budget == 1
    requests[0].generated = [7, 7, 7, 7]
    requests[0].status = FINISHED
    assert [request.id for request in scheduler.schedule()] == [1]
    assert scheduler.preemptions == 0


def test_fix3_current_reserved_columns_are_zero_but_final_keeps_difference(monkeypatch):
    class FakeEngine:
        def __init__(self, model, **kwargs):
            self.num_blocks = kwargs.get("num_blocks")

        def step(self, requests):
            chosen = {}
            for request in requests:
                request.generated.append(7)
                chosen[request.id] = 7
                if len(request.generated) >= request.output_len:
                    request.status = FINISHED
            return chosen

        def release(self, request_id):
            pass

    monkeypatch.setattr(offline, "_OfflineEngine", FakeEngine)
    monkeypatch.setattr(offline, "_per_token", lambda model: 1)
    model = SimpleNamespace(
        cfg=SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=2),
        dtype=None,
        device="cpu",
    )

    def requests():
        return [
            Request(0, 0.0, [1], output_len=2),
            Request(1, 0.0, [1, 2], output_len=1),
        ]

    def replay(admission):
        scheduler = ContinuousScheduler(
            max_batch=2,
            kv="paged",
            block_size=4,
            kv_budget=100,
            admission=admission,
        )
        return offline.replay_offline(
            model,
            requests(),
            scheduler,
            step_cost_ns=1_000_000_000,
            kv="paged",
            block_size=4,
            summary_contract="ch09",
        )

    current = replay("current")["summary"]
    final = replay("final")["summary"]

    # 최종 길이와 현재 길이의 차이는 final 행에서만 reserved_avg/max에 남긴다.
    assert current["reserved_avg"] == 0
    assert current["reserved_max"] == 0
    assert final["reserved_avg"] == pytest.approx(2)
    assert final["reserved_max"] == 3
