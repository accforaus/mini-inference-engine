"""F193 request diagnostics and prefill waiting-queue contracts."""

from bench import run_ch10_chunked as runner


def _event(request_id, arrival, start, first_token, status="complete"):
    return {
        "id": request_id,
        "arrival": arrival,
        "start": start,
        "first_token": first_token,
        "wait_s": None if start is None else start - arrival,
        "prefill_s": (
            None if start is None or first_token is None
            else first_token - start
        ),
        "status": status,
    }


def test_queue_at_tracks_increase_hold_and_resolution():
    events = [
        _event(0, 0.0, 2.0, 3.0),
        _event(1, 1.0, 4.0, 5.0),
        _event(2, 5.0, 6.0, 7.0),
    ]

    assert [runner.queue_at(events, t) for t in range(7)] == [
        1, 2, 1, 1, 0, 1, 0,
    ]


def test_queue_at_right_truncates_unstarted_incomplete_at_condition_end():
    event = _event(0, 0.0, None, None, status="incomplete")

    assert runner.queue_at([event], 9.0, condition_end=10.0) == 1
    assert runner.queue_at([event], 10.0, condition_end=10.0) == 0
    assert event["start"] is None
    assert event["first_token"] is None


def test_queue_at_does_not_invent_timeout_completion():
    event = _event(0, 0.0, None, None, status="incomplete")

    assert runner.queue_at([event], 9.0) is None
    assert event["start"] is None
    assert event["first_token"] is None


def test_queue_at_uses_actual_start_for_started_incomplete_request():
    event = _event(0, 0.0, 4.0, None, status="incomplete")

    assert runner.queue_at([event], 3.0) == 1
    assert runner.queue_at([event], 4.0) == 0


def test_queue_at_distinguishes_missing_fields_from_explicit_null():
    missing_arrival = _event(0, 0.0, None, None, status="incomplete")
    del missing_arrival["arrival"]
    null_arrival = _event(1, 0.0, None, None, status="incomplete")
    null_arrival["arrival"] = None
    missing_start = _event(2, 0.0, None, None, status="incomplete")
    del missing_start["start"]
    null_start = _event(3, 0.0, None, None, status="incomplete")

    assert runner.queue_at([missing_arrival], 9.0, condition_end=10.0) is None
    assert runner.queue_at([null_arrival], 9.0, condition_end=10.0) is None
    assert runner.queue_at([missing_start], 9.0, condition_end=10.0) is None
    assert runner.queue_at([null_start], 9.0, condition_end=10.0) == 1
