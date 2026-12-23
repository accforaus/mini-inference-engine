"""F186 trace, Little law, queue, and fixed-mean workload contracts."""

import statistics

import pytest


def test_trace_summary_uses_actual_arrivals_and_longest_arrival_ordinal():
    from bench.ch08_metrics import trace_summary

    rows = [
        {"id": 10, "arrival": 2.0, "output_len": 2},
        {"id": 11, "arrival": 2.5, "output_len": 7},
        {"id": 12, "arrival": 4.0, "output_len": 3},
    ]
    result = trace_summary(rows)

    assert result["request_count"] == 3
    assert result["last_arrival"] == pytest.approx(4.0)
    assert result["mean_arrival_interval"] == pytest.approx(1.0)
    assert result["mean_output_len"] == pytest.approx(4.0)
    assert result["median_output_len"] == pytest.approx(3.0)
    assert result["p95_output_len"] == pytest.approx(7.0)
    assert result["max_output_len"] == 7
    assert result["longest_request_id"] == 11
    assert result["longest_request_arrival"] == pytest.approx(2.5)
    assert result["longest_request_arrival_ordinal"] == 2
    assert result["longest_request_arrival_index"] == 1


def test_little_law_integrates_clipped_events_and_reports_trailing_requests():
    from bench.ch08_metrics import little_law_check

    rows = [
        {"id": 0, "arrival": 0.0, "finish": 4.0, "e2e": 4.0},
        {"id": 1, "arrival": 1.0, "finish": 3.0, "e2e": 2.0},
        {"id": 2, "arrival": 2.0, "finish": 6.0, "e2e": 4.0},
    ]
    result = little_law_check(rows, 1.0, 5.0)

    # On [1, 5], the event-integrated areas are 2 + 3 + 2 + 1 = 8.
    assert result["time_average_concurrency"] == pytest.approx(2.0)
    assert result["completed_requests"] == 2
    assert result["throughput_req_s"] == pytest.approx(0.5)
    assert result["mean_e2e_s"] == pytest.approx(3.0)
    assert result["lambda_w"] == pytest.approx(1.5)
    assert result["law_residual"] == pytest.approx(0.5)
    assert result["law_holds"] is False
    assert result["trailing_request_ids"] == [2]
    assert result["note"]


def test_little_law_full_observation_satisfies_lambda_w():
    from bench.ch08_metrics import little_law_check

    rows = [
        {"id": 0, "arrival": 0.0, "finish": 4.0},
        {"id": 1, "arrival": 1.0, "finish": 3.0},
        {"id": 2, "arrival": 2.0, "finish": 6.0},
    ]
    result = little_law_check(rows, 0.0, 6.0)

    assert result["time_average_concurrency"] == pytest.approx(10.0 / 6.0)
    assert result["throughput_req_s"] == pytest.approx(0.5)
    assert result["mean_e2e_s"] == pytest.approx(10.0 / 3.0)
    assert result["law_residual"] == pytest.approx(0.0, abs=1e-12)
    assert result["law_holds"] is True
    assert result["trailing_request_ids"] == []


def test_little_law_zero_duration_at_observation_start_has_no_concurrency():
    from bench.ch08_metrics import little_law_check

    result = little_law_check(
        [{"id": 0, "arrival": 1.0, "finish": 1.0}], 1.0, 5.0,
    )

    assert result["integrated_request_time"] == pytest.approx(0.0)
    assert result["time_average_concurrency"] == pytest.approx(0.0)
    assert result["law_residual"] == pytest.approx(0.0)
    assert result["law_holds"] is True


def test_little_law_zero_duration_in_middle_does_not_change_concurrency():
    from bench.ch08_metrics import little_law_check

    result = little_law_check(
        [
            {"id": 0, "arrival": 1.0, "finish": 5.0},
            {"id": 1, "arrival": 2.0, "finish": 2.0},
        ],
        1.0,
        5.0,
    )

    assert result["integrated_request_time"] == pytest.approx(4.0)
    assert result["time_average_concurrency"] == pytest.approx(1.0)
    assert result["trailing_request_ids"] == []


def test_little_law_preserves_active_and_end_completion_integration():
    from bench.ch08_metrics import little_law_check

    result = little_law_check(
        [
            {"id": 0, "arrival": 0.0, "finish": 4.0},
            {"id": 1, "arrival": 1.0, "finish": 5.0},
            {"id": 2, "arrival": 0.0, "finish": 1.0},
        ],
        1.0,
        5.0,
    )

    assert result["integrated_request_time"] == pytest.approx(7.0)
    assert result["time_average_concurrency"] == pytest.approx(1.75)
    assert result["trailing_request_ids"] == []


def _queue_rows(count=10):
    rows = []
    for i in range(count):
        arrival = 100.0 + i
        start = arrival + 2.0 + i
        first_token = start + 1.0
        tokens = 1 if i == 0 else i + 2
        finish = first_token + max(tokens - 1, 0) * (i + 1)
        rows.append({
            "id": i,
            "scheduler": "continuous",
            "arrival": arrival,
            "start": start,
            "first_token": first_token,
            "finish": finish,
            "tokens": tokens,
        })
    return rows


def test_queue_breakdown_uses_arrival_and_excludes_one_token_tpot():
    from bench.ch08_metrics import queue_breakdown

    result = queue_breakdown({"continuous": _queue_rows()})["continuous"]

    assert result["wait"]["samples"] == [float(i + 2) for i in range(10)]
    assert result["wait"]["p50"] == pytest.approx(6.5)
    assert result["first_execution"]["samples"] == [1.0] * 10
    assert result["first_execution"]["p50"] == pytest.approx(1.0)
    assert result["tpot"]["samples"] == [float(i + 1) for i in range(1, 10)]
    assert result["tpot"]["n"] == 9
    assert result["tpot"]["p50"] is None
    assert result["tpot"]["p95"] is None
    assert result["tpot"]["max"] == pytest.approx(10.0)


def test_queue_breakdown_p95_uses_existing_minimum_sample_rule():
    from bench.ch08_metrics import queue_breakdown

    rows = _queue_rows(30)
    result = queue_breakdown(rows)["continuous"]
    assert result["tpot"]["n"] == 29
    assert result["tpot"]["p95"] is None

    rows = _queue_rows(31)
    result = queue_breakdown(rows)["continuous"]
    assert result["tpot"]["n"] == 30
    assert result["tpot"]["p95"] == pytest.approx(30.0)


def test_little_law_note_reports_clipped_flag_and_trailing_request_ids():
    from bench.ch08_metrics import little_law_check

    clipped = little_law_check(
        [{"id": 7, "arrival": 0.0, "finish": 10.0}], 1.0, 5.0,
    )
    assert clipped["clipped_observation"] is True
    assert "clipped_observation=true" in clipped["note"]
    assert "trailing_request_ids=[7]" in clipped["note"]

    complete = little_law_check(
        [{"id": 8, "arrival": 1.0, "finish": 5.0}], 1.0, 5.0,
    )
    assert complete["clipped_observation"] is False
    assert "clipped_observation=false" in complete["note"]
    assert "trailing_request_ids=없음" in complete["note"]


def test_fixed_mean_workload_preserves_mean_and_exposes_variance():
    from sim.batching import LENGTH_DISTS, generate_fixed_mean_workload

    variances = []
    for length_dist in LENGTH_DISTS:
        for seed in (0, 1):
            rows = generate_fixed_mean_workload(
                seed, 2.0, length_dist, n=32, prompt_len=2, mean_output_len=8,
            )
            lengths = [row["output_len"] for row in rows]
            assert len(rows) == 32
            assert min(lengths) >= 1
            assert statistics.fmean(lengths) == pytest.approx(8.0)
            variances.append(statistics.pvariance(lengths))
            if length_dist == "fixed":
                assert statistics.pvariance(lengths) == pytest.approx(0.0)

    assert max(variances) > min(variances)
