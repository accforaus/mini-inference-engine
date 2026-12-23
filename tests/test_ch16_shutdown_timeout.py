"""ServingEngine 종료 상한과 늦은 작업자 완료 회귀 시험."""

import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from mie.engine import api


def _request_threads():
    return [
        thread for thread in threading.enumerate()
        if "process_request_thread" in thread.name
    ]


def _wait_until(predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


def _post(url, slot, outcomes):
    body = json.dumps({"prompt_ids": [slot + 1], "output_len": 1}).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            outcomes[slot] = ("ok", response.status, json.loads(response.read()))
    except urllib.error.HTTPError as exc:
        outcomes[slot] = ("error", exc.code, exc.read().decode())
    except Exception as exc:  # noqa: BLE001 - 스레드에서 시험 결과로 수집한다
        outcomes[slot] = ("exception", exc)


def _cleanup_engine(serving, release):
    release.set()
    serving._shutdown.set()
    serving._queue.put(None)
    serving._worker.join(3)


def test_shutdown_timeout_releases_http_request_threads():
    release = threading.Event()
    started = threading.Event()

    class StubGenerator:
        def generate(self, prompt_ids, output_len, *, on_first_token=None, on_token=None):
            started.set()
            release.wait(2)
            return "late", 0.0

    serving = api.ServingEngine(StubGenerator(), metrics_enabled=False)
    httpd = api.make_server(serving, "127.0.0.1", 0)
    serve_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    serve_thread.start()
    host, port = httpd.server_address
    url = f"http://{host}:{port}/generate"
    initial_request_threads = set(_request_threads())
    outcomes = {}
    clients = []
    server_closed = False
    try:
        first = threading.Thread(target=_post, args=(url, 0, outcomes))
        first.start()
        clients.append(first)
        assert started.wait(2), "stub worker did not start"
        second = threading.Thread(target=_post, args=(url, 1, outcomes))
        second.start()
        clients.append(second)
        _wait_until(lambda: serving._queue.qsize() >= 1)

        httpd.shutdown()
        serve_thread.join(2)
        with pytest.raises(TimeoutError):
            serving.shutdown(timeout=0.1)
        for client in clients:
            client.join(2)
        assert all(not client.is_alive() for client in clients)
        assert set(outcomes) == {0, 1}
        assert all(outcome[0] == "error" for outcome in outcomes.values())
        httpd.server_close()
        server_closed = True
        assert not (set(_request_threads()) - initial_request_threads)
    finally:
        _cleanup_engine(serving, release)
        if not server_closed:
            httpd.shutdown()
            httpd.server_close()
        serve_thread.join(2)
        for client in clients:
            client.join(3)

    assert all(not client.is_alive() for client in clients)
    assert set(outcomes) == {0, 1}
    assert all(outcome[0] == "error" for outcome in outcomes.values())
    assert not (set(_request_threads()) - initial_request_threads)


def test_shutdown_waits_for_inflight_request_within_timeout():
    release = threading.Event()
    started = threading.Event()
    shutdown_started = threading.Event()
    shutdown_done = threading.Event()

    class StubGenerator:
        def generate(self, prompt_ids, output_len, *, on_first_token=None, on_token=None):
            started.set()
            release.wait(2)
            return "finished", 0.0

    serving = api.ServingEngine(StubGenerator(), metrics_enabled=False)
    outcomes = {}
    errors = {}

    def submit():
        try:
            outcomes["result"] = serving.submit([1], 1)
        except Exception as exc:  # noqa: BLE001 - 스레드에서 시험 결과로 수집한다
            errors["request"] = exc

    def shutdown():
        shutdown_started.set()
        try:
            serving.shutdown(timeout=2)
        except Exception as exc:  # noqa: BLE001 - 스레드에서 시험 결과로 수집한다
            errors["shutdown"] = exc
        finally:
            shutdown_done.set()

    request_thread = threading.Thread(target=submit)
    shutdown_thread = threading.Thread(target=shutdown)
    try:
        request_thread.start()
        assert started.wait(2), "stub worker did not start"
        shutdown_thread.start()
        assert shutdown_started.wait(2)
        assert not shutdown_done.wait(0.05), "shutdown did not wait for generation"
        release.set()
        request_thread.join(3)
        shutdown_thread.join(3)
        assert not request_thread.is_alive()
        assert not shutdown_thread.is_alive()
        assert errors == {}
        assert outcomes["result"]["text"] == "finished"
        assert not serving._worker.is_alive()
    finally:
        _cleanup_engine(serving, release)
        request_thread.join(3)
        shutdown_thread.join(3)


def test_late_worker_does_not_overwrite_cancelled_result(monkeypatch):
    release = threading.Event()
    started = threading.Event()
    jobs = []
    original_job = api._Job

    def capture_job(*args, **kwargs):
        job = original_job(*args, **kwargs)
        jobs.append(job)
        return job

    monkeypatch.setattr(api, "_Job", capture_job)

    class StubGenerator:
        def generate(self, prompt_ids, output_len, *, on_first_token=None, on_token=None):
            started.set()
            release.wait(2)
            return "late", 0.0

    serving = api.ServingEngine(StubGenerator(), metrics_enabled=True)
    errors = {}

    def submit():
        try:
            serving.submit([1], 1)
        except Exception as exc:  # noqa: BLE001 - 스레드에서 시험 결과로 수집한다
            errors["request"] = exc

    request_thread = threading.Thread(target=submit)
    try:
        request_thread.start()
        assert started.wait(2), "stub worker did not start"
        assert len(jobs) == 1
        with pytest.raises(TimeoutError):
            serving.shutdown(timeout=0.1)
        request_thread.join(3)
        assert not request_thread.is_alive()
        assert isinstance(errors["request"], RuntimeError)
        cancelled_error = jobs[0].error
        completed_before = serving.completed.value

        release.set()
        serving._worker.join(3)
        assert not serving._worker.is_alive()
        assert jobs[0].result is None
        assert jobs[0].error is cancelled_error
        assert serving.completed.value == completed_before == 0
    finally:
        _cleanup_engine(serving, release)
        request_thread.join(3)
