"""ch16 서빙 종료 경로 회귀 시험."""

import threading
import time

from bench import loadgen
from mie.engine import api


def _request_threads():
    return [
        thread for thread in threading.enumerate()
        if "process_request_thread" in thread.name
    ]


def test_shutdown_stops_worker_and_request_threads_with_queued_requests(monkeypatch):
    release_first = threading.Event()
    release_queued = threading.Event()
    first_started = threading.Event()
    call_lock = threading.Lock()
    call_count = 0
    initial_request_threads = set(_request_threads())

    class StubGenerator:
        def generate(self, prompt_ids, output_len, *, on_first_token=None, on_token=None):
            nonlocal call_count
            with call_lock:
                call_count += 1
                current_call = call_count
            if on_first_token is not None:
                on_first_token()
            if current_call == 1:
                first_started.set()
                release_first.wait(10)
            else:
                release_queued.wait(10)
            return "stub", 0.0

    serving = api.ServingEngine(StubGenerator(), metrics_enabled=False)
    httpd = api.make_server(serving, "127.0.0.1", 0)
    serve_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    serve_thread.start()
    host, port = httpd.server_address
    url = f"http://{host}:{port}"
    requests = [
        {"id": i, "arrival": 0.0, "output_len": 1, "prompt_ids": [i + 1]}
        for i in range(4)
    ]
    original_post = loadgen._post_generate
    monkeypatch.setattr(
        loadgen, "_post_generate",
        lambda request_url, request: original_post(request_url, request, timeout=0.05),
    )
    cleanup = None
    try:
        loadgen.replay(requests, url)
        assert first_started.wait(2), "stub worker did not start"
        time.sleep(0.1)

        def close_server_and_engine():
            httpd.shutdown()
            serve_thread.join(2)
            serving.shutdown()
            httpd.server_close()

        cleanup = threading.Thread(target=close_server_and_engine, daemon=True)
        cleanup.start()
        assert serving._shutdown.wait(2), "engine shutdown was not signaled"
        release_first.set()
        cleanup.join(1)

        assert not cleanup.is_alive(), "shutdown did not finish with queued requests"
        assert not serving._worker.is_alive(), "serving worker is still alive"
        new_request_threads = set(_request_threads()) - initial_request_threads
        assert not new_request_threads, "HTTP request threads are still alive"
    finally:
        release_first.set()
        release_queued.set()
        if cleanup is not None:
            cleanup.join(15)
        if serving._worker.is_alive():
            serving._worker.join(5)
        httpd.server_close()
        serve_thread.join(2)
