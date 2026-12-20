"""ch12 HTTP 스트리밍을 서버 PID로 시작·종료하며 검사한다."""

import json
import os
import select
import signal
import subprocess
import sys
import urllib.request
from pathlib import Path


_SERVER_SCRIPT = r"""
import json
from mie.engine import api


class _Tokenizer:
    def encode(self, text):
        return [7] if text == "unicode" else [1, 2, 3]

    def decode(self, ids):
        ids = list(ids)
        if ids == [127, 102]:
            return "é"
        if ids == [127] or ids == [102]:
            return "\ufffd"
        return "".join({4: "A", 5: "B", 6: "C"}.get(token, "") for token in ids)


class _Generator:
    tokenizer = _Tokenizer()

    def generate(self, prompt_ids, output_len, *, on_first_token=None, on_token=None):
        if on_first_token is not None:
            on_first_token()
        tokens = [127, 102] if prompt_ids == [7] else [4, 5, 6]
        generated = tokens[:output_len]
        for token in generated:
            if on_token is not None:
                on_token(token)
        return self.tokenizer.decode(generated), 0.0


serving = api.ServingEngine(_Generator(), metrics_enabled=False)
httpd = api.make_server(serving, "127.0.0.1", 0)
host, port = httpd.server_address
print(json.dumps({"port": port}), flush=True)
try:
    httpd.serve_forever()
finally:
    httpd.server_close()
    serving.shutdown()
"""


def _start_server():
    root = Path(__file__).resolve().parents[1]
    process = subprocess.Popen(
        [sys.executable, "-c", _SERVER_SCRIPT],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready, _, _ = select.select([process.stdout], [], [], 15)
        if not ready:
            raise AssertionError("HTTP server did not print its port within 15 seconds")
        line = process.stdout.readline()
        if not line:
            raise AssertionError(f"HTTP server exited before startup: {process.stderr.read()}")
        return process, json.loads(line)["port"]
    except Exception:
        if process.poll() is None:
            os.kill(process.pid, signal.SIGTERM)
        process.wait(timeout=5)
        raise


def _stop_server(process):
    if process.poll() is None:
        os.kill(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.kill(process.pid, signal.SIGKILL)
        process.wait(timeout=5)


def test_v1_generate_streams_token_events_and_stops_only_spawned_pid():
    process, port = _start_server()
    try:
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/generate",
            data=json.dumps({"prompt": "hello", "max_tokens": 3, "stream": True}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=15) as response:
            assert response.status == 200
            assert response.headers.get("Content-Type", "").startswith("text/event-stream")
            body = response.read().decode("utf-8")
        events = [line[5:].strip() for line in body.splitlines() if line.startswith("data:")]
        assert events[-1] == "[DONE]"
        payloads = [json.loads(event) for event in events[:-1]]
        assert [payload["choices"][0]["delta"]["content"] for payload in payloads] == ["A", "B", "C"]
    finally:
        _stop_server(process)
    assert process.poll() is not None


def test_v1_completions_stream_uses_the_openai_response_shape():
    process, port = _start_server()
    try:
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions",
            data=json.dumps({
                "model": "Qwen/Qwen3-8B", "prompt": [1, 2, 3],
                "max_tokens": 2, "stream": True,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=15) as response:
            assert response.status == 200
            body = response.read().decode("utf-8")
        events = [line[5:].strip() for line in body.splitlines() if line.startswith("data:")]
        assert events[-1] == "[" + "DONE]"
        payloads = [json.loads(event) for event in events[:-1]]
        texts = [payload["choices"][0]["text"] for payload in payloads if payload["choices"]]
        assert [text for text in texts if text] == ["A", "B"]
        assert payloads[-1]["usage"]["completion_tokens"] == 2
    finally:
        _stop_server(process)
    assert process.poll() is not None


def test_v1_generate_stream_matches_full_decode_for_split_multibyte_token():
    process, port = _start_server()
    try:
        stream_request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/generate",
            data=json.dumps({
                "prompt": "unicode", "max_tokens": 2, "stream": True,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(stream_request, timeout=15) as response:
            assert response.status == 200
            stream_body = response.read().decode("utf-8")
        events = [line[5:].strip() for line in stream_body.splitlines()
                  if line.startswith("data:")]
        assert events[-1] == "[DONE]"
        payloads = [json.loads(event) for event in events[:-1]]
        streamed = "".join(
            payload["choices"][0]["delta"]["content"] for payload in payloads
        )

        full_request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/generate",
            data=json.dumps({"prompt": "unicode", "max_tokens": 2}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(full_request, timeout=15) as response:
            full = json.loads(response.read().decode("utf-8"))["text"]

        assert full == "é"
        assert streamed == full
    finally:
        _stop_server(process)
