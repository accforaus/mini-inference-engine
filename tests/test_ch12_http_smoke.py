"""ch12 HTTP 스트리밍을 서버 PID로 시작·종료하며 검사한다."""

import json
import os
import select
import signal
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path


_SERVER_SCRIPT = r"""
import json
from mie.engine import api


_BYTE_TOKENS = {
    4: b"A",
    5: b"B",
    6: b"C",
    127: "é".encode("utf-8")[:1],
    102: "é".encode("utf-8")[1:],
}
_KOREAN_TOKENS = list(range(200, 200 + len("안녕하세요".encode("utf-8"))))
for _index, _byte in enumerate("안녕하세요".encode("utf-8")):
    _BYTE_TOKENS[200 + _index] = bytes([_byte])


class _Tokenizer:
    def encode(self, text):
        if text == "unicode":
            return [7]
        if text == "korean":
            return [8]
        return [1, 2, 3]

    def decode(self, ids):
        data = b"".join(_BYTE_TOKENS.get(token, b"") for token in ids)
        return data.decode("utf-8", errors="replace")


class _Generator:
    tokenizer = _Tokenizer()

    def generate(self, prompt_ids, output_len, *, on_first_token=None, on_token=None):
        if on_first_token is not None:
            on_first_token()
        if prompt_ids == [7]:
            tokens = [127, 102]
        elif prompt_ids == [8]:
            tokens = _KOREAN_TOKENS
        else:
            tokens = [4, 5, 6]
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


def _stream_payloads(body):
    prefix = "data" + ":"
    events = [line[len(prefix):].strip() for line in body.splitlines()
              if line.startswith(prefix)]
    assert events[-1] == "[" + "DONE" + "]"
    return [json.loads(event) for event in events[:-1]]


def _deltas(payloads):
    return [payload["choices"][0]["delta"]["content"] for payload in payloads]


def _korean_request(port, max_tokens, stream):
    body = {"prompt": "korean", "max_tokens": max_tokens, "stream": stream}
    return urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )


def test_v1_generate_korean_stream_matches_nonstream_text():
    process, port = _start_server()
    try:
        with urllib.request.urlopen(_korean_request(port, 15, True), timeout=15) as response:
            assert response.status == 200
            payloads = _stream_payloads(response.read().decode("utf-8"))
        streamed = "".join(_deltas(payloads))

        with urllib.request.urlopen(_korean_request(port, 15, False), timeout=15) as response:
            assert response.status == 200
            full = json.loads(response.read().decode("utf-8"))["text"]

        assert full == "안녕하세요"
        assert streamed == full
        assert _deltas(payloads) == ["안", "녕", "하", "세", "요"]
    finally:
        _stop_server(process)


def test_v1_generate_korean_stream_has_no_empty_deltas_at_truncated_character():
    process, port = _start_server()
    try:
        with urllib.request.urlopen(_korean_request(port, 14, True), timeout=15) as response:
            assert response.status == 200
            payloads = _stream_payloads(response.read().decode("utf-8"))
        deltas = _deltas(payloads)

        assert deltas == ["안", "녕", "하", "세", "\ufffd"]
        assert all(delta for delta in deltas)
    finally:
        _stop_server(process)


def _assert_v1_generate_400(port, body, expected_error):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        urllib.request.urlopen(request, timeout=15)
    except urllib.error.HTTPError as exc:
        assert exc.code == 400
        payload = json.loads(exc.read().decode("utf-8"))
        exc.close()
        assert payload == {"error": expected_error}
    else:
        raise AssertionError("expected HTTP 400")


def test_v1_generate_rejects_zero_max_tokens():
    process, port = _start_server()
    try:
        _assert_v1_generate_400(
            port,
            {"prompt": "korean", "max_tokens": 0, "stream": False},
            "max_tokens는 1 이상의 정수여야 한다",
        )
    finally:
        _stop_server(process)


def test_v1_generate_rejects_non_boolean_stream():
    process, port = _start_server()
    try:
        _assert_v1_generate_400(
            port,
            {"prompt": "korean", "max_tokens": 1, "stream": "yes"},
            "stream은 bool이어야 한다",
        )
    finally:
        _stop_server(process)
