"""F199 Task 3: HTTP schema validation and constrained GenerationEngine."""

from contextlib import contextmanager
import json
from types import SimpleNamespace
import threading
import urllib.error
import urllib.request

import pytest
import torch

from mie.engine import api
from mie.schema import MAX_ENUM_VALUES, MAX_OBJECT_KEYS, MAX_SCHEMA_BYTES


class _Tokenizer:
    texts = {0: "", 1: "1", 2: "2", 3: "x", 4: "-"}

    def encode(self, _text):
        return [9]

    def decode(self, ids):
        return "".join(self.texts.get(token, "") for token in ids)

    def decoded_token_texts(self):
        return dict(self.texts)


class _LegacyGenerator:
    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.calls = []

    def generate(self, prompt_ids, output_len, *, on_first_token=None, on_token=None):
        call = {"prompt_ids": list(prompt_ids), "output_len": output_len, "events": []}
        self.calls.append(call)
        if on_first_token is not None:
            on_first_token()
            call["events"].append("first")
        generated = [1, 2][:output_len]
        for token in generated:
            if on_token is not None:
                on_token(token)
                call["events"].append(token)
        return self.tokenizer.decode(generated), 0.25


@contextmanager
def _running_server(generator):
    serving = api.ServingEngine(generator, metrics_enabled=False)
    httpd = api.make_server(serving, "127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address
    try:
        yield f"http://{host}:{port}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        serving.shutdown()
        thread.join(5)


def _request(base, path, body):
    request = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return response.status, response.headers, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, exc.headers, exc.read().decode("utf-8")
        finally:
            exc.close()


def _stream_events(body):
    events = [line[5:].strip() for line in body.splitlines() if line.startswith("data:")]
    assert events[-1] == "[DONE]"
    return [json.loads(event) for event in events[:-1]]


def _assert_400(response):
    status, _headers, body = response
    assert status == 400, body
    assert json.loads(body)["error"]


_ENDPOINT_CASES = [
    ("/generate", {"prompt_ids": [9], "output_len": 2}, ["first"]),
    ("/v1/generate", {"prompt": "hello", "max_tokens": 2}, ["first"]),
    ("/v1/generate", {"prompt": "hello", "max_tokens": 2, "stream": True},
     ["first", 1, 2]),
    ("/v1/completions", {"prompt": [9], "max_tokens": 2}, ["first", 1, 2]),
    ("/v1/completions", {"prompt": [9], "max_tokens": 2, "stream": True},
     ["first", 1, 2]),
]


def test_absent_schema_preserves_legacy_generator_and_response_shapes():
    generator = _LegacyGenerator()
    with _running_server(generator) as base:
        for path, body, expected_events in _ENDPOINT_CASES:
            status, _headers, response_body = _request(base, path, body)
            assert status == 200, response_body
            if body.get("stream"):
                events = _stream_events(response_body)
                if path == "/v1/generate":
                    assert [event["choices"][0]["delta"]["content"] for event in events] == [
                        "1", "2"
                    ]
                else:
                    assert [event["choices"][0]["text"] for event in events if event["choices"]] == [
                        "1", "2"
                    ]
                    assert events[-1]["usage"] == {"completion_tokens": 2}
            elif path == "/v1/completions":
                payload = json.loads(response_body)
                assert payload["choices"][0]["text"] == "12"
                assert payload["usage"] == {"completion_tokens": 2}
            else:
                payload = json.loads(response_body)
                assert payload["text"] == "12"
                assert set(payload) == {"text", "ttft_s", "e2e_s"}
        assert len(generator.calls) == len(_ENDPOINT_CASES)
        assert [call["events"] for call in generator.calls] == [
            case[2] for case in _ENDPOINT_CASES
        ]


class _ConstrainedModel:
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self):
        self.config = SimpleNamespace(vocab_size=5)
        self.cfg = SimpleNamespace(
            num_hidden_layers=1, num_key_value_heads=1, head_dim=1,
        )
        self.calls = []

    def __call__(self, ids, *, cache=None, start_pos=0):
        self.calls.append(ids.detach().cpu().tolist())
        if cache is not None:
            shape = (1, 1, ids.shape[1], 1)
            cache.append(0, torch.zeros(shape), torch.zeros(shape))
        logits = torch.full((1, ids.shape[1], 5), -100.0)
        last = logits[0, -1]
        last[3] = 100.0
        if start_pos == 0:
            last[1] = 50.0
        elif start_pos == 1:
            last[2] = 50.0
        else:
            last[1] = 50.0
        return logits


class _NoCacheEngine:
    def __init__(self):
        self.calls = []
        self.last_kv_usage = 0.75

    def generate(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        raise AssertionError("constrained generation must not use the cache engine")


def _constrained_generation_engine():
    generator = api.GenerationEngine.__new__(api.GenerationEngine)
    generator.model = _ConstrainedModel()
    generator.tokenizer = _Tokenizer()
    generator.cfg = generator.model.cfg
    generator.device = "cpu"
    generator._torch_dtype = torch.float32
    generator.engine = _NoCacheEngine()
    return generator


def test_generation_engine_schema_is_greedy_constrained_and_preserves_callbacks():
    generator = _constrained_generation_engine()
    events = []
    text, kv_usage = generator.generate(
        [9], 2,
        on_first_token=lambda: events.append("first"),
        on_token=lambda token: events.append(token),
        schema={"type": "integer"},
    )
    assert text == "12"
    assert kv_usage == pytest.approx(2 / 3)
    assert events == ["first", 1, 2]
    assert generator.model.calls == [[[9]], [[1]]]
    assert generator.engine.calls == []


def test_generation_engine_schema_none_keeps_legacy_engine_path():
    class LegacyEngine:
        def __init__(self):
            self.calls = []
            self.last_kv_usage = 0.5

        def generate(self, prompt_ids, output_len, *, on_first_token=None, on_token=None):
            self.calls.append((list(prompt_ids), output_len))
            if on_first_token is not None:
                on_first_token()
            generated = [1, 2][:output_len]
            for token in generated:
                if on_token is not None:
                    on_token(token)
            return generated

    generator = api.GenerationEngine.__new__(api.GenerationEngine)
    generator.tokenizer = _Tokenizer()
    generator.engine = LegacyEngine()
    events = []
    text, kv_usage = generator.generate(
        [9], 2,
        on_first_token=lambda: events.append("first"),
        on_token=lambda token: events.append(token),
        schema=None,
    )
    assert text == "12"
    assert kv_usage == 0.5
    assert events == ["first", 1, 2]
    assert generator.engine.calls == [([9], 2)]


@pytest.mark.parametrize("path,body", [
    case[:2] for case in _ENDPOINT_CASES
])
def test_valid_schema_reaches_constrained_generation_on_every_endpoint(path, body):
    generator = _constrained_generation_engine()
    request_body = dict(body)
    request_body["schema"] = {"type": "integer"}
    with _running_server(generator) as base:
        status, _headers, response_body = _request(base, path, request_body)
        assert status == 200, response_body
        if request_body.get("stream"):
            events = _stream_events(response_body)
            if path == "/v1/generate":
                content = [
                    event["choices"][0]["delta"]["content"]
                    for event in events
                    if event["choices"] and "content" in event["choices"][0]["delta"]
                ]
                assert content == ["1", "2"]
            else:
                content = [
                    event["choices"][0]["text"]
                    for event in events
                    if event["choices"] and event["choices"][0].get("text")
                ]
                assert content == ["1", "2"]
                assert events[-1]["usage"] == {"completion_tokens": 2}
            assert any(
                event["choices"] and event["choices"][0].get("finish_reason") == "length"
                for event in events
            )
        elif path == "/v1/completions":
            payload = json.loads(response_body)
            assert payload["choices"][0]["text"] == "12"
            assert payload["choices"][0]["finish_reason"] == "length"
            assert payload["usage"] == {"completion_tokens": 2}
        else:
            payload = json.loads(response_body)
            assert payload["text"] == "12"
            assert payload["finish_reason"] == "length"
            assert set(payload) == {"text", "ttft_s", "e2e_s", "finish_reason"}
    assert generator.model.calls == [[[9]], [[1]]]
    assert generator.engine.calls == []


_INVALID_ENDPOINT_CASES = [
    ("/generate", {"prompt_ids": [9], "output_len": 1}),
    ("/v1/generate", {"prompt": "hello", "max_tokens": 1}),
    ("/v1/generate", {"prompt": "hello", "max_tokens": 1, "stream": True}),
    ("/v1/completions", {"prompt": [9], "max_tokens": 1}),
    ("/v1/completions", {"prompt": [9], "max_tokens": 1, "stream": True}),
]


@pytest.mark.parametrize("path,body", _INVALID_ENDPOINT_CASES)
@pytest.mark.parametrize("schema", [
    pytest.param(None, id="null"),
    pytest.param({"type": "array"}, id="invalid-type"),
    pytest.param({"type": "string", "minLength": 1}, id="unsupported-keyword"),
])
def test_invalid_schema_is_400_before_generation_or_streaming(path, body, schema):
    generator = _LegacyGenerator()
    request_body = dict(body)
    request_body["schema"] = schema
    with _running_server(generator) as base:
        _assert_400(_request(base, path, request_body))
    assert generator.calls == []


def _object_key_limit_schema():
    return {
        "type": "object",
        "properties": {
            f"k{index}": {"type": "integer"}
            for index in range(MAX_OBJECT_KEYS + 1)
        },
    }


def _dfa_limit_schema():
    values = [
        chr(0x61 + index) + chr(0x41 + (index * 7) % 26) * 139
        for index in range(MAX_ENUM_VALUES)
    ]
    return {"enum": values}


@pytest.mark.parametrize("path,body", [
    ("/generate", {"prompt_ids": [9], "output_len": 1}),
    ("/v1/generate", {"prompt": "hello", "max_tokens": 1}),
    ("/v1/completions", {"prompt": [9], "max_tokens": 1}),
])
@pytest.mark.parametrize("schema", [
    pytest.param({"enum": ["x" * MAX_SCHEMA_BYTES]}, id="schema-bytes"),
    pytest.param(_object_key_limit_schema(), id="object-keys"),
    pytest.param({"enum": list(range(MAX_ENUM_VALUES + 1))}, id="enum-values"),
    pytest.param(_dfa_limit_schema(), id="dfa-states"),
])
def test_schema_limit_excess_is_400_before_generation(path, body, schema):
    generator = _LegacyGenerator()
    request_body = dict(body)
    request_body["schema"] = schema
    with _running_server(generator) as base:
        _assert_400(_request(base, path, request_body))
    assert generator.calls == []
