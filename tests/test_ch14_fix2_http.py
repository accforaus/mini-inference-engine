"""F199 fix2 HTTP index cache, EOS and KV-cache contracts."""

from types import SimpleNamespace

import pytest
import torch

from mie.constrained_decoding import FSMError
from mie.engine import api


class _Tokenizer:
    eos_id = 0
    texts = {0: "", 1: "1", 2: "2"}

    def encode(self, _text):
        return [9]

    def decode(self, ids):
        return "".join(self.texts.get(token, "") for token in ids)

    def decoded_token_texts(self):
        return dict(self.texts)


class _CacheModel:
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self):
        self.config = SimpleNamespace(vocab_size=3)
        self.cfg = SimpleNamespace(
            num_hidden_layers=1, num_key_value_heads=1, head_dim=1,
        )
        self.calls = []

    def __call__(self, ids, *, cache=None, start_pos=0):
        self.calls.append((ids.detach().cpu().tolist(), cache, start_pos))
        if cache is not None:
            shape = (1, 1, ids.shape[1], 1)
            cache.append(0, torch.zeros(shape), torch.zeros(shape))
        logits = torch.full((1, ids.shape[1], 3), -100.0)
        logits[0, -1, 1 if start_pos == 0 else 0] = 100.0
        return logits


class _RejectingGenerator:
    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.calls = []

    def prepare_schema(self, schema):
        raise FSMError("이 어휘로 수락에 닿을 수 없다")

    def generate(self, prompt_ids, output_len, **kwargs):
        self.calls.append((prompt_ids, output_len, kwargs))
        return "1", 0.25


class _FinishGenerator:
    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.last_finish_reason = "stop"

    def prepare_schema(self, schema):
        return object()

    def generate(self, prompt_ids, output_len, **kwargs):
        return "1", 0.25


def _request(base, path, body):
    import json
    import urllib.error
    import urllib.request

    request = urllib.request.Request(
        f"{base}{path}", data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, exc.read().decode("utf-8")
        finally:
            exc.close()


def _running_server(generator):
    from contextlib import contextmanager
    import threading

    @contextmanager
    def running():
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

    return running()


def test_schema_index_cache_limit_bounds_memory():
    assert api._SCHEMA_INDEX_CACHE_LIMIT == 4


def test_schema_index_is_cached_by_normalized_json(monkeypatch):
    generator = api.GenerationEngine.__new__(api.GenerationEngine)
    generator.tokenizer = _Tokenizer()
    generator.model = _CacheModel()
    generator.cfg = generator.model.cfg
    calls = []

    def fake_build(*args, **kwargs):
        calls.append((args, kwargs))
        return object()

    monkeypatch.setattr(api, "build_vocab_index", fake_build)
    first = generator.prepare_schema({"type": "integer"})
    second = generator.prepare_schema({"type": "integer"})
    assert first is second
    assert len(calls) == 1


def test_unreachable_schema_is_400_before_streaming_headers():
    generator = _RejectingGenerator()
    with _running_server(generator) as base:
        status, body = _request(base, "/v1/generate", {
            "prompt": "hello", "max_tokens": 2, "stream": True,
            "schema": {"type": "integer"},
        })
    assert status == 400, body
    assert generator.calls == []


def test_constrained_completion_finish_reason_is_stop():
    generator = _FinishGenerator()
    with _running_server(generator) as base:
        status, body = _request(base, "/v1/completions", {
            "prompt": [9], "max_tokens": 2, "schema": {"type": "integer"},
        })
    assert status == 200, body
    import json
    payload = json.loads(body)
    assert payload["choices"][0]["finish_reason"] == "stop"


def test_constrained_generation_uses_kv_cache_and_actual_usage():
    generator = api.GenerationEngine.__new__(api.GenerationEngine)
    generator.model = _CacheModel()
    generator.tokenizer = _Tokenizer()
    generator.cfg = generator.model.cfg
    generator.device = "cpu"
    generator._torch_dtype = torch.float32
    generator.engine = SimpleNamespace(last_kv_usage=0.0)

    text, kv_usage = generator.generate([9], 4, schema={"type": "integer"})

    assert text == "1"
    assert generator.last_finish_reason == "stop"
    # prefill 한 토큰과 첫 생성 토큰을 decode_step에 넣은 뒤 EOS에서 멈춘다.
    # 캐시에는 prompt 1개와 content token 1개, 총 2개가 실제 저장된다.
    assert kv_usage == pytest.approx(2 / 5)
    assert len(generator.model.calls) == 2
    assert all(call[1] is not None for call in generator.model.calls)
    assert generator.model.calls[1][2] == 1
