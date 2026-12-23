"""ch12 엔진 기능 플래그와 greedy 출력 동등성 시험."""

from contextlib import nullcontext
from itertools import product

import pytest
import torch

from mie.config import ModelConfig
from mie.engine import engine as engine_module
from mie.engine.engine import Engine
from mie.engine.request import Request
from mie.model.transformer import Transformer


PROMPT_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
OUTPUT_LEN = 4
FLAG_NAMES = ("kv_cache", "continuous", "paged", "prefix_cache", "chunked_prefill")


def _config(**kwargs):
    return engine_module.EngineConfig(**kwargs)


def _tiny_model() -> Transformer:
    cfg = ModelConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=64, qk_norm=False, attention_bias=False,
    )
    generator = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float32) * 0.2

    embed = rand(cfg.vocab_size, cfg.hidden_size)
    weights = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": embed,
        "model.layers.0.input_layernorm.weight": torch.ones(cfg.hidden_size),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(cfg.hidden_size),
        "model.layers.0.self_attn.q_proj.weight": rand(16, 16),
        "model.layers.0.self_attn.k_proj.weight": rand(8, 16),
        "model.layers.0.self_attn.v_proj.weight": rand(8, 16),
        "model.layers.0.self_attn.o_proj.weight": rand(16, 16),
        "model.layers.0.mlp.gate_proj.weight": rand(32, 16),
        "model.layers.0.mlp.up_proj.weight": rand(32, 16),
        "model.layers.0.mlp.down_proj.weight": rand(16, 32),
    }
    return Transformer(cfg, weights).eval()


def _direct_greedy(model, prompt_ids, output_len):
    ids = list(prompt_ids)
    generated = []
    with torch.no_grad():
        for _ in range(output_len):
            logits = model(torch.tensor([ids], dtype=torch.long))
            token = int(torch.argmax(logits[0, -1]).item())
            generated.append(token)
            ids.append(token)
    return generated


@pytest.mark.parametrize(
    "values",
    list(product((False, True), repeat=len(FLAG_NAMES))),
    ids=lambda values: "-".join(
        f"{name}={int(value)}" for name, value in zip(FLAG_NAMES, values)
    ),
)
def test_all_flag_combinations_match_direct_greedy(values):
    model = _tiny_model()
    expected = _direct_greedy(model, PROMPT_IDS, OUTPUT_LEN)
    config = _config(
        **dict(zip(FLAG_NAMES, values)),
        token_budget=3,
        block_size=4,
        num_blocks=64,
    )
    actual = Engine(model, config).generate(PROMPT_IDS, OUTPUT_LEN)
    assert actual == expected


def test_no_cache_flag_does_not_allocate_a_kv_cache():
    model = _tiny_model()
    engine = Engine(model, _config(kv_cache=False, continuous=False))
    request = Request(0, 0.0, PROMPT_IDS, output_len=2)
    engine.step([request])
    assert len(request.generated) == 1
    assert engine.caches == {}


def test_paged_flag_selects_paged_cache():
    from mie.kv.paged_cache import PagedKVCache

    model = _tiny_model()
    engine = Engine(model, _config(paged=True, block_size=4, num_blocks=64))
    request = Request(0, 0.0, PROMPT_IDS, output_len=2)
    engine.step([request])
    assert isinstance(engine.caches[request.id], PagedKVCache)


def test_prefix_cache_reuses_full_prompt_blocks():
    model = _tiny_model()
    engine = Engine(
        model,
        _config(paged=True, prefix_cache=True, block_size=4, num_blocks=64),
    )
    prompt = PROMPT_IDS[:8]
    first = engine.generate(prompt, 2)
    assert engine.last_prefix_hits == 0
    second = engine.generate(prompt, 2)
    assert second == first
    assert engine.last_prefix_hits == 2


def test_chunked_prefill_uses_the_token_budget(monkeypatch):
    import mie.engine.paged_serve as paged_serve

    original_forward = paged_serve._forward
    input_lengths = []

    def recording_forward(state, model, ids, start_pos):
        input_lengths.append(len(ids))
        return original_forward(state, model, ids, start_pos)

    monkeypatch.setattr(paged_serve, "_forward", recording_forward)
    model = _tiny_model()
    engine = Engine(
        model,
        _config(
            paged=True,
            chunked_prefill=True,
            token_budget=3,
            block_size=4,
            num_blocks=64,
        ),
    )
    engine.generate(PROMPT_IDS, 2)
    assert input_lengths[:4] == [3, 3, 3, 1]


def test_continuous_false_uses_sequential_requests(monkeypatch):
    model = _tiny_model()
    engine = Engine(model, _config(continuous=False, block_size=4, num_blocks=64))
    requests = [
        Request(0, 0.0, [1, 2, 3], output_len=1),
        Request(1, 0.0, [4, 5], output_len=1),
    ]
    expected = {
        request.id: _direct_greedy(model, request.prompt_ids, 1)[0]
        for request in requests
    }
    seen = []
    original = Engine._segments

    def recording_segments(self, reqs):
        seen.append(len(reqs))
        return original(self, reqs)

    monkeypatch.setattr(Engine, "_segments", recording_segments)
    chosen = engine.step(requests)

    assert seen == [1, 1]
    assert chosen == expected


def _install_fake_http_server(monkeypatch):
    from mie import cli
    from mie.engine import api

    captured = {}

    class FakeEngine:
        def __init__(self, model, *, config=None, dtype=None, device=None):
            captured["engine_loaded"] = True
            captured["config"] = config
            captured["dtype"] = dtype
            captured["device"] = device

    class FakeServing:
        def __init__(self, engine, metrics_enabled=False):
            pass

        def shutdown(self):
            pass

    class FakeServer:
        server_address = ("127.0.0.1", 0)

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr(api, "GenerationEngine", FakeEngine)
    monkeypatch.setattr(api, "ServingEngine", FakeServing)
    monkeypatch.setattr(api, "make_server", lambda serving, host, port: FakeServer())
    monkeypatch.setattr(cli, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(cli, "thread_metadata", lambda threads: {})
    return captured


def test_http_cli_passes_engine_flags(monkeypatch):
    from mie import cli

    captured = _install_fake_http_server(monkeypatch)
    rc = cli.main([
        "serve", "--http", "--kv", "paged", "--prefix-cache",
        "--chunked-prefill", "--token-budget", "3",
    ])

    assert rc == 0
    config = captured["config"]
    assert config.paged is True
    assert config.prefix_cache is True
    assert config.chunked_prefill is True
    assert config.token_budget == 3


def test_http_cli_closes_server_when_serving_shutdown_times_out(monkeypatch):
    from mie import cli
    from mie.engine import api

    events = []

    class FakeEngine:
        def __init__(self, *args, **kwargs):
            pass

    class FakeServing:
        def __init__(self, engine, metrics_enabled=False):
            pass

        def shutdown(self):
            events.append("serving.shutdown")
            raise TimeoutError("timeout")

    class FakeServer:
        server_address = ("127.0.0.1", 12345)

        def serve_forever(self):
            events.append("serve_forever")

        def shutdown(self):
            events.append("httpd.shutdown")

        def server_close(self):
            events.append("httpd.server_close")

    monkeypatch.setattr(api, "GenerationEngine", FakeEngine)
    monkeypatch.setattr(api, "ServingEngine", FakeServing)
    monkeypatch.setattr(api, "make_server", lambda serving, host, port: FakeServer())
    monkeypatch.setattr(cli, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(cli, "thread_metadata", lambda threads: {})

    with pytest.raises(TimeoutError, match="timeout"):
        cli.main(["serve", "--http", "--port", "12345"])

    assert events == [
        "serve_forever", "httpd.shutdown", "serving.shutdown", "httpd.server_close",
    ]


def test_http_cli_passes_gpu_dtype_and_device_as_a_pair(monkeypatch):
    from mie import cli

    captured = _install_fake_http_server(monkeypatch)
    rc = cli.main([
        "serve", "--http", "--device", "cuda", "--dtype", "bf16",
    ])

    assert rc == 0
    assert captured["dtype"] == "bf16"
    assert captured["device"] == "cuda"


@pytest.mark.parametrize(
    "extra",
    [
        ["--prefix-cache"],
        ["--chunked-prefill", "--token-budget", "3"],
    ],
    ids=["prefix", "chunked"],
)
def test_http_cli_maps_implicit_special_flags_to_paged(monkeypatch, extra):
    from mie import cli

    captured = _install_fake_http_server(monkeypatch)
    rc = cli.main(["serve", "--http", *extra])

    assert rc == 0
    assert captured["config"].paged is True


@pytest.mark.parametrize(
    "argv",
    [
        ["serve", "--http", "--kv", "contiguous", "--prefix-cache"],
        ["serve", "--http", "--kv", "contiguous", "--chunked-prefill"],
        ["serve", "--http", "--block-size", "4"],
        ["serve", "--http", "--prefix-cache", "--block-size", "4"],
        [
            "serve", "--http", "--chunked-prefill", "--token-budget", "3",
            "--block-size", "4",
        ],
        ["serve", "--http", "--chunked-prefill", "--token-budget", "0"],
        ["serve", "--http", "--token-budget", "3"],
        ["serve", "--http", "--kv", "paged", "--block-size", "0"],
        [
            "serve", "--http", "--kv", "paged", "--block-size", "4",
            "--block-size", "8",
        ],
        ["serve", "--http", "--dtype", "fp32"],
        ["serve", "--http", "--device", "cpu"],
        ["serve", "--offline", "--http"],
    ],
)
def test_http_cli_rejects_invalid_options_before_model_loading(monkeypatch, argv):
    from mie import cli

    captured = _install_fake_http_server(monkeypatch)
    with pytest.raises(SystemExit) as exc_info:
        cli.main(argv)

    assert exc_info.value.code == 2
    assert "engine_loaded" not in captured


def test_flags_record_script_uses_the_same_flag_axis():
    from bench import run_ch12_flags

    assert run_ch12_flags.FLAG_NAMES == FLAG_NAMES
