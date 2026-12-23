"""ch04 장치 선택 시험(메모 6.2 「장치 선택」, 6.3절, 티켓 F86).

CPU CI에서 도는 시험은 건너뜀이 없다. 장치가 실제로 전달되는지는 GPU 없이
device="meta"로 확인한다(load_weights, rope_cos_sin, prealloc/cat 캐시,
장치가 다른 append의 오류). 동기화 횟수와 순서는 torch.cuda.synchronize와
시계를 가짜로 바꿔 「동기화 → 시계 → 순전파 → 동기화 → 시계」 순서를 본다.

GPU 시험(@pytest.mark.gpu, smollm2-135m)은 CUDA가 있어야 돌고 기본 선택
(-m "not gpu")에서 빠진다. GPU 없는 이미지에서는 skipped로 끝난다.
"""

import itertools
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import mie.cli as cli
from mie.config import ModelConfig
from mie.kv.contiguous import ContiguousKVCache
from mie.model.layers import rope_cos_sin
from mie.model.transformer import Transformer
from mie.weights import load_weights

ROOT = Path(__file__).resolve().parent.parent


def tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=64, qk_norm=False, attention_bias=False,
    )


def tiny_weights(cfg: ModelConfig) -> dict[str, torch.Tensor]:
    """무작위 초기화한 작은 가중치 사전. 묶인 임베딩은 같은 객체로 둔다."""
    g = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32) * 0.2

    embed = rand(cfg.vocab_size, cfg.hidden_size)
    weights = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": embed,  # 묶인 임베딩
    }
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        weights[p + "input_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[p + "post_attention_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[p + "self_attn.q_proj.weight"] = rand(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "self_attn.k_proj.weight"] = rand(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "self_attn.v_proj.weight"] = rand(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "self_attn.o_proj.weight"] = rand(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "mlp.gate_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        weights[p + "mlp.up_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        weights[p + "mlp.down_proj.weight"] = rand(cfg.hidden_size, cfg.intermediate_size)
    return weights


def _safetensors_dir(tmp_path: Path) -> Path:
    """묶인 임베딩(tie=True)을 재현하는 최소 safetensors 디렉터리 하나를 만든다."""
    embed = torch.randn(16, 16, generator=torch.Generator().manual_seed(1))
    save_file({"model.embed_tokens.weight": embed}, str(tmp_path / "model.safetensors"))
    return tmp_path


class FakeTokenizer:
    """고정된 토큰 열만 내는 가짜 토크나이저(test_ch04_cache_impl.py와 같은 계약)."""

    bos_id = 0
    eos_id = 2

    def __init__(self, prompt_ids=(1, 2, 3, 4, 5)):
        self._ids = list(prompt_ids)

    def encode(self, text):
        return list(self._ids)

    def decode(self, ids):
        return " ".join(f"t{t}" for t in ids)

    def token_strings(self, ids):
        return [f"t{t}" for t in ids]


# ---------------------------------------------------------------------------
# load_weights 장치 전달 (메모 목표 1)
# ---------------------------------------------------------------------------


def test_load_weights_moves_to_meta_and_shares_tied_embedding(tmp_path):
    # device="meta"면 모든 텐서가 meta에 있고, 묶인 임베딩은 올린 뒤에도 같은 객체다.
    cfg = tiny_cfg()
    assert cfg.tie_word_embeddings
    path = _safetensors_dir(tmp_path)
    weights = load_weights(path, cfg, dtype=torch.float32, device="meta")
    assert weights, "불러온 텐서가 없다"
    assert all(t.device.type == "meta" for t in weights.values())
    assert weights["lm_head.weight"] is weights["model.embed_tokens.weight"]


def test_load_weights_default_device_cpu(tmp_path):
    # device를 생략하면 예전처럼 CPU다(기존 호출자의 동작이 깨지지 않는다).
    cfg = tiny_cfg()
    path = _safetensors_dir(tmp_path)
    weights = load_weights(path, cfg, dtype=torch.float32)
    assert all(t.device.type == "cpu" for t in weights.values())
    assert weights["lm_head.weight"] is weights["model.embed_tokens.weight"]


def test_transformer_device_property():
    # Transformer.device는 읽기 전용 속성이고 embed_weight의 장치다.
    cfg = tiny_cfg()
    model = Transformer(cfg, {k: v.to("meta") for k, v in tiny_weights(cfg).items()})
    assert model.device.type == "meta"
    cpu_model = Transformer(cfg, tiny_weights(cfg))
    assert cpu_model.device.type == "cpu"


# ---------------------------------------------------------------------------
# rope_cos_sin 장치 (메모 목표 2)
# ---------------------------------------------------------------------------


def test_rope_cos_sin_follows_positions_device():
    # positions가 meta면 cos·sin도 meta다(inv_freq를 positions.device로 옮긴다).
    positions = torch.arange(4, device="meta")
    cos, sin = rope_cos_sin(positions, 8, 10000.0, dtype=torch.float32)
    assert cos.device.type == "meta"
    assert sin.device.type == "meta"
    assert cos.shape == sin.shape == (4, 8)


def test_rope_cpu_values_bit_identical():
    # CPU 결과는 inv_freq를 CPU float32로 계산한 예전 값과 비트까지 같아야 한다.
    # 기대값은 장치 선택 수정 이전 구현(2026-12-16, lab main a0e8912)의 CPU 출력에서
    # 그대로 옮긴 float32 값이다(문자열은 float32에서 왕복한다).
    cos, sin = rope_cos_sin(torch.arange(4), 8, 10000.0, dtype=torch.float32)
    expected_cos = torch.tensor([
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.5403023362159729, 0.9950041770935059, 0.9999499917030334, 0.9999995231628418,
         0.5403023362159729, 0.9950041770935059, 0.9999499917030334, 0.9999995231628418],
        [-0.416146844625473, 0.9800665974617004, 0.9998000264167786, 0.9999980330467224,
         -0.416146844625473, 0.9800665974617004, 0.9998000264167786, 0.9999980330467224],
        [-0.9899924993515015, 0.9553365111351013, 0.9995500445365906, 0.9999955296516418,
         -0.9899924993515015, 0.9553365111351013, 0.9995500445365906, 0.9999955296516418],
    ], dtype=torch.float32)
    expected_sin = torch.tensor([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.8414709568023682, 0.0998334214091301, 0.009999833069741726, 0.0009999999310821295,
         0.8414709568023682, 0.0998334214091301, 0.009999833069741726, 0.0009999999310821295],
        [0.9092974066734314, 0.19866932928562164, 0.019998665899038315, 0.0019999986980110407,
         0.9092974066734314, 0.19866932928562164, 0.019998665899038315, 0.0019999986980110407],
        [0.14112000167369843, 0.29552021622657776, 0.029995499178767204, 0.0029999956022948027,
         0.14112000167369843, 0.29552021622657776, 0.029995499178767204, 0.0029999956022948027],
    ], dtype=torch.float32)
    assert torch.equal(cos, expected_cos)
    assert torch.equal(sin, expected_sin)


# ---------------------------------------------------------------------------
# ContiguousKVCache 장치 (메모 목표 3)
# ---------------------------------------------------------------------------


def test_prealloc_cache_on_meta():
    # prealloc 저장소가 meta에 잡히고 device 속성이 그 장치를 말한다.
    cfg = tiny_cfg()
    cache = ContiguousKVCache(cfg, batch=1, dtype=torch.float32,
                              impl="prealloc", max_seq=8, device="meta")
    assert cache.device.type == "meta"
    k = torch.randn(1, 2, 3, 4, device="meta")
    v = torch.randn(1, 2, 3, 4, device="meta")
    cache.append(0, k, v)
    k_all, v_all = cache.view(0)
    assert k_all.device.type == "meta"
    assert v_all.device.type == "meta"
    assert cache.seq_len == 3


def test_cat_cache_follows_input_device():
    # cat 캐시는 들어온 K, V의 장치를 따라간다.
    cfg = tiny_cfg()
    cache = ContiguousKVCache(cfg, batch=1, dtype=torch.float32, impl="cat", device="meta")
    k = torch.randn(1, 2, 3, 4, device="meta")
    v = torch.randn(1, 2, 3, 4, device="meta")
    cache.append(0, k, v)
    k_all, _ = cache.view(0)
    assert k_all.device.type == "meta"


def test_cache_append_device_mismatch_errors():
    # 캐시와 다른 장치의 텐서가 들어오면 dtype 검사와 같은 방식으로 ValueError다.
    cfg = tiny_cfg()
    cache = ContiguousKVCache(cfg, batch=1, dtype=torch.float32,
                              impl="prealloc", max_seq=8, device="meta")
    k = torch.randn(1, 2, 1, 4)  # CPU
    v = torch.randn(1, 2, 1, 4, device="meta")
    with pytest.raises(ValueError, match="device"):
        cache.append(0, k, v)


# ---------------------------------------------------------------------------
# mie generate와 CLI의 장치 (메모 목표 4, 5)
# ---------------------------------------------------------------------------


def test_cli_generate_device_default_cpu(monkeypatch):
    # --device를 주지 않으면 모델 파라미터가 CPU에 있다(로더에 cpu가 전달된다).
    calls = []
    cfg = tiny_cfg()
    model = Transformer(cfg, tiny_weights(cfg))

    def fake_loader(name, dtype_name, device):
        calls.append(device)
        return model, cfg, FakeTokenizer()

    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", fake_loader)
    rc = cli.main(["generate", "--engine", "mie", "--max-new-tokens", "2"])
    assert rc == 0
    assert calls == ["cpu"]
    assert model.embed_weight.device.type == "cpu"
    assert model.blocks[0].q_weight.device.type == "cpu"


@pytest.mark.parametrize("extra", [
    [],
    ["--engine", "mie"],
    ["--engine", "mie", "--cache"],
    ["--cache-impl", "cat"],
    ["--report-kv", "--cache"],
    ["--timing", "--table-out", "t.json"],
    ["--timing", "--table-out", "t.json", "--cache-impl", "none,prealloc", "--interleave"],
    ["--engine", "hf"],
])
def test_cli_generate_device_cuda_unavailable_errors(monkeypatch, capsys, extra):
    # cuda를 못 쓰면 어떤 옵션 조합에서도 모델을 읽기 전에 이유 한 줄과 0이 아닌 코드로 끝낸다.
    # CPU로 바꾸지 않는다. 모델 적재 함수가 불리지 않는 것까지 단언한다.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _no_loader(*args, **kwargs):
        raise AssertionError("장치 확인 전에 모델을 읽으면 안 된다")

    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", _no_loader)
    monkeypatch.setattr(cli, "_load_model_and_tokenizer", _no_loader)
    rc = cli.main(["generate", "--device", "cuda", "--max-new-tokens", "2"] + extra)
    captured = capsys.readouterr()
    assert rc != 0
    lines = captured.err.strip().splitlines()
    assert len(lines) == 1 and "cuda" in lines[0], f"이유 한 줄이 아니다: {captured.err!r}"
    assert captured.out == ""


# ---------------------------------------------------------------------------
# 동기화 순서 (메모 목표 4): 동기화 → 시계 → 순전파 → 동기화 → 시계
# ---------------------------------------------------------------------------


def _install_timing_fakes(monkeypatch, events):
    """torch.cuda.synchronize와 시계를 가짜로 바꾼다. cuda 장치 생성은 cpu로 우회한다."""
    import mie.generate as gen

    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda *args, **kwargs: events.append("sync")
    )
    counter = itertools.count()
    monkeypatch.setattr(gen.time, "perf_counter_ns",
                        lambda: (events.append("clock"), next(counter))[1])
    original_tensor = torch.tensor

    def fake_tensor(*args, **kwargs):
        if str(kwargs.get("device", "")) == "cuda":
            kwargs["device"] = "cpu"
        return original_tensor(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", fake_tensor)


MEASURED = ["sync", "clock", "forward", "sync", "clock"]


def test_generate_nocache_cuda_sync_order(monkeypatch):
    # 캐시 없는 판도 잴 때마다 앞뒤로 동기화한다.
    from mie.generate import generate
    from mie.sampling import SamplingConfig

    events = []
    _install_timing_fakes(monkeypatch, events)

    def forward(ids):
        events.append("forward")
        return torch.zeros(1, ids.shape[1], 16)

    generate(forward, [1, 2, 3], max_new_tokens=2,
             sampling=SamplingConfig(temperature=0.0), device="cuda")
    # prefill 1회 + decode 1회(max_new_tokens=2에서 두 번째 토큰은 eos 검사와 함께 멈춤).
    assert events == MEASURED * 2, events


def test_generate_cached_cuda_sync_order(monkeypatch):
    # 캐시 판도 같은 순서를 따른다. decode_step의 입력은 cache.device에 만든다.
    from mie.generate import generate
    from mie.sampling import SamplingConfig

    events = []
    _install_timing_fakes(monkeypatch, events)
    cfg = tiny_cfg()
    cache = ContiguousKVCache(cfg, batch=1, dtype=torch.float32,
                              impl="prealloc", max_seq=8, device="cpu")

    def forward(ids, *, cache=None, start_pos=0):
        events.append("forward")
        return torch.zeros(1, ids.shape[1], 16)

    generate(forward, [1, 2, 3], max_new_tokens=2,
             sampling=SamplingConfig(temperature=0.0),
             mode="prealloc", cache=cache, device="cuda")
    assert events == MEASURED * 2, events


def test_generate_cpu_does_not_sync(monkeypatch):
    # CPU에서는 동기화를 부르지 않는다(예전 동작 유지).
    from mie.generate import generate
    from mie.sampling import SamplingConfig

    events = []
    _install_timing_fakes(monkeypatch, events)

    def forward(ids):
        events.append("forward")
        return torch.zeros(1, ids.shape[1], 16)

    generate(forward, [1, 2, 3], max_new_tokens=2,
             sampling=SamplingConfig(temperature=0.0))
    assert events == ["clock", "forward", "clock"] * 2, events


def test_decode_step_uses_cache_device():
    # decode_step의 입력 텐서는 cache.device에 만든다.
    from mie.generate import decode_step

    cfg = tiny_cfg()
    cache = ContiguousKVCache(cfg, batch=1, dtype=torch.float32,
                              impl="prealloc", max_seq=8, device="meta")
    seen = []

    def model(ids, *, cache=None, start_pos=0):
        seen.append(ids.device.type)
        return torch.zeros(1, 1, 16)

    decode_step(model, 5, cache)
    assert seen == ["meta"]


class _FakeDeviceModel:
    """run_interleaved·teacher_forced_logits가 쓰는 최소 모델 계약(cfg, dtype, device, forward)."""

    def __init__(self, seen):
        self.cfg = tiny_cfg()
        self.dtype = torch.float32
        self.device = torch.device("meta")
        self._seen = seen

    def forward(self, ids, *, cache=None, start_pos=0):
        self._seen.append(ids.device.type)
        return torch.zeros(1, ids.shape[1], 16)

    def __call__(self, ids, **kwargs):
        # teacher_forced_logits는 model(ctx)와 prefill(cache=…) 두 방식으로 부른다.
        return self.forward(ids, **kwargs)


def test_run_interleaved_uses_model_device():
    # 번갈아 실행은 모델 장치로 캐시와 입력을 만든다.
    from mie.generate import run_interleaved

    seen = []
    model = _FakeDeviceModel(seen)
    samples = run_interleaved(lambda: model, [1, 2, 3], modes=["none", "prealloc"],
                              max_new_tokens=2, warmup=0, repeat=1)
    assert set(samples) == {"none", "prealloc"}
    assert set(seen) == {"meta"}, seen


def test_teacher_forced_logits_uses_model_device():
    # teacher forcing도 모델 장치를 쓴다(none과 prealloc 둘 다).
    from mie.generate import teacher_forced_logits

    seen = []
    model = _FakeDeviceModel(seen)
    ids = [1, 2, 3, 4, 5, 6]
    for mode in ("none", "prealloc"):
        out = teacher_forced_logits(model, ids, prompt_len=3, mode=mode)
        assert out.shape == (3, 16)
    assert set(seen) == {"meta"}, seen


# ---------------------------------------------------------------------------
# GPU 시험(smollm2-135m). CUDA가 있어야 돌고 기본 선택에서 빠진다.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def smollm2_gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA 장치 없음")
    from mie.models import snapshot
    from mie.tokenizer import Tokenizer

    path = snapshot("smollm2-135m")
    return path, Tokenizer.from_pretrained(path)


def _cuda_model(path, dtype):
    cfg = ModelConfig.from_hf(path)
    weights = load_weights(path, cfg, dtype=dtype, device="cuda")
    model = Transformer(cfg, weights).eval()
    return cfg, model, weights


@pytest.mark.gpu
def test_generate_device_cuda_all_modes_gpu(smollm2_gpu):
    # none·cat·prealloc 세 판이 cuda에서 생성을 끝내고 가중치·캐시·로짓이 모두 cuda에 있다.
    from mie.generate import generate
    from mie.sampling import SamplingConfig

    path, tokenizer = smollm2_gpu
    cfg, model, weights = _cuda_model(path, torch.float32)
    assert all(t.device.type == "cuda" for t in weights.values())
    prompt_ids = tokenizer.encode("KV caching speeds up decoding")
    ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
    with torch.no_grad():
        logits = model(ids)
    assert logits.device.type == "cuda"

    for mode in ("none", "cat", "prealloc"):
        cache = None
        if mode != "none":
            cache = ContiguousKVCache(
                cfg, batch=1, dtype=torch.float32, impl=mode,
                max_seq=len(prompt_ids) + 4 if mode == "prealloc" else None,
                device="cuda",
            )
        result = generate(
            model.forward, prompt_ids, max_new_tokens=4,
            sampling=SamplingConfig(temperature=0.0), eos_id=tokenizer.eos_id,
            mode=mode, cache=cache, device="cuda",
        )
        assert result.new_ids, f"{mode} 판이 토큰을 못 뽑았다"
        if cache is not None:
            assert cache.device.type == "cuda"
        print(f"{mode}: new_tokens={len(result.new_ids)}")


@pytest.mark.gpu
def test_prefill_argmax_matches_cpu_fp32_gpu(smollm2_gpu):
    # 같은 프롬프트의 prefill 마지막 위치 argmax가 CPU fp32와 같다.
    # 이후 토큰의 일치 여부는 출력만 하고 단언하지 않는다.
    from mie.generate import generate
    from mie.sampling import SamplingConfig

    path, tokenizer = smollm2_gpu
    cfg_cpu, cpu_model, _ = _cuda_model(path, torch.float32)
    cpu_model = Transformer(cfg_cpu, load_weights(path, cfg_cpu, dtype=torch.float32)).eval()
    _, cuda_model, _ = _cuda_model(path, torch.float32)
    prompt = "KV caching speeds up decoding because"
    prompt_ids = tokenizer.encode(prompt)

    ids_cpu = torch.tensor([prompt_ids], dtype=torch.long)
    ids_cuda = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
    with torch.no_grad():
        argmax_cpu = int(cpu_model(ids_cpu)[0, -1].argmax())
        argmax_cuda = int(cuda_model(ids_cuda)[0, -1].argmax())
    assert argmax_cpu == argmax_cuda, f"prefill argmax 불일치: cpu {argmax_cpu} vs cuda {argmax_cuda}"

    def run(model, device):
        return generate(
            model.forward, prompt_ids, max_new_tokens=8,
            sampling=SamplingConfig(temperature=0.0), eos_id=tokenizer.eos_id,
            device=device,
        ).new_ids

    cpu_tokens = run(cpu_model, "cpu")
    cuda_tokens = run(cuda_model, "cuda")
    print(f"decode 8 tokens cpu={cpu_tokens} cuda={cuda_tokens} match={cpu_tokens == cuda_tokens}")


@pytest.mark.gpu
def test_alloc_delta_ge_formula_gpu(smollm2_gpu):
    # 할당 증가량이 KV 공식값 이상이다. 공식과의 비는 출력만 한다(상한은 정하지 않는다).
    from mie.cost.memory import kv_bytes

    seq = 64
    proc = subprocess.run(
        [sys.executable, str(ROOT / "bench" / "run_ch04_alloc_delta.py"),
         "--model", "smollm2-135m", "--device", "cuda", "--dtype", "bf16",
         "--seq", str(seq), "--warmup", "0", "--repeat", "10", "--json"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    record = json.loads(proc.stdout.strip().splitlines()[-1])
    formula = kv_bytes(layers=30, kv_heads=3, head_dim=64, seq=seq, batch=1, dtype="bf16")
    assert record["value"] >= formula, (
        f"할당 증가량 {record['value']} B < KV 공식값 {formula} B")
    assert record["stats"]["n"] == 10
    print(f"alloc delta median={record['value']} B, KV formula={formula} B, "
          f"ratio={record['value'] / formula:.3f}")