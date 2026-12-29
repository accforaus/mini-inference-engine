"""ch01 생성 루프·CLI·토크나이저 시험.

- mie/generate.py: 캐시 없는 생성 루프. 순전파는 HF 모델로 대신한다(ch02에서 엔진으로 교체).
- mie/cli.py: mie generate·mie tokenize·mie flops.
- mie/tokenizer.py: tokenizers 래퍼. encode는 BOS를 붙이지 않는다.
- mie/prompts.py: FIXED_PROMPT·FIXED_PROMPT_TOKENS.

모델을 받는 시험은 SmolLM2-135M(models.toml 고정 revision, 토큰 없이 내려받는다)을 쓴다.
CPU 조건: 스레드 4(CPU_THREADS), fp32.
"""

import json
import time
from pathlib import Path

import pytest
import torch

import mie.cli as cli
from mie.generate import CPU_THREADS, generate
from mie.models import snapshot
from mie.prompts import FIXED_PROMPT, FIXED_PROMPT_TOKENS
from mie.sampling import SamplingConfig
from mie.tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
FIBONACCI_PROMPT = "def fibonacci(n):"


class FakeForward:
    """정해진 토큰 열을 차례로 내는 가짜 순전파. 받은 입력을 기록한다.

    logits[0, -1, t] = 1인 one-hot이라 greedy면 t가 뽑힌다.
    """

    def __init__(self, token_sequence, vocab=8):
        self.token_sequence = token_sequence
        self.vocab = vocab
        self.calls = []
        self.step = 0

    def __call__(self, ids):
        self.calls.append([int(x) for x in ids[0].tolist()])
        t = self.token_sequence[min(self.step, len(self.token_sequence) - 1)]
        self.step += 1
        logits = torch.zeros(1, ids.shape[1], self.vocab, dtype=torch.float32)
        logits[0, -1, t] = 1.0
        return logits


@pytest.fixture(scope="module")
def model_path():
    return snapshot("smollm2-135m")


@pytest.fixture(scope="module")
def tokenizer(model_path):
    return Tokenizer.from_pretrained(model_path)


@pytest.fixture(scope="module")
def hf_model_fp32(model_path):
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(CPU_THREADS)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()
    return model


def _forward(hf_model):
    def forward(ids):
        with torch.no_grad():
            return hf_model(input_ids=ids).logits

    return forward


def test_step_ns_length():
    torch.set_num_threads(CPU_THREADS)
    cfg = SamplingConfig(temperature=0.0)
    r = generate(FakeForward([1, 2, 3, 4, 5, 6]), [7, 8], max_new_tokens=5, sampling=cfg)
    assert len(r.step_ns) == len(r.new_ids) - 1
    assert r.prefill_ns > 0
    # max_new_tokens = 1이면 step_ns == []
    r1 = generate(FakeForward([1]), [7], max_new_tokens=1, sampling=cfg)
    assert r1.step_ns == []
    assert len(r1.new_ids) == 1
    # eos로 일찍 끝나도 같은 관계
    r2 = generate(FakeForward([1, 2, 3, 4]), [0], max_new_tokens=4, sampling=cfg, eos_id=3)
    assert r2.new_ids[-1] == 3
    assert len(r2.step_ns) == len(r2.new_ids) - 1


@pytest.mark.parametrize("mode", ["none", "prealloc"])
def test_prefill_includes_first_token_selection(monkeypatch, mode):
    import mie.generate as generate_module

    class FakeClock:
        def __init__(self):
            self.now = 0

        def __call__(self):
            return self.now

        def advance(self, nanoseconds):
            self.now += nanoseconds

    class TimingCache:
        batch = 1
        device = "cpu"

        def __init__(self):
            self.seq_len = 0

    class TimedForward(FakeForward):
        def __init__(self, clock):
            super().__init__([2, 3])
            self.clock = clock

        def __call__(self, ids, cache=None, start_pos=0):
            self.clock.advance(100)
            if cache is not None:
                cache.seq_len = start_pos + ids.shape[1]
            return super().__call__(ids)

    clock = FakeClock()
    monkeypatch.setattr(generate_module.time, "perf_counter_ns", clock)

    def fake_sample(logits, sampling, rng):
        clock.advance(30)
        return int(torch.argmax(logits))

    monkeypatch.setattr(generate_module, "sample", fake_sample)
    cache = TimingCache() if mode == "prealloc" else None

    result = generate_module.generate(
        TimedForward(clock), [7, 8], max_new_tokens=2,
        sampling=SamplingConfig(temperature=0.0), mode=mode, cache=cache,
        device="cpu",
    )

    assert result.new_ids == [2, 3]
    assert result.prefill_ns == 130
    assert result.step_ns == [100]


def test_temperature0_is_deterministic():
    torch.set_num_threads(CPU_THREADS)
    cfg = SamplingConfig(temperature=0.0)
    a = generate(FakeForward([2, 3, 4, 5]), [1], max_new_tokens=4, sampling=cfg)
    b = generate(FakeForward([2, 3, 4, 5]), [1], max_new_tokens=4, sampling=cfg)
    assert a.new_ids == b.new_ids


def test_timing_ignores_eos():
    # --timing(eos_id=None)은 eos를 무시하고 항상 max_new_tokens개를 만든다.
    # 뽑은 eos를 그대로 다음 입력으로 넣어 계속한다.
    torch.set_num_threads(CPU_THREADS)
    eos = 3
    tokens = [5, 3, 7, 6, 5, 3, 1]
    cfg = SamplingConfig(temperature=0.0)
    # eos_id를 주면 eos에서 멈춘다.
    r_stop = generate(FakeForward(tokens), [0], max_new_tokens=6, sampling=cfg, eos_id=eos)
    assert r_stop.new_ids == [5, 3]
    # eos_id=None이면 계속한다.
    fwd = FakeForward(tokens)
    r_run = generate(fwd, [0], max_new_tokens=6, sampling=cfg, eos_id=None)
    assert len(r_run.new_ids) == 6
    # 뽑은 eos를 그대로 다음 decode 입력에 넣으므로 그 입력에 eos id가 들어 있다.
    decode_inputs = [call[-1] for call in fwd.calls[1:]]
    assert eos in decode_inputs


def test_timing_uses_perf_counter_ns(monkeypatch):
    # time.perf_counter_ns를 정해진 값을 차례로 내는 가짜로 바꾸면
    # prefill_ns와 step_ns가 그 차이와 정확히 같다.
    values = iter([0, 100, 200, 500, 700, 1200])
    real = time.perf_counter_ns

    def fake():
        try:
            return next(values)
        except StopIteration:
            return real()

    monkeypatch.setattr(time, "perf_counter_ns", fake)
    torch.set_num_threads(CPU_THREADS)
    r = generate(
        FakeForward([1, 2, 3]), [0], max_new_tokens=3,
        sampling=SamplingConfig(temperature=0.0),
    )
    assert r.prefill_ns == 100
    assert r.step_ns == [300, 500]


def test_seed_changes_sample(model_path, tokenizer, hf_model_fp32):
    # 온도 1에서 seed 0과 1의 토큰열이 다르다(고정 프롬프트에서 실제로 다른지 확인하고 사례를 고른다).
    torch.set_num_threads(CPU_THREADS)
    prompt_ids = tokenizer.encode(FIXED_PROMPT)
    forward = _forward(hf_model_fp32)
    seqs = []
    for seed in (0, 1):
        r = generate(
            forward, prompt_ids, max_new_tokens=8,
            sampling=SamplingConfig(temperature=1.0, seed=seed),
        )
        seqs.append(r.new_ids)
    assert seqs[0] != seqs[1]


def test_fixed_prompt_token_count(model_path, tokenizer):
    ids = tokenizer.encode(FIXED_PROMPT)
    assert len(ids) == FIXED_PROMPT_TOKENS == 10
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(model_path)
    assert ids == hf_tok(FIXED_PROMPT)["input_ids"]


def test_encode_adds_no_bos(model_path, tokenizer):
    ids = tokenizer.encode(FIXED_PROMPT)
    assert ids[0] != tokenizer.bos_id
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(model_path)
    assert ids[0] == hf_tok(FIXED_PROMPT)["input_ids"][0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fixed_prompt_no_eos_within_64(model_path, tokenizer, dtype):
    # 고정 revision, greedy, 64토큰, 스레드 4에서 FIXED_PROMPT의 생성 토큰에 eos가 없다.
    # fp32와 bf16 둘 다 확인한다.
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(CPU_THREADS)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype, attn_implementation="eager"
    )
    model.eval()
    prompt_ids = tokenizer.encode(FIXED_PROMPT)
    r = generate(
        _forward(model), prompt_ids, max_new_tokens=64,
        sampling=SamplingConfig(temperature=0.0), eos_id=tokenizer.eos_id,
    )
    assert len(r.new_ids) == 64
    assert tokenizer.eos_id not in r.new_ids


def test_greedy_matches_hf_generate(model_path, tokenizer, hf_model_fp32):
    # 우리 루프의 greedy 토큰열 = HF generate(do_sample=False) 토큰열.
    assert next(hf_model_fp32.parameters()).dtype == torch.float32
    torch.set_num_threads(CPU_THREADS)
    cfg = SamplingConfig(temperature=0.0)
    prompt_ids = tokenizer.encode(FIXED_PROMPT)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)
    with torch.no_grad():
        hf_out = hf_model_fp32.generate(input_ids, do_sample=False, max_new_tokens=64, eos_token_id=None)
    hf_tokens = hf_out[0].tolist()[len(prompt_ids):]
    assert len(hf_tokens) == 64
    ours = generate(_forward(hf_model_fp32), prompt_ids, max_new_tokens=64, sampling=cfg, eos_id=None)
    assert ours.new_ids == hf_tokens
    # eos로 멈추는 사례: 길이가 64보다 짧고 마지막 토큰이 eos다.
    fib_ids = tokenizer.encode(FIBONACCI_PROMPT)
    fib_input = torch.tensor([fib_ids], dtype=torch.long)
    with torch.no_grad():
        hf_out = hf_model_fp32.generate(
            fib_input, do_sample=False, max_new_tokens=64, eos_token_id=tokenizer.eos_id
        )
    hf_tokens = hf_out[0].tolist()[len(fib_ids):]
    assert len(hf_tokens) < 64
    assert hf_tokens[-1] == tokenizer.eos_id
    ours = generate(
        _forward(hf_model_fp32), fib_ids, max_new_tokens=64,
        sampling=cfg, eos_id=tokenizer.eos_id,
    )
    assert ours.new_ids == hf_tokens


def test_timing_continues_after_eos_like_hf(model_path, tokenizer, hf_model_fp32):
    # def fibonacci(n):, fp32에서 --timing 판(eos_id=None)의 토큰 64개가
    # HF generate(do_sample=False, max_new_tokens=64, eos_token_id=None)과 같다.
    torch.set_num_threads(CPU_THREADS)
    prompt_ids = tokenizer.encode(FIBONACCI_PROMPT)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)
    with torch.no_grad():
        hf_out = hf_model_fp32.generate(
            input_ids, do_sample=False, max_new_tokens=64, eos_token_id=None
        )
    hf_tokens = hf_out[0].tolist()[len(prompt_ids):]
    assert len(hf_tokens) == 64
    ours = generate(
        _forward(hf_model_fp32), prompt_ids, max_new_tokens=64,
        sampling=SamplingConfig(temperature=0.0), eos_id=None,
    )
    assert ours.new_ids == hf_tokens


def test_tokenizer_matches_hf(model_path, tokenizer):
    # 한국어·영어 예문 묶음에서 Tokenizer.encode가 HF AutoTokenizer(고정 revision)와
    # 같은 id를 내고, decode(encode(x)) == x다.
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(model_path)
    examples = [
        "인공 지능은 텍스트를 토큰으로 나누어 처리한다.",
        "KV 캐시는 자기 회귀 디코딩을 빠르게 만든다.",
        "The quick brown fox jumps over the lazy dog.",
        "Autoregressive decoding generates one token at a time.",
        "Hello, world! 123",
    ]
    for text in examples:
        assert tokenizer.encode(text) == hf_tok(text)["input_ids"], text
        assert tokenizer.decode(tokenizer.encode(text)) == text, text


def test_cli_flops_table_columns(tmp_path, monkeypatch):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert cli.main(["flops", "--n-ctx-list", "1,64", "--table-out", "fwd_flops.json"]) == 0
    doc = json.loads((tmp_path / "fwd_flops.json").read_text(encoding="utf-8"))
    names = [c["name"] for c in doc["columns"]]
    assert names == ["n_ctx", "2N", "lm_head", "attention", "total", "lm_head_over_2N"]
    assert [r[0] for r in doc["rows"]] == [1, 64]
    for n_ctx, two_n, lm_head, attention, total, ratio in doc["rows"]:
        assert total == two_n + lm_head + attention
        assert ratio == lm_head / two_n


def test_cli_generate_show_ids_shape(capsys):
    assert cli.main(["generate", "--max-new-tokens", "3", "--show-ids"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    # 토큰마다 id와 문자열 한 줄, 끝에 생성 수 한 줄.
    assert len(lines) == 4
    for line in lines[:3]:
        token_id, token_str = line.split("\t")
        assert type(int(token_id)) is int
        assert token_str
    assert lines[3] == "new_tokens: 3"


def test_cli_tokenize_shape(capsys):
    assert cli.main(["tokenize", "--text", "KV caching speeds up decoding"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].startswith("n_tokens: ")
    n = int(lines[0].split(": ", 1)[1])
    assert lines[1].startswith("ids: ")
    ids = json.loads(lines[1][len("ids: "):])
    assert len(ids) == n


def test_timing_table_excludes_prefill(tmp_path, monkeypatch):
    # --timing --table-out의 열은 position·mode·n·median·p95/max(mode는 none)이고,
    # 첫 position이 프롬프트 길이 + 1이며 행 수가 max_new_tokens - 1이다.
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main([
        "generate", "--timing", "--max-new-tokens", "4",
        "--warmup", "0", "--repeat", "10", "--table-out", "step_latency.json",
    ])
    assert rc == 0
    doc = json.loads((tmp_path / "step_latency.json").read_text(encoding="utf-8"))
    names = [c["name"] for c in doc["columns"]]
    assert names[:4] == ["position", "mode", "n", "median"]
    assert names[4] in ("p95", "max")
    rows = doc["rows"]
    assert len(rows) == 3  # max_new_tokens - 1. prefill은 표에 넣지 않는다.
    assert all(r[1] == "none" for r in rows)
    positions = [r[0] for r in rows]
    assert positions == sorted(positions)
    assert positions[0] == 11  # FIXED_PROMPT 길이 10 + 1
    assert all(r[2] == 10 for r in rows)  # n = 반복 수