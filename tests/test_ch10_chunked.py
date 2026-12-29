"""ch10 chunked prefill·paged 서빙 시험.

설계 메모 ch10의 ``test_ch10_chunked.py`` 요건(조각 prefill 결과 = 한 번 prefill 결과)을
지킨다. plus: ChunkedPrefillPolicy의 decode-우선·예산 FIFO, PagedKVCache의 연속 캐시
동등성, ``mie serve``의 실패 경로(새 CLI 실패 경로 시험 요건).
"""

import json
from contextlib import nullcontext

import pytest
import torch

import mie.cli as cli
from bench.workload import make_trace, write_trace
from mie.config import ModelConfig
from mie.engine.paged_serve import PagedKVCache, percentile, serve_offline
from mie.engine.scheduler import ChunkedPrefillPolicy, PrefillJob
from mie.kv.contiguous import ContiguousKVCache
from mie.model.transformer import Transformer


def tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=64, qk_norm=False, attention_bias=False,
    )


def tiny_model(seed: int = 0) -> Transformer:
    cfg = tiny_cfg()
    g = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32) * 0.2

    embed = rand(cfg.vocab_size, cfg.hidden_size)
    weights = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": embed,
    }
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        weights[p + "input_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[p + "post_attention_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[p + "self_attn.q_proj.weight"] = rand(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "self_attn.k_proj.weight"] = rand(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "self_attn.v_proj.weight"] = rand(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "self_attn.o_proj.weight"] = rand(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim)
        weights[p + "mlp.gate_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        weights[p + "mlp.up_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        weights[p + "mlp.down_proj.weight"] = rand(cfg.hidden_size, cfg.intermediate_size)
    return Transformer(cfg, weights).eval()


class FakeTokenizer:
    bos_id = 0
    eos_id = 2

    def __init__(self, prompt_ids=(1, 2, 3)):
        self._ids = list(prompt_ids)

    def encode(self, text):
        return list(self._ids)

    def decode(self, ids):
        return " ".join(f"t{t}" for t in ids)

    def token_strings(self, ids):
        return [f"t{t}" for t in ids]


# --- ChunkedPrefillPolicy ---------------------------------------------------


def test_policy_rejects_bad_budget():
    with pytest.raises(ValueError):
        ChunkedPrefillPolicy(0)
    with pytest.raises(ValueError):
        ChunkedPrefillPolicy(-1)
    ChunkedPrefillPolicy(1)  # 1은 허용


def test_policy_decode_first():
    # decode 중 인 요청이 prefill 조각보다 먼저 나온다(decode가 prefill에 막히지 않게).
    jobs = [
        PrefillJob(id=0, decoding=False, prefill_remaining=10),
        PrefillJob(id=1, decoding=True, prefill_remaining=0),
    ]
    policy = ChunkedPrefillPolicy(token_budget=4)
    actions = policy.schedule(jobs)
    assert actions[0] == (1, 0)  # decode가 먼저
    assert any(rid == 0 and n > 0 for rid, n in actions)  # 그 다음 prefill 조각


def test_policy_respects_token_budget():
    jobs = [PrefillJob(id=0, decoding=False, prefill_remaining=100)]
    actions = ChunkedPrefillPolicy(token_budget=4).schedule(jobs)
    total = sum(n for _, n in actions)
    assert total <= 4
    assert total == 4  # 예산만큼 채운다


def test_policy_prefill_fifo_within_budget():
    # 예산 4에 prefill 3씩인 둘 → 먼저 온 요청이 먼저 채운다(FIFO).
    jobs = [
        PrefillJob(id=0, decoding=False, prefill_remaining=3),
        PrefillJob(id=1, decoding=False, prefill_remaining=3),
    ]
    actions = ChunkedPrefillPolicy(token_budget=4).schedule(jobs)
    by_id = dict(actions)
    assert by_id[0] == 3  # 앞 요청이 통째로
    assert by_id[1] == 1  # 남은 예산 1
    assert sum(n for _, n in actions) <= 4


def test_policy_only_decode_when_no_prefill():
    jobs = [PrefillJob(id=0, decoding=True, prefill_remaining=0),
            PrefillJob(id=1, decoding=True, prefill_remaining=0)]
    actions = ChunkedPrefillPolicy(token_budget=4).schedule(jobs)
    assert actions == [(0, 0), (1, 0)]


def test_policy_mixed_step_total_tokens_within_budget():
    # decode 토큰도 예산에서 먼저 차감한다(설계 메모 ch10: decode를 먼저 넣고 남은 자리에 prefill).
    # decode·prefill가 섞인 단계의 총 토큰 수(decode 한 건은 토큰 하나)가 예산을 넘으면 안 된다.
    jobs = [
        PrefillJob(id=0, decoding=True, prefill_remaining=0),
        PrefillJob(id=1, decoding=True, prefill_remaining=0),
        PrefillJob(id=2, decoding=False, prefill_remaining=10),
    ]
    actions = ChunkedPrefillPolicy(token_budget=4).schedule(jobs)
    decode_tokens = sum(1 for _, n in actions if n == 0)
    prefill_tokens = sum(n for _, n in actions if n > 0)
    assert decode_tokens + prefill_tokens <= 4


def test_policy_defers_decode_beyond_budget_to_next_step():
    # decode 요청이 예산보다 많으면 예산만큼만 이번 단계에 넣고 나머지는 다음 단계로 이월한다.
    # 설계 메모가 decode가 예산을 넘는 경우를 정하지 않아 이월로 보수적으로 갔다(보고서 질문).
    jobs = [PrefillJob(id=i, decoding=True, prefill_remaining=0) for i in range(4)]
    policy = ChunkedPrefillPolicy(token_budget=2)
    actions = policy.schedule(jobs)
    assert actions == [(0, 0), (1, 0)]
    # 이월된 decode는 앞의 decode가 끝난 다음 단계에 들어간다(버려지지 않는다).
    actions2 = policy.schedule(jobs[2:])
    assert actions2 == [(2, 0), (3, 0)]


# --- PagedKVCache ↔ ContiguousKVCache --------------------------------------


def test_paged_kv_cache_matches_contiguous():
    cfg = tiny_cfg()
    block_size, num_blocks, seq = 4, 8, 12
    contig = ContiguousKVCache(cfg, batch=1, dtype=torch.float32, impl="prealloc", max_seq=seq)
    paged = PagedKVCache(cfg, block_size=block_size, num_blocks=num_blocks, dtype=torch.float32)
    paged.set_block_table([0, 1, 2])  # 3블록 × 4 = 12 ≥ seq
    torch.manual_seed(0)
    for _pos in range(seq):
        for layer in range(cfg.num_hidden_layers):
            k = torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim)
            v = torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim)
            kc, vc = contig.append(layer, k, v)
            kp, vp = paged.append(layer, k, v)
            assert torch.equal(kc, kp)
            assert torch.equal(vc, vp)
            assert kc.shape == (1, cfg.num_key_value_heads, _pos + 1, cfg.head_dim)


# --- 조각 prefill = 한 번 prefill (로짓) ------------------------------------


def test_chunked_prefill_matches_full_prefill_logits():
    cfg = tiny_cfg()
    model = tiny_model()
    prompt = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]  # 10 토큰
    with torch.no_grad():
        # 한 번에
        cache_full = PagedKVCache(cfg, block_size=4, num_blocks=8, dtype=torch.float32)
        cache_full.set_block_table([0, 1, 2])
        out_full = model(torch.tensor([prompt]), cache=cache_full, start_pos=0)
        logits_full = out_full[0, -1]
        # 4 + 4 + 2 조각
        cache_ch = PagedKVCache(cfg, block_size=4, num_blocks=8, dtype=torch.float32)
        cache_ch.set_block_table([0, 1, 2])
        start = 0
        last = None
        for chunk in (prompt[0:4], prompt[4:8], prompt[8:10]):
            last = model(torch.tensor([chunk]), cache=cache_ch, start_pos=start)
            start += len(chunk)
        logits_ch = last[0, -1]
    assert torch.allclose(logits_full, logits_ch, atol=1e-6)


# --- serve_offline: 조각 = 한 번 (출력 토큰) --------------------------------


def _tiny_trace(tmp_path):
    trace = make_trace(seed=0, n=3, prompt_tokens=8, output_len=3,
                       shared_prefix_ratio=0.5, vocab_limit=15)
    return trace


def test_serve_chunked_matches_plain_output(tmp_path):
    cfg = tiny_cfg()
    model = tiny_model()
    trace = _tiny_trace(tmp_path)
    plain = serve_offline(model, cfg, trace, prefix_cache=False, chunked_prefill=False,
                          block_size=4, num_blocks=64)
    chunked = serve_offline(model, cfg, trace, prefix_cache=False, chunked_prefill=True,
                            token_budget=4, block_size=4, num_blocks=64)
    assert [r.output_ids for r in plain] == [r.output_ids for r in chunked]


def test_serve_prefix_cache_hit_equivalence(tmp_path):
    # prefix cache가 있어도 출력은 cache 없는 판과 같아야 한다(KV 재사용은 동등).
    cfg = tiny_cfg()
    model = tiny_model()
    trace = _tiny_trace(tmp_path)
    no_cache = serve_offline(model, cfg, trace, prefix_cache=False,
                             block_size=4, num_blocks=64)
    with_cache = serve_offline(model, cfg, trace, prefix_cache=True,
                               block_size=4, num_blocks=64)
    assert [r.output_ids for r in no_cache] == [r.output_ids for r in with_cache]
    # 두 번째 요청 이후는 prefix 적중이 있어야 한다(공유 앞부분).
    assert any(r.hit_blocks > 0 for r in with_cache)


def test_serve_full_prefix_hit_equivalence():
    # shared_prefix_ratio=1.0 → 둘째 요청부터 프롬프트 통째로 적중(start_pos가 프롬프트 끝).
    # 마지막 토큰을 다시 계산해 로짓을 얻고, 출력은 cache 없는 판과 같아야 한다.
    cfg = tiny_cfg()
    model = tiny_model()
    trace = make_trace(seed=0, n=3, prompt_tokens=8, output_len=3,
                       shared_prefix_ratio=1.0, vocab_limit=15)
    no_cache = serve_offline(model, cfg, trace, prefix_cache=False,
                             block_size=4, num_blocks=64)
    with_cache = serve_offline(model, cfg, trace, prefix_cache=True,
                               block_size=4, num_blocks=64)
    assert [r.output_ids for r in no_cache] == [r.output_ids for r in with_cache]
    assert [r.hit_blocks for r in with_cache] == [0, 2, 2]


def test_serve_partial_prompt_hit_blocks_excludes_partial_block():
    # 프롬프트 길이가 블록 배수가 아니면 마지막 반쪽 블록은 해시에도 적중에도 들어가지
    # 않는다(설계: 해시는 꽉 찬 블록에만). 부분 블록을 적중으로 세는 구현은 여기서
    # 죽는다(적대적 리뷰가 살린 count-partial-as-hit 뮤턴트).
    cfg = tiny_cfg()
    model = tiny_model()
    trace = make_trace(seed=0, n=3, prompt_tokens=10, output_len=3,
                       shared_prefix_ratio=1.0, vocab_limit=15)
    results = serve_offline(model, cfg, trace, prefix_cache=True,
                            block_size=4, num_blocks=64)
    # 10토큰 = 꽉 찬 블록 2개(4·4) + 반쪽 2토큰. 첫 요청은 적중 0,
    # 둘째 요청부터 적중은 꽉 찬 블록 2개다(반쪽 1개 아님).
    assert [r.hit_blocks for r in results] == [0, 2, 2]


def test_percentile_nearest_rank():
    # nearest-rank: r = ceil(q·n/100)(1 이상), 정렬한 표본의 r-1번째.
    assert percentile([0.1, 0.2, 0.3], 50) == 0.2
    assert percentile([0.3, 0.1, 0.2], 50) == 0.2  # 정렬되지 않은 입력도 같다
    assert percentile([0.1, 0.2, 0.3], 95) == 0.3
    assert percentile([0.5], 95) == 0.5


# --- mie serve CLI 실패 경로 -------------------------------------------------


def _no_loader(*a, **k):
    raise AssertionError("_load_engine_and_tokenizer은 호출되어선 안 된다")


def _serve_argv(*extra):
    return ["serve", "--offline", *extra]


def test_serve_rejects_chunked_without_budget_for_round_robin(
    tmp_path, monkeypatch, capsys,
):
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", _no_loader)
    trace = tmp_path / "t.jsonl"
    write_trace(_tiny_trace(tmp_path), trace)

    with pytest.raises(SystemExit) as exc:
        cli.main(_serve_argv(
            "--trace", str(trace), "--kv", "paged", "--chunked-prefill",
        ))

    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "--chunked-prefill" in error
    assert "--token-budget" in error


def test_serve_rejects_budget_without_chunked(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", _no_loader)
    trace = tmp_path / "t.jsonl"
    write_trace(_tiny_trace(tmp_path), trace)
    with pytest.raises(SystemExit) as exc:
        cli.main(_serve_argv("--trace", str(trace), "--kv", "paged", "--token-budget", "256"))
    assert exc.value.code == 2


def test_serve_rejects_contiguous_kv(monkeypatch):
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", _no_loader)
    with pytest.raises(SystemExit) as exc:
        cli.main(_serve_argv("--trace", "x.jsonl", "--kv", "contiguous"))
    assert exc.value.code == 2


def test_serve_rejects_missing_trace(monkeypatch):
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", _no_loader)
    with pytest.raises(SystemExit) as exc:
        cli.main(_serve_argv("--trace", "/nonexistent/ch10.jsonl", "--kv", "paged"))
    assert exc.value.code == 2


def test_serve_rejects_empty_trace(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", _no_loader)
    trace = tmp_path / "empty.jsonl"
    trace.write_text("")
    with pytest.raises(SystemExit) as exc:
        cli.main(_serve_argv("--trace", str(trace), "--kv", "paged"))
    assert exc.value.code == 2


def test_serve_rejects_bad_token_budget(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", _no_loader)
    trace = tmp_path / "t.jsonl"
    write_trace(_tiny_trace(tmp_path), trace)
    with pytest.raises(SystemExit) as exc:
        cli.main(_serve_argv("--trace", str(trace), "--kv", "paged",
                             "--chunked-prefill", "--token-budget", "0"))
    assert exc.value.code == 2


def test_serve_rejects_bad_dtype(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", _no_loader)
    trace = tmp_path / "t.jsonl"
    write_trace(_tiny_trace(tmp_path), trace)
    with pytest.raises(SystemExit) as exc:
        cli.main(_serve_argv("--trace", str(trace), "--kv", "paged", "--dtype", "int8"))
    assert exc.value.code == 2


def test_serve_cuda_unavailable_returns_1(monkeypatch):
    import mie.cli as c
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(c, "_load_engine_and_tokenizer", _no_loader)
    rc = cli.main(_serve_argv("--trace", "x.jsonl", "--kv", "paged", "--device", "cuda"))
    assert rc == 1


def test_serve_smoke_tiny_model(tmp_path, monkeypatch, capsys):
    cfg = tiny_cfg()
    model = tiny_model()
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer",
                        lambda name, dtype, device="cpu": (model, cfg, FakeTokenizer()))
    trace = tmp_path / "t.jsonl"
    write_trace(_tiny_trace(tmp_path), trace)
    rc = cli.main(_serve_argv("--trace", str(trace), "--kv", "paged", "--prefix-cache"))
    assert rc == 0
    out = capsys.readouterr().out
    assert "TTFT" in out or "ttft" in out.lower()


def test_serve_offline_requires_trace(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", _no_loader)
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--offline"])
    assert exc.value.code == 2
    assert "--trace" in capsys.readouterr().err


def test_serve_offline_passes_threads_to_common_pinning(tmp_path, monkeypatch):
    cfg = tiny_cfg()
    model = tiny_model()
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda name, dtype, device="cpu": (model, cfg, FakeTokenizer()),
    )
    calls = []

    def fake_pinned_threads(threads):
        calls.append(threads)
        return nullcontext()

    monkeypatch.setattr(cli, "pinned_threads", fake_pinned_threads)
    trace = tmp_path / "t.jsonl"
    write_trace(_tiny_trace(tmp_path), trace)
    rc = cli.main(_serve_argv("--trace", str(trace), "--kv", "paged", "--threads", "2"))
    assert rc == 0
    assert calls == [2]


def test_serve_offline_records_common_thread_metadata(tmp_path, monkeypatch, capsys):
    cfg = tiny_cfg()
    model = tiny_model()
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda name, dtype, device="cpu": (model, cfg, FakeTokenizer()),
    )
    calls = []

    def fake_pinned_threads(threads):
        calls.append(("pinned_threads", threads))
        return nullcontext()

    def fake_thread_metadata(threads):
        calls.append(("thread_metadata", threads))
        return {"requested_threads": threads, "torch_threads": threads}

    monkeypatch.setattr(cli, "pinned_threads", fake_pinned_threads)
    monkeypatch.setattr(cli, "thread_metadata", fake_thread_metadata)
    trace = tmp_path / "t.jsonl"
    write_trace(_tiny_trace(tmp_path), trace)

    rc = cli.main(_serve_argv("--trace", str(trace), "--kv", "paged", "--threads", "2"))

    assert rc == 0
    assert calls == [("pinned_threads", 2), ("thread_metadata", 2)]
    printed = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert printed == {"meta": {"requested_threads": 2, "torch_threads": 2}}


@pytest.mark.parametrize("start,length", [(2, 6), (1, 5), (3, 1)])
def test_paged_serve_append_block_segments_match_contiguous(start, length):
    cfg = tiny_cfg()
    total = start + length
    contiguous = ContiguousKVCache(
        cfg, batch=1, dtype=torch.float32, impl="prealloc", max_seq=total,
    )
    paged = PagedKVCache(cfg, block_size=4, num_blocks=8, dtype=torch.float32)
    paged.set_block_table([0, 1, 2])
    generator = torch.Generator().manual_seed(2000 + start * 10 + length)
    for pos in range(start):
        for layer in range(cfg.num_hidden_layers):
            k = torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim,
                            generator=generator)
            v = torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim,
                            generator=generator)
            contiguous.append(layer, k, v)
            paged.append(layer, k, v)

    for layer in range(cfg.num_hidden_layers):
        k = torch.randn(1, cfg.num_key_value_heads, length, cfg.head_dim,
                        generator=generator)
        v = torch.randn(1, cfg.num_key_value_heads, length, cfg.head_dim,
                        generator=generator)
        kc, vc = contiguous.append(layer, k, v)
        kp, vp = paged.append(layer, k, v)
        assert torch.equal(kc, kp)
        assert torch.equal(vc, vp)
        assert torch.equal(kp[:, :, start:start + length], k)
        assert torch.equal(vp[:, :, start:start + length], v)


def test_paged_serve_append_rejects_v_dtype_mismatch():
    cfg = tiny_cfg()
    cache = PagedKVCache(cfg, block_size=4, num_blocks=8, dtype=torch.float32)
    cache.set_block_table([0, 1])
    k = torch.zeros(1, cfg.num_key_value_heads, 1, cfg.head_dim, dtype=torch.float32)
    v = torch.zeros(1, cfg.num_key_value_heads, 1, cfg.head_dim, dtype=torch.float64)

    with pytest.raises(ValueError, match="v dtype"):
        cache.append(0, k, v)
    assert cache.seq_len == 0


def test_paged_serve_append_copy_count_is_per_affected_block(monkeypatch):
    cfg = tiny_cfg()
    cache = PagedKVCache(cfg, block_size=4, num_blocks=8, dtype=torch.float32)
    cache.set_block_table([0, 1], start_len=2)
    original_copy = torch.Tensor.copy_
    copied_lengths = []

    def counting_copy(self, source, *args, **kwargs):
        copied_lengths.append(self.shape[0])
        return original_copy(self, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", counting_copy)
    for layer in range(cfg.num_hidden_layers):
        k = torch.zeros(1, cfg.num_key_value_heads, 6, cfg.head_dim)
        v = torch.zeros(1, cfg.num_key_value_heads, 6, cfg.head_dim)
        cache.append(layer, k, v)

    assert sorted(copied_lengths) == [2, 2, 2, 2, 4, 4, 4, 4]


def test_diagnostic_callback_is_rejected_outside_round_robin():
    cfg = tiny_cfg()
    model = tiny_model()
    trace = _tiny_trace(None)

    with pytest.raises(ValueError, match="diagnostic"):
        serve_offline(
            model, cfg, trace, chunked_prefill=True, token_budget=4,
            diagnostic=lambda event: None,
        )
