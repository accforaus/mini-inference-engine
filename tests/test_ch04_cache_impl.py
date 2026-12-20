"""ch04 캐시 구현 시험: cat/prealloc, 번갈아 실행, mie generate의 캐시 옵션.

메모 6.3절 test_ch04_cache_impl.py 표를 따른다. 구조를 보는 시험은 무작위 초기화한
작은 우리 엔진 모델과 가짜 토크나이저를 쓰고, 값 대조 시험만 실모델(SmolLM2-135M)을 쓴다.
시험 하나는 10초 이내로 둔다(반복은 --repeat 2 --warmup 0 같은 작은 값으로 본다).
"""

import json
from pathlib import Path

import pytest
import torch

import mie.cli as cli
from mie.config import ModelConfig
from mie.cost.memory import KV_REPORT_SEQS, SEQ_QWEN3_8B
from mie.generate import generate, run_interleaved, teacher_forced_logits
from mie.kv.contiguous import ContiguousKVCache
from mie.model.transformer import Transformer
from mie.prompts import FIXED_PROMPT_TOKENS

ROOT = Path(__file__).resolve().parent.parent
SMOLLM2_CONFIG = ROOT / "tests" / "fixtures" / "configs" / "smollm2-135m" / "config.json"
QWEN3_8B_CONFIG = ROOT / "tests" / "fixtures" / "configs" / "qwen3-8b" / "config.json"


def tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=64, qk_norm=False, attention_bias=False,
    )


def tiny_model(seed: int = 0) -> Transformer:
    """무작위 초기화한 작은 우리 엔진 모델. 가중치는 작게 잡아 발산을 막는다."""
    cfg = tiny_cfg()
    g = torch.Generator().manual_seed(seed)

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
        weights[p + "self_attn.o_proj.weight"] = rand(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim)
        weights[p + "mlp.gate_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        weights[p + "mlp.up_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        weights[p + "mlp.down_proj.weight"] = rand(cfg.hidden_size, cfg.intermediate_size)
    return Transformer(cfg, weights).eval()


class FakeTokenizer:
    """고정된 토큰 열만 내는 가짜 토크나이저."""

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


class RecordingModel:
    """호출 순서와 판을 기록하는 가짜 모델. run_interleaved의 규칙 시험에만 쓴다.

    forward는 cache 인자를 받는다(우리 엔진 규약). cache가 있으면 그 판의 impl을,
    없으면 "none"으로 기록한다. 로짓은 마지막 위치에 one-hot(도는 토큰)이라 greedy가 결정적이다.
    """

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.calls: list[str] = []

    @property
    def dtype(self):
        return torch.float32

    @property
    def device(self):
        return torch.device("cpu")

    def forward(self, ids, *, cache=None, start_pos=0, return_hidden=False):
        self.calls.append("none" if cache is None else cache.impl)
        logits = torch.zeros(1, ids.shape[1], self.cfg.vocab_size, dtype=torch.float32)
        logits[0, -1, (len(self.calls) % 5) + 1] = 1.0
        return logits


def _rotate(modes, r):
    r = r % len(modes)
    return list(modes[r:]) + list(modes[:r])


def test_cat_and_prealloc_same_logits():
    # 두 구현의 로짓이 비트 단위로 같다(fp32, teacher forcing).
    model = tiny_model()
    ids = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    prompt_len = 4
    torch.testing.assert_close(
        teacher_forced_logits(model, ids, prompt_len=prompt_len, mode="cat"),
        teacher_forced_logits(model, ids, prompt_len=prompt_len, mode="prealloc"),
        rtol=0, atol=0,
    )


def test_prealloc_overflow_is_error():
    # max_seq를 넘으면 조용히 늘리지 않고 오류.
    cache = ContiguousKVCache(tiny_cfg(), batch=1, dtype=torch.float32, impl="prealloc", max_seq=4)
    k = torch.zeros(1, 2, 3, 4)
    v = torch.zeros(1, 2, 3, 4)
    cache.append(0, k, v)
    with pytest.raises(ValueError):
        cache.append(0, torch.zeros(1, 2, 2, 4), torch.zeros(1, 2, 2, 4))


def test_interleave_order_rotates():
    # 두 판은 반복마다 뒤집히고, 세 판은 한 칸씩 돈다. 워밍업 호출은 표본에 들지 않는다.
    for modes, warmup, repeat in ((["none", "prealloc"], 1, 2), (["none", "cat", "prealloc"], 0, 3)):
        model = RecordingModel(tiny_cfg())
        max_new = 3
        samples = run_interleaved(
            lambda: model, [1, 2], modes=modes, max_new_tokens=max_new,
            warmup=warmup, repeat=repeat,
        )
        assert set(samples) == set(modes)
        calls_per_run = max_new  # prefill 1 + decode (max_new - 1)
        total_runs = warmup + repeat
        assert len(model.calls) == total_runs * len(modes) * calls_per_run
        # 워밍업도 같은 순서 규칙(반복 카운터는 워밍업부터 연속)을 따르지만 표본에 없다.
        for i, mode in enumerate(modes):
            assert len(samples[mode]) == repeat
            assert all(len(steps) == max_new - 1 for steps in samples[mode])
        # 표본에 들어간 호출(워밍업 뒤)의 판 순서를 반복 r마다 rotate(r)와 대조한다.
        recorded = model.calls[warmup * len(modes) * calls_per_run:]
        for r in range(repeat):
            expected = []
            for mode in _rotate(modes, warmup + r):
                expected.extend([mode] * calls_per_run)
            assert recorded[r * len(modes) * calls_per_run:(r + 1) * len(modes) * calls_per_run] == expected


def test_cache_impl_list_requires_interleave():
    # --cache-impl에 둘 이상을 주면 --interleave 없이는 0이 아닌 종료 코드.
    with pytest.raises(SystemExit) as exc:
        cli.main(["generate", "--cache-impl", "none,prealloc", "--max-new-tokens", "2"])
    assert exc.value.code != 0


def test_interleave_shares_model(monkeypatch, tmp_path):
    # 번갈아 실행에서 모델을 한 번만 읽는다(적재 함수 호출 1회).
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    calls = []
    model = tiny_model()

    def fake_loader(name, dtype_name, device="cpu"):
        calls.append(name)
        return model, model.cfg, FakeTokenizer()

    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", fake_loader)
    rc = cli.main([
        "generate", "--timing", "--cache-impl", "none,prealloc", "--interleave",
        "--warmup", "0", "--repeat", "2", "--max-new-tokens", "3", "--table-out", "t.json",
    ])
    assert rc == 0
    assert len(calls) == 1


def _timing_table(tmp_path, monkeypatch, extra, name="t.json"):
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    model = tiny_model()
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer",
                        lambda name, dtype, device="cpu": (model, model.cfg, FakeTokenizer()))
    rc = cli.main(["generate", "--timing", "--interleave", "--warmup", "0",
                   "--repeat", "2", "--max-new-tokens", "3", "--table-out", name] + extra)
    assert rc == 0
    return json.loads((tmp_path / name).read_text(encoding="utf-8"))


def test_cli_generate_timing_table_columns(tmp_path, monkeypatch):
    # 열이 position, mode, n, median이고 n < 30이면 max 열이다.
    # mode 값은 준 판 그대로다. 판이 하나(--no-cache만)여도 mode 열을 둔다.
    doc = _timing_table(tmp_path, monkeypatch, ["--cache-impl", "none,prealloc"])
    names = [c["name"] for c in doc["columns"]]
    assert names == ["position", "mode", "n", "median", "max"]
    modes_seen = {row[1] for row in doc["rows"]}
    assert modes_seen == {"none", "prealloc"}
    assert all(row[2] == 2 for row in doc["rows"])
    single = _timing_table(tmp_path, monkeypatch, ["--no-cache"], name="single.json")
    names = [c["name"] for c in single["columns"]]
    assert names == ["position", "mode", "n", "median", "max"]
    assert {row[1] for row in single["rows"]} == {"none"}


def test_cli_generate_timing_records_thread_metadata(tmp_path, monkeypatch):
    # 메타는 표 파일 안에 넣지 않고 표 옆 형제 파일에 쓴다(F172, 증거 스키마).
    _timing_table(tmp_path, monkeypatch, ["--threads", "2"], name="threads.json")
    meta = json.loads((tmp_path / "threads.json.meta.json").read_text(encoding="utf-8"))
    assert meta["requested_threads"] == 2
    assert meta["threads"] == 2
    assert meta["torch_threads"] == 2
    assert meta["env"]["OMP_NUM_THREADS"] == "2"


def test_cli_cache_impl_table_three_modes(tmp_path, monkeypatch):
    # 세 판 표는 같은 열이고, 위치마다 mode 세 행이 none, cat, prealloc 순서다.
    doc = _timing_table(tmp_path, monkeypatch, ["--cache-impl", "none,cat,prealloc"])
    names = [c["name"] for c in doc["columns"]]
    assert names == ["position", "mode", "n", "median", "max"]
    rows = doc["rows"]
    assert len(rows) == 2 * 3  # 위치 2개 × 판 3개
    for pos in (rows[0][0], rows[1][0]):
        group = [row for row in rows if row[0] == pos]
        assert [row[1] for row in group] == ["none", "cat", "prealloc"]


def test_timing_positions_absolute(tmp_path, monkeypatch):
    # position은 프롬프트 길이 + 1부터 시작하고 prefill 행이 없다.
    doc = _timing_table(tmp_path, monkeypatch, ["--cache-impl", "none,prealloc"])
    positions = sorted({row[0] for row in doc["rows"]})
    assert positions == [6, 7]  # 가짜 프롬프트 5토큰 + 1부터, prefill 행 없음


def test_cli_report_kv_two_lines_equal(monkeypatch, capsys):
    # 터미널 출력(실습 2단계)에서 공식값 줄과 nbytes 줄의 수가 같고 값도 같다.
    model = tiny_model()
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer",
                        lambda name, dtype, device="cpu": (model, model.cfg, FakeTokenizer()))
    rc = cli.main(["generate", "--cache", "--max-new-tokens", "8",
                   "--report-kv", "--seq-list", "6,7"])
    assert rc == 0
    out = capsys.readouterr().out.splitlines()
    formula = [line for line in out if line.startswith("formula ")]
    nbytes = [line for line in out if line.startswith("nbytes ")]
    assert len(formula) == len(nbytes) == 2
    for f_line, n_line in zip(formula, nbytes):
        assert f_line.split("bytes=")[1] == n_line.split("bytes=")[1]


def test_cli_report_kv_table_measured_only(monkeypatch, tmp_path):
    # 표 출력에는 실측값만 쓴다: 열이 정확히 seq, nbytes다.
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    model = tiny_model()
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer",
                        lambda name, dtype, device="cpu": (model, model.cfg, FakeTokenizer()))
    rc = cli.main(["generate", "--cache", "--max-new-tokens", "8",
                   "--report-kv", "--seq-list", "6,7", "--table-out", "kv_actual.json"])
    assert rc == 0
    doc = json.loads((tmp_path / "kv_actual.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in doc["columns"]] == ["seq", "nbytes"]
    assert [row[0] for row in doc["rows"]] == [6, 7]


def test_kv_report_seqs_reachable():
    # KV_REPORT_SEQS는 [P, P+64-1] 안에 있고 오름차순이며 중복이 없다.
    assert len(KV_REPORT_SEQS) == len(set(KV_REPORT_SEQS))
    assert list(KV_REPORT_SEQS) == sorted(KV_REPORT_SEQS)
    assert FIXED_PROMPT_TOKENS <= min(KV_REPORT_SEQS)
    assert max(KV_REPORT_SEQS) <= FIXED_PROMPT_TOKENS + 64 - 1


def test_report_kv_errors_if_seq_not_reached(monkeypatch, tmp_path):
    # 가짜 순전파가 일찍 eos를 내서 목록의 길이에 닿지 못하면 짧은 표를 쓰지 않고
    # 0이 아닌 종료 코드로 끝난다.
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    class EosModel:
        def __init__(self):
            self.cfg = tiny_cfg()

        @property
        def dtype(self):
            return torch.float32

        def forward(self, ids, *, cache=None, start_pos=0, return_hidden=False):
            logits = torch.zeros(1, ids.shape[1], self.cfg.vocab_size)
            logits[0, -1, FakeTokenizer.eos_id] = 1.0
            return logits

    monkeypatch.setattr(cli, "_load_engine_and_tokenizer",
                        lambda name, dtype, device="cpu": (EosModel(), tiny_cfg(), FakeTokenizer([1, 2, 3])))
    rc = cli.main(["generate", "--cache", "--max-new-tokens", "8",
                   "--report-kv", "--seq-list", "10", "--table-out", "kv_short.json"])
    assert rc != 0
    assert not (tmp_path / "kv_short.json").exists()


def test_seq_qwen_within_max_position():
    # SEQ_QWEN3_8B가 오름차순이고 최댓값이 fixture qwen3-8b config의
    # max_position_embeddings와 같다.
    assert list(SEQ_QWEN3_8B) == sorted(SEQ_QWEN3_8B)
    cfg_data = json.loads(QWEN3_8B_CONFIG.read_text(encoding="utf-8"))
    assert max(SEQ_QWEN3_8B) == cfg_data["max_position_embeddings"]


def test_kv_formula_and_actual_tables_agree(tmp_path, monkeypatch, capsys):
    # 공식 표(mie kv-bytes --config --seq-list)와 실측 표(mie generate --report-kv
    # --seq-list)의 seq 열이 같고 행마다 bytes == nbytes다.
    # seq 목록은 lab 상수 KV_REPORT_SEQS 하나에서 두 명령이 함께 읽는다.
    # (메모 명령의 mie kv-bytes --table-out은 F54 범위라 여기서는 stdout TSV를 읽는다.)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    seqs = ",".join(str(s) for s in KV_REPORT_SEQS)
    rc = cli.main(["kv-bytes", "--config", str(SMOLLM2_CONFIG),
                   "--seq-list", seqs, "--batch", "1", "--dtype", "bf16"])
    assert rc == 0
    formula_lines = capsys.readouterr().out.strip().splitlines()
    assert formula_lines[0] == "seq\tbytes"
    formula = {int(line.split("\t")[0]): int(line.split("\t")[1]) for line in formula_lines[1:]}

    rc = cli.main(["generate", "--model", "smollm2-135m", "--cache",
                   "--max-new-tokens", "64", "--report-kv", "--seq-list", seqs,
                   "--dtype", "bf16", "--table-out", "kv_actual.json"])
    assert rc == 0
    doc = json.loads((tmp_path / "kv_actual.json").read_text(encoding="utf-8"))
    actual = {row[0]: row[1] for row in doc["rows"]}
    assert list(formula) == list(actual) == list(KV_REPORT_SEQS)
    for seq in KV_REPORT_SEQS:
        assert formula[seq] == actual[seq]