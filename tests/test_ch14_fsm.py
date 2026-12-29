"""ch14 제약 디코딩 시험(티켓 F153).

FSM 전이, 어휘 색인, 마스크 재정규화, 신규 CLI의 실패 경로를 다룬다.
스키마 변환·독립 검사 시험은 tests/test_ch14_schema.py(티켓 F199 결정 4·6)에
있다. 스키마 요청·응답 시험(tests/test_ch14_api.py)은 Task 3에서 구현한다.

마스크 정의(시리즈 문서 ch14 이론 트랙): 허용 집합 A에 속한 토큰만 남기고
softmax로 재정규화한다. t∈A이면 p'(t)=p(t)/Σ_{u∈A}p(u), 아니면 p'(t)=0이다.
"""

import json
import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from mie import cli
from mie.constrained_decoding import (
    FSMError,
    apply_mask,
    allowed_tokens,
    build_vocab_index,
    compile_fsm,
    is_accept,
    step_fsm,
)


def _walk(fsm, text):
    """시작 상태에서 문자열을 한 글자씩 옮긴 뒤 상태를 돌려준다(죽으면 None)."""
    states = fsm.start
    for ch in text:
        states = step_fsm(fsm, states, ch)
        if states is None:
            return None
    return states


# ── FSM 전이 ──────────────────────────────────────────────────────────────


def test_step_fsm_digit_plus():
    fsm = compile_fsm("[0-9]+")
    assert not is_accept(fsm, fsm.start)
    s = step_fsm(fsm, fsm.start, "0")
    assert s is not None
    assert is_accept(fsm, s)
    # 반복 상태: 한 자리 더 옮겨도 허용 상태다.
    assert is_accept(fsm, step_fsm(fsm, s, "5"))
    # 숫자가 아닌 글자는 죽는다.
    assert step_fsm(fsm, fsm.start, "x") is None
    assert step_fsm(fsm, s, "-") is None


def test_step_fsm_alternation():
    fsm = compile_fsm("yes|no")
    assert is_accept(fsm, _walk(fsm, "yes"))
    assert is_accept(fsm, _walk(fsm, "no"))
    # "y"까지만 옮긴 상태는 아직 수락하지 않는다.
    assert not is_accept(fsm, _walk(fsm, "y"))
    assert _walk(fsm, "x") is None
    assert _walk(fsm, "ye") is not None


def test_step_fsm_dot_and_star_and_question():
    fsm = compile_fsm("a.c")
    assert is_accept(fsm, _walk(fsm, "abc"))
    # '.'은 줄바꿈에 대응하지 않는다.
    assert step_fsm(fsm, step_fsm(fsm, fsm.start, "a"), "\n") is None

    star = compile_fsm("ab*c")
    assert is_accept(star, _walk(star, "ac"))
    assert is_accept(star, _walk(star, "abbbc"))
    assert not is_accept(star, _walk(star, "a"))

    question = compile_fsm("ab?c")
    assert is_accept(question, _walk(question, "ac"))
    assert is_accept(question, _walk(question, "abc"))
    assert not is_accept(question, _walk(question, "abbc"))


def test_step_fsm_escapes():
    digits = compile_fsm("\\d+")
    assert is_accept(digits, _walk(digits, "42"))
    assert _walk(digits, "a4") is None

    word = compile_fsm("\\w+")
    assert is_accept(word, _walk(word, "ab1_2"))

    space = compile_fsm("\\s+")
    assert is_accept(space, _walk(space, " \t"))


def test_compile_fsm_rejects_unsupported_syntax():
    # 이 lab의 정규식은 리터럴·문자 클래스·'|'·연결·'*'·'+'·'?'·'()'·'.'·\\d\\w\\s만 받는다.
    # 지원하지 않는 구문은 조용히/pass하지 않고 오류로 끝낸다.
    for pattern in ("", "^a", "a$", "a{2}", "a{1,3}", "(?i)a", "(?=a)", "(?!a)",
                    "a\\1", "\\b", "[a-]"):
        with pytest.raises(FSMError):
            compile_fsm(pattern)


# ── 허용 토큰 집합 ────────────────────────────────────────────────────────


def test_allowed_tokens_digit_plus():
    fsm = compile_fsm("[0-9]+")
    vocab = ["0", "12", "a", " 5", "x0"]
    # 시작 상태: 숫자로 시작하는 토큰만 남는다. "x0"은 첫 글자에서 죽는다.
    assert allowed_tokens(fsm, fsm.start, vocab) == [0, 1]
    # 한 자리 옮긴 뒤에도 같은 집합이다(반복 상태).
    assert allowed_tokens(fsm, step_fsm(fsm, fsm.start, "1"), vocab) == [0, 1]


def test_allowed_tokens_requires_completable_end():
    fsm = compile_fsm("ab")
    vocab = ["", "a", "b", "ab", "c"]
    # 수락 전의 빈 토큰은 상태를 진행시키지 못하므로 허용하지 않는다.
    # "a"와 "ab"만 수락에 도달할 수 있는 비어 있지 않은 전이다.
    assert allowed_tokens(fsm, fsm.start, vocab) == [1, 3]
    after_a = step_fsm(fsm, fsm.start, "a")
    # "a" 뒤에는 "b"만 허용한다. "ab"의 'a'는 이미 쓴 글자와 다시 맞춰야 해 죽는다.
    assert allowed_tokens(fsm, after_a, vocab) == [2]
    # 수락 상태에서도 빈 토큰은 출력을 만들지 못하므로 허용하지 않는다.
    accepted = step_fsm(fsm, after_a, "b")
    assert is_accept(fsm, accepted)
    assert allowed_tokens(fsm, accepted, vocab) == []


# ── 어휘 색인 ─────────────────────────────────────────────────────────────


def test_build_vocab_index_covers_allowed_states():
    fsm = compile_fsm("[0-9]+")
    vocab = ["0", "12", "a", " 5"]
    index = build_vocab_index(fsm, vocab)
    # 시작 상태와 숫자 뒤 반복 상태 두 개다.
    assert len(index.states) == 2
    assert index.states[0] == fsm.start
    # 각 상태의 허용 목록이 allowed_tokens와 같다.
    for states, allowed in zip(index.states, index.allowed):
        assert allowed == allowed_tokens(fsm, states, vocab)
    # 허용 토큰을 옮긴 뒤 상태가 색인에 들어 있다.
    after = step_fsm(fsm, fsm.start, "1")
    assert after in index.index


def test_build_vocab_index_is_deterministic():
    fsm = compile_fsm("yes|no")
    vocab = ["yes", "no", "y", "n", "e", "s", "o", "x"]
    a = build_vocab_index(fsm, vocab)
    b = build_vocab_index(fsm, vocab)
    assert a.states == b.states
    assert a.allowed == b.allowed
    assert a.index == b.index


def test_build_vocab_index_is_bfs_ordered():
    # 구축은 BFS다: 허용 토큰 순서대로 도달하는 상태가 먼저 색인에 들어간다.
    fsm = compile_fsm("a|b")
    vocab = ["a", "b"]
    index = build_vocab_index(fsm, vocab)
    after_a = step_fsm(fsm, fsm.start, "a")
    after_b = step_fsm(fsm, fsm.start, "b")
    assert after_a in index.index and after_b in index.index
    # 첫 번째 허용 토큰("a")의 상태가 두 번째("b")의 상태보다 색인에서 앞선다.
    assert index.states.index(after_a) < index.states.index(after_b)


# ── 마스크 재정규화 ───────────────────────────────────────────────────────


def test_apply_mask_renormalizes_over_allowed_set():
    # 재정규화 등식(p'=p/Σ_A p)을 1e-12로 검증하려면 float64 입력이 필요하다
    # (float32 softmax는 합이 1에서 약 6e-8 벗어나므로 sim 벡터와 같은 float64를 쓴다).
    logits = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0], dtype=torch.float64)
    out = apply_mask(logits, [0, 2])
    probs = out.softmax(dim=-1)
    # 허용 집합 밖은 확률 0이다.
    assert float(probs[1]) == 0.0
    assert float(probs[3]) == 0.0
    assert float(probs[4]) == 0.0
    # 재정규화: 허용 집합의 합이 1이다.
    assert abs(float(probs.sum()) - 1.0) < 1e-12
    # p'(t)=p(t)/Σ_A p(u): 허용된 두 토큰의 비가 마스킹 전과 같다.
    e0, e2 = math.exp(2.0), math.exp(0.5)
    assert abs(float(probs[0]) - e0 / (e0 + e2)) < 1e-12
    assert abs(float(probs[2]) - e2 / (e0 + e2)) < 1e-12
    # 입력 로짓은 바꾸지 않는다.
    assert logits.tolist() == [2.0, 1.0, 0.5, 0.0, -1.0]


def test_apply_mask_empty_allowed_raises():
    with pytest.raises(ValueError):
        apply_mask(torch.tensor([1.0, 2.0]), [])


def test_apply_mask_out_of_range_raises():
    with pytest.raises(ValueError):
        apply_mask(torch.tensor([1.0, 2.0]), [5])
    with pytest.raises(ValueError):
        apply_mask(torch.tensor([1.0, 2.0]), [-1])


# ── F199 결정 4: FSM 확장(범위 predicate·\u 이스케이프) ───────────────────────


def test_compile_fsm_unicode_escape_literal():
    # \uXXXX·\UXXXXXXXX 이스케이프는 리터럴 글자다(문자열 변환이 필요로 한다).
    fsm = compile_fsm("\\u0041")
    assert is_accept(fsm, _walk(fsm, "A"))
    assert not is_accept(fsm, _walk(fsm, "B"))
    # 이스케이프 형식 텍스트 자체는 글자가 아니므로 거부한다.
    assert _walk(fsm, "\\u0041") is None
    up = compile_fsm("\\U0001F600")
    assert is_accept(up, _walk(up, "\U0001F600"))
    assert not is_accept(up, _walk(up, "\U0001F601"))


@pytest.mark.parametrize("pattern", [
    "\\u00", "\\u004", "\\uZZZZ", "\\uG000", "\\U0010FF", "\\UFFFFFFFF",
])
def test_compile_fsm_rejects_bad_unicode_escape(pattern):
    with pytest.raises(FSMError):
        compile_fsm(pattern)


def test_compile_fsm_wide_range_lazy():
    # 큰 유니코드 범위: 문자 집합으로 모두 만들지 않고 범위 predicate로 옮긴다
    # (F199 결정 4: 0x5D~0x10FFFF를 글자로 모두 만들지 않는다).
    fsm = compile_fsm("[\\u005D-\\U0010FFFF]")
    assert is_accept(fsm, _walk(fsm, "]"))            # 하한
    assert is_accept(fsm, _walk(fsm, "한"))            # 범위 안
    assert is_accept(fsm, _walk(fsm, "\U0010FFFF"))   # 상한
    assert _walk(fsm, "[") is None                    # 0x5B: 하한 아래
    assert _walk(fsm, "\\") is None                   # 0x5C
    # 좁은 범위·리터럴과 섞인 클래스도 같은 방식으로 옮긴다.
    mixed = compile_fsm("[a\\u005D-\\U0010FFFF]")
    assert is_accept(mixed, _walk(mixed, "a"))
    assert is_accept(mixed, _walk(mixed, "}"))
    assert _walk(mixed, "\\") is None      # 0x5C: 범위 아래, 리터럴도 아니다


def test_compile_fsm_range_bounds_and_errors():
    # 범위 경계도 \u 이스케이프를 받는다.
    fsm = compile_fsm("[a-\\u007A]+")
    assert is_accept(fsm, _walk(fsm, "abc"))
    assert not is_accept(fsm, _walk(fsm, "ab1"))
    for pattern in ("[z-a]",               # 거꾸로인 범위
                    "[\\u007B-\\u007A]",     # 거꾸로인 범위(이스케이프 경계)
                    "[a-\\d]",               # 범위 경계에 짧은 클래스는 못 쓴다
                    "[a-\\u00]",              # 경계의 깨진 이스케이프
                    "[^a-\\U0010FFFF]"):      # 부정 클래스의 넓은 범위
        with pytest.raises(FSMError):
            compile_fsm(pattern)


def test_negated_class_ascii_deviation_unchanged():
    # 부정 클래스는 문서화된 편차를 유지한다: PRINTABLE ASCII(0x20~0x7e) 안의 여집합.
    fsm = compile_fsm("[^a]")
    assert is_accept(fsm, _walk(fsm, "b"))
    assert _walk(fsm, "a") is None
    assert _walk(fsm, "한") is None     # ASCII 밖 글자는 전이가 없다
    assert _walk(fsm, "\n") is None
    # 좁은 범위 부정 클래스는 기존과 같이 글자로 펼쳐 여집합을 만든다.
    narrow = compile_fsm("[^a-z0-9]")
    assert is_accept(narrow, _walk(narrow, "A"))
    assert _walk(narrow, "a") is None
    assert _walk(narrow, "5") is None
    assert _walk(narrow, "한") is None


# ── 신규 CLI 실패 경로 ────────────────────────────────────────────────────


def test_cli_generate_regex_empty_pattern_rejected():
    # 빈 패턴은 모델을 읽기 전에 거부해야 한다(SystemExit 2).
    with pytest.raises(SystemExit) as exc:
        cli.main(["generate", "--regex", ""])
    assert exc.value.code == 2


@pytest.mark.parametrize("pattern", ["[0-9)", "a{2}", "^a"])
def test_cli_generate_regex_invalid_pattern_rejected(pattern):
    with pytest.raises(SystemExit) as exc:
        cli.main(["generate", "--regex", pattern])
    assert exc.value.code == 2


def test_cli_generate_regex_rejects_timing_combo():
    # --regex는 캐시·timing 경로와 함께 쓰지 않는다(별도 생성 경로를 탄다).
    with pytest.raises(SystemExit) as exc:
        cli.main(["generate", "--regex", "[0-9]+", "--timing", "--table-out", "x.json"])
    assert exc.value.code == 2


def test_cli_generate_regex_rejects_bad_samples():
    with pytest.raises(SystemExit) as exc:
        cli.main(["generate", "--regex", "[0-9]+", "--samples", "0"])
    assert exc.value.code == 2


@pytest.mark.parametrize("argv", [
    ["bench", "structured"],                                # --trace가 없다
    ["bench", "structured", "--trace", "kb-F153-no-such.jsonl"],  # 트레이스 파일이 없다
    ["bench", "structured", "--trace", "kb-F153-no-such.jsonl", "--limit", "0"],
    ["bench", "structured", "--trace", "kb-F153-no-such.jsonl", "--regex", "a{2}"],
])
def test_cli_bench_structured_failure_paths(argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2


# ── 통합(모델 필요): 제약 생성이 실제로 돈다 ─────────────────────────────


def test_cli_generate_regex_end_to_end(capsys):
    rc = cli.main(["generate", "--regex", "[0-9]+", "--samples", "1",
                   "--max-new-tokens", "8", "--temperature", "0"])
    assert rc == 0
    out = capsys.readouterr().out
    # 제약 유무별 형식 일치율 행과 허용 토큰 표가 출력에 있다.
    assert "unconstrained" in out
    assert "constrained" in out
    assert "token" in out


def test_structured_script_passes_threads_and_preserves_output_fields(monkeypatch, capsys):
    import bench.run_ch14_structured as runner

    def fake_valid_rate_table(regex, *, prompts, seeds, max_new_tokens, threads):
        assert threads == 2
        return {
            "columns": runner.VALID_RATE_COLUMNS,
            "rows": [],
            "meta": {"requested_threads": threads, "torch_threads": threads},
        }

    monkeypatch.setattr(runner, "valid_rate_table", fake_valid_rate_table)
    assert runner.main(["--valid-rate", "--threads", "2", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["threads"] == 2
    assert doc["meta"]["requested_threads"] == 2
    assert doc["meta"]["torch_threads"] == 2


# ── r1 수정: 중첩 반복은 fail-closed로 거부한다(리뷰 2026-12-19-F153-r1 MEDIUM-2) ──


@pytest.mark.parametrize("pattern", ["a**", "a+*", "a*+", "a??", "a?+", "a***"])
def test_nested_repetition_rejected(pattern):
    # 중첩 반복은 문서화된 부분집합에 없다. Python re는 multiple repeat 오류를 내고,
    # *+·??·?+는 possessive·lazy 의미가 있어 같은 구문으로 받아들여선 안 된다.
    with pytest.raises(FSMError):
        compile_fsm(pattern)


# ── r1 수정: FSM 입력은 토큰이 실제로 디코드되는 글자다(리뷰 2026-12-19-F153-r1 HIGH) ──


@pytest.fixture(scope="module")
def model_path():
    from mie.models import snapshot
    return snapshot("smollm2-135m")


@pytest.fixture(scope="module")
def tokenizer(model_path):
    from mie.tokenizer import Tokenizer
    return Tokenizer.from_pretrained(model_path)


def test_decoded_token_texts_matches_decode(tokenizer, model_path):
    # raw 어휘 49,152개 중 32,905개가 토큰별 decode 문자열과 다르다. raw 문자열은
    # 바이트 수준 BPE 기호("Ġt", "Ċ", "<|endoftext|>" 등)이고, 모델의 실제 출력이
    # 디코드되는 글자는 다르다(" t", "\n", ""). decoded_token_texts는 decode([id])와
    # 같은 글자를 돌려야 한다(FSM 제약이 최종 출력과 어긋나지 않으려면).
    from tokenizers import Tokenizer as RawTokenizer

    texts = tokenizer.decoded_token_texts()
    raw = RawTokenizer.from_file(str(model_path / "tokenizer.json"))
    raw_vocab = raw.get_vocab()
    assert len(texts) == len(raw_vocab)
    assert tokenizer.eos_id == 0
    assert texts[raw.token_to_id("<|endoftext|>")] == ""
    assert texts[raw.token_to_id("Ġt")] == " t"
    assert texts[raw.token_to_id("Ċ")] == "\n"
    for s, i in raw_vocab.items():
        assert texts[i] == tokenizer.decode([i]), s


@pytest.fixture(scope="module")
def model():
    # bench·cli의 제약 생성 경로는 HF 모델(AutoModelForCausalLM)을 쓴다.
    # bench의 생산 로더를 그대로 써서 시험이 생산 경로와 같은 조건에서 돈다.
    import torch
    from bench.run_ch14_structured import _load_model

    torch.set_num_threads(4)
    model, _tokenizer = _load_model()
    return model


@pytest.fixture(scope="module")
def constrained_contexts(model, tokenizer):
    """패턴별 (fsm, 어휘 색인, tok_str). 어휘는 생산 경로(_vocab)의 디코드 문자열이다.

    (ab|cd)+는 여기서 넣지 않는다: 마스크가 완료 가능한 접두사 토큰("c" 등)을 허용하므로
    생성이 패턴 중간에서 끝날 수 있고(전체 일치가 아니게 됨), 이는 어휘 문제와 별인
    설계 속성이다. 형식 일치율 레코드도 중간에서 끝날 수 없는 패턴([0-9]+)을 쓴다.
    """
    from bench.run_ch14_structured import _make_vocab_index, _vocab
    from mie.constrained_decoding import compile_fsm

    vocab_ids, vocab = _vocab(tokenizer)
    contexts = {}
    for pattern in [r"\s+", r".+", "[0-9]+", "[a-zA-Z_][a-zA-Z0-9_]*"]:
        fsm = compile_fsm(pattern)
        contexts[pattern] = (fsm, _make_vocab_index(fsm, model, tokenizer),
                             dict(zip(vocab_ids, vocab)))
    return contexts


@pytest.mark.parametrize(
    "pattern", [r"\s+", r".+", "[0-9]+", "[a-zA-Z_][a-zA-Z0-9_]*"])
@pytest.mark.parametrize("seed", [0, 1, 2, 7, 13])
def test_constrained_generation_valid_under_full_decode(
        model, tokenizer, constrained_contexts, pattern, seed):
    # 수정 전에는 FSM 입력이 raw 어휘 문자열이라 .+ 출력에 줄바꿈(id 198 Ċ→"\n")이
    # 새고 \s+는 허용 집합이 비어 ValueError가 났다. 생성된 토큰 id 전체를
    # 데코드한 글자열이 정규식을 만족해야 한다(FSM으로 글자 단위 판정, re 모듈 아님).
    from bench.run_ch14_structured import _content_ids, _text_valid, generate_stepwise
    from mie.prompts import FIXED_PROMPT
    from mie.sampling import SamplingConfig
    from sim.prng import Mulberry32

    fsm, index, tok_str = constrained_contexts[pattern]
    new_ids, _step_ns = generate_stepwise(
        model, tokenizer.encode(FIXED_PROMPT), max_new_tokens=8,
        sampling=SamplingConfig(temperature=1.0), rng=Mulberry32(seed),
        fsm=fsm, index=index, tok_str=tok_str, tokenizer=tokenizer,
    )
    text = tokenizer.decode(_content_ids(new_ids, tokenizer.eos_id))
    assert _text_valid(fsm, text), f"{pattern!r} seed={seed} text={text!r}"


def test_cli_generate_regex_whitespace_pattern(capsys):
    # HIGH: raw 어휘에서 \s+는 허용 토큰 0개(ValueError)였다. 디코드 문자열로는
    # 179개가 허용되어 생성이 끝나고 형식 일치율 1.0이 나온다.
    rc = cli.main(["generate", "--regex", r"\s+", "--samples", "1",
                   "--max-new-tokens", "4", "--temperature", "0"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "constrained  1.0  1" in out


# ── F199 Task 1: 측정 경로(티켓 결정 1, 2, 3, 7) ─────────────────────────────
# 결정 1: 서로 다른 프롬프트 8개 이상 × 시드 5개 이상, temperature 1.0.
#         길이 한도에서 형식이 완성되지 않은 출력은 제약을 켜도 불일치다.
# 결정 2: 마스크 시간(허용 토큰 조회+마스크 생성·적용)을 따로 재고, 같은 토큰열을
#         양쪽에 강제 재생하며, 회차마다 제약 유무 순서를 바꾼다.
# 결정 3: 색인 구축은 회차 중앙값·최솟값·최댓값, DFA 상태 수, 어휘 크기를 낸다.
# 결정 7: 제약이 없으면 마스크는 항등이다(무제약 경로는 apply_mask를 부르지 않는다).


class _TickClock:
    """가짜 시계: 읽을 때마다 현재 값을 돌려주고 1ns 전진한다. advance(ns)는 더 옮긴다."""

    def __init__(self):
        self.t = 0

    def perf_counter_ns(self):
        value = self.t
        self.t += 1
        return value

    def advance(self, ns):
        self.t += ns


class _ListClock:
    """가짜 시계: 목록의 값을 순서대로 돌려준다(마지막 값 반복)."""

    def __init__(self, values):
        self.values = list(values)
        self.i = 0

    def perf_counter_ns(self):
        value = self.values[min(self.i, len(self.values) - 1)]
        self.i += 1
        return value


class _StubModel:
    """스텁 모델: forward 호출 입력을 기록하고 가짜 시계를 forward_cost ns 전진시킨다."""

    def __init__(self, clock, *, forward_cost=1_000_000, vocab=8):
        self._param = torch.zeros(1)
        self.clock = clock
        self.forward_cost = forward_cost
        self.vocab = vocab
        self.calls = []

    def parameters(self):
        return iter([self._param])

    def __call__(self, input_ids):
        self.clock.advance(self.forward_cost)
        self.calls.append([int(i) for i in input_ids[0].tolist()])
        # 실모델과 같은 shape: ids[1, S] -> logits[1, S, V].
        return SimpleNamespace(
            logits=torch.zeros(1, input_ids.shape[1], self.vocab))


def _explode_mask(*args, **kwargs):
    raise AssertionError("무제약 경로에서 apply_mask가 불렸다(결정 7: 마스크는 항등)")


def test_valid_rate_prompts_constant_is_eight_distinct_prompts():
    # 결정 1: 서로 다른 프롬프트 8개 이상.
    from bench import run_ch14_structured as runner

    prompts = runner.VALID_RATE_PROMPTS
    assert len(prompts) >= 8
    assert len(set(prompts)) == len(prompts)


def test_valid_rate_table_uses_distinct_prompts_seeds_and_temperature_one(monkeypatch):
    # 결정 1: 8개 프롬프트 × 5개 시드, temperature 1.0, 같은 (프롬프트, 시드) 쌍을
    # 제약 유무 양쪽에 적용한다. 열: 패턴, 제약 유무, 프롬프트 수, 시드 수, 표본 수,
    # 일치 수, 일치율, 길이 한도에서 끝난 수.
    from bench import run_ch14_structured as runner
    from sim.prng import Mulberry32

    calls = []
    seeds = []

    class SeedRecorder:
        def __init__(self, seed):
            seeds.append(seed)
            self._inner = Mulberry32(seed)

        def next_float(self):
            return self._inner.next_float()

    class FakeTokenizer:
        eos_id = 3

        def __init__(self):
            self._prompt_ids = {}
            self._chars = {}

        def encode(self, text):
            if text not in self._prompt_ids:
                self._prompt_ids[text] = [500 + len(self._prompt_ids)]
            return list(self._prompt_ids[text])

        def decode(self, ids):
            return "".join(self._chars.get(i, "") for i in ids)

    tokenizer = FakeTokenizer()
    # 두 경로 모두 EOS 앞에서 끝난다. 제약 측은 숫자를, 무제약 측은 FSM이
    # 죽는 문자를 만들어 일치율이 EOS 앞의 텍스트만으로 판정됨을 확인한다.
    tokenizer._chars.update({1: "1", 2: "x"})

    def fake_generate(model, prompt_ids, *, max_new_tokens, sampling, rng,
                      fsm=None, index=None, tok_str=None, timed=False,
                      tokenizer=None, eos_id=None):
        calls.append({
            "prompt_ids": tuple(prompt_ids),
            "temperature": sampling.temperature,
            "constrained": fsm is not None,
        })
        token = 1 if fsm is not None else 2
        return [token] * (max_new_tokens - 1) + [eos_id], []

    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {"threads": threads})
    monkeypatch.setattr(runner, "_load_model", lambda *a, **k: (object(), tokenizer))
    monkeypatch.setattr(runner, "_vocab", lambda tok: ([1, 2], ["1", "x"]))
    monkeypatch.setattr(runner, "generate_stepwise", fake_generate)
    monkeypatch.setattr(runner, "Mulberry32", SeedRecorder)

    table = runner.valid_rate_table("[0-9]+", prompts=8, seeds=5,
                                    max_new_tokens=6, threads=4)

    names = [c["name"] for c in table["columns"]]
    assert names == ["pattern", "constraint", "n_prompts", "n_seeds",
                     "n_samples", "n_matched_eos", "n_matched_at_limit",
                     "valid_rate", "n_length_limited"]
    unconstrained, constrained = table["rows"]
    assert unconstrained == [
        "[0-9]+", "unconstrained", 8, 5, 40, 0, 0, 0.0, 0]
    assert constrained == [
        "[0-9]+", "constrained", 8, 5, 40, 40, 0, 1.0, 0]
    # 80개 표본 = 8개 프롬프트 × 5개 시드. temperature는 전부 1.0이다.
    assert len(calls) == 80
    assert all(call["temperature"] == 1.0 for call in calls)
    assert len({call["prompt_ids"] for call in calls}) == 8
    assert len(set(seeds)) == 5
    # 같은 (프롬프트, 시드) 쌍을 양쪽에 같은 순서로 적용한다.
    pairs = [(call["prompt_ids"], seed) for call, seed in zip(calls, seeds)]
    assert pairs[:40] == pairs[40:]
    assert not any(call["constrained"] for call in calls[:40])
    assert all(call["constrained"] for call in calls[40:])


def test_valid_rate_counts_length_limited_output_as_mismatch(monkeypatch):
    # 결정 1(뮤턴트 나): 길이 한도에서 형식이 완성되지 않은 출력("abc" 패턴에
    # "ab"는 살아 있지만 미수락)은 제약을 켜도 불일치로 센다. n_length_limited 열에 담는다.
    from bench import run_ch14_structured as runner
    from sim.prng import Mulberry32

    class FakeTokenizer:
        eos_id = 5

        def __init__(self):
            self._prompt_ids = {}
            self._chars = {1: "a", 2: "b", 3: "c", 4: "abc"}

        def encode(self, text):
            if text not in self._prompt_ids:
                self._prompt_ids[text] = [500 + len(self._prompt_ids)]
            return list(self._prompt_ids[text])

        def decode(self, ids):
            return "".join(self._chars.get(token_id, "") for token_id in ids)

    tokenizer = FakeTokenizer()

    def fake_generate(model, prompt_ids, *, max_new_tokens, sampling, rng,
                      fsm=None, index=None, tok_str=None, timed=False,
                      tokenizer=None, eos_id=None):
        # "ab"는 살아 있는 상태지만 수락 상태가 아니라 길이 한도에서 끝난다.
        return [1, 2], []

    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {"threads": threads})
    monkeypatch.setattr(runner, "_load_model", lambda *a, **k: (object(), tokenizer))
    monkeypatch.setattr(
        runner, "_vocab", lambda tok: ([1, 2, 3, 4], ["a", "b", "c", "abc"]))
    monkeypatch.setattr(runner, "generate_stepwise", fake_generate)
    monkeypatch.setattr(runner, "Mulberry32", Mulberry32)

    table = runner.valid_rate_table("abc", prompts=8, seeds=5,
                                    max_new_tokens=2, threads=4)
    for row in table["rows"]:
        # n_matched_eos, n_matched_at_limit, valid_rate, n_length_limited
        assert row[5:] == [0, 0, 0.0, 40], row


def test_valid_rate_does_not_count_length_limited_match_as_eos_match(monkeypatch):
    from bench import run_ch14_structured as runner
    from sim.prng import Mulberry32

    class FakeTokenizer:
        eos_id = 2

        def encode(self, text):
            return [500]

        def decode(self, ids):
            return "".join({1: "1", 2: ""}.get(token_id, "") for token_id in ids)

    def fake_generate(model, prompt_ids, *, max_new_tokens, sampling, rng,
                      fsm=None, index=None, tok_str=None, timed=False,
                      tokenizer=None, eos_id=None):
        return [1] * max_new_tokens, []

    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {"threads": threads})
    monkeypatch.setattr(runner, "_load_model", lambda *a, **k: (object(), FakeTokenizer()))
    monkeypatch.setattr(runner, "_vocab", lambda tok: ([1], ["1"]))
    monkeypatch.setattr(runner, "generate_stepwise", fake_generate)
    monkeypatch.setattr(runner, "Mulberry32", Mulberry32)

    table = runner.valid_rate_table("[0-9]+", prompts=8, seeds=5,
                                    max_new_tokens=3, threads=4)
    for row in table["rows"]:
        assert row[5:] == [0, 40, 0.0, 40], row


def test_replay_stepwise_unconstrained_never_applies_mask(monkeypatch):
    # 결정 7: 무제약 측 재생은 apply_mask를 전혀 부르지 않는다(마스크는 항등).
    from bench import run_ch14_structured as runner

    monkeypatch.setattr(runner, "apply_mask", _explode_mask)
    model = _StubModel(_TickClock())
    step_ns, mask_ns = runner._replay_stepwise(
        model, [9, 9], [1, 2, 3, 4], fsm=None, index=None,
        tok_str={1: "1", 2: "2", 3: "3", 4: "4"}, timed=True)
    assert len(step_ns) == 3          # max_new_tokens - 1
    assert mask_ns == []
    # prefill + forward 3개(마지막 토큰은 열의 길이만 정하고 전달하지 않는다,
    # generate_stepwise와 같은 규칙: 4개 토큰이면 forward는 4번).
    assert model.calls == [[9, 9], [9, 9, 1], [9, 9, 1, 2], [9, 9, 1, 2, 3]]


def test_replay_stepwise_mask_time_excludes_forward(monkeypatch):
    # 결정 2(뮤턴트 라): 마스크 전용 시간에는 모델 forward를 넣지 않는다.
    # 가짜 시계에서 forward는 1ms를 소모하고, 마스크 구간은 1 tick이다.
    from bench import run_ch14_structured as runner
    from mie.constrained_decoding import build_vocab_index, compile_fsm

    clock = _TickClock()
    model = _StubModel(clock, forward_cost=1_000_000, vocab=3)
    monkeypatch.setattr(runner, "time", clock)
    fsm = compile_fsm("[0-9]+")
    index = build_vocab_index(fsm, ["1", "2"], token_ids=[1, 2], vocab_size=3)
    step_ns, mask_ns = runner._replay_stepwise(
        model, [9], [1, 2, 1], fsm=fsm, index=index,
        tok_str={1: "1", 2: "2"}, timed=True)
    assert len(step_ns) == 2 and len(mask_ns) == 2
    # 마스크 전용 시간은 가짜 시계 1 tick이다(forward 비용이 섞이면 1_000_003이 된다).
    assert mask_ns == [1, 1]
    # 전체 단계 시간에는 forward 비용이 들어 있다.
    assert step_ns == [1_000_003, 1_000_003]


def test_generate_stepwise_unconstrained_output_unchanged(monkeypatch):
    # 결정 7 회귀: 제약이 없을 때 generate_stepwise의 출력과 forward 입력은
    # 기존과 같다(마스크 없이 평범한 표본 추출).
    from bench import run_ch14_structured as runner
    from mie.sampling import SamplingConfig
    from sim.prng import Mulberry32

    monkeypatch.setattr(runner, "apply_mask", _explode_mask)
    model = _StubModel(_TickClock(), vocab=8)   # 영 로짓 → greedy는 항상 0
    new_ids, step_ns = runner.generate_stepwise(
        model, [9, 9], max_new_tokens=4,
        sampling=SamplingConfig(temperature=0.0), rng=Mulberry32(0),
        tok_str={0: "0"}, timed=True)
    assert new_ids == [0, 0, 0, 0]
    assert len(step_ns) == 3
    assert model.calls == [[9, 9], [9, 9, 0], [9, 9, 0, 0], [9, 9, 0, 0, 0]]


def test_tpot_table_alternates_order_and_replays_same_tokens(monkeypatch, tmp_path):
    # 결정 2: 회차마다 제약 유무 순서를 바꾸고(짝 회차 unconstrained 먼저),
    # 두 쪽이 같은 토큰열을 재생한다. 표는 회차 중앙값·최솟값·최댓값과
    # 마스크 전용 시간을 낸다. 무제약 행의 마스크 시간은 정의상 0.0이다.
    from bench import run_ch14_structured as runner

    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        json.dumps({"generator": "test"}) + "\n"
        + json.dumps({"id": 0, "arrival": 0, "output_len": 1, "prompt_ids": [7]}) + "\n"
        + json.dumps({"id": 1, "arrival": 0, "output_len": 1, "prompt_ids": [8]}) + "\n",
        encoding="utf-8")

    replay_calls = []
    ref_calls = []

    def fake_replay(model, prompt_ids, token_ids, *, fsm=None, index=None,
                    tok_str=None, timed=False, tokenizer=None):
        replay_calls.append({
            "prompt_ids": tuple(prompt_ids),
            "token_ids": tuple(token_ids),
            "constrained": fsm is not None,
        })
        # 재생 단계 수는 len(token_ids) - 1이다(generate_stepwise와 같은 규칙).
        n_steps = len(token_ids) - 1
        return [1_000_000] * n_steps, [2_000_000] * n_steps

    def fake_ref(model, prompt_ids, *, max_new_tokens, sampling, rng,
                 fsm=None, index=None, tok_str=None, timed=False,
                 tokenizer=None, eos_id=None):
        ref_calls.append({
            "prompt_ids": tuple(prompt_ids),
            "constrained": fsm is not None,
            "temperature": sampling.temperature,
        })
        return [1, 2] * (max_new_tokens // 2), []

    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {"threads": threads})
    monkeypatch.setattr(runner, "_load_model", lambda *a, **k: (object(), object()))
    monkeypatch.setattr(runner, "_vocab", lambda tok: ([1, 2], ["1", "2"]))
    monkeypatch.setattr(runner, "_replay_stepwise", fake_replay)
    monkeypatch.setattr(runner, "generate_stepwise", fake_ref)

    table = runner.tpot_table(trace, limit=2, max_new_tokens=6,
                              regex="[0-9]+", rounds=3, threads=4)

    names = [c["name"] for c in table["columns"]]
    assert names == ["constraint", "tpot_median_ms", "tpot_min_ms", "tpot_max_ms",
                     "mask_median_ms", "mask_min_ms", "mask_max_ms", "n_steps"]
    # 참조 토큰열: 요청마다 제약 생성(그리디)으로 한 번(측정 밖).
    assert len(ref_calls) == 2
    assert all(call["constrained"] for call in ref_calls)
    assert all(call["temperature"] == 0.0 for call in ref_calls)
    # 두 쪽이 같은 토큰열을 재생한다(요청별 토큰열은 하나다).
    per_prompt = {}
    for call in replay_calls:
        per_prompt.setdefault(call["prompt_ids"], set()).add(call["token_ids"])
    assert len(per_prompt) == 2
    assert all(len(token_sets) == 1 for token_sets in per_prompt.values())
    # 회차마다 순서 교대: 짝 회차 unconstrained 먼저, 홀 회차 constrained 먼저.
    sides = [call["constrained"] for call in replay_calls]
    assert len(sides) == 3 * 2 * 2
    assert sides[:4] == [False, False, True, True]     # 회차 0
    assert sides[4:8] == [True, True, False, False]    # 회차 1
    assert sides[8:12] == [False, False, True, True]   # 회차 2
    unconstrained, constrained = table["rows"]
    assert unconstrained[0] == "unconstrained"
    assert unconstrained[1:4] == [1.0, 1.0, 1.0]
    assert unconstrained[4:7] == [0.0, 0.0, 0.0]
    assert constrained[1:4] == [1.0, 1.0, 1.0]
    assert constrained[4:7] == [2.0, 2.0, 2.0]
    assert unconstrained[7] == 10 and constrained[7] == 10


def test_index_build_table_reports_median_min_max_states_vocab(monkeypatch):
    # 결정 3: 표에 회차 중앙값·최솟값·최댓값, DFA 상태 수, 어휘 크기를 낸다.
    # 가짜 시계: 세 회차 구축이 1.0ms, 1.5ms, 3.0ms다.
    import mie.models
    import mie.tokenizer
    from bench import run_ch14_structured as runner

    clock = _ListClock([0, 1_000_000, 2_000_000, 3_500_000, 4_000_000, 7_000_000])
    builds = []
    real_build = runner.build_vocab_index

    def fake_build(fsm, vocab, **kwargs):
        builds.append(list(vocab))
        return real_build(fsm, vocab, **kwargs)

    class FakeTokenizer:
        @staticmethod
        def from_pretrained(path):
            class _Tok:
                def decoded_token_texts(self):
                    return {0: "1", 1: "2", 2: "a"}
            return _Tok()

    monkeypatch.setattr(runner, "time", clock)
    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(runner, "thread_metadata", lambda threads: {"threads": threads})
    monkeypatch.setattr(runner, "build_vocab_index", fake_build)
    monkeypatch.setattr(mie.models, "snapshot", lambda name: "unused")
    monkeypatch.setattr(mie.tokenizer, "Tokenizer", FakeTokenizer)

    table = runner.index_build_table(patterns=["[0-9]+"], rounds=3, threads=4)
    names = [c["name"] for c in table["columns"]]
    assert names == ["pattern", "n_states", "vocab_size",
                     "build_ms", "build_min_ms", "build_max_ms"]
    assert table["rows"] == [["[0-9]+", 2, 3, 1.5, 1.0, 3.0]]
    assert len(builds) == 3


# ── F199 후속: 분할 UTF-8 디코드와 마지막 토큰 전이 ─────────────────────


def test_generate_stepwise_applies_final_token_to_fsm():
    from bench import run_ch14_structured as runner
    from mie.sampling import SamplingConfig
    from sim.prng import Mulberry32

    model = _StubModel(_TickClock(), vocab=1)
    fsm = compile_fsm("[0-9]+")
    real_index = build_vocab_index(fsm, ["0"])

    class RecordingIndex:
        def __init__(self):
            self.visited = []

        def mask(self, states, **kwargs):
            return real_index.mask(states, **kwargs)

        def next_state(self, states, token_id):
            next_states = real_index.next_state(states, token_id)
            self.visited.append(next_states)
            return next_states

    index = RecordingIndex()
    new_ids, _step_ns = runner.generate_stepwise(
        model, [9], max_new_tokens=1,
        sampling=SamplingConfig(temperature=0.0), rng=Mulberry32(0),
        fsm=fsm, index=index, tok_str={0: "0"},
    )
    assert new_ids == [0]
    assert len(index.visited) == 1
    assert is_accept(fsm, index.visited[-1])


def test_split_utf8_fragments_are_rejected_without_streaming_decoder():
    import mie.constrained_decoding as cd
    from mie.schema import compile_schema

    assert not hasattr(cd, "StreamingConstrainedDecoder")
    tokenizer = _SplitUnicodeTokenizer()
    vocab = [tokenizer.texts[token_id] for token_id in range(4)]
    fsm = compile_schema({"enum": ["한"]})
    with pytest.raises(FSMError):
        build_vocab_index(fsm, vocab)


class _SplitUnicodeTokenizer:
    """한글 두 바이트 조각을 독립 디코드하면 U+FFFD가 되는 작은 가짜 토크나이저."""

    texts = {0: "", 1: '"', 2: "\ufffd", 3: "\ufffd"}

    def decoded_token_texts(self):
        return dict(self.texts)


class _CompleteUnicodeTokenizer:
    eos_id = 4
    texts = {0: "", 1: '"', 2: "한", 3: "x", 4: ""}

    def decoded_token_texts(self):
        return dict(self.texts)

    def decode(self, ids):
        return "".join(self.texts.get(token_id, "") for token_id in ids)


class _CompleteUnicodeModel:
    def __init__(self):
        self._param = torch.zeros(1)

    def parameters(self):
        return iter([self._param])

    def __call__(self, input_ids):
        sequence = tuple(input_ids[0].tolist())
        next_token = {
            (9,): 1,
            (9, 1): 2,
            (9, 1, 2): 1,
            (9, 1, 2, 1): 4,
        }.get(sequence, 3)
        logits = torch.full((1, len(sequence), 5), -100.0)
        logits[0, -1, next_token] = 100.0
        return SimpleNamespace(logits=logits)


def test_complete_unicode_tokens_generate_and_stop_at_eos():
    from bench import run_ch14_structured as runner
    from mie.cli import _generate_sample
    from mie.sampling import SamplingConfig
    from mie.schema import compile_schema
    from sim.prng import Mulberry32

    tokenizer = _CompleteUnicodeTokenizer()
    vocab = [tokenizer.texts[token_id] for token_id in range(5)]
    fsm = compile_schema({"enum": ["한"]})
    index = build_vocab_index(
        fsm, vocab, token_ids=list(range(5)), eos_id=4, vocab_size=5)
    new_ids, _step_ns = runner.generate_stepwise(
        _CompleteUnicodeModel(), [9], max_new_tokens=5,
        sampling=SamplingConfig(temperature=0.0), rng=Mulberry32(0),
        fsm=fsm, index=index, tok_str=tokenizer.texts, tokenizer=tokenizer,
    )
    assert new_ids == [1, 2, 1, 4]
    assert tokenizer.decode(new_ids[:-1]) == '"한"'

    cli_ids = _generate_sample(
        _CompleteUnicodeModel(), [9], 5,
        SamplingConfig(temperature=0.0), Mulberry32(0),
        fsm=fsm, index=index, tok_str=tokenizer.texts, tokenizer=tokenizer,
    )
    assert cli_ids == new_ids
