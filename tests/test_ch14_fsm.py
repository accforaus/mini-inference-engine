"""ch14 제약 디코딩 시험(티켓 F153).

FSM 전이, 어휘 색인, 마스크 재정규화, 신규 CLI의 실패 경로를 다룬다.
스키마 요청·응답 시험(tests/test_ch14_api.py)은 JSON 스키마→정규식 변환 규칙을
확인한 뒤 구현한다(변환 규칙 출처 미확인, 보고서 질문 참조).

마스크 정의(시리즈 문서 ch14 이론 트랙): 허용 집합 A에 속한 토큰만 남기고
softmax로 재정규화한다. t∈A이면 p'(t)=p(t)/Σ_{u∈A}p(u), 아니면 p'(t)=0이다.
"""

import math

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
    # 시작 상태: 빈 토큰(시작이 수락에 도달 가능), "a"(끝 상태가 수락에 도달 가능), "ab"(수락).
    # "b"·"c"는 첫 글자에서 죽는다.
    assert allowed_tokens(fsm, fsm.start, vocab) == [0, 1, 3]
    after_a = step_fsm(fsm, fsm.start, "a")
    # "a" 뒤: 빈 토큰과 "b"(수락). "ab"의 'a'는 이미 쓴 글자와 다시 맞춰야 해 죽는다.
    assert allowed_tokens(fsm, after_a, vocab) == [0, 2]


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