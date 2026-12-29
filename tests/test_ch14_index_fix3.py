"""F199 fix3: vocabulary index construction work bounds."""

import mie.constrained_decoding as cd
from mie.constrained_decoding import build_vocab_index, compile_fsm


SMALL_VOCAB = ["a", "b", "c", "d", "ab", "cd", "x", ""]


def test_index_build_does_not_call_full_scan_allowed_tokens(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("build_vocab_index used the full-scan baseline")

    monkeypatch.setattr(cd, "allowed_tokens", forbidden)
    build_vocab_index(compile_fsm("(ab|cd)+"), SMALL_VOCAB)


def test_index_build_computes_each_state_char_pair_once(monkeypatch):
    real_step = cd.step_fsm
    calls = []

    def counting_step(fsm, states, char):
        calls.append((states, char))
        return real_step(fsm, states, char)

    monkeypatch.setattr(cd, "step_fsm", counting_step)
    index = build_vocab_index(compile_fsm("(ab|cd)+"), SMALL_VOCAB)

    # Different characters must not share a cache entry at the same state.
    assert index.next_state(index.fsm.start, 0) != index.next_state(index.fsm.start, 2)
    assert len(calls) == len(set(calls)), "a (state, char) transition was recomputed"


def test_index_build_checks_completability_once_per_state(monkeypatch):
    real_completable = cd.is_completable
    calls = []

    def counting_completable(fsm, states):
        calls.append(states)
        return real_completable(fsm, states)

    monkeypatch.setattr(cd, "is_completable", counting_completable)
    build_vocab_index(compile_fsm("(ab|cd)+"), SMALL_VOCAB)
    assert len(calls) == len(set(calls)), "completability was checked twice for a state"


def test_index_build_checks_acceptance_once_per_state(monkeypatch):
    real_accept = cd.is_accept
    calls = []

    def counting_accept(fsm, states):
        calls.append(states)
        return real_accept(fsm, states)

    monkeypatch.setattr(cd, "is_accept", counting_accept)
    build_vocab_index(
        compile_fsm("[0-9]+"),
        ["1", "12", "x"],
        token_ids=[0, 1, 2],
        eos_id=3,
        vocab_size=4,
    )
    assert len(calls) == len(set(calls)), "acceptance was checked twice for a state"
