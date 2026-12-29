"""F199 fix2: precomputed vocabulary indexes and EOS-aware generation."""

from types import SimpleNamespace

import pytest
import torch

from mie import constrained_decoding as cd
from mie.constrained_decoding import (
    FSMError,
    allowed_tokens,
    build_vocab_index,
    compile_fsm,
    is_accept,
    step_fsm,
)


def test_allowed_tokens_rejects_empty_and_replacement_char_tokens():
    fsm = compile_fsm(".+")
    assert allowed_tokens(fsm, fsm.start, ["\ufffd", "", "a"]) == [2]
    accepted = step_fsm(fsm, fsm.start, "a")
    assert is_accept(fsm, accepted)
    assert allowed_tokens(fsm, accepted, ["\ufffd", "", "a"]) == [2]


def test_index_precomputes_actual_id_masks_and_state_token_transitions():
    fsm = compile_fsm("[0-9]+")
    index = build_vocab_index(
        fsm,
        ["1", "12", "x"],
        token_ids=[10, 11, 12],
        eos_id=3,
        vocab_size=13,
    )
    assert index.allowed_for(fsm.start) == [10, 11]
    assert index.index[fsm.start] == [10, 11]
    mask = index.mask(fsm.start)
    assert mask.dtype == torch.bool
    assert mask.shape == (13,)
    assert mask.tolist() == [False] * 10 + [True, True, False]
    after = index.next_state(fsm.start, 10)
    assert after is not None and is_accept(fsm, after)
    assert index.next_state(after, 3) is None
    assert index.allowed_for(after) == [3, 10, 11]
    assert 12 not in index.allowed_for(after)
    assert index.mask(after).tolist()[3] is True


def test_index_rejects_accept_unreachable_with_actual_vocab():
    with pytest.raises(FSMError):
        build_vocab_index(compile_fsm("한"), ["\ufffd", "\ufffd"])
    with pytest.raises(FSMError):
        build_vocab_index(compile_fsm("ab"), ["a"])


def test_index_matches_full_scan_for_every_small_vocab_state():
    fsm = compile_fsm("(ab|cd)+")
    vocab = ["a", "b", "c", "d", "ab", "cd", "x", ""]
    index = build_vocab_index(fsm, vocab)
    assert index.states
    for states in index.states:
        expected = allowed_tokens(fsm, states, vocab)
        assert index.allowed_for(states) == expected
        for token_id in expected:
            current = states
            for char in vocab[token_id]:
                current = step_fsm(fsm, current, char)
            assert index.next_state(states, token_id) == current


def test_generation_uses_index_without_allowed_tokens_or_streaming_decoder(monkeypatch):
    from bench import run_ch14_structured as runner
    from mie.sampling import SamplingConfig
    from sim.prng import Mulberry32

    fsm = compile_fsm("[0-9]+")
    index = build_vocab_index(
        fsm, ["1", "2", "x"], token_ids=[0, 1, 2], eos_id=3, vocab_size=4
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("generation scanned the vocabulary again")

    monkeypatch.setattr(cd, "allowed_tokens", forbidden)

    class Model:
        def __init__(self):
            self._param = torch.zeros(1)

        def parameters(self):
            return iter([self._param])

        def __call__(self, input_ids):
            logits = torch.full((1, input_ids.shape[1], 4), -100.0)
            logits[0, -1, 0] = 100.0
            return SimpleNamespace(logits=logits)

    class Tokenizer:
        eos_id = 3

        def new_decode_stream(self):
            raise AssertionError("streaming decoder must not be constructed")

    new_ids, _steps = runner.generate_stepwise(
        Model(),
        [9],
        max_new_tokens=2,
        sampling=SamplingConfig(temperature=0.0),
        rng=Mulberry32(0),
        fsm=fsm,
        index=index,
        tok_str={0: "1", 1: "2", 2: "x"},
        tokenizer=Tokenizer(),
        eos_id=3,
    )
    assert new_ids == [0, 0]


def test_eos_is_allowed_only_after_accept_and_stops_generation(monkeypatch):
    from bench import run_ch14_structured as runner
    from mie.sampling import SamplingConfig
    from sim.prng import Mulberry32

    fsm = compile_fsm("[0-9]+")
    index = build_vocab_index(
        fsm, ["1", "x"], token_ids=[0, 1], eos_id=2, vocab_size=3
    )
    assert 2 not in index.allowed_for(fsm.start)
    accepted = index.next_state(fsm.start, 0)
    assert 2 in index.allowed_for(accepted)

    class Model:
        def __init__(self):
            self._param = torch.zeros(1)
            self.calls = 0

        def parameters(self):
            return iter([self._param])

        def __call__(self, input_ids):
            self.calls += 1
            logits = torch.full((1, input_ids.shape[1], 3), -100.0)
            token = 0 if input_ids.shape[1] == 1 else 2
            logits[0, -1, token] = 100.0
            return SimpleNamespace(logits=logits)

    model = Model()
    new_ids, _steps = runner.generate_stepwise(
        model,
        [9],
        max_new_tokens=5,
        sampling=SamplingConfig(temperature=0.0),
        rng=Mulberry32(0),
        fsm=fsm,
        index=index,
        tok_str={0: "1", 1: "x"},
        eos_id=2,
    )
    assert new_ids == [0, 2]
    assert model.calls == 2


def test_streaming_decoder_and_literal_search_are_removed():
    assert not hasattr(cd, "StreamingConstrainedDecoder")


@pytest.fixture(scope="module")
def real_vocab_index():
    from mie.models import snapshot
    from mie.tokenizer import Tokenizer

    tokenizer = Tokenizer.from_pretrained(snapshot("smollm2-135m"))
    decoded = tokenizer.decoded_token_texts()
    token_ids = sorted(decoded)
    vocab = [decoded[token_id] for token_id in token_ids]
    fsm = compile_fsm("(ab|cd)+")
    index = build_vocab_index(
        fsm,
        vocab,
        token_ids=token_ids,
        eos_id=tokenizer.eos_id,
        vocab_size=max(token_ids) + 1,
    )
    return tokenizer, fsm, index, token_ids, vocab


def test_real_vocab_index_matches_full_scan_at_five_states(real_vocab_index):
    _tokenizer, fsm, index, token_ids, vocab = real_vocab_index
    texts = dict(zip(token_ids, vocab))
    assert len(index.states) == 5
    for states in index.states:
        expected = [
            token_ids[position]
            for position in allowed_tokens(fsm, states, vocab)
        ]
        assert index.allowed_for(states, include_eos=False) == expected
        assert (index.eos_id in index.allowed_for(states)) == is_accept(fsm, states)
        for token_id in expected:
            current = states
            for char in texts[token_id]:
                current = step_fsm(fsm, current, char)
            assert index.next_state(states, token_id) == current


def test_real_vocab_generation_never_calls_allowed_tokens(real_vocab_index, monkeypatch):
    from bench import run_ch14_structured as runner
    from mie.sampling import SamplingConfig
    from sim.prng import Mulberry32

    tokenizer, fsm, index, token_ids, vocab = real_vocab_index
    token_id = next(
        token_id for token_id, text in zip(token_ids, vocab) if text == "ab"
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("generation scanned the real vocabulary again")

    monkeypatch.setattr(cd, "allowed_tokens", forbidden)

    class Model:
        def __init__(self):
            self._param = torch.zeros(1)
            self.calls = 0

        def parameters(self):
            return iter([self._param])

        def __call__(self, input_ids):
            self.calls += 1
            logits = torch.full(
                (1, input_ids.shape[1], index.vocab_size), -100.0)
            logits[0, -1, token_id] = 100.0
            return SimpleNamespace(logits=logits)

    model = Model()
    new_ids, _steps = runner.generate_stepwise(
        model,
        [9],
        max_new_tokens=2,
        sampling=SamplingConfig(temperature=0.0),
        rng=Mulberry32(0),
        fsm=fsm,
        index=index,
        tok_str=dict(zip(token_ids, vocab)),
        tokenizer=tokenizer,
        eos_id=tokenizer.eos_id,
    )
    assert new_ids == [token_id, token_id]
    assert model.calls == 2


def test_unconstrained_generation_stops_immediately_at_eos():
    from bench import run_ch14_structured as runner
    from mie.sampling import SamplingConfig
    from sim.prng import Mulberry32

    class Tokenizer:
        eos_id = 2

    class Model:
        def __init__(self):
            self._param = torch.zeros(1)
            self.calls = 0

        def parameters(self):
            return iter([self._param])

        def __call__(self, input_ids):
            self.calls += 1
            token = 0 if input_ids.shape[1] == 1 else 2
            logits = torch.full((1, input_ids.shape[1], 3), -100.0)
            logits[0, -1, token] = 100.0
            return SimpleNamespace(logits=logits)

    model = Model()
    new_ids, _steps = runner.generate_stepwise(
        model,
        [9],
        max_new_tokens=5,
        sampling=SamplingConfig(temperature=0.0),
        rng=Mulberry32(0),
        tokenizer=Tokenizer(),
        eos_id=2,
    )
    assert new_ids == [0, 2]
    assert model.calls == 2
