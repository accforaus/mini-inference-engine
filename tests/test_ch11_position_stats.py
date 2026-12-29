"""F194 position-level acceptance counts and prediction identities."""

import pytest
import torch

from mie.spec.spec_engine import spec_generate
from sim import spec_decode
from sim.spec_decode import expected_tokens_per_step


def _position_expected(reviewed, accepted, gamma):
    assert hasattr(spec_decode, "expected_tokens_per_step_positions")
    return spec_decode.expected_tokens_per_step_positions(reviewed, accepted, gamma)


class _Cache:
    def __init__(self):
        self.seq_len = 0
        self.device = "cpu"

    def truncate(self, keep):
        self.seq_len = keep


class _ConstantModel:
    def __init__(self, token, *, first_token=None):
        self.token = token
        self.first_token = first_token
        self.calls = 0

    def __call__(self, ids, cache=None, start_pos=0):
        token = self.first_token if self.calls == 0 and self.first_token is not None else self.token
        self.calls += 1
        cache.seq_len = start_pos + ids.shape[1]
        logits = torch.full((1, ids.shape[1], 8), -100.0)
        logits[:, :, token] = 100.0
        return logits


class _MiddleRejectTarget:
    """Accept draft token 2, reject draft token 3 with replacement 5."""

    def __call__(self, ids, cache=None, start_pos=0):
        cache.seq_len = start_pos + ids.shape[1]
        logits = torch.full((1, ids.shape[1], 8), -100.0)
        if ids.shape[1] > 1:
            logits[0, 0, 5] = 100.0
            logits[0, 1:, 4] = 100.0
        else:
            # The replacement token 5 starts the next round with draft token 2.
            logits[0, -1, 2] = 100.0
        return logits


class _MiddleRejectDraft:
    def __call__(self, ids, cache=None, start_pos=0):
        cache.seq_len = start_pos + ids.shape[1]
        logits = torch.full((1, ids.shape[1], 8), -100.0)
        token = int(ids[0, -1])
        next_token = {5: 2, 2: 3, 3: 4, 4: 2}.get(token, 2)
        logits[0, -1, next_token] = 100.0
        return logits


def _run(target, draft, *, gamma, max_new_tokens):
    return spec_generate(
        target, _Cache(), draft, _Cache(), [1],
        gamma=gamma, temperature=0.0, seed=0,
        max_new_tokens=max_new_tokens, device="cpu",
    )


def test_all_accepted_and_final_truncation_hand_example():
    result = _run(_ConstantModel(2), _ConstantModel(2), gamma=4, max_new_tokens=6)
    assert hasattr(result, "truncated_rounds")

    # prefill one token, then one complete round with four drafts and a bonus.
    # The round starts with five tokens left, so it is complete.
    assert result.rounds == 1
    assert result.truncated_rounds == 0
    assert result.complete_rounds == 1
    assert result.complete_tokens == 5
    assert result.complete_tokens_per_verify == 5.0
    assert result.reviewed_by_position == [1, 1, 1, 1]
    assert result.accepted_by_position == [1, 1, 1, 1]
    assert result.complete_reviewed_by_position == [1, 1, 1, 1]
    assert result.complete_accepted_by_position == [1, 1, 1, 1]
    assert result.p_hat == 1.0
    assert result.complete_p_hat == 1.0
    assert expected_tokens_per_step(result.complete_p_hat, 4) == 5.0
    assert _position_expected(
        result.complete_reviewed_by_position,
        result.complete_accepted_by_position,
        4,
    ) == result.complete_tokens_per_verify


def test_first_rejection_hand_example():
    result = _run(_ConstantModel(5), _ConstantModel(2), gamma=3, max_new_tokens=5)
    assert hasattr(result, "reviewed_by_position")

    # Three speculative rounds reject position 0 and emit only replacements;
    # the final remaining token uses the target-only path. Only the first
    # round starts with the gamma + 1 = 4 tokens needed for a complete round.
    assert result.truncated_rounds == 3
    assert result.complete_rounds == 1
    assert result.complete_tokens == 1
    assert result.reviewed_by_position == [3, 0, 0]
    assert result.accepted_by_position == [0, 0, 0]
    assert result.complete_reviewed_by_position == [1, 0, 0]
    assert result.complete_accepted_by_position == [0, 0, 0]
    assert result.p_hat == 0.0
    assert result.complete_p_hat == 0.0
    assert result.complete_tokens_per_verify == 1.0
    assert _position_expected([1, 0, 0], [0, 0, 0], 3) == 1.0


def test_middle_rejection_hand_example_and_two_predictions(monkeypatch):
    import mie.spec.spec_engine as engine

    def middle_rejection(p_rows, q_rows, draft_tokens, rng):
        return [2], 5

    monkeypatch.setattr(engine, "accept_reject", middle_rejection)
    result = _run(_ConstantModel(2), _ConstantModel(2), gamma=3, max_new_tokens=10)
    assert hasattr(result, "complete_reviewed_by_position")

    # Each speculative round accepts position 0, rejects position 1, and emits
    # two tokens. The first three rounds are complete; the fourth is truncated,
    # and the last remaining token uses the target-only path.
    assert result.rounds == 5
    assert result.truncated_rounds == 2
    assert result.complete_rounds == 3
    assert result.complete_tokens == 6
    assert result.reviewed_by_position == [4, 4, 0]
    assert result.accepted_by_position == [4, 0, 0]
    assert result.complete_reviewed_by_position == [3, 3, 0]
    assert result.complete_accepted_by_position == [3, 0, 0]
    assert result.p_hat == pytest.approx(0.5)
    assert result.complete_p_hat == pytest.approx(0.5)
    assert result.complete_tokens_per_verify == 2.0
    assert expected_tokens_per_step(result.complete_p_hat, 3) == pytest.approx(1.875)
    # p = (1, 0, undefined): 1 + 1 + 0 = 2. The bonus is the initial 1,
    # not an additional accepted draft token.
    assert _position_expected([3, 3, 0], [3, 0, 0], 3) == 2.0


def test_prefill_eos_stops_before_any_round():
    result = spec_generate(
        _ConstantModel(2), _Cache(), _ConstantModel(2), _Cache(), [1],
        gamma=2, temperature=0.0, seed=0, max_new_tokens=10, eos_id=2,
        device="cpu",
    )

    assert result.new_ids == [2]
    assert result.rounds == 0
    assert result.eos_rounds == 0
    assert result.complete_rounds == 0
    assert result.truncated_rounds == 0
    assert result.complete_p_hat is None


def test_eos_round_is_separate_from_complete_and_truncated():
    result = spec_generate(
        _ConstantModel(2, first_token=5), _Cache(), _ConstantModel(2), _Cache(), [1],
        gamma=2, temperature=0.0, seed=0, max_new_tokens=10, eos_id=2,
        device="cpu",
    )

    assert result.new_ids == [5, 2]
    assert result.rounds == 1
    assert result.eos_rounds == 1
    assert result.complete_rounds == 0
    assert result.truncated_rounds == 0
    assert result.complete_tokens == 0
    assert result.complete_p_hat is None


def test_position_product_matches_mixed_rounds_hand_calculation():
    # Two first-position rejections, one second-position rejection, and one
    # fully accepted round: reviewed=(4,2,1), accepted=(2,1,1).
    # p=(1/2,1/2,1), so 1 + 1/2 + 1/4 + 1/4 = 2.
    assert _position_expected([4, 2, 1], [2, 1, 1], 3) == 2.0


def test_position_product_rejects_impossible_counts():
    with pytest.raises(ValueError):
        _position_expected([1, 1], [2, 0], 2)
    with pytest.raises(ValueError):
        _position_expected([1], [1], 2)


def test_timing_boundaries_include_both_prefills_and_first_token(monkeypatch):
    import mie.spec.draft as draft_module
    import mie.spec.spec_engine as spec_engine_module

    class FakeClock:
        def __init__(self):
            self.now = 0

        def __call__(self):
            return self.now

        def advance(self, nanoseconds):
            self.now += nanoseconds

    class TimedConstantModel(_ConstantModel):
        def __init__(self, token, delay, clock):
            super().__init__(token)
            self.delay = delay
            self.clock = clock

        def __call__(self, ids, cache=None, start_pos=0):
            self.clock.advance(self.delay)
            return super().__call__(ids, cache=cache, start_pos=start_pos)

    clock = FakeClock()
    monkeypatch.setattr(spec_engine_module.time, "perf_counter_ns", clock)

    def fake_sample_index(probabilities, uniform):
        if not hasattr(fake_sample_index, "called"):
            fake_sample_index.called = True
            clock.advance(30)
        return int(torch.argmax(probabilities))

    monkeypatch.setattr(draft_module, "sample_index", fake_sample_index)
    monkeypatch.setattr(spec_engine_module, "sample_index", fake_sample_index)

    result = spec_engine_module.spec_generate(
        TimedConstantModel(2, 100, clock), _Cache(),
        TimedConstantModel(2, 200, clock), _Cache(), [1],
        gamma=2, temperature=0.0, seed=0, max_new_tokens=3, device="cpu",
    )

    # Target prefill 100 + draft prefill 200 + first target-token selection 30.
    assert result.prefill_ns == 330
    # One remaining token means gamma is capped to one: one draft decode (200)
    # and one target verify (100). There is no bonus append call.
    assert result.decode_ns == 300
    assert result.wall_ns == 630
