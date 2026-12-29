"""F212 engine round, cache, and boundary contracts."""

import torch

import mie.spec.spec_engine as spec_engine
from mie.spec.spec_engine import spec_generate


class _Cache:
    def __init__(self):
        self.seq_len = 0
        self.device = "cpu"
        self.truncations = []

    def truncate(self, keep):
        self.truncations.append(keep)
        self.seq_len = keep


class _RecordingModel:
    def __init__(self, token, *, first_token=None):
        self.token = token
        self.first_token = first_token
        self.calls = []

    def __call__(self, ids, cache=None, start_pos=0):
        token = self.token
        if self.first_token is not None and not self.calls:
            token = self.first_token
        self.calls.append({
            "ids": ids[0].tolist(),
            "start_pos": start_pos,
            "cache_before": cache.seq_len,
        })
        cache.seq_len = start_pos + ids.shape[1]
        logits = torch.full((1, ids.shape[1], 8), -100.0)
        logits[:, :, token] = 100.0
        return logits


def test_target_verify_is_one_gamma_plus_one_call_and_draft_is_gamma_calls():
    target = _RecordingModel(2)
    draft = _RecordingModel(2)
    target_cache = _Cache()
    draft_cache = _Cache()

    result = spec_generate(
        target, target_cache, draft, draft_cache, [1],
        gamma=2, temperature=0.0, seed=0, max_new_tokens=7, device="cpu",
    )

    # prefill + two verification rounds; no append call after bonus/replacement.
    assert len(target.calls) == 3
    assert [len(call["ids"]) for call in target.calls[1:]] == [3, 3]
    # prefill + gamma calls in each of two rounds. The second round starts
    # with the previous last proposal and the pending bonus (two tokens).
    assert len(draft.calls) == 5
    assert [len(call["ids"]) for call in draft.calls[1:]] == [1, 1, 2, 1]
    assert draft.calls[3]["ids"] == [2, 2]
    assert result.new_ids == [2] * 7
    assert result.proposed == result.accepted == 4
    assert result.rounds == 2
    assert target_cache.seq_len == 1 + len(result.new_ids) - 1
    assert draft_cache.seq_len == target_cache.seq_len - 1


def test_partial_rejection_rolls_back_before_replacement_is_pending(monkeypatch):
    target = _RecordingModel(2)
    draft = _RecordingModel(2)
    target_cache = _Cache()
    draft_cache = _Cache()

    def partial_accept(p_rows, q_rows, draft_tokens, rng):
        return [2], 3

    monkeypatch.setattr(spec_engine, "accept_reject", partial_accept)
    result = spec_generate(
        target, target_cache, draft, draft_cache, [1],
        gamma=2, temperature=0.0, seed=0, max_new_tokens=4, device="cpu",
    )

    # The first round accepts one of two proposals and emits its replacement.
    # Both caches roll back to prompt + pending token + accepted prefix (3),
    # while the replacement remains the next input rather than being appended.
    assert target_cache.truncations == [3]
    assert draft_cache.truncations == [3]
    assert result.new_ids == [2, 2, 3, 2]
    # The final one-token round uses only the pending replacement as input.
    assert target.calls[-1]["ids"] == [3]
    assert len(target.calls[-1]["ids"]) == 1
    assert target_cache.seq_len == 4
    assert draft_cache.seq_len == 3


def test_first_rejection_rolls_back_to_pending_prefix(monkeypatch):
    target = _RecordingModel(2)
    draft = _RecordingModel(2)
    target_cache = _Cache()
    draft_cache = _Cache()

    monkeypatch.setattr(
        spec_engine, "accept_reject", lambda *args: ([], 3),
    )
    result = spec_generate(
        target, target_cache, draft, draft_cache, [1],
        gamma=2, temperature=0.0, seed=0, max_new_tokens=4,
        eos_id=3, device="cpu",
    )

    assert result.new_ids == [2, 3]
    assert target_cache.truncations == [2]
    assert draft_cache.truncations == [2]
    assert target_cache.seq_len == draft_cache.seq_len == 2
    assert result.eos_rounds == 1


def test_zero_guess_length_runs_target_only_once():
    target = _RecordingModel(2)
    draft = _RecordingModel(2)
    target_cache = _Cache()
    draft_cache = _Cache()

    result = spec_generate(
        target, target_cache, draft, draft_cache, [1],
        gamma=8, temperature=0.0, seed=0, max_new_tokens=2, device="cpu",
    )

    assert result.new_ids == [2, 2]
    assert result.proposed == result.accepted == 0
    assert result.rounds == 1
    assert result.truncated_rounds == 1
    assert len(target.calls) == 2
    assert target.calls[-1]["ids"] == [2]
    assert len(draft.calls) == 1  # draft prefill only


def test_eos_in_accepted_proposal_discards_later_tokens_and_rolls_back():
    target = _RecordingModel(2, first_token=5)
    draft = _RecordingModel(2)
    target_cache = _Cache()
    draft_cache = _Cache()

    result = spec_generate(
        target, target_cache, draft, draft_cache, [1],
        gamma=2, temperature=0.0, seed=0, max_new_tokens=10,
        eos_id=2, device="cpu",
    )

    assert result.new_ids == [5, 2]
    assert result.rounds == 1
    assert result.eos_rounds == 1
    assert len(target.calls) == 2  # prefill + one verify; no bonus append
    assert target_cache.truncations == [2]
    assert draft_cache.truncations == [2]
    assert target_cache.seq_len == draft_cache.seq_len == 2
