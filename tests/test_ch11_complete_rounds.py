"""Start-of-round complete classification with independent acceptance."""

import pytest
import torch

import mie.spec.spec_engine as spec_engine


class _Cache:
    def __init__(self):
        self.seq_len = 0
        self.device = "cpu"

    def truncate(self, keep):
        self.seq_len = keep


class _ConstantDistributionModel:
    def __init__(self, probabilities):
        self.logits = torch.log(torch.tensor(probabilities, dtype=torch.float32))

    def __call__(self, ids, cache=None, start_pos=0):
        cache.seq_len = start_pos + ids.shape[1]
        return self.logits.reshape(1, 1, -1).expand(1, ids.shape[1], -1)


def test_complete_p_hat_uses_start_of_round_length(monkeypatch):
    # Draft tokens 0 and 1 have q=1/2. Target probabilities p/2 at those
    # positions make every draft acceptance an independent Bernoulli(p) draw.
    # Token 2 receives the remaining target mass and is never proposed by the draft.
    acceptance_probability = 0.6
    gamma = 4
    max_new_tokens = 12
    run_count = 20_000
    target = _ConstantDistributionModel([0.3, 0.3, 0.4])
    draft = _ConstantDistributionModel([0.5, 0.5, 0.0])

    original_accept_reject = spec_engine.accept_reject
    outcomes = []

    def recording_accept_reject(p_rows, q_rows, draft_tokens, rng):
        accepted, replacement = original_accept_reject(
            p_rows, q_rows, draft_tokens, rng,
        )
        outcomes.append((len(accepted), replacement is None, len(draft_tokens)))
        return accepted, replacement

    monkeypatch.setattr(spec_engine, "accept_reject", recording_accept_reject)

    new_reviewed = 0
    new_accepted = 0
    new_complete_rounds = 0
    new_complete_tokens = 0
    new_truncated_rounds = 0
    result_reviewed = 0
    result_accepted = 0
    result_complete_rounds = 0
    result_complete_tokens = 0
    result_truncated_rounds = 0
    result_rounds = 0

    for run_index in range(run_count):
        outcomes.clear()
        result = spec_engine.spec_generate(
            target, _Cache(), draft, _Cache(), [1],
            gamma=gamma, temperature=1.0, seed=104_729 + run_index,
            max_new_tokens=max_new_tokens, device="cpu",
        )

        # The first token is sampled in prefill. Each recorded outcome is one
        # speculative round; a final one-token target-only round has no outcome.
        remaining = max_new_tokens - 1
        for accepted_count, all_reviewed, draft_count in outcomes:
            reviewed_count = draft_count if all_reviewed else accepted_count + 1
            emitted = min(remaining, accepted_count + 1)

            # The new definition uses only the length left when the round starts.
            if remaining >= gamma + 1:
                new_reviewed += reviewed_count
                new_accepted += accepted_count
                new_complete_rounds += 1
                new_complete_tokens += emitted
            else:
                new_truncated_rounds += 1
            remaining -= emitted

        final_target_only = remaining == 1
        if final_target_only:
            remaining = 0
            new_truncated_rounds += 1
        assert remaining == 0
        assert result.rounds == len(outcomes) + int(final_target_only)
        result_reviewed += sum(result.complete_reviewed_by_position)
        result_accepted += sum(result.complete_accepted_by_position)
        result_complete_rounds += result.complete_rounds
        result_complete_tokens += result.complete_tokens
        result_truncated_rounds += result.truncated_rounds
        result_rounds += result.rounds

        assert result.truncated_rounds == (
            len(outcomes) - int(result.complete_rounds) + int(final_target_only)
        )

    assert new_reviewed > 0
    new_p_hat = result_accepted / result_reviewed
    assert abs(new_p_hat - acceptance_probability) <= 0.01, (
        f"new complete_p_hat={new_p_hat}, true p={acceptance_probability}"
    )

    # The independent reconstruction must agree with the engine's new counters.
    assert result_reviewed == new_reviewed
    assert result_accepted == new_accepted
    assert result_complete_rounds == new_complete_rounds
    assert result_complete_tokens == new_complete_tokens
    assert result_truncated_rounds == new_truncated_rounds
    assert result_complete_rounds + result_truncated_rounds == result_rounds
    assert new_accepted / new_reviewed == pytest.approx(new_p_hat)
