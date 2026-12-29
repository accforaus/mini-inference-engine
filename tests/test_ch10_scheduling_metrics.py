"""F193 fix2 ch10 hand-computed scheduling and ITL contract tests."""

from types import SimpleNamespace

import torch

from mie.engine.paged_serve import serve_offline


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class _Model:
    def __init__(self, clock):
        self.cfg = SimpleNamespace(
            num_hidden_layers=1, num_key_value_heads=1, head_dim=1,
        )
        self.dtype = torch.float32
        self.clock = clock

    def __call__(self, ids, *, cache, start_pos=0):
        tokens = [int(token) for token in ids[0].tolist()]
        cache._len = start_pos + len(tokens)
        self.clock.advance(0.001 * len(tokens))
        logits = torch.zeros((1, len(tokens), 16), dtype=torch.float32)
        logits[0, :, 1] = 1.0
        return logits


def _rows():
    return [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1], "output_len": 4},
        {"id": 1, "arrival": 0.0, "prompt_ids": [2] * 1024, "output_len": 1},
    ]


def _serve(budget):
    clock = _Clock()
    model = _Model(clock)
    results = serve_offline(
        model, model.cfg, _rows(), round_robin=True, token_budget=budget,
        clock=clock, dtype=torch.float32, block_size=16, num_blocks=128,
    )
    return results


class _RecordingModel(_Model):
    def __init__(self, clock):
        super().__init__(clock)
        self.calls = []

    def __call__(self, ids, *, cache, start_pos=0):
        tokens = [int(token) for token in ids[0].tolist()]
        self.calls.append((tokens, start_pos))
        return super().__call__(ids, cache=cache, start_pos=start_pos)


def test_comparison_uses_decode_first_and_prefill_fifo_without_rotation():
    clock = _Clock()
    model = _RecordingModel(clock)
    rows = [
        {"id": 0, "arrival": 0.0, "prompt_ids": [1, 2, 3], "output_len": 2},
        {"id": 1, "arrival": 0.0, "prompt_ids": [4], "output_len": 2},
    ]
    serve_offline(
        model, model.cfg, rows, round_robin=True, token_budget=2,
        clock=clock, dtype=torch.float32, block_size=4, num_blocks=64,
    )

    assert [tokens for tokens, _ in model.calls[:3]] == [[1, 2], [3], [4]]


def test_hand_computed_prefill_tokens_between_excludes_own_prefill():
    unlimited = _serve(None)
    budget_256 = _serve(256)
    budget_64 = _serve(64)

    assert unlimited[0].prefill_tokens_between == [1024, 0, 0]
    assert budget_256[0].prefill_tokens_between == [255, 255, 255]
    assert budget_64[0].prefill_tokens_between == [63, 63, 63]
    for results in (unlimited, budget_256, budget_64):
        assert all(
            len(result.prefill_tokens_between) == len(result.itl_s)
            for result in results
        )
