"""F189 fix2: device-aware sync and uniform HTTP stream token definitions."""

import json

import pytest
import torch

from bench import run_ch12_vs_vllm as compare

_DONE = "[" + "DONE]"
_DATA = "da" + "ta: "


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class _Stream:
    def __init__(self, chunks, clock, end):
        self.chunks = chunks
        self.clock = clock
        self.end = end

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        for when, line in self.chunks:
            self.clock.now = when
            yield line
        self.clock.now = self.end


def _event(text="", finish=None, usage=None, error=None, choices=None):
    if error is not None:
        payload = {"error": error}
    else:
        if choices is None:
            choices = [{"text": text, "index": 0, "finish_reason": finish}]
        payload = {"choices": choices}
    if usage is not None:
        payload["usage"] = usage
    return (_DATA + json.dumps(payload) + "\n\n").encode()


def _done():
    return (_DATA + _DONE + "\n\n").encode()


def _run(monkeypatch, chunks, *, end, arrival=0.0, output_len=1):
    clock = _Clock()
    monkeypatch.setattr(compare.time, "monotonic", clock)
    monkeypatch.setattr(
        compare.urllib.request, "urlopen",
        lambda *args, **kwargs: _Stream(chunks, clock, end),
    )
    return compare._request_completion(
        "http://127.0.0.1", {"prompt_ids": [1], "output_len": output_len},
        "model", arrival,
    )


def test_empty_chunk_before_token_is_not_a_token_arrival(monkeypatch):
    result = _run(monkeypatch, [
        (1.0, _event("")),
        (5.0, _event("A")),
        (9.0, _event("", "length", {"completion_tokens": 1})),
        (9.5, _done()),
    ], end=10.0)

    assert result["ttft_s"] == 5.0
    assert result["tpot_s"] is None
    assert result["tokens"] == 1


def test_empty_chunk_in_middle_does_not_change_ttft_or_tpot(monkeypatch):
    result = _run(monkeypatch, [
        (2.0, _event("A")),
        (3.0, _event("")),
        (4.0, _event("B")),
        (6.0, _event("C")),
        (6.0, _event("", "length", {"completion_tokens": 3})),
        (9.0, _done()),
    ], end=10.0, output_len=3)

    assert result["ttft_s"] == 2.0
    assert result["tpot_s"] == pytest.approx(2.0)
    assert result["tokens"] == 3


def test_multiple_tokens_in_one_chunk_use_usage_denominator(monkeypatch):
    result = _run(monkeypatch, [
        (2.0, _event("AB")),
        (8.0, _event("C")),
        (9.0, _event("", "length", {"completion_tokens": 3})),
        (9.5, _done()),
    ], end=10.0, output_len=3)

    assert result["ttft_s"] == 2.0
    assert result["tpot_s"] == pytest.approx(3.5)
    assert result["tokens"] == 3


def test_single_token_tpot_is_none_not_zero(monkeypatch):
    result = _run(monkeypatch, [
        (2.0, _event("A")),
        (5.0, _event("", "length", {"completion_tokens": 1})),
        (6.0, _done()),
    ], end=7.0)

    assert result["ttft_s"] == 2.0
    assert result["tpot_s"] is None
    assert result["tokens"] == 1


def test_missing_usage_is_an_error(monkeypatch):
    with pytest.raises(ValueError, match="usage"):
        _run(monkeypatch, [
            (2.0, _event("A")),
            (5.0, _event("", "length")),
            (6.0, _done()),
        ], end=7.0)


def test_error_chunk_raises_value_error(monkeypatch):
    with pytest.raises(ValueError, match="boom"):
        _run(monkeypatch, [
            (2.0, _event("A")),
            (3.0, _event(error="boom")),
            (4.0, _done()),
        ], end=5.0)


def test_same_token_arrival_times_across_server_shapes_give_equal_ttft_tpot(
    monkeypatch,
):
    shapes = {
        "mie": [
            (2.0, _event("A")),
            (5.0, _event("B")),
            (9.0, _event("", "length")),
            (9.6, _event(choices=[], usage={"completion_tokens": 3})),
            (9.8, _done()),
        ],
        "vllm": [
            (1.0, _event("")),
            (2.0, _event("A")),
            (3.0, _event("")),
            (5.0, _event("B")),
            (7.0, _event("")),
            (9.0, _event("C")),
            (9.0, _event("", "length", {"completion_tokens": 3})),
            (9.8, _done()),
        ],
        "sglang": [
            (0.5, _event("")),
            (2.0, _event("A")),
            (3.5, _event("")),
            (5.0, _event("B")),
            (6.5, _event("")),
            (9.0, _event("C")),
            (9.0, _event("", "length")),
            (9.6, _event(choices=[], usage={"completion_tokens": 3})),
            (9.8, _done()),
        ],
    }
    values = {}
    for name, chunks in shapes.items():
        result = _run(monkeypatch, chunks, end=10.0, output_len=3)
        values[name] = (result["ttft_s"], result["tpot_s"], result["tokens"])

    assert values["mie"] == (2.0, pytest.approx(3.5), 3)
    assert values["vllm"] == values["mie"]
    assert values["sglang"] == values["mie"]


def test_summary_and_table_skip_none_tpot():
    rows = [
        {"ok": True, "ttft_s": 1.0, "tpot_s": None},
        {"ok": True, "ttft_s": 2.0, "tpot_s": 0.2},
        {"ok": True, "ttft_s": 3.0, "tpot_s": 0.4},
        {"ok": False, "ttft_s": None, "tpot_s": None},
    ]
    summary = compare.summarize_results(rows, 1.0)

    assert summary["tpot_p50_s"] == 0.2
    assert summary["tpot_p95_s"] == 0.4

    none_summary = compare.summarize_results(
        [{"ok": True, "ttft_s": 1.0, "tpot_s": None}], 1.0,
    )
    configurations = compare.comparison_rows("vllm")
    table = compare.build_comparison_table(
        {row["key"]: none_summary for row in configurations}, {},
    )
    column = [item["name"] for item in table["columns"]].index("tpot_p50_s")
    assert len(table["rows"]) == 4
    assert all(row[column] is None for row in table["rows"])


_CUDA_DEVICES = [
    "cuda",
    "cuda:1",
    torch.device("cuda"),
    torch.device("cuda:1"),
]
_CPU_DEVICES = ["cpu", torch.device("cpu")]


@pytest.mark.parametrize("device", _CUDA_DEVICES + _CPU_DEVICES)
def test_stage_time_synchronize_passes_requested_device(monkeypatch, device):
    from bench import run_ch12_stage_time as runner

    calls = []
    monkeypatch.setattr(
        torch.cuda, "synchronize",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    class Clock:
        def __call__(self):
            return 0.0

    class Engine:
        def step_logits(self, requests):
            return {}

        def step(self, requests):
            return self.step_logits(requests)

    engine = Engine()
    with runner._timed_engine(engine, Clock(), device=device):
        engine.step([])

    if runner._is_cuda_device(device):
        assert calls
        assert all(args == (device,) and kwargs == {} for args, kwargs in calls)
    else:
        assert calls == []


@pytest.mark.parametrize("device", _CUDA_DEVICES + _CPU_DEVICES)
def test_generate_sync_if_cuda_passes_requested_device(monkeypatch, device):
    from mie.generate import _sync_if_cuda

    calls = []
    monkeypatch.setattr(
        torch.cuda, "synchronize",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    _sync_if_cuda(device)

    if torch.device(device).type == "cuda":
        assert calls == [((device,), {})]
    else:
        assert calls == []
