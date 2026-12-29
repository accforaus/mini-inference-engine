"""F189 fix3: TPOT end time is the last stream chunk with non-empty choices."""

import json

import pytest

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


def _event(text="", finish=None, usage=None, choices=None):
    if choices is None:
        choices = [{"text": text, "index": 0, "finish_reason": finish}]
    payload = {"choices": choices}
    if usage is not None:
        payload["usage"] = usage
    return (_DATA + json.dumps(payload) + "\n\n").encode()


def _done():
    return (_DATA + _DONE + "\n\n").encode()


def _run(monkeypatch, chunks, *, end=10.0, arrival=0.0, output_len=3):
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


def test_tpot_uses_empty_finish_chunk_before_usage_only_chunk(monkeypatch):
    result = _run(monkeypatch, [
        (2.0, _event("A")),
        (5.0, _event("B")),
        (9.0, _event("", "length")),
        (9.5, _event(choices=[], usage={"completion_tokens": 3})),
        (9.8, _done()),
    ], end=10.0)

    assert result["ttft_s"] == 2.0
    assert result["tpot_s"] == pytest.approx(3.5)
    assert result["tokens"] == 3


def test_tpot_uses_last_chunk_with_finish_and_usage_together(monkeypatch):
    result = _run(monkeypatch, [
        (2.0, _event("A")),
        (5.0, _event("B")),
        (9.0, _event("", "length", {"completion_tokens": 3})),
        (9.8, _done()),
    ], end=10.0)

    assert result["ttft_s"] == 2.0
    assert result["tpot_s"] == pytest.approx(3.5)
    assert result["tokens"] == 3


def test_tpot_uses_last_choices_chunk_after_empty_text_chunk(monkeypatch):
    result = _run(monkeypatch, [
        (2.0, _event("A")),
        (5.0, _event("B")),
        (8.5, _event("")),
        (9.0, _event("", "length", {"completion_tokens": 3})),
        (9.5, _done()),
    ], end=10.0)

    assert result["ttft_s"] == 2.0
    assert result["tpot_s"] == pytest.approx(3.5)
    assert result["tokens"] == 3


def test_usage_only_chunk_and_stream_close_do_not_change_tpot(monkeypatch):
    result = _run(monkeypatch, [
        (2.0, _event("A")),
        (5.0, _event("B")),
        (9.0, _event("", "length")),
        (50.0, _event(choices=[], usage={"completion_tokens": 3})),
    ], end=70.0)

    assert result["tpot_s"] == pytest.approx(3.5)
    assert result["e2e_s"] == pytest.approx(70.0)


def test_multibyte_delay_uses_last_choices_chunk(monkeypatch):
    result = _run(monkeypatch, [
        (2.0, _event("가")),
        (4.0, _event("")),
        (7.0, _event("나")),
        (9.0, _event("", "length", {"completion_tokens": 3})),
        (9.5, _done()),
    ], end=10.0)

    assert result["ttft_s"] == 2.0
    assert result["tpot_s"] == pytest.approx(3.5)
    assert result["tokens"] == 3


def test_single_text_chunk_with_later_choices_chunk_computes_tpot(monkeypatch):
    result = _run(monkeypatch, [
        (2.0, _event("AB")),
        (5.0, _event("", "length", {"completion_tokens": 3})),
        (5.5, _done()),
    ], end=6.0)

    assert result["ttft_s"] == 2.0
    assert result["tpot_s"] == pytest.approx(1.5)
    assert result["tokens"] == 3


def test_all_tokens_in_one_chunk_tpot_is_none(monkeypatch):
    result = _run(monkeypatch, [
        (2.0, _event("ABC", "length", {"completion_tokens": 3})),
    ], end=4.0)

    assert result["ttft_s"] == 2.0
    assert result["tpot_s"] is None
    assert result["tokens"] == 3
    assert result["e2e_s"] == pytest.approx(4.0)


def test_single_token_with_later_choices_chunk_tpot_is_none(monkeypatch):
    result = _run(monkeypatch, [
        (2.0, _event("A")),
        (5.0, _event("", "length", {"completion_tokens": 1})),
        (5.5, _done()),
    ], end=6.0, output_len=1)

    assert result["ttft_s"] == 2.0
    assert result["tpot_s"] is None
    assert result["tokens"] == 1


def test_error_rows_do_not_enter_quantiles():
    rows = [
        {"ok": True, "ttft_s": 1.0, "tpot_s": 0.2, "max_concurrency": 1},
        {
            "ok": False, "ttft_s": 100.0, "tpot_s": 100.0,
            "max_concurrency": 1, "error": "boom",
        },
    ]
    summary = compare.summarize_results(rows, 1.0)

    assert summary["n"] == 2
    assert summary["completed"] == 1
    assert summary["errors"] == 1
    assert summary["ttft_p50_s"] == 1.0
    assert summary["ttft_p95_s"] == 1.0
    assert summary["tpot_p50_s"] == 0.2
    assert summary["tpot_p95_s"] == 0.2
