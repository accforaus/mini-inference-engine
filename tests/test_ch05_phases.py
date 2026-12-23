"""ch05 phase sweep의 입력과 표본 요약을 모델 다운로드 없이 시험한다."""

from bench.run_ch05_phases import (
    parse_positive_int_list,
    prompt_ids_for_length,
    summarize_phase_samples,
)
from mie.prompts import FIXED_PROMPT

import pytest


class _Tokenizer:
    def encode(self, text):
        assert text == FIXED_PROMPT
        return [3, 17, 42]


def _sample(ttft_ms, tpot_ms, *, batch=1, output_len=4):
    e2e_ms = ttft_ms + (output_len - 1) * tpot_ms
    return {
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "itl_ms": tpot_ms,
        "e2e_ms": e2e_ms,
        "tokens_per_second": batch * output_len / (e2e_ms / 1000),
    }


def test_parse_positive_int_list_rejects_empty_and_nonpositive_values():
    assert parse_positive_int_list("32, 128", option="--prompt-lens") == [32, 128]
    for text in ("", "32,", "32,-1", "0", "abc"):
        with pytest.raises(ValueError):
            parse_positive_int_list(text, option="--prompt-lens")


def test_prompt_ids_for_length_repeats_the_fixed_prompt_ids():
    assert prompt_ids_for_length(_Tokenizer(), 5) == [3, 17, 42, 3, 17]
    assert prompt_ids_for_length(_Tokenizer(), 1) == [3]
    with pytest.raises(ValueError):
        prompt_ids_for_length(_Tokenizer(), 0)


def test_summarize_phase_samples_selects_median_e2e_whole_repeat():
    samples = [_sample(100, 1), _sample(10, 4), _sample(30, 8)]

    summary = summarize_phase_samples(samples)

    assert summary["n"] == 3
    assert summary["ttft_ms"] == 30
    assert summary["tpot_ms"] == 8
    assert summary["itl_ms"] == 8
    assert summary["e2e_ms"] == 54
    assert summary["tokens_per_second"] == pytest.approx(4 / (54 / 1000))
    assert summary["e2e_ms"] == summary["ttft_ms"] + 3 * summary["tpot_ms"]
    with pytest.raises(ValueError):
        summarize_phase_samples([])


def test_summarize_phase_samples_even_count_uses_lower_middle_e2e():
    samples = [_sample(7, 1), _sample(14, 2), _sample(21, 3), _sample(28, 4)]

    summary = summarize_phase_samples(samples)

    assert summary["n"] == 4
    assert summary["ttft_ms"] == 14
    assert summary["tpot_ms"] == 2
    assert summary["itl_ms"] == 2
    assert summary["e2e_ms"] == 20
    assert summary["tokens_per_second"] == pytest.approx(200)


def test_summarize_phase_samples_tie_uses_earliest_repeat():
    samples = [_sample(1, 3), _sample(4, 2), _sample(5, 5)]

    summary = summarize_phase_samples(samples)

    assert summary["n"] == 3
    assert summary["ttft_ms"] == 1
    assert summary["tpot_ms"] == 3
    assert summary["itl_ms"] == 3
    assert summary["e2e_ms"] == 10
    assert summary["tokens_per_second"] == pytest.approx(400)


def test_run_phases_emits_table_rows_as_lists(monkeypatch):
    from bench import run_ch05_phases as phases

    summary = {
        "n": 1,
        "ttft_ms": 10.0,
        "tpot_ms": 4.0,
        "itl_ms": 4.0,
        "e2e_ms": 22.0,
        "tokens_per_second": 100.0,
    }
    monkeypatch.setattr(phases, "_measure_phase", lambda *args, **kwargs: summary)
    table = phases.run_phases(
        "unused",
        prompt_lens=[2],
        batches=[1],
        repeat=1,
        warmup=0,
        threads=2,
        engine=(object(), object(), _Tokenizer()),
    )
    assert table["rows"] == [[2, 1, 1, 10.0, 4.0, 4.0, 22.0, 100.0]]
    assert table["meta"]["requested_threads"] == 2
    assert table["meta"]["torch_threads"] == 2
