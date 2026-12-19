"""ch12 single-request stage-time table and CLI contract tests."""

from contextlib import nullcontext
import json
import math

import pytest


COLUMNS = ["combo", "prefill", "decode", "sched", "other", "total"]


def _sample(combo, prefill, decode, sched, other, total=None):
    if total is None:
        total = math.fsum((prefill, decode, sched, other))
    return {
        "combo": combo,
        "prefill": prefill,
        "decode": decode,
        "sched": sched,
        "other": other,
        "total": total,
    }


def test_stage_time_table_has_fixed_columns_and_four_stage_sum():
    from bench.run_ch12_stage_time import build_stage_time_table

    measurements = {
        "nocache": [
            _sample("nocache", 8, 4, 2, 6, 20),
            _sample("nocache", 10, 4, 2, 6, 22),
        ],
        "nocache+kv": [
            _sample("nocache+kv", 4, 2, 2, 6, 14),
            _sample("nocache+kv", 6, 2, 2, 6, 16),
        ],
    }
    table = build_stage_time_table(measurements)

    assert [column["name"] for column in table["columns"]] == COLUMNS
    assert [row[0] for row in table["rows"]] == ["nocache", "nocache+kv"]
    assert table["meta"]["batch_size"] == 1
    assert len(table["meta"]["measurements"]["nocache"]) == 2
    for row in table["rows"]:
        assert math.fsum(row[1:5]) == pytest.approx(row[5], abs=1e-12)
        assert all(value >= 0 for value in row[1:])


def test_stage_time_row_rejects_an_inconsistent_total():
    from bench.run_ch12_stage_time import stage_time_row

    with pytest.raises(ValueError):
        stage_time_row("nocache", 8, 4, 2, 6, total=21)


def test_special_generation_records_non_compute_time_as_sched(monkeypatch):
    from bench import run_ch12_stage_time
    from mie.engine import paged_serve

    class FakeClock:
        def __init__(self):
            self.value = 0.0

        def __call__(self):
            return self.value

        def advance(self, seconds):
            self.value += seconds

    clock = FakeClock()

    def prefill(*args, **kwargs):
        clock.advance(2.0)

    def decode(*args, **kwargs):
        clock.advance(3.0)

    monkeypatch.setattr(paged_serve, "_prefill_step", prefill)
    monkeypatch.setattr(paged_serve, "_decode_step", decode)

    class FakeEngine:
        def step(self, requests):
            return {}

        def step_logits(self, requests):
            return {}

        def _generate_paged_special(self, prompt_ids, output_len, emit):
            clock.advance(4.0)
            paged_serve._prefill_step()
            paged_serve._decode_step()
            clock.advance(1.0)
            return [1]

    engine = FakeEngine()
    with run_ch12_stage_time._timed_engine(engine, clock) as records:
        engine._generate_paged_special([1], 1, lambda token: None)

    assert records == {"prefill": 2.0, "decode": 3.0, "sched": 5.0}


def test_stage_time_cli_rejects_invalid_repeats_before_model_loading(monkeypatch):
    from bench import run_ch12_stage_time
    from mie import cli

    loaded = []
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", lambda *args: loaded.append(args))
    with pytest.raises(SystemExit) as exc_info:
        run_ch12_stage_time.main(["--repeats", "0"])
    assert exc_info.value.code == 2
    assert loaded == []


def test_stage_time_cli_uses_common_threads_and_dependency_injection(monkeypatch, capsys):
    from bench import run_ch12_stage_time
    from mie import cli

    row = _sample("nocache", 8, 4, 2, 6, 20)
    table = {
        "columns": [{"name": name} for name in COLUMNS],
        "rows": [[row[name] for name in COLUMNS]],
        "meta": {"batch_size": 1, "measurements": {"nocache": [row]}},
    }
    monkeypatch.setattr(run_ch12_stage_time, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(
        run_ch12_stage_time, "thread_metadata", lambda threads: {"requested_threads": threads}
    )
    monkeypatch.setattr(run_ch12_stage_time, "run_stage_time", lambda *args, **kwargs: table)

    class FakeTokenizer:
        def encode(self, text):
            return [1, 2, 3]

    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer", lambda *args: (object(), object(), FakeTokenizer())
    )

    assert run_ch12_stage_time.main(["--threads", "2", "--repeats", "1"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["rows"] == [["nocache", 8, 4, 2, 6, 20]]
    assert output["meta"]["threads"] == {"requested_threads": 2}


def test_special_path_charges_prepare_and_policy_to_sched(monkeypatch):
    from bench.run_ch12_stage_time import _measure_engine
    from mie.engine import paged_serve
    from mie.engine.scheduler import ChunkedPrefillPolicy

    class Clock:
        def __init__(self):
            self.now = 0.0

        def __call__(self):
            return self.now

        def advance(self, seconds):
            self.now += seconds

    clock = Clock()

    def prepare(*args):
        clock.advance(2.0)

    def schedule(self, jobs):
        clock.advance(3.0)
        return []

    def prefill(*args):
        clock.advance(5.0)

    def decode(*args):
        clock.advance(7.0)

    monkeypatch.setattr(paged_serve, "_prepare", prepare)
    monkeypatch.setattr(ChunkedPrefillPolicy, "schedule", schedule)
    monkeypatch.setattr(paged_serve, "_prefill_step", prefill)
    monkeypatch.setattr(paged_serve, "_decode_step", decode)

    class SpecialEngine:
        def generate(self, prompt_ids, output_len, *, on_token=None):
            paged_serve._prepare(None, None, None, None)
            ChunkedPrefillPolicy(10).schedule([])
            paged_serve._prefill_step(None, None, 1, 0.0)
            on_token(1)
            paged_serve._decode_step(None, None, 0.0)
            on_token(2)
            return [1, 2]

    row = _measure_engine(SpecialEngine(), "prefix+chunked", clock, [1, 2], 2)

    assert row == {
        "combo": "prefix+chunked",
        "prefill": 5.0,
        "decode": 7.0,
        "sched": 5.0,
        "other": 0.0,
        "total": 17.0,
    }


def test_nested_special_sched_timers_count_each_interval_once(monkeypatch):
    from bench.run_ch12_stage_time import _timed_engine
    from mie.engine import paged_serve
    from mie.engine.scheduler import ChunkedPrefillPolicy

    class Clock:
        def __init__(self):
            self.now = 0.0

        def __call__(self):
            return self.now

        def advance(self, seconds):
            self.now += seconds

    clock = Clock()

    def schedule(self, jobs):
        clock.advance(3.0)
        return []

    def prepare(*args):
        ChunkedPrefillPolicy(10).schedule([])
        clock.advance(2.0)

    monkeypatch.setattr(ChunkedPrefillPolicy, "schedule", schedule)
    monkeypatch.setattr(paged_serve, "_prepare", prepare)

    class Engine:
        def _generate_paged_special(self, prompt_ids, output_len, emit):
            paged_serve._prepare()
            return [1]

    engine = Engine()
    with _timed_engine(engine, clock) as records:
        engine._generate_paged_special([1], 1, lambda token: None)

    assert records == {"prefill": 0.0, "decode": 0.0, "sched": 5.0}
