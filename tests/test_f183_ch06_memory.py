"""F183 ch06 measurement contracts that run without CUDA."""

import json
import os
import shlex
import subprocess
import sys
import tomllib
import tracemalloc
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from bench import run_ch06_memory as ch06

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def _tracing_state(initial):
    if initial:
        if not tracemalloc.is_tracing():
            tracemalloc.start()
    elif tracemalloc.is_tracing():
        tracemalloc.stop()
    try:
        yield
    finally:
        if initial:
            if not tracemalloc.is_tracing():
                tracemalloc.start()
        elif tracemalloc.is_tracing():
            tracemalloc.stop()


def _records():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        return {row["id"]: row for row in tomllib.load(stream)["record"]}


def test_f183_cpu_time_is_untraced_and_memory_is_separate(monkeypatch):
    events = []
    state = {"tracing": False}

    def fake_call():
        events.append("traced" if state["tracing"] else "untraced")
        return SimpleNamespace(nbytes=8192)

    def fake_start():
        events.append("start")
        state["tracing"] = True

    def fake_stop():
        events.append("stop")
        state["tracing"] = False

    def fake_get_traced_memory():
        events.append("get")
        return 0, 4096

    clock = iter((1_000_000, 3_000_000))
    monkeypatch.setattr(ch06, "_callable", lambda seq, impl, block: fake_call)
    monkeypatch.setattr(ch06.tracemalloc, "start", fake_start)
    monkeypatch.setattr(ch06.tracemalloc, "stop", fake_stop)
    monkeypatch.setattr(ch06.tracemalloc, "get_traced_memory", fake_get_traced_memory)
    monkeypatch.setattr(ch06.time, "perf_counter_ns", lambda: next(clock))

    measured = ch06.measure_attention(8, "naive")

    assert measured["peak_memory_bytes"] == 8192
    assert measured["time_ms"] == pytest.approx(2.0)
    assert events == ["untraced", "untraced", "start", "traced", "get", "stop"]


@pytest.mark.parametrize("initial_tracing", [False, True])
def test_f183_cpu_tracing_passes_and_restores_state(monkeypatch, initial_tracing):
    states = []

    def fake_call():
        states.append(tracemalloc.is_tracing())
        return SimpleNamespace(nbytes=8192)

    monkeypatch.setattr(ch06, "_callable", lambda seq, impl, block: fake_call)

    with _tracing_state(initial_tracing):
        ch06.measure_attention(8, "naive")
        assert states == [False, False, True]
        assert tracemalloc.is_tracing() is initial_tracing


@pytest.mark.parametrize("initial_tracing", [False, True])
@pytest.mark.parametrize("failure_call", [1, 2, 3])
def test_f183_cpu_tracing_restores_state_on_error(monkeypatch, initial_tracing, failure_call):
    states = []

    def fake_call():
        states.append(tracemalloc.is_tracing())
        if len(states) == failure_call:
            raise RuntimeError("DUMMY tracing failure")
        return SimpleNamespace(nbytes=8192)

    monkeypatch.setattr(ch06, "_callable", lambda seq, impl, block: fake_call)

    with _tracing_state(initial_tracing):
        with pytest.raises(RuntimeError, match="DUMMY tracing failure"):
            ch06.measure_attention(8, "naive")
        expected_states = [False] * failure_call
        if failure_call == 3:
            expected_states[-1] = True
        assert states == expected_states
        assert tracemalloc.is_tracing() is initial_tracing


def _install_fake_cuda(monkeypatch, events):
    import torch.nn.attention as attention
    import torch.nn.functional as functional

    class FakeTensor:
        def __init__(self, shape):
            self.shape = shape

    class FakeEvent:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            events.append("event")

        def elapsed_time(self, end):
            return 1.25

    def fake_randn(shape, device, dtype):
        events.append(("shape", shape, device, dtype))
        return FakeTensor(shape)

    def fake_attention(q, k, v):
        events.append("sdpa")
        return SimpleNamespace()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    monkeypatch.setattr(torch, "randn", fake_randn)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("synchronize"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: events.append("reset"))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 123456)
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(functional, "scaled_dot_product_attention", fake_attention)
    monkeypatch.setattr(attention, "sdpa_kernel", lambda backend: nullcontext())


def _shapes(events):
    return [event[1] for event in events if isinstance(event, tuple) and event[0] == "shape"]


def test_f183_sdpa_shape_defaults_and_peak_reset(monkeypatch):
    events = []
    _install_fake_cuda(monkeypatch, events)
    try:
        explicit = ch06.measure_sdpa(8, "math", heads=2, dim=32, warmup=2, repeat=1)
    except TypeError as error:
        pytest.fail(f"F183 SDPA shape arguments are not supported: {error}")

    assert explicit["peak_memory_bytes"] == 123456
    assert explicit["time_ms"] == pytest.approx(1.25)
    assert _shapes(events) == [(1, 2, 8, 32)] * 3
    assert events.count("sdpa") == 3
    assert events.index("reset") > events.index("sdpa")
    assert events.index("reset") < events.index("event")

    events.clear()
    default = ch06.measure_sdpa(8, "math", warmup=0, repeat=1)
    assert default["peak_memory_bytes"] == 123456
    assert _shapes(events) == [(1, 1, 8, 64)] * 3


def test_f183_sdpa_table_forwards_shape_without_changing_columns(monkeypatch):
    calls = []

    def fake_measure(seq, backend, **kwargs):
        calls.append((seq, backend, kwargs))
        return {"peak_memory_bytes": 10, "time_ms": 2.0, "warmup_calls": 4}

    monkeypatch.setattr(ch06, "measure_sdpa", fake_measure)
    monkeypatch.setattr(ch06, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(ch06, "thread_metadata", lambda threads: {})

    table = ch06.sdpa_memory_table([8], ["math"])

    assert calls == [(
        8,
        "math",
        {
            "warmup": ch06.SDPA_WARMUP, "repeat": ch06.SDPA_REPEAT,
            "heads": 1, "dim": 64, "min_warmup_s": 0.0,
        },
    )]
    assert [column["name"] for column in table["columns"]] == [
        "seq", "backend", "peak_memory_bytes", "time_ms",
    ]
    assert table["rows"] == [[8, "math", 10, 2.0]]
    assert table["meta"]["min_warmup_s"] == 0.0
    assert table["meta"]["warmup_calls"] == {"8:math": 4}


def test_f183_sdpa_cli_forwards_default_and_explicit_shape(monkeypatch, capsys):
    calls = []

    def fake_table(seqs, backends, **kwargs):
        calls.append((seqs, backends, kwargs))
        return {"columns": [{"name": "seq"}], "rows": [], "meta": {}}

    monkeypatch.setattr(ch06, "sdpa_memory_table", fake_table)
    base = ["--seq", "8", "--device", "cuda", "--sdpa-backend", "math"]
    assert ch06.main([*base, "--json"]) == 0
    try:
        assert ch06.main([*base, "--heads", "4", "--dim", "32", "--json"]) == 0
    except SystemExit as error:
        pytest.fail(f"F183 SDPA CLI shape arguments are not supported: {error}")
    capsys.readouterr()

    assert calls[0][2]["heads"] == 1
    assert calls[0][2]["dim"] == 64
    assert calls[1][2]["heads"] == 4
    assert calls[1][2]["dim"] == 32


@pytest.mark.parametrize("kwargs", [{"heads": 0}, {"dim": 0}, {"heads": True}, {"dim": 1.5}])
def test_f183_measure_sdpa_rejects_invalid_shape(kwargs):
    with pytest.raises(ValueError):
        ch06.measure_sdpa(8, "math", **kwargs)


@pytest.mark.parametrize("option", ["--heads", "--dim"])
def test_f183_sdpa_cli_rejects_nonpositive_shape(option, capsys):
    with pytest.raises(SystemExit) as exc_info:
        ch06.main(["--seq", "8", "--device", "cuda", "--sdpa-backend", "math", option, "0"])
    assert exc_info.value.code == 2
    assert "1 이상의 정수" in capsys.readouterr().err


@pytest.mark.parametrize("option,value", [("--heads", "1"), ("--dim", "64")])
def test_f183_sdpa_cli_rejects_shape_on_cpu(option, value, capsys):
    with pytest.raises(SystemExit) as exc_info:
        ch06.main(["--seq", "8", "--device", "cpu", option, value])
    assert exc_info.value.code == 2
    assert "--device cuda에서만" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--head", "--di", "--head=2", "--di=2"])
def test_f183_cpu_cli_rejects_abbreviated_shape_options(monkeypatch, option, capsys):
    monkeypatch.setattr(
        ch06,
        "attention_memory_table",
        lambda *args, **kwargs: {"columns": [], "rows": []},
    )
    argv = ["--seq", "8", "--device", "cpu"]
    if "=" in option:
        argv.append(option)
    else:
        argv.extend([option, "2"])

    with pytest.raises(SystemExit) as exc_info:
        ch06.main(argv)

    assert exc_info.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_f183_large_sram_record_conditions_and_table(tmp_path):
    record = next(
        (row for row in _records().values() if row["id"] == "ch06-hbm-traffic-model-large-sram"),
        None,
    )
    assert record is not None, "F183 large-sram computed record가 없다"
    assert record["kind"] == "computed"
    assert record["columns"] == ["impl", "seq", "dim", "sram", "hbm_accesses"]
    command = shlex.split(record["command"])
    seq = int(command[command.index("--seq") + 1])
    dim = int(command[command.index("--dim") + 1])
    sram = int(command[command.index("--sram") + 1])
    assert dim**2 < sram
    assert dim <= sram <= seq * dim

    env = dict(os.environ)
    env["EVIDENCE_TABLE_DIR"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, "-m", "mie.cli", *command[1:]],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    document = json.loads((tmp_path / "hbm_traffic_large_sram.json").read_text(encoding="utf-8"))
    assert [column["name"] for column in document["columns"]] == record["columns"]
    rows = {row[0]: row for row in document["rows"]}
    assert rows["naive"][1:4] == [seq, dim, sram]
    assert rows["tiled"][1:4] == [seq, dim, sram]
    assert rows["naive"][-1] == seq * dim + seq**2
    assert rows["tiled"][-1] == seq**2 * dim**2 / sram


def test_f183_sdpa_record_commands_use_selected_shape():
    records = _records()
    expected = (
        "python bench/run_ch06_memory.py --threads 4 --device cuda "
        "--sdpa-backend flash,math --seq 4096,8192,12288,16384 --heads 4 --dim 64 --trials 20 "
        "--table-out sdpa_attention.json"
    )
    for record_id in ("ch06-sdpa-backend-time-gpu", "ch06-sdpa-backend-mem-gpu"):
        assert records[record_id]["command"] == expected
        assert records[record_id]["columns"] == [
            "seq", "backend", "peak_memory_bytes", "time_ms",
        ]
    time_note = records["ch06-sdpa-backend-time-gpu"]["note"]
    assert "30회" in time_note and "trials 20" in time_note
    assert records["ch06-hbm-traffic-model"]["command"] == (
        "mie cost attn-io --seq 256 --dim 4 --sram 16 --table-out hbm_traffic.json"
    )


def test_f222_cpu_time_warmup_precedes_time_and_memory_samples(monkeypatch):
    with _tracing_state(False), monkeypatch.context() as m:
        events = []
        state = {"tracing": False}
        now = [0]

        def fake_call():
            events.append("traced" if state["tracing"] else "untraced")
            now[0] += 40_000_000
            return SimpleNamespace(nbytes=8192)

        def fake_start():
            events.append("start")
            state["tracing"] = True

        def fake_stop():
            events.append("stop")
            state["tracing"] = False

        def fake_clock():
            events.append("clock")
            return now[0]

        m.setattr(ch06, "_callable", lambda seq, impl, block: fake_call)
        m.setattr(ch06.tracemalloc, "start", fake_start)
        m.setattr(ch06.tracemalloc, "stop", fake_stop)
        m.setattr(
            ch06.tracemalloc, "get_traced_memory",
            lambda: (events.append("get"), (0, 4096))[1],
        )
        m.setattr(ch06.time, "perf_counter_ns", fake_clock)

        measured = ch06.measure_attention(8, "naive", min_warmup_s=0.1)

    assert measured["warmup_calls"] == 3
    assert measured["time_ms"] == pytest.approx(40.0)
    assert measured["peak_memory_bytes"] == 8192
    assert events == [
        "clock", "untraced", "clock", "untraced", "clock", "untraced", "clock",
        "clock", "untraced", "clock", "start", "traced", "get", "stop",
    ]


def test_f222_attention_table_forwards_every_combo_and_meta(monkeypatch):
    calls = []

    def fake_measure(seq, impl, block=ch06.DEFAULT_BLOCK, *, min_warmup_s=0.0):
        calls.append((seq, impl, block, min_warmup_s))
        return {
            "peak_memory_bytes": 10,
            "time_ms": 2.0,
            "warmup_calls": seq + (1 if impl == "tiled" else 0),
        }

    monkeypatch.setattr(ch06, "measure_attention", fake_measure)
    monkeypatch.setattr(ch06, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(ch06, "thread_metadata", lambda threads: {})

    table = ch06.attention_memory_table(
        [8, 16], ["naive", "tiled"], min_warmup_s=0.25
    )

    assert calls == [
        (8, "naive", ch06.DEFAULT_BLOCK, 0.25),
        (8, "tiled", ch06.DEFAULT_BLOCK, 0.25),
        (16, "naive", ch06.DEFAULT_BLOCK, 0.25),
        (16, "tiled", ch06.DEFAULT_BLOCK, 0.25),
    ]
    assert table["meta"]["min_warmup_s"] == 0.25
    assert table["meta"]["warmup_calls"] == {
        "8:naive": 8, "8:tiled": 9, "16:naive": 16, "16:tiled": 17,
    }


def test_f222_sdpa_table_forwards_every_combo_and_meta(monkeypatch):
    calls = []

    def fake_measure(seq, backend, **kwargs):
        calls.append((seq, backend, kwargs))
        return {
            "peak_memory_bytes": 10,
            "time_ms": 2.0,
            "warmup_calls": 2 if backend == "flash" else 3,
        }

    monkeypatch.setattr(ch06, "measure_sdpa", fake_measure)
    monkeypatch.setattr(ch06, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(ch06, "thread_metadata", lambda threads: {})

    table = ch06.sdpa_memory_table(
        [8, 16], ["flash", "math"], warmup=2, repeat=4, min_warmup_s=0.5
    )

    assert [(seq, backend) for seq, backend, _ in calls] == [
        (8, "flash"), (8, "math"), (16, "flash"), (16, "math"),
    ]
    assert all(kwargs["min_warmup_s"] == 0.5 for _, _, kwargs in calls)
    assert table["meta"]["min_warmup_s"] == 0.5
    assert table["meta"]["warmup_calls"] == {
        "8:flash": 2, "8:math": 3, "16:flash": 2, "16:math": 3,
    }


def test_f222_sdpa_warmup_sync_reset_and_samples_have_fixed_order(monkeypatch):
    import torch.nn.functional as functional

    events = []
    now = [0]
    _install_fake_cuda(monkeypatch, events)

    def fake_clock():
        events.append("clock")
        return now[0]

    def fake_attention(q, k, v):
        events.append("sdpa")
        now[0] += 40_000_000
        return SimpleNamespace()

    monkeypatch.setattr(ch06.time, "perf_counter_ns", fake_clock)
    monkeypatch.setattr(functional, "scaled_dot_product_attention", fake_attention)

    measured = ch06.measure_sdpa(
        8, "math", warmup=2, repeat=1, min_warmup_s=0.1
    )

    assert measured["warmup_calls"] == 3
    assert measured["time_ms"] == pytest.approx(1.25)
    assert events.count("sdpa") == 4
    assert events.count("event") == 2
    first_sync = events.index("synchronize")
    reset = events.index("reset")
    first_event = events.index("event")
    assert first_sync < reset < first_event
    assert max(
        index for index, event in enumerate(events) if event == "sdpa"
    ) > first_event
    assert events[first_event + 1] == "sdpa"
    assert events[first_event + 2] == "event"
    assert events[first_event + 3] == "synchronize"


def test_f222_direct_cli_min_warmup_default_and_explicit(monkeypatch, capsys):
    calls = []

    def fake_table(*args, **kwargs):
        calls.append(kwargs)
        return {"columns": [{"name": "seq"}], "rows": [], "meta": {}}

    monkeypatch.setattr(ch06, "attention_memory_table", fake_table)
    monkeypatch.setattr(ch06, "sdpa_memory_table", fake_table)
    cpu = ["--seq", "8", "--device", "cpu"]
    cuda = ["--seq", "8", "--device", "cuda", "--sdpa-backend", "math"]

    assert ch06.main([*cpu, "--json"]) == 0
    assert ch06.main([*cpu, "--min-warmup-seconds", "0.25", "--json"]) == 0
    assert ch06.main([*cuda, "--json"]) == 0
    assert ch06.main([*cuda, "--min-warmup-seconds", "0.25", "--json"]) == 0
    capsys.readouterr()

    assert [call["min_warmup_s"] for call in calls] == [1.0, 0.25, 1.0, 0.25]


def test_f222_mie_attn_cli_min_warmup_default_and_explicit(monkeypatch, capsys):
    from mie import cli

    calls = []

    def fake_table(*args, **kwargs):
        calls.append(kwargs)
        return {"columns": [{"name": "seq"}], "rows": [], "meta": {}}

    monkeypatch.setattr(ch06, "attention_memory_table", fake_table)

    assert cli.main(["bench", "attn-memory", "--seq", "8"]) == 0
    assert cli.main([
        "bench", "attn-memory", "--seq", "8", "--min-warmup-seconds", "0.25",
    ]) == 0
    capsys.readouterr()

    assert [call["min_warmup_s"] for call in calls] == [1.0, 0.25]


@pytest.mark.parametrize("value", ["-0.1", "nan", "inf", "-inf"])
def test_f222_direct_cli_rejects_invalid_min_warmup(value, capsys):
    with pytest.raises(SystemExit) as exc_info:
        ch06.main(["--seq", "8", f"--min-warmup-seconds={value}"])

    assert exc_info.value.code == 2
    assert "유한한 음이 아닌" in capsys.readouterr().err


def test_f222_mie_attn_cli_rejects_invalid_min_warmup(capsys):
    from mie import cli

    with pytest.raises(SystemExit) as exc_info:
        cli.main([
            "bench", "attn-memory", "--seq", "8", "--min-warmup-seconds", "nan",
        ])

    assert exc_info.value.code == 2
    assert "유한한 음이 아닌" in capsys.readouterr().err


def test_f222_ch06_records_note_minimum_warmup_and_commands_unchanged():
    records = _records()
    expected_commands = {
        "ch06-peak-mem-naive-cpu": (
            "mie bench attn-memory --threads 4 --seq 256,512,1024,2048 "
            "--impl naive --trials 5 --table-out attn_memory_naive.json"
        ),
        "ch06-peak-mem-tiled-cpu": (
            "mie bench attn-memory --threads 4 --seq 256,512,1024,2048 "
            "--impl tiled --trials 5 --table-out attn_memory_tiled.json"
        ),
        "ch06-time-naive-vs-tiled-cpu": (
            "mie bench attn-memory --threads 4 --seq 256,512,1024,2048 "
            "--impl naive,tiled --trials 5 --table-out attn_memory.json"
        ),
        "ch06-sdpa-backend-time-gpu": (
            "python bench/run_ch06_memory.py --threads 4 --device cuda "
            "--sdpa-backend flash,math --seq 4096,8192,12288,16384 --heads 4 --dim 64 "
            "--trials 20 --table-out sdpa_attention.json"
        ),
        "ch06-sdpa-backend-mem-gpu": (
            "python bench/run_ch06_memory.py --threads 4 --device cuda "
            "--sdpa-backend flash,math --seq 4096,8192,12288,16384 --heads 4 --dim 64 "
            "--trials 20 --table-out sdpa_attention.json"
        ),
    }

    for record_id, command in expected_commands.items():
        assert records[record_id]["command"] == command
        note = records[record_id]["note"]
        assert "최소 1초" in note, record_id
        assert "min_warmup_s" in note, record_id
        assert "warmup_calls" in note, record_id
