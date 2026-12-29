"""F207 step-latency measurement order and ch08 replay equivalence."""

import json
import shlex
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mie import cli
from mie.engine.request import FINISHED, Request
from mie.engine.scheduler import ContinuousScheduler

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = [
    ("contiguous", None, 16),
    ("paged", 4, 4),
    ("paged", 8, 8),
    ("paged", 16, 16),
]


def _model():
    return SimpleNamespace(
        cfg=SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=2),
        dtype=torch.float32,
        device="cpu",
    )


def _trace_doc():
    return {
        "header": {
            "generator": "mie trace make", "version": 1, "seed": 0,
            "rate": 2.0, "n": 2, "len_dist": "fixed", "prompt_len": 2,
        },
        "requests": [
            {"id": 0, "arrival": 0.0, "output_len": 2, "prompt_ids": [1, 2]},
            {"id": 1, "arrival": 0.0, "output_len": 2, "prompt_ids": [3, 4]},
        ],
    }


def _write_trace(tmp_path):
    from bench.workload import write_trace

    trace = tmp_path / "trace.jsonl"
    write_trace(trace, _trace_doc())
    return trace


def _install_fake_model(monkeypatch):
    model = _model()
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args, **kwargs: (model, model.cfg, None),
    )


def test_step_latency_rotates_conditions_by_trial_and_records_round_order(
    monkeypatch, tmp_path,
):
    from mie.engine import offline

    _install_fake_model(monkeypatch)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    trace = _write_trace(tmp_path)
    calls = []

    def fake_replay(
        model, requests, scheduler, *, kv, block_size, kv_budget,
        summary_contract, slot_tokens=None,
    ):
        assert kv_budget == 1024
        assert summary_contract == "ch09"
        assert slot_tokens is None
        calls.append((kv, block_size))
        return {
            "step_timings": [
                {"duration_s": 1.0, "kind": "decode", "positions": {0: 1}}
                for _ in range(30)
            ],
        }

    monkeypatch.setattr(offline, "replay_offline", fake_replay)
    argv = [
        "serve", "--offline", "--trace", str(trace),
        "--kv", "contiguous", "--kv", "paged",
        "--block-size", "4", "--block-size", "8", "--block-size", "16",
        "--kv-budget", "1KiB", "--step-latency", "--warmup", "1",
        "--repeat", "1", "--trials", "5", "--table-out", "steps.json",
    ]
    assert cli.main(argv) == 0

    internal_conditions = [(kv, block_size) for kv, _display, block_size in CONDITIONS]
    expected_calls = []
    expected_round_order = []
    for trial in range(5):
        offset = trial % len(CONDITIONS)
        rotated = CONDITIONS[offset:] + CONDITIONS[:offset]
        rotated_internal = internal_conditions[offset:] + internal_conditions[:offset]
        expected_calls.extend(
            condition for condition in rotated_internal for _ in range(2)
        )
        expected_round_order.append([
            [kv, display] for kv, display, _block_size in rotated
        ])
    assert calls == expected_calls

    document = json.loads((tmp_path / "steps.json").read_text(encoding="utf-8"))
    meta = json.loads((tmp_path / "steps.json.meta.json").read_text(encoding="utf-8"))
    assert meta["round_order"] == expected_round_order
    assert [row[0] for row in document["rows"]] == [None, 4, 8, 16]
    assert [row[-1] for row in document["rows"]] == [
        "contiguous", "paged", "paged", "paged",
    ]
    assert all(row[2] == 150 and row[3] == 5 for row in document["rows"])


def test_ch08_trace_step_request_sets_match_for_all_step_latency_conditions(monkeypatch):
    from bench.workload import load_trace
    from mie.engine import offline
    from sim.kv_cache import kv_bytes_per_token

    document = load_trace(ROOT / "bench" / "traces" / "ch08.jsonl")
    budget = 256 * 2**20
    per_token = kv_bytes_per_token(layers=1, kv_heads=1, head_dim=2, dtype="fp32")
    batch_sets = {}
    summaries = {}

    for kv, _display_block_size, block_size in CONDITIONS:
        batches = []

        class FakeEngine:
            def __init__(self, model, *, kv, block_size, num_blocks, slot_tokens=None):
                self.num_blocks = num_blocks

            def step(self, requests):
                batches.append(frozenset(request.id for request in requests))
                for request in requests:
                    request.generated.append(7)
                    if len(request.generated) >= request.output_len:
                        request.status = FINISHED
                return {request.id: 7 for request in requests}

            def release(self, request_id):
                pass

        monkeypatch.setattr(offline, "_OfflineEngine", FakeEngine)
        requests = [
            Request(
                int(row["id"]), float(row["arrival"]), list(row["prompt_ids"]),
                int(row["output_len"]),
            )
            for row in document["requests"]
        ]
        scheduler = ContinuousScheduler(
            max_batch=8, kv_budget=budget, kv_bytes_per_token=per_token,
            block_size=block_size, kv=kv, admission="final",
        )
        result = offline.replay_offline(
            _model(), requests, scheduler, kv=kv, block_size=block_size,
            kv_budget=budget, summary_contract="ch09", step_cost_ns=1_000_000,
        )
        batch_sets[(kv, block_size)] = batches
        summaries[(kv, block_size)] = result["summary"]

    baseline = batch_sets[("contiguous", 16)]
    assert baseline
    assert all(batches == baseline for batches in batch_sets.values())
    assert all(summary["blocked_by_budget"] == 0 for summary in summaries.values())


class _SleepingFakeModel:
    """조건별 캐시에서 실제 sleep 시간을 크게 다르게 만드는 가짜 모델."""

    def __init__(self):
        self.cfg = SimpleNamespace(
            num_hidden_layers=1, num_key_value_heads=1, head_dim=2,
        )
        self.dtype = torch.float32
        self.device = "cpu"

    def __call__(self, ids, cache=None, start_pos=0):
        from mie.kv.contiguous import ContiguousKVCache

        del start_pos
        if isinstance(cache, ContiguousKVCache):
            delay_s = 0.050
        else:
            delay_s = {4: 0.001, 8: 0.005, 16: 0.020}[cache.block_size]
        time.sleep(delay_s)
        for layer in range(self.cfg.num_hidden_layers):
            k = torch.zeros(
                1, self.cfg.num_key_value_heads, ids.shape[1], self.cfg.head_dim,
                dtype=self.dtype,
            )
            v = torch.zeros_like(k)
            cache.append(layer, k, v)
        return torch.zeros(1, ids.shape[1], 16, dtype=self.dtype)


class _CountingSleepingModel:
    def __init__(self):
        self._model = _SleepingFakeModel()
        self.cfg = self._model.cfg
        self.dtype = self._model.dtype
        self.device = self._model.device
        self.calls = []

    def __call__(self, ids, cache=None, start_pos=0):
        self.calls.append((ids.tolist(), start_pos))
        return self._model(ids, cache=cache, start_pos=start_pos)


def _write_schedule_trace(tmp_path):
    from bench.workload import write_trace

    document = _trace_doc()
    document["header"]["n"] = 4
    document["requests"] = [
        {"id": 0, "arrival": 0.00, "output_len": 4, "prompt_ids": [1]},
        {"id": 1, "arrival": 0.05, "output_len": 4, "prompt_ids": [2]},
        {"id": 2, "arrival": 0.10, "output_len": 4, "prompt_ids": [3]},
        {"id": 3, "arrival": 0.15, "output_len": 4, "prompt_ids": [4]},
    ]
    trace = tmp_path / "schedule-trace.jsonl"
    write_trace(trace, document)
    return trace


def test_cli_step_latency_fixed_schedule_aligns_batches_and_sample_counts(
    monkeypatch, tmp_path,
):
    from mie.engine import offline

    model = _SleepingFakeModel()
    monkeypatch.setattr(
        cli, "_load_engine_and_tokenizer",
        lambda *args, **kwargs: (model, model.cfg, None),
    )
    monkeypatch.setattr(cli, "STEP_LATENCY_MIN_N", 1)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    trace = _write_schedule_trace(tmp_path)
    real_replay = offline.replay_offline
    results = {}

    def recording_replay(
        model, requests, scheduler, *, kv, block_size, kv_budget,
        summary_contract, schedule_step_ns,
    ):
        assert schedule_step_ns == 100_000_000
        result = real_replay(
            model, requests, scheduler, kv=kv, block_size=block_size,
            kv_budget=kv_budget, summary_contract=summary_contract,
            schedule_step_ns=schedule_step_ns,
        )
        key = (kv, block_size)
        results.setdefault(key, []).append(result)
        return result

    monkeypatch.setattr(offline, "replay_offline", recording_replay)
    rc = cli.main([
        "serve", "--offline", "--trace", str(trace),
        "--kv", "contiguous", "--kv", "paged",
        "--block-size", "4", "--block-size", "8", "--block-size", "16",
        "--kv-budget", "1MiB", "--step-latency", "--schedule-step-ms", "100",
        "--warmup", "0", "--repeat", "1", "--trials", "1", "--max-batch", "2",
        "--table-out", "steps.json",
    ])

    assert rc == 0
    expected_keys = {(kv, block_size) for kv, _display, block_size in CONDITIONS}
    assert set(results) == expected_keys
    assert all(len(values) == 1 for values in results.values())
    signatures = {
        key: [
            tuple(sorted(timing["positions"]))
            for timing in values[0]["step_timings"]
        ]
        for key, values in results.items()
    }
    baseline = signatures[("contiguous", 16)]
    assert baseline
    assert all(value == baseline for value in signatures.values())

    document = json.loads((tmp_path / "steps.json").read_text(encoding="utf-8"))

    display_blocks = {
        (kv, block_size): display
        for kv, display, block_size in CONDITIONS
    }

    def sample_counts(key):
        kv, block_size = key
        return [
            (row[1], row[2]) for row in document["rows"]
            if row[-1] == kv and row[0] == display_blocks[key]
        ]

    baseline_counts = sample_counts(("contiguous", 16))
    assert baseline_counts
    assert all(sample_counts(key) == baseline_counts for key in expected_keys)
    meta = json.loads((tmp_path / "steps.json.meta.json").read_text(encoding="utf-8"))
    assert meta["schedule_step_ns"] == 100_000_000

    mean_durations = {}
    for key, values in results.items():
        durations = [
            timing["duration_s"] for timing in values[0]["step_timings"]
        ]
        assert any(abs(duration - 0.1) > 0.005 for duration in durations)
        mean_durations[key] = sum(durations) / len(durations)
    assert max(mean_durations.values()) - min(mean_durations.values()) > 0.005


def test_replay_schedule_step_ns_separates_clock_from_measured_duration(monkeypatch):
    from mie.engine import offline

    class FakeEngine:
        def __init__(self, model, *, kv, block_size, num_blocks, slot_tokens=None):
            self.num_blocks = num_blocks

        def step(self, requests):
            for request in requests:
                request.generated.append(7)
                if len(request.generated) >= request.output_len:
                    request.status = FINISHED
            return {request.id: 7 for request in requests}

        def release(self, request_id):
            pass

    monkeypatch.setattr(offline, "_OfflineEngine", FakeEngine)

    def run(schedule_step_ns):
        measured_ns = iter([0, 200_000_000, 200_000_000, 500_000_000])
        monkeypatch.setattr(
            offline, "time",
            SimpleNamespace(perf_counter_ns=lambda: next(measured_ns)),
        )
        requests = [Request(0, 0.0, [1], output_len=2)]
        scheduler = ContinuousScheduler(max_batch=1)
        kwargs = {} if schedule_step_ns is None else {
            "schedule_step_ns": schedule_step_ns,
        }
        return offline.replay_offline(
            _model(), requests, scheduler, kv="contiguous", block_size=16,
            summary_contract="ch09", **kwargs,
        )

    baseline = run(None)
    scheduled = run(100_000_000)
    assert baseline["requests"][0]["finish"] == pytest.approx(0.5)
    assert scheduled["requests"][0]["finish"] == pytest.approx(0.2)
    for result in (baseline, scheduled):
        assert [timing["duration_s"] for timing in result["step_timings"]] == (
            pytest.approx([0.2, 0.3])
        )


def test_replay_rejects_step_cost_and_schedule_step_together():
    from mie.engine.offline import replay_offline

    with pytest.raises(ValueError, match="함께"):
        replay_offline(
            _model(), [Request(0, 0.0, [1], output_len=1)],
            ContinuousScheduler(max_batch=1), step_cost_ns=1, schedule_step_ns=1,
        )


def test_replay_schedule_step_ns_is_keyword_only_and_last():
    import inspect
    from mie.engine.offline import replay_offline

    parameters = list(inspect.signature(replay_offline).parameters.values())
    assert parameters[-1].name == "schedule_step_ns"
    assert parameters[-1].kind is inspect.Parameter.KEYWORD_ONLY


def test_ch09_record_pins_fixed_schedule_step():
    with (ROOT / "bench" / "records.toml").open("rb") as handle:
        records = tomllib.load(handle)["record"]
    record = next(
        row for row in records
        if row["id"] == "ch09-step-latency-vs-blocksize-smollm2-135m-cpu"
    )
    argv = shlex.split(record["command"])
    option = argv.index("--schedule-step-ms")
    assert argv[option + 1] == "100"
    assert (
        "네 조건이 같은 배치로 실행되도록 도착 시계를 단계마다 100 ms 로 고정했다"
        in record["note"]
    )


def test_cli_schedule_step_requires_step_latency(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([
            "serve", "--offline", "--trace", "unused.jsonl",
            "--schedule-step-ms", "100",
        ])

    assert exc.value.code == 2
    assert "--schedule-step-ms는 ch09 --step-latency에서만 쓸 수 있다" in (
        capsys.readouterr().err
    )


def test_step_logits_falls_back_for_each_non_fused_segment():
    from mie.engine import offline

    model = _CountingSleepingModel()
    engine = offline._OfflineEngine(
        model, kv="contiguous", block_size=16, num_blocks=None,
    )
    requests = [
        Request(0, 0.0, [1, 2], output_len=1),
        Request(1, 0.0, [3, 4], output_len=1),
    ]

    logits = engine.step_logits(requests)

    assert set(logits) == {0, 1}
    assert len(model.calls) == 2
    engine.release(0)
    engine.release(1)


def test_step_advanced_falls_back_for_each_non_fused_segment():
    from mie.engine import offline

    model = _CountingSleepingModel()
    engine = offline._OfflineEngine(
        model, kv="paged", block_size=4, num_blocks=16, token_budget=2,
    )
    requests = [
        Request(0, 0.0, [1], output_len=1),
        Request(1, 0.0, [2], output_len=1),
    ]
    for request in requests:
        engine.prepare(request)

    chosen = engine.step_advanced(requests)

    assert set(chosen) == {0, 1}
    assert len(model.calls) == 2
    assert len(engine.last_segments) == 2


def test_ch09_sweep_rejects_schedule_step_without_step_latency(
    monkeypatch, tmp_path, capsys,
):
    trace = _write_trace(tmp_path)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    args = cli.build_parser().parse_args([
        "serve", "--offline", "--trace", str(trace),
        "--kv", "contiguous", "--kv", "paged",
        "--table-out", "sweep.json", "--schedule-step-ms", "100",
    ])

    def unexpected_load(*args, **kwargs):
        raise AssertionError("모델을 로드하면 안 된다")

    monkeypatch.setattr(cli, "_load_engine_and_tokenizer", unexpected_load)
    with pytest.raises(SystemExit) as exc:
        cli._cmd_serve_ch09_sweep(args)

    assert exc.value.code == 2
    assert "--schedule-step-ms는 ch09 --step-latency에서만 쓸 수 있다" in (
        capsys.readouterr().err
    )
