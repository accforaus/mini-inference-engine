"""F189 fix1: clock reads synchronize only at CUDA measurement boundaries."""

from types import SimpleNamespace

import torch

from mie.spec import spec_engine


class _EventClock:
    def __init__(self, events):
        self.events = events
        self.now = 0.0

    def __call__(self):
        self.events.append("clock")
        return self.now

    def advance(self, seconds):
        self.now += seconds


def _sync_recorder(events):
    def sync():
        events.append("sync")
    return sync


def test_cuda_stage_finish_reads_clock_after_sync_and_cpu_adds_no_sync():
    from bench import run_ch12_stage_time as runner

    cuda_events = []
    cuda_clock = _EventClock(cuda_events)

    class Engine:
        def step_logits(self, requests):
            cuda_clock.advance(1.0)
            return {}

        def step(self, requests):
            return self.step_logits(requests)

    cuda_engine = Engine()
    with runner._timed_engine(
        cuda_engine, cuda_clock, device="cuda",
        sync=_sync_recorder(cuda_events),
    ):
        cuda_engine.step([SimpleNamespace(generated=[1])])
    assert cuda_events == ["clock", "clock", "sync", "clock", "sync", "clock"]

    cpu_events = []
    cpu_clock = _EventClock(cpu_events)

    def forbidden_sync():
        cpu_events.append("sync")

    class CpuEngine:
        def step_logits(self, requests):
            cpu_clock.advance(1.0)
            return {}

        def step(self, requests):
            return self.step_logits(requests)

    cpu_engine = CpuEngine()
    with runner._timed_engine(
        cpu_engine, cpu_clock, device="cpu", sync=forbidden_sync
    ):
        cpu_engine.step([])
    assert cpu_events == ["clock", "clock", "clock", "clock"]
    assert "sync" not in cpu_events


def test_paged_chunked_prefill_finish_reads_clock_after_sync(monkeypatch):
    from bench import run_ch12_stage_time as runner
    from mie.engine import paged_serve

    events = []
    clock = _EventClock(events)

    def prefill(*args, **kwargs):
        clock.advance(2.0)

    monkeypatch.setattr(paged_serve, "_prefill_step", prefill)

    with runner._timed_engine(
        object(), clock, device="cuda", sync=_sync_recorder(events)
    ):
        paged_serve._prefill_step(None, None, 1, 0.0)

    assert events == ["clock", "sync", "clock"]


def test_stage_measurement_infers_cuda_from_engine_model_device():
    from bench import run_ch12_stage_time as runner

    events = []
    clock = _EventClock(events)

    class Model:
        device = "cuda"

    class Engine:
        def __init__(self, model, config):
            self.model = model

        def step_logits(self, requests):
            clock.advance(1.0)
            return {}

        def step(self, requests):
            return self.step_logits(requests)

        def generate(self, prompt_ids, output_len, *, on_token=None):
            self.step([])
            if on_token is not None:
                on_token(1)
            return [1]

    row = runner._measure_engine(
        Engine(Model(), object()), "nocache", clock, [1], 1,
        sync=_sync_recorder(events),
    )
    assert row["total"] == 1.0
    assert "sync" in events


class _FakeCache:
    def __init__(self):
        self.seq_len = 0
        self.device = "cpu"

    def truncate(self, keep):
        self.seq_len = keep


class _FakeModel:
    def __init__(self, token):
        self.token = token

    def __call__(self, ids, cache=None, start_pos=0):
        cache.seq_len = start_pos + ids.shape[1]
        logits = torch.full((1, ids.shape[1], 4), -100.0)
        logits[0, :, self.token] = 100.0
        return logits


def test_spec_temp_all_accepted_terminal_bonus_syncs_before_final_clock(monkeypatch):
    events = []
    monkeypatch.setattr(
        spec_engine, "_sync_if_cuda",
        lambda device: events.append("sync"), raising=False,
    )
    monkeypatch.setattr(
        spec_engine.time, "perf_counter_ns",
        lambda: _record_clock(events),
    )
    model = _FakeModel(token=2)
    result = spec_engine.spec_generate(
        model, _FakeCache(), model, _FakeCache(), [0, 1],
        gamma=4, temperature=1.0, seed=0, max_new_tokens=5,
        device="cpu",
    )
    assert result.new_ids == [2, 2, 2, 2, 2]
    assert result.accepted == result.proposed == 4
    assert result.rounds == 1
    assert events[-2:] == ["sync", "clock"]


def _record_clock(events):
    events.append("clock")
    return 0
