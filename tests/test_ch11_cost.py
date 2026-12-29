"""F212 direct draft/target cost-ratio measurement contracts."""

import importlib
import importlib.util
import json
from types import SimpleNamespace

import pytest
import torch


def _module():
    assert importlib.util.find_spec("bench.run_ch11_cost") is not None
    return importlib.import_module("bench.run_ch11_cost")


def test_cost_ratio_table_uses_context_and_verify_over_decode():
    module = _module()
    assert hasattr(module, "cost_ratio_table")

    table = module.cost_ratio_table(
        {"target_decode": [10, 20], "draft_decode": [30, 40], "verify": [100, 200]},
        gamma=3,
        context=32,
    )

    assert [column["name"] for column in table["columns"]] == [
        "context", "target", "tokens", "median_ns", "n", "ratio",
    ]
    assert table["rows"] == [
        [32, "draft_decode", 1, 35.0, 2, pytest.approx(35.0 / 15.0)],
        [32, "target_decode", 1, 15.0, 2, 1.0],
        [32, "verify", 4, 150.0, 2, 10.0],
    ]


class _Cache:
    def __init__(self):
        self.seq_len = 0
        self.device = "cpu"

    def truncate(self, keep):
        self.seq_len = keep


class _Model:
    def __init__(self, label, events):
        self.label = label
        self.events = events

    def __call__(self, ids, cache=None, start_pos=0):
        if start_pos == 0 and ids.shape[1] > 1:
            self.events.append((self.label, "prefill", ids.shape[1], start_pos))
            cache.seq_len = ids.shape[1]
            return None
        kind = "verify" if ids.shape[1] > 1 else "decode"
        self.events.append((self.label, kind, ids.shape[1], start_pos))
        cache.seq_len = start_pos + ids.shape[1]
        return None


def test_measurement_rotates_three_items_and_discards_warmup(monkeypatch):
    module = _module()
    assert hasattr(module, "measure_cost_samples")
    events = []
    target = _Model("target", events)
    draft = _Model("draft", events)
    clock = iter(range(0, 10000, 10))
    monkeypatch.setattr(module.time, "perf_counter_ns", lambda: next(clock))
    monkeypatch.setattr(module, "_sync_if_cuda", lambda _device: None)

    samples = module.measure_cost_samples(
        target, draft, _Cache(), _Cache(), [1, 2, 3], [4, 4, 4, 4],
        gamma=3, warmup=1, repeat=3, device="cpu",
    )

    measured = [event for event in events if event[1] != "prefill"]
    assert [event[:2] for event in measured] == [
        # The warmup is executed but is not a measurement sample.
        ("target", "decode"), ("draft", "decode"), ("target", "verify"),
        ("target", "decode"), ("draft", "decode"), ("target", "verify"),
        ("draft", "decode"), ("target", "verify"), ("target", "decode"),
        ("target", "verify"), ("target", "decode"), ("draft", "decode"),
    ]
    assert all(event[3] == 3 for event in measured)
    assert [event[2] for event in measured] == [
        1, 1, 4, 1, 1, 4, 1, 4, 1, 4, 1, 1,
    ]
    assert {name: len(values) for name, values in samples.items()} == {
        "target_decode": 3, "draft_decode": 3, "verify": 3,
    }


def test_measurement_rejects_empty_samples():
    module = _module()
    with pytest.raises(ValueError):
        module.cost_ratio_table(
            {"target_decode": [], "draft_decode": [1], "verify": [1]},
            gamma=1, context=32,
        )


def test_timed_decode_synchronizes_before_each_clock_read(monkeypatch):
    module = _module()
    events = []
    target_events = []
    draft_events = []
    target = _Model("target", target_events)
    draft = _Model("draft", draft_events)
    monkeypatch.setattr(module, "_sync_if_cuda", lambda _device: events.append("sync"))
    monkeypatch.setattr(
        module.time, "perf_counter_ns",
        lambda: events.append("clock") or 0,
    )

    module.measure_cost_samples(
        target, draft, _Cache(), _Cache(), [1, 2, 3], [4, 4],
        gamma=1, warmup=0, repeat=1, device="cpu",
    )

    assert events == ["sync", "clock", "sync", "clock"] * 3


def test_quick_cli_writes_both_contexts_and_sidecar_meta(monkeypatch, tmp_path, capsys):
    module = _module()
    assert hasattr(module, "main")

    class Tokenizer:
        eos_id = 0

        def encode(self, text):
            return [1, 2, 3]

    tokenizer = Tokenizer()
    model = SimpleNamespace(cfg=SimpleNamespace(vocab_size=1))
    draft = SimpleNamespace(cfg=SimpleNamespace(vocab_size=1))
    monkeypatch.setattr(
        module, "_load_pair",
        lambda *args: (model, model.cfg, tokenizer, draft),
        raising=False,
    )
    monkeypatch.setattr(
        "mie.kv.contiguous.ContiguousKVCache", lambda *args, **kwargs: object(),
    )
    calls = []

    def measure(*args, **kwargs):
        calls.append((args, kwargs))
        return {"target_decode": [10], "draft_decode": [30], "verify": [100]}

    monkeypatch.setattr(module, "measure_cost_samples", measure, raising=False)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

    rc = module.main(["--gamma", "3", "--quick", "--json", "--table-out", "cost.json"])

    assert rc == 0
    assert len(calls) == 2
    assert [len(call[0][4]) for call in calls] == [32, 256]
    assert all(len(call[0][5]) == 4 for call in calls)
    assert all(call[1]["gamma"] == 3 for call in calls)
    assert all(call[1]["warmup"] == 1 for call in calls)
    assert all(call[1]["repeat"] == 1 for call in calls)
    document = json.loads((tmp_path / "cost.json").read_text(encoding="utf-8"))
    assert document["rows"] == [
        [32, "draft_decode", 1, 30, 1, 3.0],
        [32, "target_decode", 1, 10, 1, 1.0],
        [32, "verify", 4, 100, 1, 10.0],
        [256, "draft_decode", 1, 30, 1, 3.0],
        [256, "target_decode", 1, 10, 1, 1.0],
        [256, "verify", 4, 100, 1, 10.0],
    ]
    meta = json.loads((tmp_path / "cost.json.meta.json").read_text(encoding="utf-8"))
    assert meta["prompt_tokens"] == 3
    assert meta["contexts"] == [32, 256]
    assert meta["warmup_included"] is False
    assert json.loads(capsys.readouterr().out)["rows"] == document["rows"]
