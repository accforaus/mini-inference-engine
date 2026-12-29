"""ch10 직접 측정 스크립트의 공통 스레드 고정과 메타 데이터 계약."""

import json
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

import bench.run_ch10_chunked as chunked
import bench.run_ch10_prefix as prefix
import mie.engine.paged_serve as paged

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script", ["run_ch10_prefix.py", "run_ch10_chunked.py"])
def test_direct_script_help_lists_threads(script):
    result = subprocess.run(
        [sys.executable, str(ROOT / "bench" / script), "--help"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "--threads" in result.stdout


def _thread_fakes(monkeypatch, runner):
    calls = []

    def fake_pinned_threads(threads):
        calls.append(("pinned_threads", threads))
        return nullcontext()

    def fake_thread_metadata(threads):
        calls.append(("thread_metadata", threads))
        return {"requested_threads": threads, "torch_threads": threads}

    monkeypatch.setattr(runner, "pinned_threads", fake_pinned_threads, raising=False)
    monkeypatch.setattr(runner, "thread_metadata", fake_thread_metadata, raising=False)
    return calls


def _prefix_args():
    return SimpleNamespace(
        model="unused", dtype="fp32", device="cpu", threads=2, table_out=None,
    )


def _prefix_result():
    return SimpleNamespace(hit_blocks=1, prompt_len=16, ttft_s=0.1, prefill_s=0.1)


@pytest.mark.parametrize("function_name", ["_hit_rate", "_ttft_sweep"])
def test_prefix_measurements_use_common_thread_handling(
        function_name, monkeypatch, capsys):
    calls = _thread_fakes(monkeypatch, prefix)
    monkeypatch.setattr(prefix, "_load_model", lambda args: (object(), object(), "fp32"))
    monkeypatch.setattr(prefix, "_prefix_trace", lambda: object())
    monkeypatch.setattr(paged, "serve_offline", lambda *args, **kwargs: [_prefix_result()])
    monkeypatch.setattr("bench.workload.make_trace", lambda **kwargs: object())

    assert getattr(prefix, function_name)(_prefix_args()) == 0

    printed = json.loads(capsys.readouterr().out)
    assert calls == [("pinned_threads", 2), ("thread_metadata", 2)]
    assert printed["meta"] == {"requested_threads": 2, "torch_threads": 2}


def _chunked_args():
    return SimpleNamespace(
        model="unused", dtype="fp32", device="cpu", threads=2, table_out=None,
        budgets="1", token_budget=256,
    )


def _chunked_results():
    return [
        SimpleNamespace(
            long=True, ttft_s=0.1, itl_s=[], prefill_tokens_between=[],
        ),
        SimpleNamespace(
            long=False, ttft_s=0.2, itl_s=[0.01], prefill_tokens_between=[1],
        ),
    ]


@pytest.mark.parametrize(
    "function_name", ["_itl_budget_sweep", "_ttft_long_compare", "_compare"]
)
def test_chunked_measurements_use_common_thread_handling(
        function_name, monkeypatch):
    calls = _thread_fakes(monkeypatch, chunked)
    monkeypatch.setattr(chunked, "_load_model", lambda args: (object(), object(), "fp32"))
    monkeypatch.setattr(chunked, "_long_trace", lambda *args, **kwargs: object())
    monkeypatch.setattr(paged, "serve_offline", lambda *args, **kwargs: _chunked_results())

    table = getattr(chunked, function_name)(_chunked_args())

    assert calls == [("pinned_threads", 2), ("thread_metadata", 2)]
    assert table["meta"] == {"requested_threads": 2, "torch_threads": 2}
