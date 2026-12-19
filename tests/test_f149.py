"""F149: 같은 문맥 greedy 비교, 레이어별 hidden 오차 표, 새 레코드 두 개."""

import json
import shlex
import subprocess
import sys
import tomllib
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

from bench import run_ch02_maxabs as maxabs
from bench.run_ch02_maxabs import hidden_layer_error, same_context_compare

ROOT = Path(__file__).resolve().parent.parent
RECORDS_TOML = ROOT / "bench" / "records.toml"

SAME_CONTEXT_ID = "ch02-greedy-same-context-smollm2-135m-bf16-cpu"
LAYER_ERROR_ID = "ch02-layer-error-smollm2-135m-bf16-cpu"


def _records():
    with open(RECORDS_TOML, "rb") as stream:
        return {r["id"]: r for r in tomllib.load(stream)["record"]}


def _logits_fn(choice):
    """last token -> {token_id: logit} 인 choice로 가짜 로짓 함수를 만든다. 문맥도 기록한다."""
    contexts = []

    def fn(batch):
        ids = batch[0].tolist()
        contexts.append(ids)
        logits = torch.zeros(1, len(ids), 12)
        for token_id, value in choice[ids[-1]].items():
            logits[0, -1, token_id] = value
        return logits

    return fn, contexts


def test_same_context_uses_fixed_reference_context_and_reports_mismatch():
    # 기준 토큰열 [1, 2, 2]를 양쪽에 그대로 먹여야 한다. 각자 생성이면 hf가 불일치 뒤
    # 자기 토큰 7을 문맥에 넣어 문맥이 갈라지고 일치 수도 달라진다.
    ours_choice = {0: {1: 10.0}, 1: {2: 10.0}, 2: {2: 10.0}}
    hf_choice = {0: {1: 10.0}, 1: {7: 10.0}, 2: {2: 10.0}, 7: {9: 10.0}}
    ours_fn, ours_contexts = _logits_fn(ours_choice)
    hf_fn, hf_contexts = _logits_fn(hf_choice)

    result = same_context_compare(ours_fn, hf_fn, [0, 0], [1, 2, 2])

    assert result["agree"] == 2
    assert result["total"] == 3
    assert result["rate"] == pytest.approx(2 / 3)
    assert result["first_mismatch_step"] == 1
    mismatch = result["first_mismatch"]
    assert mismatch["step"] == 1
    assert mismatch["ours_token"] == 2
    assert mismatch["hf_token"] == 7
    expected_contexts = [[0, 0], [0, 0, 1], [0, 0, 1, 2]]
    assert ours_contexts == expected_contexts
    assert hf_contexts == expected_contexts


def test_same_context_marks_tie_in_top_ranked_logits():
    ours_choice = {0: {3: 5.0, 4: 5.0}}
    hf_choice = {0: {5: 6.0, 6: 5.0}}
    ours_fn, _ = _logits_fn(ours_choice)
    hf_fn, _ = _logits_fn(hf_choice)

    result = same_context_compare(ours_fn, hf_fn, [0, 0], [3])

    mismatch = result["first_mismatch"]
    assert mismatch is not None
    assert mismatch["step"] == 0
    assert mismatch["ours_token"] == 3
    assert mismatch["hf_token"] == 5
    assert mismatch["ours_top2"]["tokens"] == [3, 4]
    assert mismatch["ours_top2"]["logits"] == [5.0, 5.0]
    assert mismatch["ours_top2"]["margin"] == 0.0
    assert mismatch["ours_top2"]["tie"] is True
    assert mismatch["hf_top2"]["logits"] == [6.0, 5.0]
    assert mismatch["hf_top2"]["margin"] == 1.0
    assert mismatch["hf_top2"]["tie"] is False
    assert mismatch["tie"] is True
    assert mismatch["tie_label"] == "동점"


def test_layer_error_table_uses_ours_32_hf_31_mapping():
    hf_hidden = [torch.full((2,), float(i)) for i in range(31)]
    ours_hidden = [torch.full((2,), float(i)) for i in range(32)]
    # HF hidden_states에 대응 항목이 없는 ours[30]은 표에 반영되면 안 된다.
    ours_hidden[30] = torch.full((2,), 999.0)
    # 마지막 norm은 ours[31] ↔ hf[30]이다.
    ours_hidden[31] = torch.full((2,), 30.0)
    # mean abs는 원소별 평균이다: |3-2|=1, |5-2|=3 → max 3, mean 2.
    ours_hidden[2] = torch.tensor([3.0, 5.0])

    result = hidden_layer_error(ours_hidden, hf_hidden, 30)

    mapping = result["hidden_mapping"]
    assert mapping["ours_count"] == 32
    assert mapping["hf_count"] == 31
    assert mapping["ours_unmapped"] == [30]
    assert "ours[0..29]" in mapping["description"]
    assert "ours[30]" in mapping["description"]
    assert "ours[31]" in mapping["description"]
    rows = result["layer_error"]
    assert len(rows) == 31
    assert rows[0]["layer"] == 0 and rows[0]["ours_index"] == 0 and rows[0]["hf_index"] == 0
    assert rows[29]["layer"] == 29 and rows[29]["ours_index"] == 29 and rows[29]["hf_index"] == 29
    assert rows[30]["layer"] == "final_norm"
    assert rows[30]["ours_index"] == 31 and rows[30]["hf_index"] == 30
    assert rows[30]["max_abs"] == 0.0 and rows[30]["mean_abs"] == 0.0
    assert rows[2]["max_abs"] == 3.0
    assert rows[2]["mean_abs"] == pytest.approx(2.0)
    assert rows[0]["max_abs"] == 0.0 and rows[0]["mean_abs"] == 0.0


def test_f149_record_commands_have_options_and_threads():
    records = _records()
    assert SAME_CONTEXT_ID in records
    assert LAYER_ERROR_ID in records

    same = records[SAME_CONTEXT_ID]
    assert same["kind"] == "measured"
    same_argv = shlex.split(same["command"])
    assert same_argv[:2] == ["python", "bench/run_ch02_maxabs.py"]
    assert same_argv[same_argv.index("--dtype") + 1] == "bf16"
    assert "--same-context" in same_argv
    assert same_argv[same_argv.index("--threads") + 1] == "4"

    layer = records[LAYER_ERROR_ID]
    assert layer["kind"] == "measured"
    layer_argv = shlex.split(layer["command"])
    assert layer_argv[:2] == ["python", "bench/run_ch02_maxabs.py"]
    assert layer_argv[layer_argv.index("--dtype") + 1] == "bf16"
    assert "--layer-table" in layer_argv
    assert layer_argv[layer_argv.index("--threads") + 1] == "4"
    assert layer["columns"] == ["layer", "max_abs", "mean_abs"]


def test_script_help_lists_new_options():
    result = subprocess.run(
        [sys.executable, str(ROOT / "bench" / "run_ch02_maxabs.py"), "--help"],
        capture_output=True, text=True, cwd=ROOT, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    for option in ("--same-context", "--layer-table", "--threads"):
        assert option in result.stdout


def test_main_combines_f149_fields_with_thread_metadata(monkeypatch, capsys):
    calls = []

    def fake_pinned_threads(threads):
        calls.append(("pinned_threads", threads))
        return nullcontext()

    def fake_thread_metadata(threads):
        calls.append(("thread_metadata", threads))
        return {"requested_threads": threads, "torch_threads": threads}

    def fake_run(dtype_name, steps, **kwargs):
        calls.append(("run", dtype_name, steps, kwargs))
        return {
            "model": "smollm2-135m",
            "dtype": dtype_name,
            "steps": steps,
            "same_context": {"agree": 3},
            "hidden_mapping": {"pairs": []},
            "layer_error": [{"layer": 0}],
        }

    monkeypatch.setattr(maxabs, "pinned_threads", fake_pinned_threads, raising=False)
    monkeypatch.setattr(maxabs, "thread_metadata", fake_thread_metadata, raising=False)
    monkeypatch.setattr(maxabs, "run", fake_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_ch02_maxabs.py",
            "--dtype", "bf16",
            "--steps", "3",
            "--same-context",
            "--layer-table",
            "--threads", "2",
        ],
    )

    assert maxabs.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["same_context"] == {"agree": 3}
    assert result["hidden_mapping"] == {"pairs": []}
    assert result["layer_error"] == [{"layer": 0}]
    assert result["meta"] == {"requested_threads": 2, "torch_threads": 2}
    assert ("pinned_threads", 2) in calls
    assert calls[-1] == ("thread_metadata", 2)
    run_call = next(call for call in calls if call[0] == "run")
    assert run_call[1:3] == ("bf16", 3)
    assert run_call[3]["same_context"] is True
    assert run_call[3]["layer_table"] is True
