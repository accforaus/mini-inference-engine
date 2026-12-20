"""GPU-less contracts for the ch12 external-engine comparison."""

import json
import subprocess

import pytest


_PINNED_SGLANG_IMAGE = (
    "lmsysorg/sglang:v0.5.21@sha256:"
    "b1259f3ea3275f66237c498ea388919729018bc9f01c3d638391e06e2cf3f469"
)
_PINNED_SGLANG_DIGEST = "sha256:b1259f3ea3275f66237c498ea388919729018bc9f01c3d638391e06e2cf3f469"


def test_sglang_dry_run_preserves_comparison_contract(capsys):
    from bench import run_ch12_vs_engine
    from bench import run_ch12_vs_vllm

    rc = run_ch12_vs_engine.main([
        "--dry-run", "--engine", "sglang", "--gpu", "2",
        "--model", "Qwen/Qwen3-8B", "--trace", "bench/traces/ch12-chat.jsonl",
    ])

    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["engine"] == "sglang"
    assert plan["engine_version"] == "0.5.21"
    assert plan["engine_image"] == _PINNED_SGLANG_IMAGE
    assert plan["engine_image_digest"] == _PINNED_SGLANG_DIGEST
    assert plan["trace"] == "bench/traces/ch12-chat.jsonl"
    assert plan["docker_gpu_args"] == ["--gpus", "device=2"]
    command = plan["external_command"]
    assert command[command.index("--model-path") + 1] == "Qwen/Qwen3-8B"
    assert command[command.index("--revision") + 1] == plan["model_revision"]
    assert not any(flag.startswith("--speculative-") for flag in command)
    assert run_ch12_vs_engine.COMPARISON_COLUMNS == run_ch12_vs_vllm.COMPARISON_COLUMNS
    assert run_ch12_vs_engine.replay is run_ch12_vs_vllm.replay


def test_comparison_table_has_mie_and_selected_engine_rows():
    from bench import run_ch12_vs_engine

    summary = {
        "n": 1, "completed": 1, "errors": 0, "throughput_req_s": 2.0,
        "ttft_p50_s": 0.1, "ttft_p95_s": 0.1,
        "tpot_p50_s": 0.01, "tpot_p95_s": 0.01, "max_concurrency": 1,
    }
    table = run_ch12_vs_engine.build_comparison_table(
        {"mie": summary, "sglang": summary}, "sglang", {"gpu_index": 2},
    )

    assert [row[0] for row in table["rows"]] == ["mie", "sglang"]
    assert [column["name"] for column in table["columns"]] == run_ch12_vs_engine.COMPARISON_COLUMNS
    assert table["meta"] == {"gpu_index": 2}


def test_unpinned_sglang_image_is_rejected(capsys):
    from bench import run_ch12_vs_engine

    with pytest.raises(SystemExit) as exc_info:
        run_ch12_vs_engine.main([
            "--dry-run", "--engine", "sglang", "--gpu", "2",
            "--engine-image", "lmsysorg/sglang:nightly",
        ])

    assert exc_info.value.code == 2
    assert "digest" in capsys.readouterr().err


def test_gpu_guard_rejects_a_compute_process(monkeypatch):
    from bench import run_ch12_vs_engine

    def fake_run(command, **kwargs):
        if "--query-gpu=memory.used" in command:
            return subprocess.CompletedProcess(command, 0, stdout="0 MiB\n", stderr="")
        if "--query-compute-apps=pid,used_memory" in command:
            return subprocess.CompletedProcess(command, 0, stdout="123, 128 MiB\n", stderr="")
        raise AssertionError(command)

    monkeypatch.setattr(run_ch12_vs_engine.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="compute"):
        run_ch12_vs_engine._assert_gpu_empty(2)


def test_gpu_less_execution_returns_a_clean_failure(monkeypatch, capsys, tmp_path):
    from bench import run_ch12_vs_engine

    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setenv("F170_HF_CACHE_HOST", str(tmp_path))

    def unavailable(_gpu):
        raise RuntimeError("GPU 2 is unavailable")

    monkeypatch.setattr(run_ch12_vs_engine, "_assert_gpu_empty", unavailable)
    rc = run_ch12_vs_engine.main(["--engine", "sglang", "--gpu", "2"])

    assert rc == 1
    assert "GPU 2 is unavailable" in capsys.readouterr().err


def test_external_container_forbids_downloads_and_uses_read_only_cache(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from bench import run_ch12_vs_engine as module

    args = SimpleNamespace(engine="sglang", gpu=2)
    plan = {"engine_image": "pinned-image"}
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="123\n", stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module, "_assert_gpu_empty", lambda _gpu: None)
    monkeypatch.setattr(module, "_wait_for_container_port", lambda *args: None)
    monkeypatch.setenv("F170_HF_CACHE_HOST", "/cache")

    module._start_external(args, plan, ["serve"], 8001, tmp_path, [], {})

    docker_run = next(command for command in commands if command[:2] == ["docker", "run"])
    assert "HF_HUB_OFFLINE=1" in docker_run
    assert "TRANSFORMERS_OFFLINE=1" in docker_run
    assert "/cache:/hf:ro" in docker_run
