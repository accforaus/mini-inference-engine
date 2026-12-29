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
    assert command[command.index("--max-running-requests") + 1] == "8"
    assert command[command.index("--max-prefill-tokens") + 1] == "128"
    assert "--chunked-prefill-size" in command
    assert command[command.index("--chunked-prefill-size") + 1] == "128"
    assert not any(flag.startswith("--speculative-") for flag in command)
    assert run_ch12_vs_engine.COMPARISON_COLUMNS == run_ch12_vs_vllm.COMPARISON_COLUMNS
    assert run_ch12_vs_engine.replay is run_ch12_vs_vllm.replay
    assert run_ch12_vs_engine._parser().parse_args([
        "--engine", "sglang", "--gpu", "2",
    ]).trials == 5
    assert run_ch12_vs_vllm._parser().parse_args([
        "--gpu", "2",
    ]).trials == 5


def test_sglang_default_row_omits_options_and_configured_rows_set_budget():
    from bench import run_ch12_vs_engine

    parser = run_ch12_vs_engine._parser()
    args = parser.parse_args([
        "--engine", "sglang", "--gpu", "2",
        "--model", "Qwen/Qwen3-8B", "--trace", "bench/traces/ch12-chat.jsonl",
        "--token-budget", "64", "--max-num-batched-tokens", "96",
    ])
    _mie, external = run_ch12_vs_engine._server_commands(
        args, "revision", 8000, 8001, batch=None, token_budget=None,
    )
    assert "--max-running-requests" not in external
    assert "--max-prefill-tokens" not in external
    assert "--chunked-prefill-size" not in external

    for batch in (1, 8):
        _mie, configured = run_ch12_vs_engine._server_commands(
            args, "revision", 8000, 8001, batch=batch,
            token_budget=args.max_num_batched_tokens,
        )
        assert configured[configured.index("--max-running-requests") + 1] == str(batch)
        assert configured[configured.index("--max-prefill-tokens") + 1] == "96"
        assert "--chunked-prefill-size" in configured
        assert configured[configured.index("--chunked-prefill-size") + 1] == "96"


def test_comparison_table_default_and_explicit_rows_use_decision4_contract():
    from bench import run_ch12_vs_engine

    summary = {
        "n": 1, "completed": 1, "errors": 0, "throughput_req_s": 2.0,
        "ttft_p50_s": 0.1, "ttft_p95_s": 0.1,
        "tpot_p50_s": 0.01, "tpot_p95_s": 0.01,
        "generated_tokens": 2, "client_max_inflight": 1,
    }
    configurations = run_ch12_vs_engine.comparison_rows("sglang")
    summaries = {row["key"]: summary for row in configurations}
    expected_labels = [
        "lab(배치 8)", "서빙 엔진(배치 1)",
        "서빙 엔진(배치 8)", "서빙 엔진(기본값)",
    ]
    expected_configuration = [(8, 128), (1, 128), (8, 128), ("기본값", "기본값")]

    tables = [
        run_ch12_vs_engine.build_comparison_table(
            summaries, "sglang", {"gpu_index": 2},
        ),
        run_ch12_vs_engine.build_comparison_table(
            summaries, "sglang", {"gpu_index": 2}, rows=configurations,
        ),
    ]
    for table in tables:
        names = [column["name"] for column in table["columns"]]
        assert names == run_ch12_vs_engine.COMPARISON_COLUMNS
        assert "budget_scope" in names
        assert len(table["rows"]) == 4
        assert [row[0] for row in table["rows"]] == expected_labels
        assert [
            (row[names.index("batch_limit")], row[names.index("token_budget")])
            for row in table["rows"]
        ] == expected_configuration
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
