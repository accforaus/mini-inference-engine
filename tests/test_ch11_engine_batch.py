"""GPU-less contracts for external-engine ch11 batch benchmarks."""

import io
import json
import subprocess

import pytest


_PINNED_VLLM_IMAGE = (
    "vllm/vllm-openai:v0.34.0@sha256:"
    "20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"
)
_PINNED_VLLM_DIGEST = "sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"
_PINNED_SGLANG_IMAGE = (
    "lmsysorg/sglang:v0.5.21@sha256:"
    "b1259f3ea3275f66237c498ea388919729018bc9f01c3d638391e06e2cf3f469"
)
_PINNED_SGLANG_DIGEST = "sha256:b1259f3ea3275f66237c498ea388919729018bc9f01c3d638391e06e2cf3f469"


def test_batch_contract_contains_every_required_batch():
    from bench import run_ch11_engine_batch

    assert run_ch11_engine_batch.BATCHES == (1, 2, 4, 8, 16)


def test_dry_run_plan_records_prompts_for_each_batch(capsys):
    from bench import run_ch11_engine_batch as module

    assert module.main(["--dry-run", "--engine", "vllm", "--gpu", "2"]) == 0
    plan = json.loads(capsys.readouterr().out)

    assert set(plan["prompts"]) == {str(batch) for batch in module.BATCHES}
    expected_lengths = {1: 16, 2: 16, 4: 16, 8: 32, 16: 64}
    for batch in module.BATCHES:
        prompts = plan["prompts"][str(batch)]
        assert prompts == list(module._prompts_for_batch(batch))
        assert len(prompts) == expected_lengths[batch]
        assert len(prompts) == plan["request_counts"][str(batch)]


def test_vllm_dry_run_separates_spec_and_base_and_pins_draft(capsys):
    from bench import run_ch11_engine_batch

    rc = run_ch11_engine_batch.main(["--dry-run", "--engine", "vllm", "--gpu", "2"])

    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["batches"] == [1, 2, 4, 8, 16]
    assert plan["output_len"] == 128
    assert plan["engine_version"] == "0.34.0"
    assert plan["engine_image"] == _PINNED_VLLM_IMAGE
    assert plan["engine_image_digest"] == _PINNED_VLLM_DIGEST
    spec = plan["engine_commands"]["spec"]
    base = plan["engine_commands"]["base"]
    assert "--speculative-config" not in base
    config = json.loads(spec[spec.index("--speculative-config") + 1])
    assert config["method"] == "draft_model"
    assert config["model"] == "Qwen/Qwen3-0.6B"
    assert config["num_speculative_tokens"] == 4
    assert config["revision"] == plan["draft_model_revision"]
    assert spec[spec.index("--revision") + 1] == plan["model_revision"]
    for command in (spec, base):
        assert "--disable-prefix-caching" in command
        assert "--enable-prefix-caching" not in command
    assert plan["prefix_cache_sources"]["vllm"].startswith("https://docs.vllm.ai/")


def test_vllm_spec_decode_metrics_flag_is_only_on_speculative_command(capsys):
    from bench import run_ch11_engine_batch

    rc = run_ch11_engine_batch.main(["--dry-run", "--engine", "vllm", "--gpu", "2"])

    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    flag = "--per-request-spec-decode-metrics"
    spec = plan["engine_commands"]["spec"]
    base = plan["engine_commands"]["base"]
    assert flag in spec
    assert spec[spec.index(flag) + 1] == "summary"
    assert flag not in base


def test_vllm_default_budget_leaves_room_for_speculative_slots(capsys):
    from bench import run_ch11_engine_batch

    rc = run_ch11_engine_batch.main(["--dry-run", "--engine", "vllm", "--gpu", "2"])

    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    budgets = []
    for mode in ("spec", "base"):
        command = plan["engine_commands"][mode]
        budgets.append(command[command.index("--max-num-batched-tokens") + 1])
    assert budgets == ["8192", "8192"]


def test_sglang_dry_run_uses_standalone_draft_and_gamma_mapping(capsys):
    from bench import run_ch11_engine_batch

    rc = run_ch11_engine_batch.main(["--dry-run", "--engine", "sglang", "--gpu", "2"])

    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["engine_version"] == "0.5.21"
    assert plan["engine_image"] == _PINNED_SGLANG_IMAGE
    assert plan["engine_image_digest"] == _PINNED_SGLANG_DIGEST
    spec = plan["engine_commands"]["spec"]
    base = plan["engine_commands"]["base"]
    assert not any(flag.startswith("--speculative-") for flag in base)
    expected = {
        "--speculative-algorithm": "STANDALONE",
        "--speculative-draft-model-path": "/hf/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca",
        "--speculative-draft-model-revision": plan["draft_model_revision"],
        "--speculative-num-steps": "4",
        "--speculative-eagle-topk": "1",
        "--speculative-num-draft-tokens": "5",
    }
    for flag, value in expected.items():
        assert spec[spec.index(flag) + 1] == value
    assert spec[spec.index("--revision") + 1] == plan["model_revision"]
    for command in (spec, base):
        assert "--disable-radix-cache" in command
    assert plan["prefix_cache_sources"]["sglang"].startswith("https://docs.sglang.io/")


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_unpinned_engine_image_is_rejected_before_execution(engine, capsys):
    from bench import run_ch11_engine_batch

    with pytest.raises(SystemExit) as exc_info:
        run_ch11_engine_batch.main([
            "--dry-run", "--engine", engine, "--gpu", "2",
            "--engine-image", f"example/{engine}:nightly",
        ])

    assert exc_info.value.code == 2
    assert "digest" in capsys.readouterr().err


def test_speedup_is_spec_over_base_and_null_acceptance_has_a_reason():
    from bench import run_ch11_engine_batch

    samples = {
        batch: {"spec_tps": 8.0, "base_tps": 4.0, "acceptance": None}
        for batch in run_ch11_engine_batch.BATCHES
    }
    table = run_ch11_engine_batch.build_table(
        "vllm", 4, samples, {"gpu_index": 2},
    )

    assert [column["name"] for column in table["columns"]] == [
        "engine", "batch", "gamma", "tps_spec", "tps_base", "speedup", "acceptance",
    ]
    assert table["rows"][0] == ["vllm", 1, 4, 8.0, 4.0, 2.0, None]
    assert table["meta"]["acceptance_reasons"]
    assert table["meta"]["acceptance_reasons"][0]["batch"] == 1
    assert table["meta"]["acceptance_reasons"][0]["reason"] == (
        "speculative acceptance metrics were not present in the engine response"
    )


def test_acceptance_metrics_are_read_from_both_engine_response_shapes():
    from bench import run_ch11_engine_batch

    vllm_payload = {
        "metrics": {"speculative_decoding": {"draft_acceptance_rate": 0.5}}
    }
    sglang_payload = {
        "choices": [{"sglext": {"spec_tokens_details": {"spec_accept_rate": 0.25}}}]
    }
    assert run_ch11_engine_batch._acceptance_from_payload(vllm_payload) == 0.5
    assert run_ch11_engine_batch._acceptance_from_payload(sglang_payload) == 0.25


def test_request_completion_reads_final_usage_speculative_metrics(monkeypatch):
    from bench import run_ch11_engine_batch as module

    response_body = b"".join(
        b"data: " + json.dumps(payload).encode("utf-8") + b"\n\n"
        for payload in (
            {"choices": [{"text": "draft"}]},
            {
                "usage": {"completion_tokens": 3},
                "metrics": {
                    "speculative_decoding": {"draft_acceptance_rate": 0.625},
                },
            },
        )
    ) + b"data: " + module._DONE.encode("utf-8") + b"\n\n"
    monkeypatch.setattr(
        module.urllib.request, "urlopen",
        lambda *args, **kwargs: io.BytesIO(response_body),
    )

    result = module._request_completion(
        "http://127.0.0.1:8000", "prompt", "model", "vllm", 32, True, 300,
    )

    assert result == {"tokens": 3, "acceptance": 0.625}


def test_request_completion_enables_ignore_eos_and_requests_128_tokens(monkeypatch):
    from bench import run_ch11_engine_batch as module

    captured = {}
    response_body = (
        b"data: " + json.dumps({"usage": {"completion_tokens": 128}}).encode("utf-8")
        + b"\n\ndata: " + module._DONE.encode("utf-8") + b"\n\n"
    )

    def fake_urlopen(request, **_kwargs):
        captured["body"] = json.loads(request.data)
        return io.BytesIO(response_body)

    monkeypatch.setattr(module.urllib.request, "urlopen", fake_urlopen)
    result = module._request_completion(
        "http://127.0.0.1:8000", "prompt", "model", "sglang", 128, False, 300,
    )

    assert result["tokens"] == 128
    assert captured["body"]["max_tokens"] == 128
    assert captured["body"]["ignore_eos"] is True


def test_gpu_guard_rejects_a_compute_process(monkeypatch):
    from bench import run_ch11_engine_batch

    def fake_run(command, **kwargs):
        if "--query-gpu=memory.used" in command:
            return subprocess.CompletedProcess(command, 0, stdout="0 MiB\n", stderr="")
        if "--query-compute-apps=pid,used_memory" in command:
            return subprocess.CompletedProcess(command, 0, stdout="123, 128 MiB\n", stderr="")
        raise AssertionError(command)

    monkeypatch.setattr(run_ch11_engine_batch.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="compute"):
        run_ch11_engine_batch._assert_gpu_empty(2)


def test_gpu_less_execution_returns_a_clean_failure(monkeypatch, capsys, tmp_path):
    from bench import run_ch11_engine_batch

    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setenv("F170_HF_CACHE_HOST", str(tmp_path))

    def unavailable(_gpu):
        raise RuntimeError("GPU 2 is unavailable")

    monkeypatch.setattr(run_ch11_engine_batch, "_assert_gpu_empty", unavailable)
    rc = run_ch11_engine_batch.main(["--engine", "vllm", "--gpu", "2"])

    assert rc == 1
    assert "GPU 2 is unavailable" in capsys.readouterr().err


def test_measure_mode_does_not_require_empty_gpu_while_engine_is_running(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from bench import run_ch11_engine_batch as module

    args = SimpleNamespace(
        gpu=2, model="Qwen/Qwen3-8B", engine="vllm", output_len=128, request_timeout=300,
    )
    active = []
    checks = []
    monkeypatch.setattr(module, "_free_port", lambda: 8000)

    def start(*_args):
        active.append("engine")
        return "engine"

    monkeypatch.setattr(module, "_start_container", start)
    monkeypatch.setattr(module, "_request_completion", lambda *args: {})
    monkeypatch.setattr(module, "_run_batch", lambda *args: {"tps": 1.0})
    monkeypatch.setattr(module, "_stop_container", lambda _name: None)
    monkeypatch.setattr(module, "_assert_gpu_empty", lambda gpu: checks.append(gpu))

    samples = module._measure_mode(args, {}, True, tmp_path, active, {})

    assert len(samples) == len(module.BATCHES)
    assert checks == []


def test_engine_container_forbids_downloads_and_uses_read_only_cache(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from bench import run_ch11_engine_batch as module

    args = SimpleNamespace(engine="vllm", gpu=2)
    plan = {
        "model_revision": "target-revision",
        "draft_model_revision": "draft-revision",
        "engine_image": "pinned-image",
    }
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="123\n", stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module, "_assert_gpu_empty", lambda _gpu: None)
    monkeypatch.setattr(module, "_engine_args", lambda *args: ["serve"])
    monkeypatch.setattr(module, "_wait_for_port", lambda *args: None)
    monkeypatch.setenv("F170_HF_CACHE_HOST", "/cache")

    module._start_container(args, plan, True, 8000, tmp_path, [], {})

    docker_run = next(command for command in commands if command[:2] == ["docker", "run"])
    assert "HF_HUB_OFFLINE=1" in docker_run
    assert "TRANSFORMERS_OFFLINE=1" in docker_run
    assert "/cache:/hf:ro" in docker_run


def test_build_table_aggregates_round_statistics_and_length_match():
    from bench import run_ch11_engine_batch as module

    samples = {}
    for batch in module.BATCHES:
        samples[batch] = {
            "spec": [
                {"tps": 8.0, "acceptance": 0.5, "length_match": True},
                {"tps": 12.0, "acceptance": 0.5, "length_match": True},
                {"tps": 10.0, "acceptance": 0.5, "length_match": True},
            ],
            "base": [
                {"tps": 4.0, "length_match": True},
                {"tps": 6.0, "length_match": True},
                {"tps": 5.0, "length_match": True},
            ],
        }
    meta = {"round_order": [["spec", "base"], ["base", "spec"], ["spec", "base"]]}

    table = module.build_table("vllm", 4, samples, meta)

    assert [column["name"] for column in table["columns"]] == module.COLUMNS
    assert table["rows"][0] == [
        "vllm", 1, 4, 10.0, 5.0, 2.0, 0.5,
        8.0, 12.0, 3, 4.0, 6.0, 3, 1,
    ]
    assert type(table["rows"][0][-1]) is int
    assert table["meta"]["round_order"] == meta["round_order"]


def test_run_batch_rejects_generated_length_mismatch(monkeypatch):
    from bench import run_ch11_engine_batch as module

    def fake_request(_url, prompt, *_args):
        return {"tokens": 128 if prompt == "first" else 127, "acceptance": 0.5}

    monkeypatch.setattr(module, "_request_completion", fake_request)

    with pytest.raises(ValueError, match="length"):
        module._run_batch(
            "http://127.0.0.1:8000", "model", "vllm", 1, 128, True, 300,
            prompts=("first", "second"),
        )


def test_run_batch_uses_required_request_count_and_reproducible_prompts(monkeypatch):
    from bench import run_ch11_engine_batch as module

    calls = []

    def fake_request(_url, prompt, *_args):
        calls.append(prompt)
        return {"tokens": 128, "acceptance": 0.5}

    monkeypatch.setattr(module, "_request_completion", fake_request)
    result = module._run_batch(
        "http://127.0.0.1:8000", "model", "vllm", 16, 128, False, 300,
    )

    assert len(calls) == max(16, 4 * 16)
    assert len(set(calls)) == len(calls)
    assert set(calls) == set(module._prompts_for_batch(16))
    assert result["length_match"] is True
    assert module._prompts_for_batch(16) == module._prompts_for_batch(16, seed=0)
    assert module._prompts_for_batch(16, seed=1) != calls


def test_execute_alternates_configuration_order_across_rounds(monkeypatch, tmp_path):
    from bench import run_ch11_engine_batch as module

    parser = module._parser()
    args = parser.parse_args([
        "--engine", "vllm", "--gpu", "2", "--table-out", "batch.json",
    ])
    args.rounds = 3
    plan = module._validate_args(args, parser)
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    monkeypatch.setenv("F170_HF_CACHE_HOST", str(tmp_path))
    monkeypatch.setattr(module, "_assert_gpu_empty", lambda _gpu: None)
    monkeypatch.setattr(module, "_gpu_metadata", lambda gpu: {"gpu_index": gpu})
    events = []

    def measure(_args, _plan, speculative, *_rest, batches=None):
        selected = module.BATCHES if batches is None else batches
        events.append((speculative, tuple(selected)))
        return {
            batch: {
                "tps": 8.0 if speculative else 4.0,
                "acceptance": 0.5 if speculative else None,
                "length_match": True,
            }
            for batch in selected
        }

    monkeypatch.setattr(module, "_measure_mode", measure)

    assert module._execute(args, parser, plan) == 0
    assert events == [
        (True, (1, 2, 4, 8, 16)), (False, (1, 2, 4, 8, 16)),
        (False, (2, 4, 8, 16, 1)), (True, (2, 4, 8, 16, 1)),
        (True, (4, 8, 16, 1, 2)), (False, (4, 8, 16, 1, 2)),
    ]
    meta = json.loads((tmp_path / "batch.json.meta.json").read_text(encoding="utf-8"))
    assert meta["rounds"] == 3
    assert meta["round_order"] == [
        ["spec", "base"], ["base", "spec"], ["spec", "base"],
    ]
    assert meta["batch_order"] == [
        [1, 2, 4, 8, 16], [2, 4, 8, 16, 1], [4, 8, 16, 1, 2],
    ]
