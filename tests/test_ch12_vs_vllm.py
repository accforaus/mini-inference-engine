"""GPU-less contracts for the ch12 mie/vLLM comparison command."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


_PINNED_VLLM_IMAGE = (
    "vllm/vllm-openai:v0.34.0@sha256:"
    "20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"
)
_PINNED_VLLM_DIGEST = "sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"


class _CompletionHandler(BaseHTTPRequestHandler):
    bodies = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        self.bodies.append(body)
        if self.path != "/v1/completions" or body.get("prompt") != [1, 2]:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for text in ("A", "B"):
            payload = {"choices": [{"text": text, "index": 0, "finish_reason": None}]}
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
            self.wfile.flush()
        final = {
            "choices": [{"text": "", "index": 0, "finish_reason": "length"}],
            "usage": {"completion_tokens": 2},
        }
        self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
        self.wfile.write(f"data: {'[' + 'DONE]'}\n\n".encode())
        self.wfile.flush()


class _EarlyEOSHandler(_CompletionHandler):
    bodies = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        self.bodies.append(body)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        payload = {"choices": [{"text": "A", "index": 0, "finish_reason": "stop"}]}
        self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
        final = {
            "choices": [{"text": "", "index": 0, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 1},
        }
        self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
        self.wfile.write(f"data: {'[' + 'DONE]'}\n\n".encode())
        self.wfile.flush()


class _LabCompletionHandler(_CompletionHandler):
    """The lab non-schema path does not interpret EOS or ignore_eos."""

    bodies = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        self.bodies.append(body)
        requested = int(body["max_tokens"])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for _index in range(requested):
            payload = {"choices": [{"text": "A", "index": 0, "finish_reason": None}]}
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
        final = {
            "choices": [{"text": "", "index": 0, "finish_reason": "length"}],
            "usage": {"completion_tokens": requested},
        }
        self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
        self.wfile.write(f"data: {'[' + 'DONE]'}\n\n".encode())
        self.wfile.flush()


def test_comparison_dry_run_is_gpu_less_and_lists_explicit_vllm_flags(capsys):
    from bench import run_ch12_vs_vllm

    rc = run_ch12_vs_vllm.main([
        "--dry-run", "--gpu", "2", "--model", "Qwen/Qwen3-8B",
        "--trace", "bench/traces/ch12-chat.jsonl",
    ])

    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["gpu_index"] == 2
    command = plan["vllm_command"]
    for flag in (
        "--enable-prefix-caching", "--enable-chunked-prefill",
        "--max-num-batched-tokens", "--block-size", "--gpu-memory-utilization",
    ):
        assert flag in command
    assert command[0] == "Qwen/Qwen3-8B"
    assert plan["docker_gpu_args"] == ["--gpus", "device=2"]


def test_comparison_rejects_an_unpinned_image_before_starting_servers(capsys):
    from bench import run_ch12_vs_vllm

    with pytest.raises(SystemExit) as exc_info:
        run_ch12_vs_vllm.main([
            "--gpu", "2", "--model", "Qwen/Qwen3-8B",
            "--trace", "bench/traces/ch12-chat.jsonl",
            "--vllm-image", "vllm/vllm-openai:nightly",
        ])

    assert exc_info.value.code == 2
    assert "digest" in capsys.readouterr().err


def test_replay_reads_the_same_completions_stream_for_a_server():
    from bench import run_ch12_vs_vllm

    server = ThreadingHTTPServer(("127.0.0.1", 0), _CompletionHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        results, _elapsed = run_ch12_vs_vllm.replay(
            [{"id": 0, "arrival": 0.0, "prompt_ids": [1, 2], "output_len": 2}],
            url,
            "Qwen/Qwen3-8B",
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert results[0]["ok"] is True
    assert results[0]["tokens"] == 2
    assert results[0]["ttft_s"] is not None
    assert results[0]["tpot_s"] is not None
    assert _CompletionHandler.bodies[-1]["ignore_eos"] is True


def _replay_early_eos(output_len):
    from bench import run_ch12_vs_vllm

    _EarlyEOSHandler.bodies = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _EarlyEOSHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        results, _elapsed = run_ch12_vs_vllm.replay(
            [{"id": 0, "arrival": 0.0, "prompt_ids": [1, 2], "output_len": output_len}],
            url,
            "Qwen/Qwen3-8B",
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    return results, _EarlyEOSHandler.bodies


def test_replay_rejects_a_generated_token_count_that_differs_from_the_request():
    results, bodies = _replay_early_eos(output_len=2)

    assert bodies[0]["ignore_eos"] is True
    assert results[0]["ok"] is False
    assert "requested=2" in results[0]["error"]
    assert "actual=1" in results[0]["error"]


def test_request_completion_rejects_a_generated_token_count_that_differs_from_the_request():
    from bench import run_ch12_vs_vllm

    _EarlyEOSHandler.bodies = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _EarlyEOSHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    error = None
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            run_ch12_vs_vllm._request_completion(
                url,
                {"id": 0, "arrival": 0.0, "prompt_ids": [1, 2], "output_len": 2},
                "Qwen/Qwen3-8B",
                0.0,
            )
        except ValueError as exc:
            error = exc
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert error is not None
    assert "requested=2" in str(error)
    assert "actual=1" in str(error)


def _replay_lab(output_len):
    from bench import run_ch12_vs_vllm

    _LabCompletionHandler.bodies = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _LabCompletionHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        results, _elapsed = run_ch12_vs_vllm.replay(
            [{"id": 0, "arrival": 0.0, "prompt_ids": [1, 2], "output_len": output_len}],
            url,
            "Qwen/Qwen3-8B",
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    return results, _LabCompletionHandler.bodies


def test_lab_non_schema_http_generates_to_output_len_without_interpreting_eos():
    results, bodies = _replay_lab(output_len=3)

    assert bodies[0]["ignore_eos"] is True
    assert results[0]["ok"] is True
    assert results[0]["tokens"] == 3


def test_warmup_uses_a_synthetic_request_and_preserves_trace(monkeypatch):
    from bench import loadgen, run_ch12_vs_vllm

    calls = []

    def fake_replay(requests, _url, _model):
        calls.append([
            dict(request, prompt_ids=list(request["prompt_ids"]))
            for request in requests
        ])
        return [{"ok": True}], 1.0

    monkeypatch.setattr(run_ch12_vs_vllm, "replay", fake_replay)
    _header, requests = loadgen.load_trace(
        run_ch12_vs_vllm.ROOT / "bench" / "traces" / "ch12-chat.jsonl"
    )
    block_size = run_ch12_vs_vllm._parser().parse_args(["--gpu", "2"]).block_size
    original_requests = json.loads(json.dumps(requests))

    assert run_ch12_vs_vllm.warmup(requests, "http://127.0.0.1", "model") is None
    assert len(calls) == 1
    prepared = calls[0][0]
    assert prepared["arrival"] == 0.0
    assert len(prepared["prompt_ids"]) == len(requests[0]["prompt_ids"])
    assert prepared["output_len"] == requests[0]["output_len"]
    assert all(
        prepared["prompt_ids"][:block_size] != request["prompt_ids"][:block_size]
        for request in requests
    )
    assert requests == original_requests


def test_warmup_failure_raises_before_measurement_replay(monkeypatch):
    from bench import run_ch12_vs_vllm

    calls = []

    def fake_replay(requests, _url, _model):
        calls.append(requests)
        if len(calls) == 1:
            return [{"ok": False, "error": "prepare failed"}], 1.0
        return [{"ok": True}], 1.0

    monkeypatch.setattr(run_ch12_vs_vllm, "replay", fake_replay)
    requests = [
        {"id": 7, "arrival": 4.0, "prompt_ids": [1, 2, 3, 4], "output_len": 2},
    ]
    original_requests = json.loads(json.dumps(requests))

    with pytest.raises(RuntimeError, match="prepare failed"):
        run_ch12_vs_vllm.warmup(requests, "http://127.0.0.1", "model")

    assert len(calls) == 1
    assert requests == original_requests


def test_warmup_leaves_measurement_requests_and_summary_unchanged(monkeypatch):
    from bench import run_ch12_vs_vllm

    requests = [
        {"id": 7, "arrival": 4.0, "prompt_ids": [1], "output_len": 2},
        {"id": 8, "arrival": 5.0, "prompt_ids": [2], "output_len": 3},
    ]
    original_requests = [dict(request) for request in requests]

    def fake_replay(current_requests, _url, _model):
        return [
            {
                "id": request["id"], "ok": True, "tokens": request["output_len"],
                "ttft_s": None, "tpot_s": None,
            }
            for request in current_requests
        ], 1.0

    monkeypatch.setattr(run_ch12_vs_vllm, "replay", fake_replay)
    run_ch12_vs_vllm.warmup(requests, "http://127.0.0.1", "model")
    results, elapsed = run_ch12_vs_vllm.replay(requests, "http://127.0.0.1", "model")
    summary = run_ch12_vs_vllm.summarize_results(results, elapsed)

    assert requests == original_requests
    assert len(requests) == 2
    assert [request["id"] for request in requests] == [7, 8]
    assert summary["n"] == 2
    assert summary["generated_tokens"] == 5


def test_summarize_results_counts_a_failed_request_row():
    from bench import run_ch12_vs_vllm

    results = [
        {
            "id": 0, "ok": True, "ttft_s": 0.1, "tpot_s": 0.01,
            "e2e_s": 0.2, "tokens": 2, "error": None,
            "client_max_inflight": 2,
        },
        {
            "id": 1, "ok": False, "ttft_s": None, "tpot_s": None,
            "e2e_s": None, "tokens": 0, "error": "stream closed",
            "client_max_inflight": 2,
        },
    ]

    summary = run_ch12_vs_vllm.summarize_results(results, 1.0)

    assert summary["n"] == 2
    assert summary["completed"] == 1
    assert summary["errors"] == 1


def test_decision4_rows_and_columns_include_configuration_and_generated_tokens():
    from bench import run_ch12_vs_vllm

    rows = run_ch12_vs_vllm.comparison_rows("vllm")
    assert [row["label"] for row in rows] == [
        "lab(배치 8)", "서빙 엔진(배치 1)",
        "서빙 엔진(배치 8)", "서빙 엔진(기본값)",
    ]
    assert rows[-1]["batch_limit"] == "기본값"
    assert rows[-1]["token_budget"] == "기본값"
    assert rows[-1]["server_batch"] is None
    assert rows[-1]["server_token_budget"] is None

    summary = {
        "n": 1, "completed": 1, "errors": 0, "throughput_req_s": 2.0,
        "ttft_p50_s": 0.1, "ttft_p95_s": 0.1,
        "tpot_p50_s": 0.01, "tpot_p95_s": 0.01,
        "generated_tokens": 2, "client_max_inflight": 1,
    }
    table = run_ch12_vs_vllm.build_comparison_table(
        {row["key"]: summary for row in rows}, {}, rows=rows,
    )
    names = [column["name"] for column in table["columns"]]
    assert names == run_ch12_vs_vllm.COMPARISON_COLUMNS
    assert "budget_scope" in names
    assert "generated_tokens" in names
    assert "client_max_inflight" in names
    assert "max_concurrency" not in names
    assert table["rows"][-1][names.index("batch_limit")] == "기본값"
    assert table["rows"][-1][names.index("token_budget")] == "기본값"


def test_server_commands_use_received_lab_and_external_budgets():
    from bench import run_ch12_vs_vllm

    parser = run_ch12_vs_vllm._parser()
    args = parser.parse_args([
        "--gpu", "2", "--model", "Qwen/Qwen3-8B",
        "--trace", "bench/traces/ch12-chat.jsonl",
        "--token-budget", "64", "--max-num-batched-tokens", "96",
    ])
    _version, _repository_tag, _digest, _revision, mie, vllm = (
        run_ch12_vs_vllm._validate_args(args, parser)
    )
    assert mie[mie.index("--max-batch") + 1] == "8"
    assert mie[mie.index("--kv") + 1] == "paged"
    assert mie[mie.index("--num-blocks") + 1] == "2048"
    assert mie[mie.index("--token-budget") + 1] == "64"
    assert vllm[vllm.index("--max-num-seqs") + 1] == "8"
    assert vllm[vllm.index("--max-num-batched-tokens") + 1] == "96"

    _mie, batch_one = run_ch12_vs_vllm._server_commands(
        args, "revision", 8000, 8001, batch=1,
        token_budget=args.max_num_batched_tokens,
    )
    assert batch_one[batch_one.index("--max-num-seqs") + 1] == "1"
    assert batch_one[batch_one.index("--max-num-batched-tokens") + 1] == "96"

    _mie, default = run_ch12_vs_vllm._server_commands(
        args, "revision", 8000, 8001, batch=None, token_budget=None,
    )
    assert "--max-num-seqs" not in default
    assert "--max-num-batched-tokens" not in default


def test_rotated_rounds_rotate_measurement_order_without_changing_table_rows():
    from bench import run_ch12_vs_vllm

    rows = [{"key": name} for name in ("a", "b", "c")]
    orders = []

    def measure(row):
        orders.append(row["key"])
        return [], 1.0

    def build_table(current):
        return {"columns": [], "rows": [], "meta": {}}

    _table, round_order, _samples, _failures = run_ch12_vs_vllm.run_rotated_rounds(
        rows, 3, measure, build_table,
    )
    assert round_order == [["a", "b", "c"], ["b", "c", "a"], ["c", "a", "b"]]
    assert orders == ["a", "b", "c", "b", "c", "a", "c", "a", "b"]


def test_rotated_rounds_stops_when_real_warmup_fails(monkeypatch):
    from bench import run_ch12_vs_vllm as module

    requests = [
        {"id": 7, "arrival": 4.0, "prompt_ids": [1, 2, 3, 4], "output_len": 2},
    ]
    replay_calls = []
    measured = []

    def fake_replay(current_requests, _url, _model):
        replay_calls.append(current_requests)
        return [{"ok": False, "error": "prepare failed"}], 1.0

    monkeypatch.setattr(module, "replay", fake_replay)

    def measure(row):
        measured.append(row["key"])
        module.warmup(requests, "http://127.0.0.1", "model")
        raise AssertionError("measurement replay must not run after warmup failure")

    with pytest.raises(RuntimeError, match="warmup failed: prepare failed"):
        module.run_rotated_rounds(
            [{"key": "a"}, {"key": "b"}], 1, measure,
            lambda _current: {"columns": [], "rows": [], "meta": {}},
        )

    assert measured == ["a"]
    assert len(replay_calls) == 1


def test_rotated_rounds_stops_when_warmup_replay_raises(monkeypatch):
    from bench import run_ch12_vs_vllm as module

    requests = [
        {"id": 7, "arrival": 4.0, "prompt_ids": [1, 2, 3, 4], "output_len": 2},
    ]
    replay_calls = []
    measured = []

    def fake_replay(current_requests, _url, _model):
        replay_calls.append(current_requests)
        if len(replay_calls) == 1:
            raise RuntimeError("prepare replay failed")
        return [{
            "ok": True, "ttft_s": None, "tpot_s": None, "tokens": 0,
        }], 1.0

    monkeypatch.setattr(module, "replay", fake_replay)

    def measure(row):
        measured.append(row["key"])
        module.warmup(requests, "http://127.0.0.1", "model")
        return module.replay(requests, "http://127.0.0.1", "model")

    with pytest.raises(RuntimeError, match="prepare replay failed"):
        module.run_rotated_rounds(
            [{"key": "a"}, {"key": "b"}], 1, measure,
            lambda _current: {"columns": [], "rows": [], "meta": {}},
        )

    assert measured == ["a"]
    assert len(replay_calls) == 1


def test_warmup_propagates_warmup_error_from_replay(monkeypatch):
    from bench import run_ch12_vs_vllm as module

    requests = [
        {"id": 7, "arrival": 4.0, "prompt_ids": [1, 2, 3, 4], "output_len": 2},
    ]
    error = module.WarmupError("prepare sentinel")

    def fake_replay(_requests, _url, _model):
        raise error

    monkeypatch.setattr(module, "replay", fake_replay)

    with pytest.raises(module.WarmupError) as exc_info:
        module.warmup(requests, "http://127.0.0.1", "model")

    assert exc_info.value is error


def test_rotated_rounds_keeps_regular_measurement_failures():
    from bench import run_ch12_vs_vllm as module

    calls = []

    def measure(row):
        calls.append(row["key"])
        if row["key"] == "a":
            raise RuntimeError("measure failed")
        return [], 1.0

    table, round_order, samples, failures = module.run_rotated_rounds(
        [{"key": "a"}, {"key": "b"}], 1, measure,
        lambda _current: {"columns": [], "rows": [], "meta": {}},
    )

    assert calls == ["a", "b"]
    assert round_order == [["a", "b"]]
    assert [sample["key"] for sample in samples] == ["b"]
    assert failures == [{"round": 1, "key": "a", "error": "measure failed"}]
    assert table == {"columns": [], "rows": [], "meta": {}}


def test_comparison_table_default_and_explicit_rows_use_decision4_contract():
    from bench import run_ch12_vs_vllm

    summary = {
        "n": 1, "completed": 1, "errors": 0, "throughput_req_s": 2.0,
        "ttft_p50_s": 0.1, "ttft_p95_s": 0.1,
        "tpot_p50_s": 0.01, "tpot_p95_s": 0.01,
        "generated_tokens": 2, "client_max_inflight": 1,
    }
    configurations = run_ch12_vs_vllm.comparison_rows("vllm")
    summaries = {row["key"]: summary for row in configurations}
    expected_labels = [
        "lab(배치 8)", "서빙 엔진(배치 1)",
        "서빙 엔진(배치 8)", "서빙 엔진(기본값)",
    ]
    expected_configuration = [(8, 128), (1, 128), (8, 128), ("기본값", "기본값")]

    tables = [
        run_ch12_vs_vllm.build_comparison_table(summaries, meta={"gpu_index": 2}),
        run_ch12_vs_vllm.build_comparison_table(
            summaries, meta={"gpu_index": 2}, rows=configurations,
        ),
    ]
    for table in tables:
        names = [column["name"] for column in table["columns"]]
        assert names == run_ch12_vs_vllm.COMPARISON_COLUMNS
        assert "budget_scope" in names
        assert len(table["rows"]) == 4
        assert [row[0] for row in table["rows"]] == expected_labels
        assert [
            (row[names.index("batch_limit")], row[names.index("token_budget")])
            for row in table["rows"]
        ] == expected_configuration
        assert all(
            value is None or type(value) in (str, int, float)
            for row in table["rows"]
            for value in row
        )
        assert table["meta"] == {"gpu_index": 2}


def test_gpu_metadata_accepts_a_single_remapped_container_gpu(monkeypatch):
    from subprocess import CompletedProcess

    from bench import run_ch12_vs_vllm

    def fake_run(command, **kwargs):
        assert command[:2] == ["nvidia-smi", "--query-gpu=index,name,driver_version"]
        return CompletedProcess(
            command, 0, stdout="0, DUMMY-GPU, DUMMY-DRIVER\n", stderr="",
        )

    monkeypatch.setattr(run_ch12_vs_vllm.subprocess, "run", fake_run)

    assert run_ch12_vs_vllm._gpu_metadata(2) == {
        "gpu_index": 2,
        "gpu_name": "DUMMY-GPU",
        "driver_version": "DUMMY-DRIVER",
    }


def test_gpu_metadata_rejects_missing_requested_gpu_in_multiple_rows(monkeypatch):
    from subprocess import CompletedProcess

    from bench import run_ch12_vs_vllm

    def fake_run(command, **kwargs):
        assert command[:2] == ["nvidia-smi", "--query-gpu=index,name,driver_version"]
        return CompletedProcess(
            command,
            0,
            stdout=(
                "0, DUMMY-GPU-0, DUMMY-DRIVER-0\n"
                "1, DUMMY-GPU-1, DUMMY-DRIVER-1\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(run_ch12_vs_vllm.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="GPU 2"):
        run_ch12_vs_vllm._gpu_metadata(2)


def test_comparison_rejects_stable_image_tag_without_digest(capsys):
    from bench import run_ch12_vs_vllm

    with pytest.raises(SystemExit) as exc_info:
        run_ch12_vs_vllm.main([
            "--dry-run", "--gpu", "2", "--model", "Qwen/Qwen3-8B",
            "--trace", "bench/traces/ch12-chat.jsonl",
            "--vllm-image", "vllm/vllm-openai:v0.34.0",
        ])

    assert exc_info.value.code == 2
    assert "digest" in capsys.readouterr().err


def test_comparison_dry_run_pins_vllm_image_metadata(capsys):
    from bench import run_ch12_vs_vllm

    rc = run_ch12_vs_vllm.main([
        "--dry-run", "--gpu", "2", "--model", "Qwen/Qwen3-8B",
        "--trace", "bench/traces/ch12-chat.jsonl",
    ])

    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["vllm_version"] == "0.34.0"
    assert plan["vllm_image"] == _PINNED_VLLM_IMAGE
    assert plan["vllm_image_digest"] == _PINNED_VLLM_DIGEST


def test_comparison_execution_metadata_helper_pins_vllm_image():
    from bench import run_ch12_vs_vllm

    parser = run_ch12_vs_vllm._parser()
    args = parser.parse_args([
        "--gpu", "2", "--model", "Qwen/Qwen3-8B",
        "--trace", "bench/traces/ch12-chat.jsonl",
    ])
    version, _repository_tag, digest, revision, mie, vllm = run_ch12_vs_vllm._validate_args(
        args, parser,
    )

    meta = run_ch12_vs_vllm._comparison_metadata(
        args, version, digest, revision, mie, vllm,
    )

    assert meta["vllm_version"] == "0.34.0"
    assert meta["vllm_image"] == _PINNED_VLLM_IMAGE
    assert meta["vllm_image_digest"] == _PINNED_VLLM_DIGEST


def test_comparison_dry_run_pins_vllm_model_revision(capsys):
    from bench import run_ch12_vs_vllm

    rc = run_ch12_vs_vllm.main([
        "--dry-run", "--gpu", "2", "--model", "Qwen/Qwen3-8B",
        "--trace", "bench/traces/ch12-chat.jsonl",
    ])

    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    command = plan["vllm_command"]
    assert "--revision" in command
    assert command[command.index("--revision") + 1] == plan["model_revision"]


def test_mie_pid_record_names_container_namespace_pid(tmp_path):
    from bench import run_ch12_vs_vllm

    meta = run_ch12_vs_vllm._record_mie_pid(tmp_path, 12345)

    assert (tmp_path / "mie.container_pid").read_text(encoding="utf-8") == "12345\n"
    assert meta == {"mie_container_pid": 12345}
    assert not (tmp_path / "mie.pid").exists()
