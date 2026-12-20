"""GPU-less contracts for the ch12 mie/vLLM comparison command."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class _CompletionHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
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


def test_comparison_table_has_one_row_per_engine_and_finite_metrics():
    from bench import run_ch12_vs_vllm

    summary = {
        "n": 1, "completed": 1, "errors": 0, "throughput_req_s": 2.0,
        "ttft_p50_s": 0.1, "ttft_p95_s": 0.1,
        "tpot_p50_s": 0.01, "tpot_p95_s": 0.01, "max_concurrency": 1,
    }
    table = run_ch12_vs_vllm.build_comparison_table(
        {"mie": summary, "vllm": summary}, meta={"gpu_index": 2}
    )

    assert [column["name"] for column in table["columns"]] == run_ch12_vs_vllm.COMPARISON_COLUMNS
    assert [row[0] for row in table["rows"]] == ["mie", "vllm"]
    assert all(value is None or isinstance(value, (int, float)) for row in table["rows"] for value in row[1:])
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
