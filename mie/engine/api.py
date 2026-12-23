"""ch16 서빙 엔진: FIFO 순차 생성기와 HTTP 인터페이스.

- ServingEngine: 요청을 도착 시각과 함께 대기열에 넣고, 작업자 스레드 하나가
  하나씩 생성한다. TTFT는 도착 시각부터 첫 토큰까지(대기 시간을 포함)이고,
  모든 지표는 mie.metrics에 남는다.
- make_server: POST /generate(생성), GET /metrics(Prometheus 텍스트).
  --metrics 없으면 /metrics는 404다.
- GenerationEngine: mie 엔진(Transformer)으로 실제로 생성하는 생성기.
  ch16 브랜치 기준점이라 앞 장의 스케줄러·연속 배칭은 없다(순차 1건, FIFO).
"""

from __future__ import annotations

import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mie import metrics as M

MIE_VERSION = "0.0.4"  # /metrics 응답의 버전 표시(책 ch16 기준점)

_DEFAULT_OUTPUT_LEN = 8


class _Job:
    __slots__ = (
        "prompt_ids", "output_len", "arrival_ns", "first_ns", "done", "result", "error",
        "on_token",
    )

    def __init__(self, prompt_ids, output_len, arrival_ns, on_token=None):
        self.prompt_ids = prompt_ids
        self.output_len = output_len
        self.arrival_ns = arrival_ns
        self.first_ns = None
        self.done = threading.Event()
        self.result = None
        self.error = None
        self.on_token = on_token


class ServingEngine:
    """도착 시각 기준 TTFT·대기열·캐시 사용률을 남기는 순차 서빙 엔진.

    generator는 generate(prompt_ids, output_len, *, on_first_token=None)가
    (텍스트, kv_cache_usage 0~1)을 돌려주는 객체다.
    """

    def __init__(self, generator, *, metrics_enabled: bool = True, registry=None):
        self.generator = generator
        self.metrics_enabled = metrics_enabled
        self.registry = registry if registry is not None else M.Registry()
        self._queue: queue.Queue = queue.Queue()
        self._shutdown = threading.Event()
        self._submit_lock = threading.Lock()
        self._jobs = set()

        self.started = M.Counter(M.REQUESTS_STARTED_TOTAL, M.STARTED_HELP)
        self.completed = M.Counter(M.REQUESTS_COMPLETED_TOTAL, M.COMPLETED_HELP)
        self.queue_gauge = M.Gauge(M.QUEUE_LENGTH, M.QUEUE_LENGTH_HELP)
        self.kv_gauge = M.Gauge(M.KV_CACHE_USAGE, M.KV_CACHE_USAGE_HELP)
        self.preemptions = M.Counter(M.NUM_PREEMPTIONS_TOTAL, M.PREEMPTIONS_HELP)
        self.ttft = M.ClassicHistogram(M.TTFT_HISTOGRAM, M.TTFT_HELP, M.TTFT_BUCKETS_S)
        for metric in (self.started, self.completed, self.queue_gauge,
                       self.kv_gauge, self.preemptions, self.ttft):
            self.registry.register(metric)

        self._worker = threading.Thread(target=self._run, name="serving-worker", daemon=True)
        self._worker.start()

    # -- 요청 접수 -----------------------------------------------------------

    def submit(self, prompt_ids, output_len, *, on_token=None):
        """요청을 대기열에 넣고 완료될 때까지 기다린다. {"text", "ttft_s", "e2e_s"}를 돌려준다.

        on_token을 주면 생성기마다 다른 콜백 시그니처를 유지하면서 토큰 id를 순서대로 받는다.
        """
        with self._submit_lock:
            if self._shutdown.is_set():
                raise RuntimeError("엔진이 내보내진 상태다")
            job = _Job(list(prompt_ids), int(output_len), time.monotonic_ns(), on_token)
            self._jobs.add(job)
            self.started.inc()
            self._queue.put(job)
            self.queue_gauge.set(self._queue.qsize())
        job.done.wait()
        if job.error is not None:
            raise job.error
        return job.result

    def shutdown(self, timeout: float = 60.0):
        with self._submit_lock:
            if not self._shutdown.is_set():
                self._shutdown.set()
                self._queue.put(None)  # 작업자를 끝내는 sentinel
        self._worker.join(timeout)
        if self._worker.is_alive():
            with self._submit_lock:
                for job in list(self._jobs):
                    self._cancel_locked(job)
            raise TimeoutError("엔진 종료 상한 안에 작업자가 끝나지 않았습니다")

    def _cancel_locked(self, job):
        if not job.done.is_set():
            job.error = RuntimeError("엔진 종료로 요청이 취소됐다")
            job.done.set()
        self._jobs.discard(job)

    def _cancel(self, job):
        with self._submit_lock:
            self._cancel_locked(job)

    def _drain_queue_locked(self):
        while True:
            try:
                pending = self._queue.get_nowait()
            except queue.Empty:
                return
            if pending is not None:
                self._cancel_locked(pending)

    def _drain_queue(self):
        with self._submit_lock:
            self._drain_queue_locked()

    # -- 작업자: FIFO로 한 건씩 생성 ------------------------------------------

    def _run(self):
        while True:
            job = self._queue.get()
            if job is None:
                self._drain_queue()
                self.queue_gauge.set(self._queue.qsize())
                return
            with self._submit_lock:
                if job.done.is_set():
                    self._drain_queue_locked()
                    self.queue_gauge.set(self._queue.qsize())
                    return
                if self._shutdown.is_set():
                    self._cancel_locked(job)
                    self._drain_queue_locked()
                    self.queue_gauge.set(self._queue.qsize())
                    return
                self.queue_gauge.set(self._queue.qsize())
            first = None

            def on_first_token():
                nonlocal first
                if first is None:
                    first = time.monotonic_ns()

            def on_token(token):
                nonlocal first
                if first is None:
                    first = time.monotonic_ns()
                job.on_token(token)

            try:
                generate_kwargs = {"on_first_token": on_first_token}
                if job.on_token is not None:
                    generate_kwargs["on_token"] = on_token
                text, kv_usage = self.generator.generate(
                    job.prompt_ids, job.output_len, **generate_kwargs)
                end_ns = time.monotonic_ns()
                if first is None:  # 생성기가 콜백을 부르지 않았으면 완료 시각을 첫 토큰으로 본다
                    first = end_ns
                ttft_s = M.ttft_seconds(job.arrival_ns, first)
                e2e_s = (end_ns - job.arrival_ns) / 1e9
                with self._submit_lock:
                    if job.done.is_set():
                        continue
                    self.kv_gauge.set(kv_usage)
                    if self.metrics_enabled:
                        self.ttft.observe(ttft_s)
                        self.completed.inc()
                    job.result = {"text": text, "ttft_s": ttft_s, "e2e_s": e2e_s}
                    job.done.set()
                    self._jobs.discard(job)
            except Exception as exc:  # noqa: BLE001 - 요청 단위 오류는 결과로 돌려준다
                with self._submit_lock:
                    if not job.done.is_set():
                        job.error = exc
                        job.done.set()
                        self._jobs.discard(job)
            finally:
                with self._submit_lock:
                    if not job.done.is_set():
                        job.done.set()
                        self._jobs.discard(job)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # 요청 로그는 조용히 한다(부하 측정 자체가 노이즈다)
        pass

    def _send(self, status, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status, obj):
        self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json")

    def do_GET(self):
        serving = self.server.serving
        if self.path == "/metrics":
            if not serving.metrics_enabled:
                self._send_json(404, {"error": "metrics가 꺼져 있다"})
                return
            body = serving.registry.render().encode("utf-8")
            self._send(200, body, "text/plain; version=" + MIE_VERSION + "; charset=utf-8")
            return
        self._send_json(404, {"error": f"없는 경로: {self.path}"})

    def _send_sse(self, payload):
        data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
        self.wfile.flush()

    def _do_v1_generate(self, serving, body):
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            self._send_json(400, {"error": "prompt는 1개 이상의 문자열이어야 한다"})
            return
        max_tokens = body.get("max_tokens", _DEFAULT_OUTPUT_LEN)
        if (not isinstance(max_tokens, int) or isinstance(max_tokens, bool)
                or max_tokens < 1):
            self._send_json(400, {"error": "max_tokens는 1 이상의 정수여야 한다"})
            return
        stream = body.get("stream", False)
        if not isinstance(stream, bool):
            self._send_json(400, {"error": "stream은 bool이어야 한다"})
            return
        tokenizer = getattr(serving.generator, "tokenizer", None)
        if tokenizer is None:
            self._send_json(500, {"error": "생성기에 토크나이저가 없다"})
            return
        try:
            prompt_ids = tokenizer.encode(prompt)
        except Exception as exc:  # noqa: BLE001 - 요청 단위 인코딩 오류를 돌려준다
            self._send_json(400, {"error": f"prompt를 인코딩할 수 없다: {exc}"})
            return
        if not prompt_ids:
            self._send_json(400, {"error": "prompt를 토큰으로 인코딩할 수 없다"})
            return
        if not stream:
            try:
                result = serving.submit(prompt_ids, max_tokens)
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": str(exc)})
                return
            self._send_json(200, result)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

        pending_ids = []

        def on_token(token):
            pending_ids.append(token)
            piece = tokenizer.decode(pending_ids)
            if "\ufffd" in piece:
                # 개별 디코드가 U+FFFD를 내면 글자가 완성될 때까지 토큰을 버퍼링한다.
                piece = ""
            else:
                pending_ids.clear()
            if piece:
                self._send_sse({"choices": [{"delta": {"content": piece}}]})

        try:
            serving.submit(prompt_ids, max_tokens, on_token=on_token)
        except Exception as exc:  # noqa: BLE001 - 이미 SSE 헤더를 보낸 후 오류를 알린다
            self._send_sse({"error": str(exc)})
        else:
            if pending_ids:
                piece = tokenizer.decode(pending_ids)
                if piece:
                    self._send_sse({"choices": [{"delta": {"content": piece}}]})
        self._send_sse("[DONE]")

    def _do_v1_completions(self, serving, body):
        prompt_ids = body.get("prompt")
        if (not isinstance(prompt_ids, list) or not prompt_ids
                or any(not isinstance(v, int) or isinstance(v, bool) for v in prompt_ids)):
            self._send_json(400, {"error": "prompt는 1개 이상의 정수 목록이어야 한다"})
            return
        max_tokens = body.get("max_tokens", _DEFAULT_OUTPUT_LEN)
        if (not isinstance(max_tokens, int) or isinstance(max_tokens, bool)
                or max_tokens < 1):
            self._send_json(400, {"error": "max_tokens는 1 이상의 정수여야 한다"})
            return
        stream = body.get("stream", False)
        if not isinstance(stream, bool):
            self._send_json(400, {"error": "stream은 bool이어야 한다"})
            return
        tokenizer = getattr(serving.generator, "tokenizer", None)
        if tokenizer is None:
            self._send_json(500, {"error": "생성기에 토크나이저가 없다"})
            return

        token_count = 0

        def count_token(_token):
            nonlocal token_count
            token_count += 1

        if not stream:
            try:
                result = serving.submit(prompt_ids, max_tokens, on_token=count_token)
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": str(exc)})
                return
            self._send_json(200, {
                "choices": [{
                    "text": result["text"], "index": 0, "finish_reason": "length",
                }],
                "usage": {"completion_tokens": token_count},
            })
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

        pending_ids = []

        def on_stream_token(token):
            nonlocal token_count
            token_count += 1
            pending_ids.append(token)
            piece = tokenizer.decode(pending_ids)
            if "\ufffd" in piece:
                piece = ""
            else:
                pending_ids.clear()
            if piece:
                self._send_sse({"choices": [{
                    "text": piece, "index": 0, "finish_reason": None,
                }]})

        try:
            serving.submit(prompt_ids, max_tokens, on_token=on_stream_token)
        except Exception as exc:  # noqa: BLE001 - SSE 헤더 이후에는 이벤트로 오류를 알린다
            self._send_sse({"error": str(exc)})
            self._send_sse("[DONE]")
            return
        if pending_ids:
            piece = tokenizer.decode(pending_ids)
            if piece and "\ufffd" not in piece:
                self._send_sse({"choices": [{
                    "text": piece, "index": 0, "finish_reason": None,
                }]})
        self._send_sse({"choices": [], "usage": {"completion_tokens": token_count}})
        self._send_sse("[DONE]")

    def do_POST(self):
        serving = self.server.serving
        if self.path not in ("/generate", "/v1/generate", "/v1/completions"):
            self._send_json(404, {"error": f"없는 경로: {self.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"error": "JSON 본문을 읽을 수 없다"})
            return
        if not isinstance(body, dict):
            self._send_json(400, {"error": "본문은 객체여야 한다"})
            return
        if self.path == "/v1/completions":
            self._do_v1_completions(serving, body)
            return
        if self.path == "/v1/generate":
            self._do_v1_generate(serving, body)
            return
        prompt_ids = body.get("prompt_ids")
        if prompt_ids is not None:
            if (not isinstance(prompt_ids, list) or not prompt_ids
                    or any(not isinstance(v, int) or isinstance(v, bool) for v in prompt_ids)):
                self._send_json(400, {"error": "prompt_ids는 1개 이상의 정수 목록이어야 한다"})
                return
        elif isinstance(body.get("prompt"), str) and body["prompt"]:
            self._send_json(400, {"error": "prompt 문자열은 서버가 인코딩하지 않는다"
                                          "(클라이언트가 prompt_ids를 보내야 한다)"})
            return
        else:
            self._send_json(400, {"error": "prompt_ids가 필요하다"})
            return
        output_len = body.get("output_len", _DEFAULT_OUTPUT_LEN)
        if (not isinstance(output_len, int) or isinstance(output_len, bool)
                or output_len < 1):
            self._send_json(400, {"error": "output_len은 1 이상의 정수여야 한다"})
            return
        try:
            result = serving.submit(prompt_ids, output_len)
        except Exception as exc:  # noqa: BLE001
            self._send_json(500, {"error": str(exc)})
            return
        self._send_json(200, result)


def make_server(serving, host: str, port: int = 0) -> ThreadingHTTPServer:
    """serving을 HTTP로 노출한다. port=0이면 남는 포트를 쓴다(server_address로 확인)."""
    httpd = ThreadingHTTPServer((host, port), _Handler)
    httpd.daemon_threads = False
    httpd.block_on_close = True
    httpd.serving = serving
    return httpd


class GenerationEngine:
    """mie 엔진(Transformer)으로 실제로 생성하는 생성기. 요청마다 캐시를 새로 잡는다."""

    def __init__(self, model_name: str = "smollm2-135m", *, dtype: str = "fp32",
                 device: str = "cpu", config=None):
        import torch

        from mie.config import ModelConfig
        from mie.engine.engine import Engine, EngineConfig
        from mie.model.transformer import Transformer
        from mie.models import snapshot
        from mie.tokenizer import Tokenizer
        from mie.weights import load_weights

        self.device = device
        path = snapshot(model_name)
        self.cfg = ModelConfig.from_hf(path)
        torch_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype]
        self._torch_dtype = torch_dtype
        self.model = Transformer(self.cfg, load_weights(path, self.cfg, dtype=torch_dtype,
                                                       device=device)).eval()
        self.tokenizer = Tokenizer.from_pretrained(path)
        self.engine = Engine(self.model, config if config is not None else EngineConfig())

    def generate(self, prompt_ids, output_len, *, on_first_token=None, on_token=None):
        """프롬프트 id 목록으로 output_len개 생성한다. (텍스트, kv_cache_usage)를 돌려준다."""
        new_ids = self.engine.generate(
            prompt_ids, output_len, on_first_token=on_first_token, on_token=on_token,
        )
        text = self.tokenizer.decode(new_ids)
        return text, self.engine.last_kv_usage