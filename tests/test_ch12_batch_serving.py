import importlib
import json
import multiprocessing
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager

import pytest
import torch

from mie import metrics as M
from mie.engine import api, offline


_PROMPT_FIRST = [1, 2, 3]
_PROMPT_SECOND = [4, 5]


def _tiny_model():
    from mie.config import ModelConfig
    from mie.model.transformer import Transformer

    cfg = ModelConfig(
        vocab_size=16,
        hidden_size=4,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=2,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        max_position_embeddings=64,
        qk_norm=False,
        attention_bias=False,
    )
    generator = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=generator) * 0.2

    embed = rand(cfg.vocab_size, cfg.hidden_size)
    weights = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": embed,
        "model.layers.0.input_layernorm.weight": torch.ones(cfg.hidden_size),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(cfg.hidden_size),
        "model.layers.0.self_attn.q_proj.weight": rand(4, 4),
        "model.layers.0.self_attn.k_proj.weight": rand(2, 4),
        "model.layers.0.self_attn.v_proj.weight": rand(2, 4),
        "model.layers.0.self_attn.o_proj.weight": rand(4, 4),
        "model.layers.0.mlp.gate_proj.weight": rand(8, 4),
        "model.layers.0.mlp.up_proj.weight": rand(8, 4),
        "model.layers.0.mlp.down_proj.weight": rand(4, 8),
    }
    return Transformer(cfg, weights).eval()


def _greedy(model, prompt_ids, output_len):
    ids = list(prompt_ids)
    generated = []
    with torch.no_grad():
        for _ in range(output_len):
            logits = model(torch.tensor([ids], dtype=torch.long))
            token = int(torch.argmax(logits[0, -1]).item())
            generated.append(token)
            ids.append(token)
    return generated


class _Tokenizer:
    eos_id = None

    def encode(self, text):
        return [int(part) for part in text.split(",")] if text else []

    def decode(self, ids):
        return ",".join(str(token) for token in ids)


class _ModelWrapper:
    def __init__(self, model, gate=None):
        self._model = model
        self.cfg = model.cfg
        self.dtype = model.dtype
        self.device = model.device
        self.gate = gate
        self.first_call = threading.Event()
        self.calls = 0

    def __call__(self, ids, *, cache=None, start_pos=0):
        if self.gate is not None and self.calls == 0:
            self.first_call.set()
            if not self.gate.wait(10):
                raise TimeoutError("first request gate was not released")
        self.calls += 1
        if cache is None:
            return self._model(ids)
        return self._model(ids, cache=cache, start_pos=start_pos)


class _Generator:
    def __init__(self, gate=None):
        self.model = _ModelWrapper(_tiny_model(), gate=gate)
        self.tokenizer = _Tokenizer()
        self.last_finish_reason = "length"
        self.last_kv_usage = 0.0

    def prepare_schema(self, schema):
        return object()

    def generate(self, prompt_ids, output_len, *, on_first_token=None, on_token=None,
                 schema=None):
        del schema
        generated = _greedy(self.model, prompt_ids, output_len)
        for token in generated:
            if on_first_token is not None:
                on_first_token()
            if on_token is not None:
                on_token(token)
        self.last_kv_usage = 0.0
        return self.tokenizer.decode(generated), self.last_kv_usage


def _batch_module():
    try:
        return importlib.import_module("mie.engine.batch_serving")
    except ModuleNotFoundError as exc:
        if exc.name == "mie.engine.batch_serving":
            return None
        raise


def _make_serving(*, max_batch=2, prefix_cache=False, chunked_prefill=False,
                  token_budget=None, num_blocks=64, block_size=2,
                  metrics_enabled=False, generator=None, preempt_on_pressure=False,
                  admission="final"):
    generator = generator or _Generator()
    module = _batch_module()
    if module is None:
        pytest.fail("--max-batch 2 이상은 mie.engine.batch_serving을 필요하다")
    return module.BatchServingEngine(
        generator,
        max_batch=max_batch,
        kv="paged",
        block_size=block_size,
        num_blocks=num_blocks,
        prefix_cache=prefix_cache,
        chunked_prefill=chunked_prefill,
        token_budget=token_budget,
        preempt_on_pressure=preempt_on_pressure,
        admission=admission,
        metrics_enabled=metrics_enabled,
    )


_ISOLATED_WAIT = 20.0
_ISOLATED_REAP_WAIT = 2.0


def _isolated_entry(connection, target, args):
    try:
        target(*args)
    except BaseException as exc:
        connection.send((False, f"{type(exc).__name__}: {exc}"))
    else:
        connection.send((True, ""))
    finally:
        connection.close()


def _reap_isolated_process(process):
    if not process.is_alive():
        return
    process.terminate()
    process.join(_ISOLATED_REAP_WAIT)
    if process.is_alive():
        process.kill()
        process.join(_ISOLATED_REAP_WAIT)


def _pytest_threads(before):
    return sorted(
        f"{thread.name}:{thread.ident}"
        for thread in threading.enumerate()
        if thread.is_alive() and (
            thread not in before
            or thread.name == "batch-serving-worker"
            or "process_request_thread" in thread.name
        )
    )


def _run_isolated(target, args=()):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_isolated_entry, args=(sender, target, args))
    before = set(threading.enumerate())
    started = False
    try:
        process.start()
        started = True
        sender.close()
        process.join(_ISOLATED_WAIT)
        timed_out = process.is_alive()
        if timed_out:
            _reap_isolated_process(process)
        if process.is_alive():
            raise AssertionError("isolated child process could not be reaped")
        pytest_threads = _pytest_threads(before)
        if timed_out:
            raise AssertionError(
                f"isolated scenario exceeded {_ISOLATED_WAIT}s; "
                f"child_reaped=True; pytest_threads={pytest_threads}"
            )
        if not receiver.poll(0):
            raise AssertionError(
                f"isolated scenario exited without a result; "
                f"exitcode={process.exitcode}; pytest_threads={pytest_threads}"
            )
        ok, message = receiver.recv()
        if not ok:
            raise AssertionError(
                f"isolated scenario failed: {message}; "
                f"child_reaped=True; pytest_threads={pytest_threads}"
            )
        assert not pytest_threads, f"pytest threads leaked: {pytest_threads}"
    finally:
        if started:
            _reap_isolated_process(process)
            if process.is_alive():
                raise AssertionError("isolated child process survived cleanup")
            process.close()
        receiver.close()
        sender.close()


@contextmanager
def _running_server(serving):
    httpd = api.make_server(serving, "127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address
    try:
        yield f"http://{host}:{port}", httpd
    finally:
        httpd.shutdown()
        thread.join(5)
        handlers = list(getattr(httpd, "_threads", ()))
        try:
            httpd.server_close()
        finally:
            serving.shutdown(timeout=5)
        assert not thread.is_alive(), "HTTP server thread is still alive"
        assert not any(handler.is_alive() for handler in handlers), (
            "HTTP request handlers are still alive"
        )


def _stream_request(base, prompt_ids, output_len):
    request = urllib.request.Request(
        base + "/v1/generate",
        data=json.dumps({
            "prompt": ",".join(str(token) for token in prompt_ids),
            "max_tokens": output_len,
            "stream": True,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(request, timeout=15)


def _post(base, body):
    request = urllib.request.Request(
        base + "/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return response.status, json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        payload = json.loads(exc.read().decode())
        exc.close()
        return exc.code, payload


def _record_token_events(serving):
    events = []
    lock = threading.Lock()
    original_submit = serving.submit

    def submit(prompt_ids, output_len, *, on_token=None, **kwargs):
        request_key = tuple(prompt_ids)

        def on_recorded_token(token):
            with lock:
                events.append((request_key, token, time.monotonic_ns()))
            if on_token is not None:
                on_token(token)

        return original_submit(
            prompt_ids, output_len, on_token=on_recorded_token, **kwargs
        )

    serving.submit = submit
    return events


def _events_for(events, prompt_ids):
    key = tuple(prompt_ids)
    return [event for event in events if event[0] == key]


def _assert_pair_interleaved_and_equal(max_batch, prefix_cache, chunked_prefill):
    gate = threading.Event()
    generator = _Generator(gate=gate)
    serving = _make_serving(
        max_batch=max_batch,
        prefix_cache=prefix_cache,
        chunked_prefill=chunked_prefill,
        token_budget=2 if chunked_prefill else None,
        generator=generator,
    )
    events = _record_token_events(serving)
    try:
        with _running_server(serving) as (base, _httpd):
            first_response = _stream_request(base, _PROMPT_FIRST, 3)
            assert generator.model.first_call.wait(5), "첫 요청이 실행을 시작하지 않았다"
            second_response = _stream_request(base, _PROMPT_SECOND, 2)
            gate.set()
            first_body = first_response.read().decode()
            second_body = second_response.read().decode()
            first_response.close()
            second_response.close()
            assert "[DONE]" in first_body
            assert "[DONE]" in second_body
    finally:
        gate.set()
        if serving._worker.is_alive():
            serving.shutdown(timeout=5)

    first_events = _events_for(events, _PROMPT_FIRST)
    second_events = _events_for(events, _PROMPT_SECOND)
    assert [event[1] for event in first_events] == _greedy(
        _tiny_model(), _PROMPT_FIRST, 3
    )
    assert [event[1] for event in second_events] == _greedy(
        _tiny_model(), _PROMPT_SECOND, 2
    )
    assert first_events and second_events
    assert second_events[0][2] < first_events[-1][2]


def _batch_interleaves_scenario(max_batch, prefix_cache, chunked_prefill):
    _assert_pair_interleaved_and_equal(max_batch, prefix_cache, chunked_prefill)


@pytest.mark.parametrize("max_batch", [2, 8])
@pytest.mark.parametrize("prefix_cache", [False, True])
@pytest.mark.parametrize("chunked_prefill", [False, True])
def test_batch_interleaves_and_matches_sequential_output(
    max_batch, prefix_cache, chunked_prefill
):
    _run_isolated(
        _batch_interleaves_scenario,
        (max_batch, prefix_cache, chunked_prefill),
    )


def test_http_max_batch_defaults_to_one_and_legacy_response_is_unchanged():
    from mie import cli

    class StubGenerator:
        tokenizer = _Tokenizer()

        def generate(self, prompt_ids, output_len, *, on_first_token=None, on_token=None):
            del prompt_ids
            for token in range(output_len):
                if on_first_token is not None:
                    on_first_token()
                if on_token is not None:
                    on_token(token)
            return "legacy", 0.25

    serving = api.ServingEngine(StubGenerator(), metrics_enabled=False)
    try:
        result = serving.submit([1, 2, 3], 2)
        assert result["text"] == "legacy"
        assert result["ttft_s"] >= 0.0
        assert result["e2e_s"] >= result["ttft_s"]
    finally:
        serving.shutdown()
    args = cli.build_parser().parse_args(["serve", "--http"])
    assert args.max_batch == 1


def test_http_batch_two_requires_paged_kv(monkeypatch, capsys):
    from mie import cli

    def unexpected_load(*args, **kwargs):
        raise AssertionError("model loading must not start")

    monkeypatch.setattr(api, "GenerationEngine", unexpected_load)
    with pytest.raises(SystemExit) as exc_info:
        cli.main([
            "serve", "--http", "--max-batch", "2", "--kv", "contiguous",
            "--num-blocks", "64",
        ])
    assert exc_info.value.code == 2
    assert "paged" in capsys.readouterr().err


def test_http_batch_two_requires_num_blocks_before_model_loading(monkeypatch, capsys):
    from contextlib import nullcontext
    from mie import cli

    loaded = []

    class FakeEngine:
        def __init__(self, *args, **kwargs):
            loaded.append(True)

    class FakeServing:
        def __init__(self, *args, **kwargs):
            pass

        def shutdown(self):
            pass

    class FakeServer:
        server_address = ("127.0.0.1", 12345)

        def serve_forever(self):
            pass

        def shutdown(self):
            pass

        def server_close(self):
            pass

    monkeypatch.setattr(api, "GenerationEngine", FakeEngine)
    monkeypatch.setattr(api, "ServingEngine", FakeServing)
    monkeypatch.setattr(api, "make_server", lambda *args: FakeServer())
    monkeypatch.setattr(cli, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(cli, "thread_metadata", lambda threads: {})
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["serve", "--http", "--max-batch", "2", "--kv", "paged"])
    assert exc_info.value.code == 2
    assert "--num-blocks" in capsys.readouterr().err
    assert loaded == []


def test_shared_prefix_requests_hit_cache(monkeypatch):
    hits = []
    original_prefix_cache = offline.PrefixCache

    class ObservedPrefixCache(original_prefix_cache):
        def lookup_and_allocate(self, tokens):
            plan = super().lookup_and_allocate(tokens)
            hits.append(len(plan.hit_block_ids) * self.block_size)
            return plan

    monkeypatch.setattr(offline, "PrefixCache", ObservedPrefixCache)
    serving = _make_serving(prefix_cache=True)
    try:
        first = serving.submit([1, 2, 3, 4], 2)
        second = serving.submit([1, 2, 3, 4], 2)
        assert first["text"] == second["text"]
        assert any(hit > 0 for hit in hits)
    finally:
        serving.shutdown()


def _callback_error_scenario():
    gate = threading.Event()
    serving = _make_serving(generator=_Generator(gate=gate))
    _record_token_events(serving)
    results = {}

    def submit_first():
        def broken_callback(_token):
            raise BrokenPipeError("client disconnected")

        try:
            serving.submit(_PROMPT_FIRST, 3, on_token=broken_callback)
        except Exception as exc:
            results["first"] = exc

    def submit_second():
        results["second"] = serving.submit(_PROMPT_SECOND, 2)

    first = threading.Thread(target=submit_first)
    second = threading.Thread(target=submit_second)
    first_started = False
    second_started = False
    try:
        first.start()
        first_started = True
        assert serving.generator.model.first_call.wait(5)
        second.start()
        second_started = True
        time.sleep(0.1)
        gate.set()
        first.join(10)
        second.join(10)
        assert not first.is_alive()
        assert not second.is_alive()
        assert "first" in results
        assert results["second"]["text"]
    finally:
        gate.set()
        if first_started:
            first.join(10)
        if second_started:
            second.join(10)
        serving.shutdown(timeout=5)


def test_callback_error_does_not_stop_other_request():
    _run_isolated(_callback_error_scenario)


def test_disconnect_does_not_stop_other_request():
    gate = threading.Event()
    serving = _make_serving(generator=_Generator(gate=gate))
    try:
        with _running_server(serving) as (base, _httpd):
            first_response = _stream_request(base, _PROMPT_FIRST, 3)
            second_response = _stream_request(base, _PROMPT_SECOND, 2)
            first_response.close()
            gate.set()
            second_body = second_response.read().decode()
            second_response.close()
            assert "[DONE]" in second_body
            status, body = _post(base, {"prompt_ids": [7], "output_len": 1})
            assert status == 200
            assert body["text"]
    finally:
        gate.set()
        if serving._worker.is_alive():
            serving.shutdown(timeout=5)


def _shutdown_cancels_scenario():
    gate = threading.Event()
    serving = _make_serving(generator=_Generator(gate=gate))
    errors = []

    def submit(prompt_ids):
        try:
            serving.submit(prompt_ids, 3)
        except Exception as exc:
            errors.append(exc)

    first = threading.Thread(target=submit, args=(_PROMPT_FIRST,))
    second = threading.Thread(target=submit, args=(_PROMPT_SECOND,))
    first_started = False
    second_started = False
    try:
        first.start()
        first_started = True
        assert serving.generator.model.first_call.wait(5)
        second.start()
        second_started = True
        time.sleep(0.1)
        gate.set()
        serving.shutdown(timeout=5)
        first.join(5)
        second.join(5)
        assert not first.is_alive()
        assert not second.is_alive()
        assert len(errors) >= 1
        assert not serving._worker.is_alive()
    finally:
        gate.set()
        if first_started:
            first.join(5)
        if second_started:
            second.join(5)
        if serving._worker.is_alive():
            serving.shutdown(timeout=5)


def test_shutdown_cancels_waiting_and_running_requests():
    _run_isolated(_shutdown_cancels_scenario)


def _shutdown_preserves_scenario():
    gate = threading.Event()
    serving = _make_serving(generator=_Generator(gate=gate))
    outcome = {}
    request_done = threading.Event()
    shutdown_done = threading.Event()

    def submit():
        try:
            outcome["result"] = serving.submit([1], 1)
        except Exception as exc:  # noqa: BLE001 - 스레드에서 오류를 수집한다
            outcome["error"] = exc
        finally:
            request_done.set()

    def shutdown():
        try:
            serving.shutdown(timeout=2)
        except Exception as exc:  # noqa: BLE001 - 스레드에서 오류를 수집한다
            outcome["shutdown_error"] = exc
        finally:
            shutdown_done.set()

    request_thread = threading.Thread(target=submit)
    shutdown_thread = threading.Thread(target=shutdown)
    request_started = False
    shutdown_started = False
    try:
        request_thread.start()
        request_started = True
        assert serving.generator.model.first_call.wait(5)
        shutdown_thread.start()
        shutdown_started = True
        assert not request_done.wait(0.1), "실행 중 요청이 종료 중에 취소됐다"
        assert not shutdown_done.wait(0.1), "종료가 실행 중 요청을 기다리지 않았다"
        gate.set()
        request_thread.join(3)
        shutdown_thread.join(3)
        assert not request_thread.is_alive(), "요청 제출이 시간 상한 안에 끝나지 않았다"
        assert not shutdown_thread.is_alive(), "종료 대기가 시간 상한 안에 끝나지 않았다"
        assert "error" not in outcome
        assert "shutdown_error" not in outcome
        assert outcome["result"]["text"]
        assert not serving._worker.is_alive()
    finally:
        gate.set()
        if request_started:
            request_thread.join(3)
        if shutdown_started:
            shutdown_thread.join(3)
        if (
            request_started
            and shutdown_started
            and not request_thread.is_alive()
            and not shutdown_thread.is_alive()
            and serving._worker.is_alive()
        ):
            serving.shutdown(timeout=5)


def test_shutdown_preserves_inflight_request_until_gate_release():
    _run_isolated(_shutdown_preserves_scenario)


def test_preemption_is_recorded_and_outputs_are_preserved():
    gate = threading.Event()
    serving = _make_serving(
        max_batch=3,
        num_blocks=24,
        block_size=2,
        preempt_on_pressure=True,
        admission="current",
        generator=_Generator(gate=gate),
    )
    requests = [
        ([1, 2, 3, 4], 20),
        ([5, 6], 20),
        ([7], 16),
    ]
    results = [None] * len(requests)
    errors = []

    def submit(index, prompt_ids, output_len):
        try:
            results[index] = serving.submit(prompt_ids, output_len)
        except Exception as exc:  # noqa: BLE001 - 시험이 요청별 오류를 기록한다
            errors.append(exc)

    # 선점 콜백이 끝난 직후의 캐시·블록 상태를 직접 관찰한다. 종료 시 일괄
    # 정리에만 의존하면 선점 직후 반환 실패를 놓을 수 있다.
    allocator = serving.engine._allocator
    original_on_preempt = serving.scheduler._on_preempt
    observations = []
    observation_lock = threading.Lock()

    def observed_on_preempt(request):
        cache = serving.engine.caches.get(request.id)
        held_before = tuple(cache.block_table) if cache is not None else ()
        original_on_preempt(request)
        observation = {
            "request_id": request.id,
            "had_cache": cache is not None,
            "blocks_before": held_before,
            "cache_after": request.id in serving.engine.caches,
            "still_held_after": tuple(
                bid for bid in held_before if allocator.refcount(bid) > 0
            ),
            "not_free_after": tuple(
                bid for bid in held_before if not allocator.is_free(bid)
            ),
        }
        with observation_lock:
            observations.append(observation)

    serving.scheduler._on_preempt = observed_on_preempt
    threads = [
        threading.Thread(target=submit, args=(index, prompt, output_len))
        for index, (prompt, output_len) in enumerate(requests)
    ]
    try:
        for thread in threads:
            thread.start()
        assert serving.generator.model.first_call.wait(5)
        deadline = time.monotonic() + 5
        while len(serving._jobs) < len(requests) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(serving._jobs) == len(requests)
        gate.set()
        for thread in threads:
            thread.join(30)
        assert not any(thread.is_alive() for thread in threads)
        with observation_lock:
            observed = list(observations)
        assert observed, "선점 콜백이 한 번도 호출되지 않았다"
        assert any(
            item["had_cache"] and item["blocks_before"] for item in observed
        ), "관찰된 선점에 캐시·블록 보유 기록이 없다"
        for item in observed:
            assert not item["cache_after"], (
                f"선점 요청 {item['request_id']}의 엔진 캐시가 "
                "콜백 직후에도 남아 있다"
            )
            assert not item["still_held_after"], (
                f"선점 요청 {item['request_id']}의 블록 "
                f"{item['still_held_after']}이 콜백 직후에도 참조된다"
            )
            assert not item["not_free_after"], (
                f"선점 요청 {item['request_id']}의 블록 "
                f"{item['not_free_after']}이 콜백 직후 free 목록에 없다"
            )
        assert not errors
        assert all(result["text"] for result in results)
        assert serving.registry.get(M.NUM_PREEMPTIONS_TOTAL).value > 0
    finally:
        gate.set()
        serving.shutdown()


def test_request_larger_than_pool_fails_only_itself():
    serving = _make_serving(num_blocks=1, block_size=2)
    errors = []
    try:
        with pytest.raises(ValueError) as exc_info:
            serving.submit([1, 2, 3, 4], 2)
        message = str(exc_info.value)
        assert "블록" in message, f"거절 오류에 블록 언급이 없다: {message}"
        assert "풀" in message, f"거절 오류에 풀 언급이 없다: {message}"
        errors.append(exc_info.value)
        # 조기 거절된 요청은 스케줄 작업 목록에 남지 않는다.
        assert not serving._jobs
        assert not serving._jobs_by_request
        result = serving.submit([5], 1)
        assert result["text"]
        assert errors
    finally:
        serving.shutdown()


def test_schema_request_gets_400_with_reason():
    serving = _make_serving()
    try:
        with _running_server(serving) as (base, _httpd):
            status, body = _post(base, {
                "prompt_ids": [1, 2, 3],
                "output_len": 1,
                "schema": {"type": "integer"},
            })
            assert status == 400
            assert body.get("error")
            assert "schema" in body["error"].lower() or "배치" in body["error"]
    finally:
        if serving._worker.is_alive():
            serving.shutdown(timeout=5)


def test_batch_ttft_includes_time_waiting_for_an_arrived_request():
    gate = threading.Event()
    serving = _make_serving(generator=_Generator(gate=gate), metrics_enabled=True)
    results = {}

    def submit(slot, prompt_ids):
        try:
            results[slot] = serving.submit(prompt_ids, 2)
        except Exception as exc:  # noqa: BLE001 - 시험이 요청별 오류를 기록한다
            results[slot] = exc

    first = threading.Thread(target=submit, args=("first", _PROMPT_FIRST))
    second = threading.Thread(target=submit, args=("second", _PROMPT_SECOND))
    try:
        first.start()
        assert serving.generator.model.first_call.wait(5)
        second.start()
        time.sleep(0.15)
        gate.set()
        first.join(10)
        second.join(10)
        assert not first.is_alive()
        assert not second.is_alive()
        assert not isinstance(results["second"], Exception)
        assert results["second"]["ttft_s"] >= 0.1
    finally:
        gate.set()
        first.join(5)
        second.join(5)
        serving.shutdown(timeout=5)


def test_metrics_ttft_and_shutdown_use_ch16_contract():
    serving = _make_serving(metrics_enabled=True)
    try:
        result = serving.submit([1, 2, 3], 2)
        assert result["ttft_s"] >= 0.0
        text = serving.registry.render()
        for name in (
            M.REQUESTS_STARTED_TOTAL,
            M.REQUESTS_COMPLETED_TOTAL,
            M.QUEUE_LENGTH,
            M.KV_CACHE_USAGE,
            M.NUM_PREEMPTIONS_TOTAL,
            M.TTFT_HISTOGRAM,
        ):
            assert name in text
        assert f"{M.TTFT_HISTOGRAM}_count 1" in text
        assert serving.registry.get(M.REQUESTS_STARTED_TOTAL).value == 1
        assert serving.registry.get(M.REQUESTS_COMPLETED_TOTAL).value == 1
        assert 0.0 <= serving.registry.get(M.KV_CACHE_USAGE).value <= 1.0
        assert serving.registry.get(M.NUM_PREEMPTIONS_TOTAL).value == 0
        serving.shutdown()
        assert not serving._worker.is_alive()
        assert serving.registry.get(M.QUEUE_LENGTH).value == 0
        assert not serving._jobs
    finally:
        if serving._worker.is_alive():
            serving.shutdown(timeout=5)
