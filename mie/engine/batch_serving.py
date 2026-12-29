"""온라인 HTTP 요청을 연속 스케줄러와 오프라인 엔진으로 실행하는 배칭 엔진."""

from __future__ import annotations

import queue
import threading
import time

from mie import metrics as M
from mie.engine.offline import _OfflineEngine
from mie.engine.request import FINISHED, Request
from mie.engine.scheduler import ContinuousScheduler
from mie.kv.block_allocator import NoFreeBlocksError

__all__ = ["BatchServingEngine"]


class _BatchJob:
    __slots__ = (
        "request", "arrival_ns", "first_ns", "done", "result", "error",
        "on_token", "schema",
    )

    def __init__(self, request, arrival_ns, on_token=None, schema=None):
        self.request = request
        self.arrival_ns = arrival_ns
        self.first_ns = None
        self.done = threading.Event()
        self.result = None
        self.error = None
        self.on_token = on_token
        self.schema = schema


class BatchServingEngine:
    """도착한 요청을 매 iteration에 다시 스케줄하는 온라인 배칭 엔진.

    모델 forward와 KV 할당은 기존 ``_OfflineEngine``에 맡기고, 이 클래스는
    요청 콜백·도착 시각·지표·종료만 온라인 서버 규칙에 맞춰 처리한다.
    """

    def __init__(
        self, generator, *, max_batch: int, kv: str = "paged", block_size: int = 16,
        num_blocks: int, prefix_cache: bool = False, chunked_prefill: bool = False,
        token_budget: int | None = None, preempt_on_pressure: bool = False,
        admission: str = "final", metrics_enabled: bool = True, registry=None,
    ):
        if type(max_batch) is not int or max_batch < 2:
            raise ValueError(f"배치 서빙은 max_batch가 2 이상이어야 한다: {max_batch!r}")
        if kv != "paged":
            raise ValueError(f"배치 서빙에는 --kv paged가 필요하다: {kv!r}")
        if type(block_size) is not int or block_size < 1:
            raise ValueError(f"block_size는 1 이상의 int여야 한다: {block_size!r}")
        if type(num_blocks) is not int or num_blocks < 1:
            raise ValueError(f"num_blocks는 1 이상의 int여야 한다: {num_blocks!r}")
        if not isinstance(prefix_cache, bool):
            raise TypeError(f"prefix_cache는 bool이어야 한다: {prefix_cache!r}")
        if not isinstance(chunked_prefill, bool):
            raise TypeError(f"chunked_prefill은 bool이어야 한다: {chunked_prefill!r}")
        if token_budget is not None and not chunked_prefill:
            raise ValueError("token_budget은 chunked_prefill과 함께만 쓸 수 있다")
        if chunked_prefill and token_budget is None:
            token_budget = 256
        if token_budget is not None and (
            type(token_budget) is not int or token_budget < 1
        ):
            raise ValueError(f"token_budget은 1 이상의 int이거나 None이어야 한다: {token_budget!r}")

        model = getattr(generator, "model", None)
        if model is None:
            raise ValueError("배치 서빙 생성기에는 model이 필요하다")
        self.generator = generator
        self.max_batch = max_batch
        self.kv = kv
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.metrics_enabled = metrics_enabled
        self.registry = registry if registry is not None else M.Registry()
        self._queue = queue.Queue()
        self._shutdown = threading.Event()
        self._submit_lock = threading.Lock()
        self._jobs = set()
        self._jobs_by_request = {}
        self._next_request_id = 0

        self.engine = _OfflineEngine(
            model, kv=kv, block_size=block_size, num_blocks=num_blocks,
            prefix_cache=prefix_cache,
            token_budget=token_budget if chunked_prefill else None,
        )
        self.scheduler = ContinuousScheduler(
            max_batch=max_batch,
            kv_budget=num_blocks * block_size,
            kv_bytes_per_token=None,
            block_size=block_size,
            kv=kv,
            preempt_on_pressure=preempt_on_pressure,
            admission=admission,
            on_preempt=self._on_preempt,
        )

        self.started = M.Counter(M.REQUESTS_STARTED_TOTAL, M.STARTED_HELP)
        self.completed = M.Counter(M.REQUESTS_COMPLETED_TOTAL, M.COMPLETED_HELP)
        self.queue_gauge = M.Gauge(M.QUEUE_LENGTH, M.QUEUE_LENGTH_HELP)
        self.kv_gauge = M.Gauge(M.KV_CACHE_USAGE, M.KV_CACHE_USAGE_HELP)
        self.preemptions = M.Counter(M.NUM_PREEMPTIONS_TOTAL, M.PREEMPTIONS_HELP)
        self.ttft = M.ClassicHistogram(M.TTFT_HISTOGRAM, M.TTFT_HELP, M.TTFT_BUCKETS_S)
        for metric in (
            self.started, self.completed, self.queue_gauge, self.kv_gauge,
            self.preemptions, self.ttft,
        ):
            self.registry.register(metric)

        self._worker = threading.Thread(
            target=self._run, name="batch-serving-worker", daemon=True,
        )
        self._worker.start()

    # -- 요청 접수 -----------------------------------------------------------

    def _required_blocks(self, prompt_ids, output_len):
        length = len(prompt_ids) + output_len
        return (length + self.block_size - 1) // self.block_size

    def submit(self, prompt_ids, output_len, *, on_token=None, schema=None):
        if schema is not None:
            raise ValueError("배치 서빙은 schema 요청을 지원하지 않는다")
        prompt_ids = list(prompt_ids)
        output_len = int(output_len)
        with self._submit_lock:
            if self._shutdown.is_set():
                raise RuntimeError("엔진이 내보내진 상태다")
            arrival_ns = time.monotonic_ns()
            request = Request(
                self._next_request_id, arrival_ns / 1e9, prompt_ids, output_len,
            )
            self._next_request_id += 1
            job = _BatchJob(request, arrival_ns, on_token, schema)
            self._jobs.add(job)
            self._jobs_by_request[request.id] = job
            self.started.inc()
            if self._required_blocks(prompt_ids, output_len) > self.num_blocks:
                job.error = ValueError(
                    f"요청 {request.id}가 필요로 하는 블록 수가 풀이 담을 수 없다"
                )
                job.done.set()
                self._jobs.discard(job)
                self._jobs_by_request.pop(request.id, None)
            else:
                self._queue.put(job)
            self.queue_gauge.set(self._queue.qsize() + len(self.scheduler.waiting))
        job.done.wait()
        if job.error is not None:
            raise job.error
        return job.result

    def _accept_locked(self, job):
        if job.done.is_set():
            self._jobs.discard(job)
            self._jobs_by_request.pop(job.request.id, None)
            return
        if self._shutdown.is_set():
            self._cancel_locked(job)
            return
        try:
            self.scheduler.submit(job.request)
        except Exception as exc:  # noqa: BLE001 - 잘못된 요청 하나만 실패시킨다
            self._fail_locked(job, exc)

    def _drain_arrivals(self):
        with self._submit_lock:
            while True:
                try:
                    job = self._queue.get_nowait()
                except queue.Empty:
                    break
                if job is not None:
                    self._accept_locked(job)
            self.queue_gauge.set(self._queue.qsize() + len(self.scheduler.waiting))

    def _cancel_locked(self, job):
        if not job.done.is_set():
            job.error = RuntimeError("엔진 종료로 요청이 취소됐다")
            job.done.set()
        self._jobs.discard(job)
        self._jobs_by_request.pop(job.request.id, None)

    def _cancel_all(self):
        with self._submit_lock:
            for job in list(self._jobs):
                self._cancel_locked(job)
            self._jobs_by_request.clear()
            self.scheduler.running.clear()
            self.scheduler.waiting.clear()
            self.queue_gauge.set(0)

    def _cancel_waiting_locked(self):
        """아직 실행에 들어가지 않은 작업만 종료로 취소한다."""
        running_ids = {request.id for request in self.scheduler.running}
        for job in list(self._jobs):
            if job.request.id in running_ids:
                continue
            self._cancel_locked(job)
            self.scheduler.waiting[:] = [
                request for request in self.scheduler.waiting
                if request.id != job.request.id
            ]
        self.queue_gauge.set(self._queue.qsize() + len(self.scheduler.waiting))

    def _cleanup_engine(self):
        for request_id in list(self.engine.caches):
            try:
                self.engine.release(request_id)
            except Exception:  # noqa: BLE001 - 종료 시 남은 캐시를 모두 해제한다
                pass
        self.scheduler.running.clear()
        self.scheduler.waiting.clear()

    # -- 콜백·결과·오류 ------------------------------------------------------

    def _on_preempt(self, request):
        had_cache = request.id in self.engine.caches
        self.engine.release(request.id)
        if had_cache:
            self.scheduler.recomputed_tokens += (
                len(request.prompt_ids) + len(request.generated)
            )
        # 선점 지표는 metrics_enabled와 관계없이 내부 계약을 확인한다.
        self.preemptions.inc()

    def _update_kv_gauge(self):
        allocator = getattr(self.engine, "_allocator", None)
        if allocator is None:
            self.kv_gauge.set(0.0)
            return
        used = len(allocator.usage())
        self.kv_gauge.set(min(1.0, used / self.num_blocks))

    def _update_queue_gauge(self):
        with self._submit_lock:
            self.queue_gauge.set(self._queue.qsize() + len(self.scheduler.waiting))

    def _fail_locked(self, job, error):
        request = job.request
        if not job.done.is_set():
            job.error = error
            job.done.set()
        self._jobs.discard(job)
        self._jobs_by_request.pop(request.id, None)
        self.scheduler.running[:] = [
            item for item in self.scheduler.running if item.id != request.id
        ]
        self.scheduler.waiting[:] = [
            item for item in self.scheduler.waiting if item.id != request.id
        ]
        request.status = FINISHED
        try:
            self.engine.release(request.id)
        except Exception:  # noqa: BLE001 - 실패 요청의 캐시 정리를 이어간다
            pass
        self.queue_gauge.set(self._queue.qsize() + len(self.scheduler.waiting))

    def _fail_job(self, job, error):
        with self._submit_lock:
            self._fail_locked(job, error)

    def _fail_batch(self, batch, error):
        with self._submit_lock:
            for request in batch:
                job = self._jobs_by_request.get(request.id)
                if job is not None:
                    self._fail_locked(job, error)

    def _complete_job(self, job, request):
        end_ns = time.monotonic_ns()
        first_ns = job.first_ns if job.first_ns is not None else end_ns
        ttft_s = M.ttft_seconds(job.arrival_ns, first_ns)
        text = self.generator.tokenizer.decode(request.generated)
        result = {
            "text": text,
            "ttft_s": ttft_s,
            "e2e_s": (end_ns - job.arrival_ns) / 1e9,
        }
        with self._submit_lock:
            if job.done.is_set():
                return
            self._update_kv_gauge()
            if self.metrics_enabled:
                self.ttft.observe(ttft_s)
                self.completed.inc()
            job.result = result
            job.done.set()
            self._jobs.discard(job)
            self._jobs_by_request.pop(request.id, None)
            self.queue_gauge.set(self._queue.qsize() + len(self.scheduler.waiting))

    # -- 작업자 --------------------------------------------------------------

    def _recover_allocation(self, batch, signature, deferred, failed_signatures):
        for request in batch:
            if request.id in self.engine.caches:
                self.scheduler.recomputed_tokens += (
                    len(request.prompt_ids) + len(request.generated)
                )
            self.engine.release(request.id)
        preempted = self.scheduler.preempt_latest()
        if preempted is None or signature in failed_signatures:
            return False
        failed_signatures.add(signature)
        deferred.add(preempted.id)
        return True

    def _fail_stuck_waiting(self):
        with self._submit_lock:
            for request in list(self.scheduler.waiting):
                job = self._jobs_by_request.get(request.id)
                if job is not None:
                    self._fail_locked(
                        job, RuntimeError("KV 예산이 부족해 요청을 끝낼 수 없다"),
                    )

    def _run(self):
        deferred = set()
        failed_signatures = set()
        try:
            while True:
                if self._shutdown.is_set():
                    self._drain_arrivals()
                    with self._submit_lock:
                        self._cancel_waiting_locked()
                    if not self.scheduler.running:
                        self._cleanup_engine()
                        self.queue_gauge.set(0)
                        return
                else:
                    self._drain_arrivals()
                    if self._shutdown.is_set():
                        continue
                with self._submit_lock:
                    if not self.scheduler.running:
                        deferred.clear()
                    batch = self.scheduler.schedule(skip=frozenset(deferred))
                    if not batch and deferred and not self.scheduler.running:
                        deferred.clear()
                        batch = self.scheduler.schedule()
                if self._shutdown.is_set() and not self.scheduler.running:
                    self._cleanup_engine()
                    self.queue_gauge.set(0)
                    return
                self._update_queue_gauge()
                if not batch:
                    if self.scheduler.waiting and not self.scheduler.running:
                        self._fail_stuck_waiting()
                    try:
                        item = self._queue.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    if item is not None:
                        with self._submit_lock:
                            self._accept_locked(item)
                    continue

                signature = tuple(request.id for request in batch)
                try:
                    chosen = self.engine.step(batch)
                except NoFreeBlocksError:
                    if self._recover_allocation(
                        batch, signature, deferred, failed_signatures,
                    ):
                        continue
                    self._fail_batch(
                        batch, RuntimeError("KV 예산이 부족해 요청을 끝낼 수 없다"),
                    )
                    continue
                except Exception as exc:  # noqa: BLE001 - 작업자를 끝내지 않고 요청을 실패시킨다
                    self._fail_batch(batch, exc)
                    continue
                failed_signatures.clear()
                self._update_kv_gauge()

                for request in batch:
                    if request.id not in chosen:
                        continue
                    with self._submit_lock:
                        job = self._jobs_by_request.get(request.id)
                    if job is None or job.done.is_set():
                        continue
                    token = chosen[request.id]
                    now = time.monotonic_ns()
                    if job.first_ns is None:
                        job.first_ns = now
                    try:
                        if job.on_token is not None:
                            job.on_token(token)
                    except Exception as exc:  # noqa: BLE001 - 클라이언트 오류는 해당 요청만 취소한다
                        self._fail_job(job, exc)
                        continue
                    if len(request.generated) >= request.output_len:
                        try:
                            self._complete_job(job, request)
                        except Exception as exc:  # noqa: BLE001
                            self._fail_job(job, exc)
                self._update_queue_gauge()
        finally:
            self._cancel_all()
            self._cleanup_engine()
            self.queue_gauge.set(0)

    def shutdown(self, timeout: float = 60.0):
        with self._submit_lock:
            if not self._shutdown.is_set():
                self._shutdown.set()
                self._queue.put(None)
            self._cancel_waiting_locked()
        self._worker.join(timeout)
        if self._worker.is_alive():
            self._cancel_all()
            raise TimeoutError("엔진 종료 상한 안에 작업자가 끝나지 않았습니다")
