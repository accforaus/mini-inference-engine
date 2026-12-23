"""도착률 스윕: 목표 도착률별로 포화 지점을 찾는다.

각 도착률마다:
- 같은 트레이스를 기준 도착률 대비 목표 도착률 비율로 압축해 개방 루프로 재생한다.
- 서버 지표를 받는다: 처리량, TTFT p95(서버 로그 기준과 히스토그램 보간 기준을
  나란히 놓고 두 값이 같은지를 확인한다), KV 캐시 사용률 최댓값, 선점 수, 대기열 최댓값.
- 히스토그램 분위는 관측값을 다시 보지 않고 bucket 경계와 누적 개수만으로도
  계산할 수 있다는 것(ch16 본문)을 보이는 열이다.

엔진은 기본으로 GenerationEngine(smollm2-135m, CPU, 스레드 고정)을 쓴다.
시험은 engine_factory로 stub 생성기를 주입한다.
"""

from __future__ import annotations

import sys
import threading
import time

from bench import loadgen, trials
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count
from mie import stats
from mie.engine.api import GenerationEngine, ServingEngine, make_server
from mie.report import write_table
from sim.histogram_quantile import histogram_quantile

SATURATION_COLUMNS = [
    "rate", "n", "completed", "errors", "throughput_req_s",
    "p95_ttft_ms_log", "p95_ttft_ms_hist",
    "kv_cache_usage_max", "num_preemptions", "queue_length_max",
    "threads",
]


def parse_rates(text):
    """"1,2,4" 같은 목록을 [1.0, 2.0, 4.0]으로. 빈 항목·0·음수·숫아가 아니면 오류."""
    rates = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            raise ValueError(f"빈 도착률 항목: {text!r}")
        try:
            rate = float(token)
        except ValueError as exc:
            raise ValueError(f"도착률이 수가 아니다: {token!r}") from exc
        if rate <= 0:
            raise ValueError(f"도착률은 0보다 커야 한다: {rate}")
        rates.append(rate)
    if not rates:
        raise ValueError(f"도착률이 없다: {text!r}")
    return rates


def _hist_p95_ms(histogram) -> float | None:
    """히스토그램 누적 개수만으로 TTFT p95를 계산한다(관측값 재계산 없음)."""
    bounds = list(histogram.bounds) + [float("inf")]
    counts = [count for _, count in histogram.bucket_counts()]
    if histogram.total == 0:
        return None
    quantile = histogram_quantile(0.95, bounds, counts)
    if quantile != quantile:  # NaN
        return None
    return quantile * 1000.0


def run_sweep(trace_path, rates, *, engine_factory=None, threads=DEFAULT_THREADS):
    """도착률별 행 목록(SATURATION_COLUMNS 키)을 돌려준다. 도착률마다 서버를 새로 띄운다."""
    with pinned_threads(threads):
        return _run_sweep(trace_path, rates, engine_factory=engine_factory, threads=threads)


def _run_sweep(trace_path, rates, *, engine_factory, threads):
    meta = loadgen.thread_metadata(threads)
    if engine_factory is None:
        engine_factory = lambda: GenerationEngine()  # noqa: E731

    header, requests = loadgen.load_trace(trace_path)
    base_rate = header.get("rate")
    rows = []
    for rate in rates:
        serving = ServingEngine(engine_factory(), metrics_enabled=True)
        httpd = make_server(serving, "127.0.0.1", 0)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        host, port = httpd.server_address
        url = f"http://{host}:{port}"

        scaled = loadgen.scale_arrivals(requests, base_rate=base_rate, target_rate=rate)
        peak = {"kv": 0.0, "queue": 0.0}
        stop = threading.Event()

        def poll():
            while not stop.is_set():
                peak["kv"] = max(peak["kv"], serving.kv_gauge.value)
                peak["queue"] = max(peak["queue"], serving.queue_gauge.value)
                time.sleep(0.002)

        poller = threading.Thread(target=poll, daemon=True)
        poller.start()
        results, elapsed = loadgen.replay(scaled, url)
        stop.set()
        poller.join(timeout=2)
        # 마지막 표본(재생이 끝난 뒤의 게이지 값도 최댓값에 포함한다)
        peak["kv"] = max(peak["kv"], serving.kv_gauge.value)
        peak["queue"] = max(peak["queue"], serving.queue_gauge.value)

        summary = loadgen.summarize_results(results, elapsed)
        ttft_ns = [round(r["ttft_s"] * 1e9) for r in results
                   if r["ok"] and r["ttft_s"] is not None]
        p95_log = None
        if len(ttft_ns) >= stats.P95_MIN_N:
            p95_log = stats.summarize(ttft_ns).p95 / 1e6

        rows.append({
            "rate": rate,
            "n": summary["n"],
            "completed": summary["completed"],
            "errors": summary["errors"],
            "throughput_req_s": summary["throughput_req_s"],
            "p95_ttft_ms_log": p95_log,
            "p95_ttft_ms_hist": _hist_p95_ms(serving.ttft),
            "kv_cache_usage_max": peak["kv"],
            "num_preemptions": int(serving.preemptions.value),
            "queue_length_max": peak["queue"],
            "threads": meta["threads"],
            "thread_env": meta["thread_env"],
        })
        httpd.shutdown()
        thread.join()
        try:
            serving.shutdown()
        finally:
            httpd.server_close()
    return rows


def main(trace, rates_text, table_out=None, threads=DEFAULT_THREADS):
    """스윕 진입점. 성공 0, 입력 오류 1."""
    try:
        rates = parse_rates(rates_text)
    except ValueError as exc:
        print(f"도착률을 읽을 수 없다: {exc}", file=sys.stderr)
        return 1
    try:
        rows = run_sweep(trace, rates, threads=threads)
    except loadgen.LoadgenError as exc:
        print(f"트레이스를 읽을 수 없다: {exc}", file=sys.stderr)
        return 1
    for row in rows:
        print(row)
    if table_out is not None:
        try:
            thread_env = (
                rows[0]["thread_env"] if rows
                else loadgen.thread_metadata(threads)["thread_env"]
            )
            path = write_table(
                table_out, [{"name": name} for name in SATURATION_COLUMNS],
                [[row[name] for name in SATURATION_COLUMNS] for row in rows],
                {"thread_env": thread_env},
            )
        except (ValueError, OSError) as exc:
            print(f"표를 쓸 수 없다: {exc}", file=sys.stderr)
            return 1
        print(f"표: {path}")
    return 0


def _cli(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="ch16 도착률 스윕(도착률별 포화 신호 표)")
    parser.add_argument("--trace", default="bench/traces/ch08.jsonl",
                        help="트레이스 파일(bench/traces/*.jsonl)")
    parser.add_argument("--rates", default="1,2,4", help="쉼표로 끊은 목표 도착률 목록")
    parser.add_argument("--table-out", default=None,
                        help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                        help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    trials.add_argument(parser)
    args = parser.parse_args(argv)
    if args.trials != 1:
        return trials.run_command(_cli, argv, args, parser)
    return main(args.trace, args.rates, table_out=args.table_out, threads=args.threads)


if __name__ == "__main__":
    sys.exit(_cli())
