"""도착률 스윕: 목표 도착률별로 포화 지점을 찾는다.

각 도착률마다:
- 같은 트레이스를 기준 도착률 대비 목표 도착률 비율로 압축해 개방 루프로 재생한다.
- 서버 지표를 받는다: 처리량, TTFT p95(리플레이 로그 기준과 히스토그램 보간 기준을
  나란히 놓고 두 값이 같은지를 확인한다), 대기열 최댓값.
- 히스토그램 분위는 관측값을 다시 보지 않고 bucket 경계와 누적 개수만으로도
  계산할 수 있다는 것(ch16 본문)을 보이는 열이다.

엔진은 기본으로 GenerationEngine(smollm2-135m, CPU, 스레드 고정)을 쓴다.
시험은 engine_factory로 stub 생성기를 주입한다.
"""

from __future__ import annotations

import math
import sys
import threading
import time

from bench import loadgen, sysinfo, trials
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count
from mie import stats
from mie.engine.api import GenerationEngine, ServingEngine, make_server
from mie.report import write_table
from sim.histogram_quantile import histogram_quantile

SATURATION_COLUMNS = [
    "rate", "n", "completed", "errors", "throughput_req_s",
    "p95_ttft_ms_log", "p95_ttft_ms_hist", "queue_length_max", "threads",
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


def _hist_p95_result(histogram) -> tuple[float | None, str | None]:
    """TTFT p95 값과 null 사유를 함께 돌려준다."""
    if histogram.total == 0:
        return None, "empty histogram"
    pairs = histogram.bucket_counts()
    rank = 0.95 * histogram.total
    selected = next(
        (index for index, (_bound, count) in enumerate(pairs) if count >= rank),
        None,
    )
    if selected is None:
        return None, "rank does not reach any bucket"
    if math.isinf(pairs[selected][0]):
        return None, "+Inf bucket"
    quantile = histogram_quantile(
        0.95,
        [bound for bound, _count in pairs],
        [count for _bound, count in pairs],
    )
    if math.isnan(quantile):
        return None, "undefined interpolation"
    return quantile * 1000.0, None


def _hist_p95_ms(histogram) -> float | None:
    """기존 호출 호환을 위해 _hist_p95_result 중 값만 돌려준다."""
    value, _reason = _hist_p95_result(histogram)
    return value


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
        peak = {"queue": 0.0}
        stop = threading.Event()

        def poll():
            while not stop.is_set():
                peak["queue"] = max(peak["queue"], serving.queue_gauge.value)
                time.sleep(0.002)

        poller = threading.Thread(target=poll, daemon=True)
        poller.start()
        results, elapsed = loadgen.replay(scaled, url)
        stop.set()
        poller.join(timeout=2)
        # 마지막 표본(재생이 끝난 뒤의 게이지 값도 최댓값에 포함한다)
        peak["queue"] = max(peak["queue"], serving.queue_gauge.value)

        summary = loadgen.summarize_results(results, elapsed)
        ttft_ns = [round(r["ttft_s"] * 1e9) for r in results
                   if r["ok"] and r["ttft_s"] is not None]
        p95_log = None
        p95_null_reasons = []
        if len(ttft_ns) < stats.P95_MIN_N:
            p95_null_reasons.append({
                "column": "p95_ttft_ms_log",
                "reason": "fewer than P95_MIN_N successful TTFT samples",
            })
        else:
            log_p95 = stats.summarize(ttft_ns).p95
            if log_p95 is None:
                p95_null_reasons.append({
                    "column": "p95_ttft_ms_log",
                    "reason": "undefined log p95",
                })
            else:
                p95_log = log_p95 / 1e6
        p95_hist, hist_reason = _hist_p95_result(serving.ttft)
        if hist_reason is not None:
            p95_null_reasons.append({
                "column": "p95_ttft_ms_hist",
                "reason": hist_reason,
            })

        rows.append({
            "rate": rate,
            "n": summary["n"],
            "completed": summary["completed"],
            "errors": summary["errors"],
            "throughput_req_s": summary["throughput_req_s"],
            "p95_ttft_ms_log": p95_log,
            "p95_ttft_ms_hist": p95_hist,
            "queue_length_max": peak["queue"],
            "threads": meta["threads"],
            "thread_env": meta["thread_env"],
            "p95_null_reasons": p95_null_reasons,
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
    server_load = {}
    try:
        server_load["start"] = sysinfo.server_load_snapshot()
        rows = run_sweep(trace, rates, threads=threads)
        server_load["end"] = sysinfo.server_load_snapshot()
    except loadgen.LoadgenError as exc:
        print(f"트레이스를 읽을 수 없다: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"서버 부하를 읽을 수 없다: {exc}", file=sys.stderr)
        return 1
    for row in rows:
        print(row)
    if table_out is not None:
        try:
            thread_env = (
                rows[0]["thread_env"] if rows
                else loadgen.thread_metadata(threads)["thread_env"]
            )
            p95_null_reasons = [
                {"rate": row["rate"], **reason}
                for row in rows
                for reason in row.get("p95_null_reasons", [])
            ]
            path = write_table(
                table_out, [{"name": name} for name in SATURATION_COLUMNS],
                [[row[name] for name in SATURATION_COLUMNS] for row in rows],
                {
                    "thread_env": thread_env,
                    "p95_null_reasons": p95_null_reasons,
                    "server_load": server_load,
                },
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
        return trials.run_command(
            _cli, argv, args, parser, merge_ch16_meta=True,
        )
    return main(args.trace, args.rates, table_out=args.table_out, threads=args.threads)


if __name__ == "__main__":
    sys.exit(_cli())
