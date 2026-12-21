"""개방 루프 부하 생성기: 트레이스 도착 시각 그대로 POST /generate를 보낸다.

- 개방 루프: 요청의 출발 시각은 오직 트레이스의 도착 시각이다. 이전 요청이
  끝났는지와 관계 없이 보낸다(closed 루프와의 차이, vLLM bench도 같은 방식).
- 트레이스 형식은 ch08이 만든 bench/traces/*.jsonl과 같다: 첫 줄은 생성 요약
 (generator·rate 등), 그다음이 요청 한 줄({"id", "arrival", "output_len", "prompt_ids"}).
- 도착률 스윕: 트레이스 arrival에 기준 도착률 대비 목표 도착률 비율을 곱한다.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from bench.threads import (
    DEFAULT_THREADS,
    pinned_threads,
    thread_metadata as _common_thread_metadata,
)
from mie import stats
from mie.report import write_table

LOADGEN_COLUMNS = ["n", "completed", "errors", "throughput_req_s", "p50_ttft_ms", "p95_ttft_ms",
                   "threads"]

# 스레드 수를 조이는 환경 변수(지시서: 측정 명령은 스레드 수를 고정하고 결과에 기록한다).
THREAD_ENV_KEYS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                   "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


class LoadgenError(Exception):
    """트레이스 읽기·검증 실패."""


def thread_metadata(threads=DEFAULT_THREADS):
    """공통 메타데이터를 ch16의 threads·thread_env 출력 형태에 맞춰 돌려준다."""
    meta = _common_thread_metadata(threads)
    return {
        "threads": meta["threads"],
        "thread_env": {key: meta["env"].get(key) for key in THREAD_ENV_KEYS},
    }


def load_trace(path):
    """트레이스 파일을 읽어 (header, requests)로 돌려준다. 형식이 틀리면 LoadgenError."""
    path = Path(path)
    if not path.is_file():
        raise LoadgenError(f"트레이스 파일이 없다: {path}")
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise LoadgenError(f"트레이스가 비어 있다: {path}")
    try:
        header = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        raise LoadgenError(f"첫 줄(요약)이 JSON이 아니다: {exc}") from exc
    if not isinstance(header, dict):
        raise LoadgenError("첫 줄(요약)은 객체여야 한다")
    requests = []
    for lineno, line in enumerate(lines[1:], start=2):
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LoadgenError(f"{lineno}번째 줄이 JSON이 아니다: {exc}") from exc
        if not isinstance(req, dict):
            raise LoadgenError(f"{lineno}번째 줄은 객체여야 한다")
        if "id" not in req or "arrival" not in req or "output_len" not in req:
            raise LoadgenError(f"{lineno}번째 줄에 id·arrival·output_len이 필요하다")
        if not isinstance(req["arrival"], (int, float)) or req["arrival"] < 0:
            raise LoadgenError(f"{lineno}번째 줄의 arrival이 0 이상의 수가 아니다")
        if not isinstance(req["output_len"], int) or req["output_len"] < 1:
            raise LoadgenError(f"{lineno}번째 줄의 output_len이 1 이상의 정수가 아니다")
        prompt_ids = req.get("prompt_ids")
        if (not isinstance(prompt_ids, list) or not prompt_ids
                or any(not isinstance(v, int) or isinstance(v, bool) for v in prompt_ids)):
            raise LoadgenError(f"{lineno}번째 줄의 prompt_ids가 1개 이상의 정수 목록이 아니다")
        requests.append(req)
    if not requests:
        raise LoadgenError(f"트레이스에 요청 줄이 없다: {path}")
    return header, requests


def scale_arrivals(requests, base_rate, target_rate):
    """도착 시각을 기준 도착률 대비 목표 도착률 비율로 늘린다(도착률이 두 배면 시각은 절반)."""
    if base_rate is None:
        raise ValueError("트레이스 요약에 기준 도착률(rate)이 없다")
    if target_rate is None or target_rate <= 0:
        raise ValueError(f"목표 도착률은 0보다 커야 한다: {target_rate!r}")
    scale = float(base_rate) / float(target_rate)
    return [{**req, "arrival": req["arrival"] * scale} for req in requests]


def _post_generate(url, req, timeout=60.0):
    body = json.dumps({"prompt_ids": req["prompt_ids"], "output_len": req["output_len"]}
                      ).encode("utf-8")
    request = urllib.request.Request(url.rstrip("/") + "/generate", data=body,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def replay(requests, url):
    """트레이스 도착 시각에 맞춰 요청을 보낸다. (결과 목록, 재생 시간 초)를 돌려준다.

   결과는 트레이스 요청 순서로 돌려준다. 연결 실패는 그 요청만 오류로
    기록하고 재생은 계속한다.
    """
    results: dict[int, dict] = {}
    lock = threading.Lock()
    t0 = time.monotonic()

    def fire(req):
        delay = req["arrival"] - (time.monotonic() - t0)
        if delay > 0:
            time.sleep(delay)
        started = time.monotonic()
        entry = {"id": req["id"], "ok": False, "ttft_s": None, "e2e_s": None, "error": None}
        try:
            response = _post_generate(url, req)
            entry.update(ok=True, ttft_s=response["ttft_s"], e2e_s=response["e2e_s"])
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            entry["error"] = str(exc)
        with lock:
            results[req["id"]] = entry

    threads = [threading.Thread(target=fire, args=(req,), daemon=True) for req in requests]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.monotonic() - t0
    ordered = [results[req["id"]] for req in requests]
    return ordered, elapsed


def summarize_results(results, elapsed_s):
    """완료 수·처리량·TTFT 분위를 요약한다. 표본이 부족하면 분위는 None이다."""
    completed = [r for r in results if r["ok"]]
    ttft_ns = [round(r["ttft_s"] * 1e9) for r in completed if r["ttft_s"] is not None]
    summary = {
        "n": len(results),
        "completed": len(completed),
        "errors": len(results) - len(completed),
        "throughput_req_s": len(completed) / elapsed_s if elapsed_s > 0 else 0.0,
        "p50_ttft_ms": None,
        "p95_ttft_ms": None,
    }
    if len(ttft_ns) >= stats.MEDIAN_MIN_N:
        summarized = stats.summarize(ttft_ns)
        summary["p50_ttft_ms"] = summarized.median / 1e6
        if summarized.p95 is not None:
            summary["p95_ttft_ms"] = summarized.p95 / 1e6
    return summary


def main(trace, url, table_out=None, threads=DEFAULT_THREADS):
    """loadgen 진입점. 성공 0, 트레이스·연결 실패 1."""
    if not url.startswith(("http://", "https://")):
        print(f"url은 http:// 또는 https://여야 한다: {url!r}", file=sys.stderr)
        return 1
    try:
        header, requests = load_trace(trace)
    except LoadgenError as exc:
        print(f"트레이스를 읽을 수 없다: {exc}", file=sys.stderr)
        return 1
    with pinned_threads(threads):
        results, elapsed = replay(requests, url)
        summary = {**summarize_results(results, elapsed), **thread_metadata(threads)}
    print(json.dumps({"trace_rate": header.get("rate"), "elapsed_s": round(elapsed, 3),
                      **summary}, ensure_ascii=False))
    if table_out is not None:
        try:
            path = write_table(
                table_out, [{"name": name} for name in LOADGEN_COLUMNS],
                [[summary[name] for name in LOADGEN_COLUMNS]],
                {"thread_env": summary["thread_env"]},
            )
        except (ValueError, OSError) as exc:
            print(f"표를 쓸 수 없다: {exc}", file=sys.stderr)
            return 1
        print(f"표: {path}")
    if summary["completed"] == 0 and summary["errors"] > 0:
        return 1
    return 0