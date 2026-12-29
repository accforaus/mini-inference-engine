"""ch16 부하 생성기 시험: 개방 루프 트레이스 재생, 도착률 스윕, 지표 수집, 표 형식.

- 개방 루프: 요청은 이전 요청의 완료 여부와 관계 없이 트레이스의 도착 시각에 보낸다.
- 트레이스 형식: 첫 줄은 생성 요약(generator·rate), 그다음이 요청 한 줄
  ({"id", "arrival", "output_len", "prompt_ids"}). ch08이 쓰는 bench/traces 형식과 같다.
- 도착률 스윕: 트레이스 도착 시각을 기준 도착률 대비 목표 도착률 비율로 늘인다.
- 표는 저장소 관례대로 {"columns", "rows"} JSON($EVIDENCE_TABLE_DIR)과 출력 텍스트로 낸다.
"""

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from bench import loadgen
from bench import run_ch16_saturation as saturation
from bench.run_ch16_saturation import SATURATION_COLUMNS, parse_rates, run_sweep
from mie import cli
from mie.generate import CPU_THREADS

ROOT = Path(__file__).resolve().parent.parent


# ── 트레이스 읽기 ─────────────────────────────────────────────────────────────


def _write_trace(path, n, *, rate=2.0, arrival_step=0.05, with_rate=True):
    header = {"generator": "test", "version": 1, "n": n}
    if with_rate:
        header["rate"] = rate
    lines = [json.dumps(header)]
    for i in range(n):
        lines.append(json.dumps({
            "id": i,
            "arrival": round(i * arrival_step, 6),
            "output_len": 4,
            "prompt_ids": [i % 7 + 1, i % 5 + 10],
        }))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestLoadTrace:
    def test_loads_header_and_requests(self, tmp_path):
        path = _write_trace(tmp_path / "t.jsonl", 3)
        header, requests = loadgen.load_trace(path)
        assert header["generator"] == "test"
        assert [r["id"] for r in requests] == [0, 1, 2]
        assert requests[1]["arrival"] == pytest.approx(0.05)
        assert requests[2]["prompt_ids"] == [2 % 7 + 1, 2 % 5 + 10]

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(loadgen.LoadgenError):
            loadgen.load_trace(tmp_path / "none.jsonl")

    def test_header_only_trace_raises(self, tmp_path):
        path = tmp_path / "t.jsonl"
        path.write_text(json.dumps({"generator": "test", "rate": 2.0}) + "\n", encoding="utf-8")
        with pytest.raises(loadgen.LoadgenError):
            loadgen.load_trace(path)

    @pytest.mark.parametrize("bad", [
        {"id": 0, "arrival": 0.0, "output_len": 0, "prompt_ids": [1]},     # 출력 길이 0
        {"id": 0, "arrival": -0.1, "output_len": 1, "prompt_ids": [1]},    # 도착 시각 음수
        {"id": 0, "arrival": 0.0, "output_len": 1, "prompt_ids": []},      # 빈 프롬프트
        {"id": 0, "arrival": 0.0, "output_len": 1},                        # prompt_ids 없음
    ])
    def test_bad_request_lines_raise(self, tmp_path, bad):
        path = tmp_path / "t.jsonl"
        path.write_text(
            json.dumps({"generator": "test", "rate": 2.0}) + "\n" + json.dumps(bad) + "\n",
            encoding="utf-8")
        with pytest.raises(loadgen.LoadgenError):
            loadgen.load_trace(path)

    def test_malformed_json_line_raises(self, tmp_path):
        path = tmp_path / "t.jsonl"
        path.write_text(
            json.dumps({"generator": "test", "rate": 2.0}) + "\n" + "{broken\n",
            encoding="utf-8")
        with pytest.raises(loadgen.LoadgenError):
            loadgen.load_trace(path)


# ── 도착률 스윕: 도착 시각 비율 ───────────────────────────────────────────────


class TestScaleArrivals:
    def test_doubling_rate_halves_arrivals(self):
        requests = [{"id": 0, "arrival": 0.0}, {"id": 1, "arrival": 0.5},
                    {"id": 2, "arrival": 1.0}]
        scaled = loadgen.scale_arrivals(requests, base_rate=2.0, target_rate=4.0)
        assert [r["arrival"] for r in scaled] == [0.0, 0.25, 0.5]

    @pytest.mark.parametrize("bad_target", [0, -1.0])
    def test_nonpositive_target_rate_raises(self, bad_target):
        with pytest.raises(ValueError):
            loadgen.scale_arrivals([{"id": 0, "arrival": 0.0}], base_rate=2.0,
                                   target_rate=bad_target)

    def test_missing_base_rate_raises(self):
        with pytest.raises(ValueError):
            loadgen.scale_arrivals([{"id": 0, "arrival": 0.0}], base_rate=None, target_rate=2.0)


class TestParseRates:
    def test_parses_comma_list(self):
        assert parse_rates("1,2,4") == [1.0, 2.0, 4.0]

    @pytest.mark.parametrize("bad", ["", "0", "-1", "abc", "1,,2"])
    def test_bad_rates_raise(self, bad):
        with pytest.raises(ValueError):
            parse_rates(bad)


# ── 개방 루프 재생: 느린 서버에서도 도착 시각에 보낸다 ─────────────────────────


class _SlowHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        state = self.server.stub_state
        with state["lock"]:
            state["inflight"] += 1
            state["max_inflight"] = max(state["max_inflight"], state["inflight"])
        time.sleep(0.25)
        with state["lock"]:
            state["inflight"] -= 1
        body = json.dumps({"text": "x", "ttft_s": 0.01, "e2e_s": 0.25}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def slow_server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _SlowHandler)
    httpd.stub_state = {"inflight": 0, "max_inflight": 0, "lock": threading.Lock()}
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    host, port = httpd.server_address
    yield f"http://{host}:{port}", httpd.stub_state
    httpd.shutdown()
    httpd.server_close()


class _FastHandler(BaseHTTPRequestHandler):
    """지연 없이 즉시 응답하고 요청 도착 시각(monotonic)을 기록한다."""

    request_queue_size = 64

    def do_POST(self):
        state = self.server.stub_state
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        with state["lock"]:
            state["arrivals"].append(time.monotonic())
        body = json.dumps({"text": "x", "ttft_s": 0.001, "e2e_s": 0.001}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def fast_server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _FastHandler)
    httpd.stub_state = {"arrivals": [], "lock": threading.Lock()}
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    host, port = httpd.server_address
    yield f"http://{host}:{port}", httpd.stub_state
    httpd.shutdown()
    httpd.server_close()


class TestArrivalSpacing:
    def test_replay_preserves_arrival_spacing_on_fast_server(self, fast_server):
        """개방 루프 도착 시각이 서버 실제 도착 간격에 그대로 찍힌다(M4 뮤턴트).

        지연 없는 서버에 rate 40(간격 0.025초)으로 16요청을 보낸다. sleep 단위
        변환이 틀리면(s초인 지연을 ms로 나눠 sleep(delay/1000)) 요청이 거의
        동시로 몰리고 평균 간격이 기대치에서 크게 벗어난다.
        """
        url, state = fast_server
        step = 0.025  # 1/40초
        requests = [{"id": i, "arrival": round(i * step, 6),
                     "output_len": 1, "prompt_ids": [1]} for i in range(16)]
        results, _elapsed = loadgen.replay(requests, url)
        assert all(r["ok"] for r in results)
        arrivals = sorted(state["arrivals"])
        assert len(arrivals) == 16
        gaps = [b - a for a, b in zip(arrivals, arrivals[1:])]
        mean_gap = sum(gaps) / len(gaps)
        assert mean_gap == pytest.approx(step, abs=0.015)


class TestReplay:
    def test_replay_is_open_loop(self, slow_server):
        url, state = slow_server
        requests = [
            {"id": 0, "arrival": 0.0, "output_len": 1, "prompt_ids": [1]},
            {"id": 1, "arrival": 0.05, "output_len": 1, "prompt_ids": [2]},
            {"id": 2, "arrival": 0.1, "output_len": 1, "prompt_ids": [3]},
            {"id": 3, "arrival": 0.15, "output_len": 1, "prompt_ids": [4]},
        ]
        results, elapsed = loadgen.replay(requests, url)
        # 각 요청은 0.25초 걸리지만 도착 시각은 0.15초 안에 모두 지난다.
        # 닫힌 루프였다면 동시 실행이 1이었다.
        assert state["max_inflight"] >= 2
        assert elapsed >= 0.14
        assert [r["ok"] for r in results] == [True] * 4
        assert all(r["ttft_s"] == pytest.approx(0.01) for r in results)

    def test_replay_records_connection_errors(self, tmp_path):
        # 아무도 듣지 않는 포트: 요청마다 오류로 기록되고 재생 자체는 끝난다.
        requests = [{"id": 0, "arrival": 0.0, "output_len": 1, "prompt_ids": [1]}]
        results, _elapsed = loadgen.replay(requests, "http://127.0.0.1:9")
        assert results[0]["ok"] is False
        assert results[0]["error"]


class TestSummarize:
    def _results(self, ttft_s_list, ok=True):
        return [{"id": i, "ok": ok, "ttft_s": t, "e2e_s": t + 0.1, "error": None}
                for i, t in enumerate(ttft_s_list)]

    def test_throughput_and_quantiles(self):
        # 40개 완료, 2초 → 20 req/s. TTFT는 1~40ms: p50 20.5ms, p95 nearest-rank 38ms.
        results = self._results([i * 0.001 for i in range(1, 41)])
        summary = loadgen.summarize_results(results, elapsed_s=2.0)
        assert summary["n"] == 40
        assert summary["completed"] == 40
        assert summary["errors"] == 0
        assert summary["throughput_req_s"] == pytest.approx(20.0)
        assert summary["p50_ttft_ms"] == pytest.approx(20.5)
        assert summary["p95_ttft_ms"] == pytest.approx(38.0)

    def test_few_samples_have_no_median_or_p95(self):
        results = self._results([0.001, 0.002, 0.003])
        summary = loadgen.summarize_results(results, elapsed_s=1.0)
        assert summary["completed"] == 3
        assert summary["p50_ttft_ms"] is None
        assert summary["p95_ttft_ms"] is None

    def test_table_columns(self):
        assert loadgen.LOADGEN_COLUMNS == [
            "n", "completed", "errors", "throughput_req_s", "p50_ttft_ms", "p95_ttft_ms",
            "threads"]

    def test_thread_metadata_records_threads_and_env(self):
        # 지시서: 측정 명령은 스레드 수를 고정하고 결과에 기록한다.
        meta = loadgen.thread_metadata()
        assert isinstance(meta["threads"], int) and meta["threads"] >= 1
        assert set(meta["thread_env"]) == set(loadgen.THREAD_ENV_KEYS)
        for value in meta["thread_env"].values():
            assert value is None or isinstance(value, str)


# ── CLI: 성공 경로(표 쓰기)와 실패 경로 ───────────────────────────────────────


class TestLoadgenCli:
    def test_success_writes_table(self, slow_server, tmp_path, monkeypatch, capsys):
        url, _state = slow_server
        trace = _write_trace(tmp_path / "t.jsonl", 4)
        monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path / "tables"))
        os.makedirs(tmp_path / "tables", exist_ok=True)
        rc = cli.main(["loadgen", "--trace", str(trace), "--url", url,
                       "--table-out", "loadgen.json"])
        assert rc == 0
        # 출력 JSON 요약에도 스레드 수와 스레드 관련 환경이 기록된다.
        printed = json.loads(capsys.readouterr().out.splitlines()[0])
        assert isinstance(printed["threads"], int) and printed["threads"] >= 1
        assert set(printed["thread_env"]) == set(loadgen.THREAD_ENV_KEYS)
        doc = json.loads((tmp_path / "tables" / "loadgen.json").read_text(encoding="utf-8"))
        assert [c["name"] for c in doc["columns"]] == loadgen.LOADGEN_COLUMNS
        assert len(doc["rows"]) == 1
        row = doc["rows"][0]
        assert isinstance(row[loadgen.LOADGEN_COLUMNS.index("threads")], int)
        assert "thread_env" not in loadgen.LOADGEN_COLUMNS
        meta = json.loads((tmp_path / "tables" / "loadgen.json.meta.json").read_text(encoding="utf-8"))
        assert set(meta["thread_env"]) == set(loadgen.THREAD_ENV_KEYS)

    def test_requested_threads_are_applied(self, slow_server, tmp_path, monkeypatch, capsys):
        url, _state = slow_server
        trace = _write_trace(tmp_path / "t.jsonl", 4)
        monkeypatch.setenv("OMP_NUM_THREADS", "64")
        rc = cli.main(["loadgen", "--trace", str(trace), "--url", url, "--threads", "2"])
        assert rc == 0
        printed = json.loads(capsys.readouterr().out.splitlines()[0])
        assert printed["threads"] == 2
        assert printed["thread_env"]["OMP_NUM_THREADS"] == "2"

    def test_cli_forwards_threads_to_loadgen(self, monkeypatch):
        seen = {}

        def fake_main(trace, url, table_out=None, threads=4):
            seen["threads"] = threads
            return 0

        monkeypatch.setattr(loadgen, "main", fake_main)
        rc = cli.main(["loadgen", "--trace", "t.jsonl", "--url", "http://127.0.0.1:9",
                       "--threads", "2"])
        assert rc == 0
        assert seen["threads"] == 2

    def test_missing_trace_argument_exits(self):
        with pytest.raises(SystemExit) as exc:
            cli.main(["loadgen"])
        assert exc.value.code != 0

    def test_missing_trace_file_fails(self, tmp_path):
        rc = cli.main(["loadgen", "--trace", str(tmp_path / "none.jsonl"),
                       "--url", "http://127.0.0.1:9"])
        assert rc == 1

    def test_empty_trace_fails(self, tmp_path):
        trace = tmp_path / "t.jsonl"
        trace.write_text(json.dumps({"generator": "test", "rate": 2.0}) + "\n",
                         encoding="utf-8")
        rc = cli.main(["loadgen", "--trace", str(trace), "--url", "http://127.0.0.1:9"])
        assert rc == 1

    def test_non_http_url_fails(self, tmp_path):
        trace = _write_trace(tmp_path / "t.jsonl", 2)
        rc = cli.main(["loadgen", "--trace", str(trace), "--url", "ftp://example.invalid"])
        assert rc == 1


# ── 포화 스윕: 도착률별 행과 지표 수집(stub 엔진, 모델 없음) ───────────────────


class _InstantGenerator:
    """즉시 완료되는 stub 엔진. KV 사용률 0.5를 돌려준다."""

    def generate(self, prompt_ids, output_len, *, on_first_token=None):
        if on_first_token is not None:
            on_first_token()
        return "stub", 0.5


class TestSaturationSweep:
    def test_script_lists_threads_option(self):
        result = subprocess.run(
            [sys.executable, "-m", "bench.run_ch16_saturation", "--help"],
            capture_output=True, text=True, cwd=ROOT, timeout=120,
        )
        assert result.returncode == 0, result.stderr
        assert "--threads" in result.stdout

    def test_sweep_columns(self):
        assert SATURATION_COLUMNS == [
            "rate", "n", "completed", "errors", "throughput_req_s",
            "p95_ttft_ms_log", "p95_ttft_ms_hist", "queue_length_max",
            "threads",
        ]

    def test_hist_p95_interpolates_within_bucket(self):
        # 결정론적 히스토그램: 경계 (1.0, 2.0], 관측 0.5·0.5·1.5·1.5 → 누적 [2, 4, 4].
        # q=0.95, rank 3.8은 버킷 (1, 2] 안: 1 + 1·(3.8-2)/(4-2) = 1.9초 = 1900ms.
        from bench.run_ch16_saturation import _hist_p95_ms
        from mie import metrics as M
        h = M.ClassicHistogram("mie:ttft_seconds", "TTFT", (1.0, 2.0))
        for v in (0.5, 0.5, 1.5, 1.5):
            h.observe(v)
        assert _hist_p95_ms(h) == pytest.approx(1900.0)

    def test_hist_p95_in_plus_inf_bucket_returns_none(self):
        # 관측 0.5·0.5·1.5·3.0 → 누적 [2, 3, 4]. rank 3.8은 +Inf 버킷이므로 null이다.
        from bench.run_ch16_saturation import _hist_p95_ms, _hist_p95_result
        from mie import metrics as M
        h = M.ClassicHistogram("mie:ttft_seconds", "TTFT", (1.0, 2.0))
        for v in (0.5, 0.5, 1.5, 3.0):
            h.observe(v)
        value, reason = _hist_p95_result(h)
        assert value is None
        assert "+Inf" in reason
        assert _hist_p95_ms(h) is None

    def test_hist_p95_rank_95_selects_plus_inf_bucket(self):
        # 94개 유한 표본 다음 rank 95는 +Inf 버킷이므로 null이어야 한다.
        # rank 0.90으로 바꾸면 유한 버킷을 선택해 이 계약을 깨뜨린다.
        from bench.run_ch16_saturation import _hist_p95_ms, _hist_p95_result
        from mie import metrics as M
        h = M.ClassicHistogram("mie:ttft_seconds", "TTFT", (1.0, 2.0))
        for value in [0.5] * 94 + [3.0] * 6:
            h.observe(value)
        value, reason = _hist_p95_result(h)
        assert value is None
        assert reason == "+Inf bucket"
        assert _hist_p95_ms(h) is None

    def test_hist_p95_finite_upper_bound_is_not_null(self):
        # 총 20개 중 rank 19가 (30, 60] 버킷의 19번째 표본과 같아 정확히 60000ms로 보간된다.
        from bench.run_ch16_saturation import _hist_p95_ms, _hist_p95_result
        from mie import metrics as M
        h = M.ClassicHistogram("mie:ttft_seconds", "TTFT", (30.0, 60.0))
        for v in [45.0] * 19 + [120.0]:
            h.observe(v)
        value, reason = _hist_p95_result(h)
        assert value == pytest.approx(60000.0)
        assert reason is None
        assert _hist_p95_ms(h) == pytest.approx(60000.0)

    def test_hist_p95_empty_histogram_is_none(self):
        from bench.run_ch16_saturation import _hist_p95_ms, _hist_p95_result
        from mie import metrics as M
        h = M.ClassicHistogram("mie:ttft_seconds", "TTFT", (1.0, 2.0))
        value, reason = _hist_p95_result(h)
        assert value is None
        assert "empty" in reason
        assert _hist_p95_ms(h) is None

    def test_run_sweep_collects_rows_and_metrics(self, tmp_path):
        trace = _write_trace(tmp_path / "t.jsonl", 32, rate=2.0, arrival_step=0.01)
        rows = run_sweep(trace, [1.0, 2.0], engine_factory=_InstantGenerator)
        assert [row["rate"] for row in rows] == [1.0, 2.0]
        for row in rows:
            assert row["n"] == 32
            assert row["completed"] == 32
            assert row["errors"] == 0
            assert row["throughput_req_s"] > 0
            assert row["p95_ttft_ms_log"] is not None
            assert row["p95_ttft_ms_hist"] is not None
            assert row["p95_ttft_ms_hist"] >= 0
            assert "kv_cache_usage_max" not in row
            assert "num_preemptions" not in row
            assert 0 <= row["queue_length_max"] <= 32
            assert row["p95_null_reasons"] == []
            # 지시서: 측정 명령은 스레드 수를 고정하고 결과에 기록한다.
            assert row["threads"] == CPU_THREADS
            assert set(row["thread_env"]) == set(loadgen.THREAD_ENV_KEYS)
        # 도착률이 두 배면 같은 트레이스의 대기 열적이 다르다(열이 비어 있지는 않다).
        assert all(row["n"] == row["completed"] for row in rows)

    def test_main_writes_p95_null_reasons_by_rate(self, tmp_path, monkeypatch):
        row = {name: 1 for name in saturation.SATURATION_COLUMNS}
        row.update({
            "rate": 1.0,
            "thread_env": {},
            "p95_null_reasons": [
                {"column": "p95_ttft_ms_hist", "reason": "+Inf bucket"},
            ],
        })
        monkeypatch.setattr(saturation, "run_sweep", lambda *args, **kwargs: [row])
        monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))

        assert saturation.main("unused.jsonl", "1", table_out="saturation.json") == 0
        meta = json.loads((tmp_path / "saturation.json.meta.json").read_text(encoding="utf-8"))
        assert meta["p95_null_reasons"] == [{
            "rate": 1.0,
            "column": "p95_ttft_ms_hist",
            "reason": "+Inf bucket",
        }]

    def test_run_sweep_applies_requested_threads(self, tmp_path):
        trace = _write_trace(tmp_path / "t.jsonl", 1, rate=2.0)
        rows = run_sweep(trace, [2.0], engine_factory=_InstantGenerator, threads=2)
        assert rows[0]["threads"] == 2
        assert rows[0]["thread_env"]["OMP_NUM_THREADS"] == "2"
        assert set(rows[0]["thread_env"]) == set(loadgen.THREAD_ENV_KEYS)

    def test_run_sweep_closes_server_when_serving_shutdown_times_out(self, tmp_path, monkeypatch):
        import bench.run_ch16_saturation as saturation
        from types import SimpleNamespace

        trace = _write_trace(tmp_path / "t.jsonl", 1, rate=2.0)
        events = []

        class FakeServing:
            def __init__(self, engine, metrics_enabled=True):
                self.kv_gauge = SimpleNamespace(value=0.0)
                self.queue_gauge = SimpleNamespace(value=0)
                self.preemptions = SimpleNamespace(value=0)
                self.ttft = SimpleNamespace(
                    bounds=[], total=0, bucket_counts=lambda: [],
                )

            def shutdown(self):
                events.append("serving.shutdown")
                raise TimeoutError("timeout")

        class FakeServer:
            server_address = ("127.0.0.1", 12345)

            def serve_forever(self):
                pass

            def shutdown(self):
                events.append("httpd.shutdown")

            def server_close(self):
                events.append("httpd.server_close")

        monkeypatch.setattr(saturation, "ServingEngine", FakeServing)
        monkeypatch.setattr(saturation, "make_server", lambda serving, host, port: FakeServer())
        monkeypatch.setattr(loadgen, "replay", lambda requests, url: ([], 0.01))

        with pytest.raises(TimeoutError, match="timeout"):
            run_sweep(trace, [2.0], engine_factory=lambda: object())

        assert events.index("httpd.shutdown") < events.index("serving.shutdown")
        assert events.index("serving.shutdown") < events.index("httpd.server_close")