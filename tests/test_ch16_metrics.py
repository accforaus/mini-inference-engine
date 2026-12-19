"""ch16 지표 시험: 지표 이름·유형·단위, Prometheus 텍스트 형식, TTFT 기준점.

- counter는 누적·단조 증가, gauge는 상하로 변하는 값, histogram은 classic 버킷+합+개수다.
- Prometheus 텍스트 형식은 라인 지향이고 classic 히스토그램은 `le` 버킷, `_sum`, `_count`로 노출한다.
- TTFT는 요청 도착 시각부터 첫 토큰까지이고 대기를 포함한다(ch05 정의, vLLM 서버 기준점과 같다).
- kv_cache_usage는 0~1 비율이다(이름과 달리 퍼센트가 아니다).
- sim/histogram_quantile.py의 bucketize·histogram_quantile은 Prometheus의 선형 보간과
  같은 버킷·분위수 계산이다(classic 히스토그램 기준).
"""

import json
import math
import threading
import time
import urllib.error
import urllib.request

import pytest

from mie import metrics as M
from mie.engine import api
from sim.histogram_quantile import bucketize, histogram_quantile


# ── 지표 유형: counter·gauge·histogram ─────────────────────────────────────────


class TestCounter:
    def test_counter_accumulates_and_is_monotonic(self):
        c = M.Counter("mie:requests_started_total", "도착한 요청 수")
        c.inc()
        c.inc(2)
        assert c.value == 3

    def test_counter_rejects_decrease(self):
        c = M.Counter("mie:requests_started_total", "도착한 요청 수")
        with pytest.raises(ValueError):
            c.inc(-1)


class TestGauge:
    def test_gauge_goes_up_and_down(self):
        g = M.Gauge("mie:queue_length", "현재 대기 요청 수")
        g.set(3)
        g.set(1)
        assert g.value == 1


class TestClassicHistogram:
    def test_observe_assigns_le_inclusive_buckets(self):
        h = M.ClassicHistogram("mie:ttft_seconds", "TTFT", (0.01, 0.1, 1.0))
        h.observe(0.005)   # 첫 버킷
        h.observe(0.01)    # 경계값은 그 버킷에 들어간다(le 포함)
        h.observe(0.05)
        h.observe(0.1)     # 두 번째 버킷
        h.observe(2.0)     # 마지막 경계보다 큼 → +Inf 버킷
        counts = h.bucket_counts()
        assert [c for _, c in counts] == [2, 4, 4, 5]
        assert [b for b, _ in counts] == [0.01, 0.1, 1.0, math.inf]
        assert h.total == 5
        assert h.sum == pytest.approx(0.005 + 0.01 + 0.05 + 0.1 + 2.0)

    def test_histogram_rejects_bad_bounds_and_negative_observation(self):
        with pytest.raises(ValueError):
            M.ClassicHistogram("x", "h", (0.1, 0.01))       # 경계가 오름차순이 아니다
        with pytest.raises(ValueError):
            M.ClassicHistogram("x", "h", (0.01, math.inf))  # 경계에 +Inf를 넣지 않는다
        h = M.ClassicHistogram("x", "h", (0.01, 1.0))
        with pytest.raises(ValueError):
            h.observe(-0.1)


class TestRegistryRender:
    def _registry(self):
        reg = M.Registry()
        counter = M.Counter(M.REQUESTS_STARTED_TOTAL, "도착한 요청 수")
        gauge = M.Gauge(M.KV_CACHE_USAGE, "KV 캐시 사용률(0~1 비율)")
        hist = M.ClassicHistogram(M.TTFT_HISTOGRAM, "요청 도착부터 첫 토큰까지의 시간(초)",
                                  (0.01, 1.0))
        for m in (counter, gauge, hist):
            reg.register(m)
        counter.inc()
        counter.inc()
        gauge.set(0.25)
        hist.observe(0.005)
        hist.observe(0.5)
        hist.observe(2.0)
        return reg

    def test_render_pins_prometheus_text_format(self):
        text = self._registry().render()
        assert text == (
            "# HELP mie:requests_started_total 도착한 요청 수\n"
            "# TYPE mie:requests_started_total counter\n"
            "mie:requests_started_total 2\n"
            "# HELP mie:kv_cache_usage KV 캐시 사용률(0~1 비율)\n"
            "# TYPE mie:kv_cache_usage gauge\n"
            "mie:kv_cache_usage 0.25\n"
            "# HELP mie:ttft_seconds 요청 도착부터 첫 토큰까지의 시간(초)\n"
            "# TYPE mie:ttft_seconds histogram\n"
            'mie:ttft_seconds_bucket{le="0.01"} 1\n'
            'mie:ttft_seconds_bucket{le="1"} 2\n'
            'mie:ttft_seconds_bucket{le="+Inf"} 3\n'
            "mie:ttft_seconds_sum 2.505\n"
            "mie:ttft_seconds_count 3\n"
        )

    def test_registry_rejects_duplicate_names(self):
        reg = M.Registry()
        reg.register(M.Counter("x_total", "h"))
        with pytest.raises(ValueError):
            reg.register(M.Counter("x_total", "h"))

    def test_metric_names_mirror_vllm_names(self):
        # 책 본문 대응표의 lab 지표 이름. kv_cache_usage는 0~1 비율이라는 주석을 단다.
        assert M.REQUESTS_STARTED_TOTAL == "mie:requests_started_total"
        assert M.REQUESTS_COMPLETED_TOTAL == "mie:requests_completed_total"
        assert M.QUEUE_LENGTH == "mie:queue_length"
        assert M.KV_CACHE_USAGE == "mie:kv_cache_usage"
        assert M.NUM_PREEMPTIONS_TOTAL == "mie:num_preemptions_total"
        assert M.TTFT_HISTOGRAM == "mie:ttft_seconds"
        assert "비율" in M.KV_CACHE_USAGE_HELP


# ── 요청 수명 주기: TTFT 기준점은 도착 시각(대기 포함) ─────────────────────────


class TestRequestTimeline:
    def test_ttft_is_measured_from_arrival(self):
        assert M.ttft_seconds(0, 250_000_000) == 0.25

    def test_ttft_rejects_first_before_arrival(self):
        with pytest.raises(ValueError):
            M.ttft_seconds(100, 50)

    def test_ttft_includes_queue_wait(self):
        # 첫 요청이 게이트에서 막히는 동안 두 번째 요청이 도착한다.
        # 두 번째 요청의 TTFT는 게이트를 열 때까지의 대기를 포함해야 한다.
        gate = threading.Event()

        class StubGenerator:
            def __init__(self):
                self.started = threading.Event()

            def generate(self, prompt_ids, output_len, *, on_first_token=None):
                self.started.set()
                gate.wait(5)
                if on_first_token is not None:
                    on_first_token()
                return "stub", 0.0

        stub = StubGenerator()
        serving = api.ServingEngine(stub, metrics_enabled=True)
        results = {}

        def submit(slot, prompt_ids):
            results[slot] = serving.submit(prompt_ids, 1)

        t1 = threading.Thread(target=submit, args=(1, [1, 2, 3]))
        t1.start()
        assert stub.started.wait(5), "작업자가 첫 요청을 시작하지 않았다"
        t2 = threading.Thread(target=submit, args=(2, [4, 5, 6]))
        t2.start()
        import time
        time.sleep(0.1)          # 이 동안 두 번째 요청은 대기열에서 기다린다
        gate.set()
        t1.join(5)
        t2.join(5)
        serving.shutdown()
        assert results[1]["text"] == "stub"
        # 도착 시각은 게이트 open 전이고 첫 토큰은 그 이후이므로 대기가 TTFT에 섞인다.
        assert results[2]["ttft_s"] >= 0.1

    def test_kv_cache_usage_gauge_is_a_fraction(self):
        class StubGenerator:
            def generate(self, prompt_ids, output_len, *, on_first_token=None):
                if on_first_token is not None:
                    on_first_token()
                return "stub", 0.25

        serving = api.ServingEngine(StubGenerator(), metrics_enabled=True)
        serving.submit([1], 1)
        assert serving.registry.get(M.KV_CACHE_USAGE).value == 0.25
        serving.shutdown()


# ── /metrics 엔드포인트: 텍스트 형식 고정, --metrics 없으면 404 ────────────────


class _StubGenerator:
    def __init__(self):
        self.calls = []

    def generate(self, prompt_ids, output_len, *, on_first_token=None):
        self.calls.append((list(prompt_ids), output_len))
        if on_first_token is not None:
            on_first_token()
        return "stub", 0.5


@pytest.fixture
def http_server():
    """stub 엔진으로 띄운 HTTP 서버. (serving, httpd, base_url)을 돌려주고 내린다."""
    stub = _StubGenerator()
    serving = api.ServingEngine(stub, metrics_enabled=True)
    httpd = api.make_server(serving, "127.0.0.1", 0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    host, port = httpd.server_address
    yield serving, httpd, f"http://{host}:{port}"
    httpd.shutdown()
    httpd.server_close()
    serving.shutdown()


def _get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read().decode()


def _post(url, body):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


class TestMetricsEndpoint:
    def test_metrics_endpoint_serves_prometheus_text(self, http_server):
        _serving, _httpd, base = http_server
        status, ctype, body = _get(f"{base}/metrics")
        assert status == 200
        assert ctype.startswith("text/plain")
        assert "# TYPE mie:ttft_seconds histogram" in body
        assert 'mie:ttft_seconds_bucket{le="+Inf"}' in body
        assert "# TYPE mie:requests_started_total counter" in body

    def test_metrics_endpoint_is_404_without_metrics(self):
        serving = api.ServingEngine(_StubGenerator(), metrics_enabled=False)
        httpd = api.make_server(serving, "127.0.0.1", 0)
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        host, port = httpd.server_address
        try:
            status, _ctype, _body = _get(f"http://{host}:{port}/metrics")
            assert status == 404
        finally:
            httpd.shutdown()
            httpd.server_close()
            serving.shutdown()

    def test_generate_endpoint_returns_text_and_timings(self, http_server):
        _serving, _httpd, base = http_server
        status, body = _post(f"{base}/generate", {"prompt_ids": [1, 2, 3], "output_len": 1})
        assert status == 200
        assert body["text"] == "stub"
        assert body["ttft_s"] >= 0.0
        assert body["e2e_s"] >= body["ttft_s"]

    def test_generate_endpoint_rejects_bad_bodies(self, http_server):
        _serving, _httpd, base = http_server
        # 프롬프트가 없다
        status, body = _post(f"{base}/generate", {"output_len": 1})
        assert status == 400 and body["error"]
        # 출력 길이가 0이다
        status, _body = _post(f"{base}/generate", {"prompt_ids": [1], "output_len": 0})
        assert status == 400
        # 프롬프트 id 목록이 비어 있다
        status, _body = _post(f"{base}/generate", {"prompt_ids": [], "output_len": 1})
        assert status == 400
        # 잘못된 JSON
        req = urllib.request.Request(f"{base}/generate", data=b"{",
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=5)
            pytest.fail("잘못된 JSON에 200을 돌려주었다")
        except urllib.error.HTTPError as e:
            assert e.code == 400

    def test_unknown_path_is_404(self, http_server):
        _serving, _httpd, base = http_server
        status, _ctype, _body = _get(f"{base}/nope")
        assert status == 404


class TestTTFTBaselineIsFirstToken:
    """TTFT 기준점이 첫 토큰인지 요청 끝인지 구별하는 시험(M2 뮤턴트).

    생성기가 첫 토큰 콜백 뒤에 고정 지연(0.3초)을 준다. TTFT는 도착~첫 토큰만
    반영해야 하고, 전체 지연은 e2e에만 보여야 한다. 기준점을 요청 끝으로 바꾼
    뮤턴트(ttft_s = ttft_seconds(arrival_ns, end_ns))는 이 시험에서 죽는다.
    """

    DELAY_S = 0.3

    class _DelayedGenerator:
        def generate(self, prompt_ids, output_len, *, on_first_token=None):
            if on_first_token is not None:
                on_first_token()
            time.sleep(TestTTFTBaselineIsFirstToken.DELAY_S)
            return "stub", 0.5

    def test_ttft_excludes_delay_after_first_token(self):
        serving = api.ServingEngine(self._DelayedGenerator(), metrics_enabled=True)
        httpd = api.make_server(serving, "127.0.0.1", 0)
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        host, port = httpd.server_address
        try:
            base = f"http://{host}:{port}"
            status, body = _post(f"{base}/generate",
                                 {"prompt_ids": [1, 2, 3], "output_len": 8})
            assert status == 200
            # 전체 지연은 e2e에 포함되지만 TTFT에는 첫 토큰 이후 지연이 없다.
            assert body["e2e_s"] >= self.DELAY_S
            assert body["ttft_s"] < self.DELAY_S / 2
            # /metrics 히스토그램 관측도 첫 토큰 기준값이다.
            _status, _ctype, text = _get(f"{base}/metrics")
            assert "mie:ttft_seconds_count 1" in text
            line = next(l for l in text.splitlines()
                        if l.startswith("mie:ttft_seconds_sum "))
            assert float(line.split()[-1]) < self.DELAY_S / 2
        finally:
            httpd.shutdown()
            httpd.server_close()
            serving.shutdown()


# ── sim 짝: bucketize와 histogram_quantile ────────────────────────────────────


class TestBucketize:
    def test_bucketize_uses_le_inclusive_buckets(self):
        bounds = [0.01, 0.1, 1.0]
        values = [0.005, 0.01, 0.05, 0.1, 2.0]
        # 버킷 i는 (boundaries[i-1], boundaries[i]]. 모든 경계보다 큰 값은 len(boundaries).
        assert bucketize(bounds, values) == [0, 0, 1, 1, 3]

    def test_bucketize_rejects_unsorted_bounds_and_empty_values(self):
        with pytest.raises(ValueError):
            bucketize([0.1, 0.01], [0.05])
        assert bucketize([0.01, 1.0], []) == []


class TestHistogramQuantile:
    BOUNDS = [1.0, 2.0, math.inf]

    def test_linear_interpolation_within_bucket(self):
        # 누적 개수 [1, 3, 3], q=0.5 → rank 1.5는 두 번째 버킷 안.
        # 버킷 (1, 2] 안 균등 분포: 1 + (2-1) * (0.5/2) = 1.25
        assert histogram_quantile(0.5, self.BOUNDS, [1, 3, 3]) == pytest.approx(1.25)

    def test_quantile_in_plus_inf_bucket_returns_last_finite_bound(self):
        # rank 2.7은 유한 버킷을 못 넘는다 → 마지막 유한 경계(2.0)를 돌려준다.
        assert histogram_quantile(0.9, self.BOUNDS, [2, 2, 3]) == 2.0

    def test_single_finite_bucket_interpolates_from_zero(self):
        # 경계 [1, +Inf], 전부 한 버킷: q=0.5 → (0, 1] 균등 분위로 0.5
        assert histogram_quantile(0.5, [1.0, math.inf], [5, 5]) == pytest.approx(0.5)

    def test_out_of_range_quantiles(self):
        assert histogram_quantile(-0.1, self.BOUNDS, [1, 3, 3]) == -math.inf
        assert histogram_quantile(1.5, self.BOUNDS, [1, 3, 3]) == math.inf

    def test_nan_and_degenerate_inputs(self):
        nan = math.nan
        assert math.isnan(histogram_quantile(nan, self.BOUNDS, [1, 3, 3]))
        assert math.isnan(histogram_quantile(0.5, [], []))
        assert math.isnan(histogram_quantile(0.5, [1.0], [1]))       # 버킷이 2개 미만
        assert math.isnan(histogram_quantile(0.5, [1.0, 2.0], [1, 2]))  # 마지막이 +Inf가 아니다
        assert math.isnan(histogram_quantile(0.5, [1.0, math.inf], [0, 0]))  # 관측값이 0

    def test_zero_quantile_with_empty_first_bucket_is_nan(self):
        # Prometheus(고정 커밋 e6684fd, promql/quantile.go BucketQuantile)는 여기서
        # Go 부동소수 0/0 = NaN을 돌려준다. 이전 구현은 ZeroDivisionError가 났다.
        assert math.isnan(histogram_quantile(0.0, self.BOUNDS, [0, 5, 5]))

    def test_out_of_range_q_is_checked_before_bucket_validation(self):
        # Prometheus는 버킷 검사는 물론 총 개수 검사보다 먼저 q<0→-Inf, q>1→+Inf를
        # 돌려준다. 퇴화 입력(빈 버킷, 마지막이 +Inf 아님, 총 개수 0)에서도 같다.
        assert histogram_quantile(-0.1, [], []) == -math.inf
        assert histogram_quantile(1.5, [1.0, 2.0], [1, 2]) == math.inf
        assert histogram_quantile(-0.1, [1.0, math.inf], [0, 0]) == -math.inf
        assert histogram_quantile(1.5, [1.0, math.inf], [0, 0]) == math.inf

    def test_first_bucket_with_nonpositive_upper_bound_is_not_interpolated(self):
        # Prometheus: 첫 버킷의 위 경계가 0 이하이면 보간하지 않고 그 경계를
        # 돌려준다(case b == 0 && buckets[0].UpperBound <= 0).
        assert histogram_quantile(0.5, [-1.0, math.inf], [3, 3]) == -1.0


# ── CLI 실패 경로: serve는 --http가 있어야 하고 포트가 유효해야 한다 ────────────


class TestServeCliFailure:
    def test_serve_without_http_exits(self):
        from mie import cli
        with pytest.raises(SystemExit) as exc:
            cli.main(["serve"])
        assert exc.value.code != 0

    def test_serve_with_bad_port_exits(self):
        from mie import cli
        with pytest.raises(SystemExit) as exc:
            cli.main(["serve", "--http", "--port", "70000"])
        assert exc.value.code != 0

    def test_serve_rejects_both_offline_and_http(self, capsys):
        from mie import cli
        with pytest.raises(SystemExit) as exc:
            cli.main(["serve", "--offline", "--http", "--trace", "unused.jsonl", "--port", "70000"])
        assert exc.value.code == 2
        assert "serve는 --offline 또는 --http 중 하나만" in capsys.readouterr().err

    def test_serve_rejects_neither_offline_nor_http(self, capsys):
        from mie import cli
        with pytest.raises(SystemExit) as exc:
            cli.main(["serve"])
        assert exc.value.code == 2
        assert "serve는 --offline 또는 --http 중 하나만" in capsys.readouterr().err

    def test_serve_http_records_common_thread_metadata(self, monkeypatch, capsys):
        from contextlib import nullcontext

        from mie import cli

        calls = []

        class FakeServing:
            def __init__(self, engine, metrics_enabled=False):
                pass

            def shutdown(self):
                pass

        class FakeServer:
            server_address = ("127.0.0.1", 0)

            def serve_forever(self):
                pass

            def shutdown(self):
                pass

            def server_close(self):
                pass

        def fake_pinned_threads(threads):
            calls.append(("pinned_threads", threads))
            return nullcontext()

        def fake_thread_metadata(threads):
            calls.append(("thread_metadata", threads))
            return {"requested_threads": threads, "torch_threads": threads}

        monkeypatch.setattr(api, "GenerationEngine", lambda model: object())
        monkeypatch.setattr(api, "ServingEngine", FakeServing)
        monkeypatch.setattr(api, "make_server", lambda serving, host, port: FakeServer())
        monkeypatch.setattr(cli, "pinned_threads", fake_pinned_threads)
        monkeypatch.setattr(cli, "thread_metadata", fake_thread_metadata)

        rc = cli.main(["serve", "--http", "--threads", "2"])

        assert rc == 0
        assert calls == [("pinned_threads", 2), ("thread_metadata", 2)]
        printed = json.loads(capsys.readouterr().out.splitlines()[-1])
        assert printed == {"meta": {"requested_threads": 2, "torch_threads": 2}}

    def test_serve_http_rejects_dtype_and_device(self, monkeypatch, capsys):
        # --http는 --dtype·--device를 받지 않는다(생성 서버는 fp32·cpu로 고정이다).
        # 실패 경로 시험은 모델 로딩을 기다리지 않게 한다: fake 엔진으로 걸러지는지 본다.
        from contextlib import nullcontext

        from mie import cli

        class FakeServing:
            def __init__(self, engine, metrics_enabled=False):
                pass

            def shutdown(self):
                pass

        class FakeServer:
            server_address = ("127.0.0.1", 0)

            def serve_forever(self):
                pass

            def shutdown(self):
                pass

            def server_close(self):
                pass

        monkeypatch.setattr(api, "GenerationEngine", lambda model: object())
        monkeypatch.setattr(api, "ServingEngine", FakeServing)
        monkeypatch.setattr(api, "make_server", lambda serving, host, port: FakeServer())
        monkeypatch.setattr(cli, "pinned_threads", lambda threads: nullcontext())
        monkeypatch.setattr(cli, "thread_metadata", lambda threads: {})

        for flag, value in (("--dtype", "fp32"), ("--device", "cpu")):
            with pytest.raises(SystemExit) as exc:
                cli.main(["serve", "--http", flag, value])
            assert exc.value.code == 2, f"{flag}는 argparse 종료 코드 2로 거부해야 한다"
            err = capsys.readouterr().err
            assert f"--http는 {flag}을 받지 않는다" in err