"""서빙 관측 지표: 카운터·게이지·히스토그램과 Prometheus 텍스트 형식 내보내기.

지표 이름은 라벨 없이 고정한다(이 실험은 단일 서버 한 대만 잰다).
내보내기는 Prometheus 텍스트 노출 형식이다: `# HELP`·`# TYPE` 줄과 `이름 값` 줄,
classic 히스토그램은 `_bucket{le="..."}` 누적 개수와 `_sum`·`_count`를 붙인다.
Pull 대상이 Prometheus가 아니어도 이 줄들은 그대로 읽을 수 있다.
"""

from __future__ import annotations

import bisect
import math

# 지표 이름(책 본문 대응표가 이 이름을 그대로 인용한다).
REQUESTS_STARTED_TOTAL = "mie:requests_started_total"
REQUESTS_COMPLETED_TOTAL = "mie:requests_completed_total"
QUEUE_LENGTH = "mie:queue_length"
KV_CACHE_USAGE = "mie:kv_cache_usage"
NUM_PREEMPTIONS_TOTAL = "mie:num_preemptions_total"
TTFT_HISTOGRAM = "mie:ttft_seconds"

STARTED_HELP = "도착한 요청 수"
COMPLETED_HELP = "완료한 요청 수"
QUEUE_LENGTH_HELP = "지금 대기열에 있는 요청 수"
KV_CACHE_USAGE_HELP = "KV 캐시 사용률: 할당 시퀀스 길이 / 캐시 용량(0~1 비율)"
PREEMPTIONS_HELP = "선점당긴 요청 수(이 엔진은 순차 실행이라 0이다)"
TTFT_HELP = "요청 도착부터 첫 토큰까지의 시간(초, 대기를 포함)"

# TTFT 버킷 경계(초). 5ms~60s.
TTFT_BUCKETS_S = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
)


def ttft_seconds(arrival_ns: int, first_token_ns: int) -> float:
    """도착 시각부터 첫 토큰까지의 시간(초). 첫 토큰이 도착보다 빠르면 오류다."""
    if first_token_ns < arrival_ns:
        raise ValueError("첫 토큰 시각이 도착 시각보다 빠를 수 없다")
    return (first_token_ns - arrival_ns) / 1e9


def _format_number(value: float) -> str:
    """노출 형식의 숫자: 정수값은 정수처럼, 나머지는 최단 완전 표현으로 쓴다."""
    if math.isfinite(value) and value == int(value):
        return str(int(value))
    return repr(value)


class Counter:
    """늘어나기만 하는 값. 음수로 늘리려 하면 오류다."""

    kind = "counter"

    def __init__(self, name: str, help: str):
        self.name = name
        self.help = help
        self._value = 0.0

    def inc(self, amount: float = 1.0) -> None:
        if amount < 0:
            raise ValueError("카운터는 음수로 늘릴 수 없다")
        self._value += amount

    @property
    def value(self) -> float:
        return self._value


class Gauge:
    """증가·감소 모두 가능한 값(대기열 길이, 캐시 사용률)."""

    kind = "gauge"

    def __init__(self, name: str, help: str):
        self.name = name
        self.help = help
        self._value = 0.0

    def set(self, value: float) -> None:
        self._value = float(value)

    @property
    def value(self) -> float:
        return self._value


class ClassicHistogram:
    """classic 히스토그램. 경계는 오름차순 유한수, 버킷 i는 (bound[i-1], bound[i]]다.

    bucket_counts는 누적 개수를 경계(마지막은 +Inf)와 짝지어 돌려준다.
    """

    kind = "histogram"

    def __init__(self, name: str, help: str, bounds):
        bounds = tuple(float(b) for b in bounds)
        if any(not math.isfinite(b) for b in bounds):
            raise ValueError("히스토그램 경계에 +Inf를 넣지 않는다(내보낼 때 붙인다)")
        if list(bounds) != sorted(bounds) or len(set(bounds)) != len(bounds):
            raise ValueError("히스토그램 경계는 오름차순·중복 없어야 한다")
        self.name = name
        self.help = help
        self.bounds = bounds
        self._counts = [0] * (len(bounds) + 1)  # 마지막 칸은 마지막 경계를 넘는 값(+Inf)
        self._total = 0
        self._sum = 0.0

    def observe(self, value: float) -> None:
        if value < 0:
            raise ValueError("히스토그램에 음수를 넣을 수 없다(시간·크기는 0 이상)")
        index = bisect.bisect_left(self.bounds, value)
        self._counts[index] += 1
        self._total += 1
        self._sum += value

    def bucket_counts(self) -> list[tuple[float, int]]:
        """(경계, 누적 개수) 쌍. 경계는 오름차순, 마지막은 +Inf이고 누적은 total과 같다."""
        out: list[tuple[float, int]] = []
        running = 0
        for bound, count in zip(self.bounds, self._counts):
            running += count
            out.append((bound, running))
        out.append((math.inf, self._total))
        return out

    @property
    def total(self) -> int:
        return self._total

    @property
    def sum(self) -> float:
        return self._sum


class Registry:
    """서버 하나가 등록하는 지표들. 등록 순서대로 Prometheus 텍스트로 그린다."""

    def __init__(self):
        self._metrics: dict[str, object] = {}

    def register(self, metric) -> None:
        if metric.name in self._metrics:
            raise ValueError(f"지표 이름이 겹친다: {metric.name}")
        self._metrics[metric.name] = metric

    def get(self, name: str):
        return self._metrics.get(name)

    def render(self) -> str:
        lines: list[str] = []
        for metric in self._metrics.values():
            lines.append(f"# HELP {metric.name} {metric.help}")
            lines.append(f"# TYPE {metric.name} {metric.kind}")
            if metric.kind == "histogram":
                for bound, count in metric.bucket_counts():
                    le = "+Inf" if math.isinf(bound) else _format_number(bound)
                    lines.append(f'{metric.name}_bucket{{le="{le}"}} {count}')
                lines.append(f"{metric.name}_sum {_format_number(metric.sum)}")
                lines.append(f"{metric.name}_count {metric.total}")
            else:
                lines.append(f"{metric.name} {_format_number(metric.value)}")
        return "\n".join(lines) + "\n"