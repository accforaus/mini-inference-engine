"""스트리밍 응답의 지연 지표. 입력 단위는 부르는 쪽이 정한다.

핵심 함수는 같은 단위의 숫자면 그대로 계산한다. ns 타임스탬프를 ms 지표로
바꿀 때는 ``*_ms`` 함수를 쓴다. TTFT는 요청 도착부터 첫 토큰까지이고,
TPOT은 첫 토큰을 제외한 출력 토큰 수로 나눈 평균 지연이다.
"""

import math
from collections.abc import Sequence

__all__ = [
    "batch_throughput",
    "e2e",
    "e2e_from_timestamps",
    "e2e_from_timestamps_ms",
    "e2e_from_timestamps_ns",
    "e2e_ms",
    "e2e_ns",
    "itl",
    "itl_ms",
    "itl_ns",
    "itl_samples",
    "itl_samples_ms",
    "itl_samples_ns",
    "throughput",
    "ttft",
    "ttft_ms",
    "ttft_ns",
    "tpot",
    "tpot_ms",
    "tpot_ns",
    "tokens_per_second",
]


def _number(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name}는 숫자여야 하다: {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name}는 유한한 숫자여야 하다: {value!r}")
    return value


def _nonnegative(name: str, value) -> float:
    value = _number(name, value)
    if value < 0:
        raise ValueError(f"{name}는 0 이상이어야 하다: {value!r}")
    return value


def _output_len(value) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"output_len은 1 이상의 int여야 하다: {value!r}")
    return value


def ttft(arrival, first_token):
    """도착 시각과 첫 토큰 시각의 차를 같은 단위로 돌려준다."""
    arrival = _nonnegative("arrival", arrival)
    first_token = _nonnegative("first_token", first_token)
    if first_token < arrival:
        raise ValueError(f"첫 토큰 시각이 도착 시각보다 빠르다: {first_token} < {arrival}")
    return first_token - arrival


def tpot(first_token, last_token, output_len: int):
    """첫 토큰부터 마지막 토큰까지의 지연을 ``output_len - 1``로 나눈다.

    출력이 한 토큰이면 나눌 decode 구간이 없으므로 0을 돌려준다(vLLM 벤치마크와 같은 규칙).
    """
    first_token = _nonnegative("first_token", first_token)
    last_token = _nonnegative("last_token", last_token)
    output_len = _output_len(output_len)
    if last_token < first_token:
        raise ValueError(f"마지막 토큰 시각이 첫 토큰 시각보다 빠르다: {last_token} < {first_token}")
    if output_len == 1:
        return 0
    return (last_token - first_token) / (output_len - 1)


def itl_samples(token_timestamps: Sequence):
    """연속 토큰 시각의 간격을 순서대로 돌려준다. 빈 입력은 오류다."""
    if not token_timestamps:
        raise ValueError("토큰 타임스탬프가 비어 있다")
    values = [_nonnegative(f"token_timestamps[{i}]", value) for i, value in enumerate(token_timestamps)]
    samples = []
    for previous, current in zip(values, values[1:]):
        if current < previous:
            raise ValueError(f"토큰 시각이 거꾸로다: {previous} > {current}")
        samples.append(current - previous)
    return samples


def itl(token_timestamps: Sequence):
    """토큰 간 간격의 산술 평균을 같은 단위로 돌려준다. 토큰이 하나면 0이다."""
    samples = itl_samples(token_timestamps)
    return sum(samples) / len(samples) if samples else 0


def e2e(ttft_value, tpot_value, output_len: int):
    """``TTFT + (output_len - 1) * TPOT``을 같은 단위로 계산한다."""
    ttft_value = _nonnegative("ttft", ttft_value)
    tpot_value = _nonnegative("tpot", tpot_value)
    output_len = _output_len(output_len)
    return ttft_value + (output_len - 1) * tpot_value


def e2e_from_timestamps(arrival, end):
    """요청 도착부터 생성 완료까지의 실제 경과 시간을 돌려준다."""
    return ttft(arrival, end)


def throughput(token_count, elapsed_seconds):
    """토큰 수와 경과 초로 tokens/s를 계산한다."""
    token_count = _nonnegative("token_count", token_count)
    elapsed_seconds = _number("elapsed_seconds", elapsed_seconds)
    if elapsed_seconds <= 0:
        raise ValueError(f"elapsed_seconds는 0보다 커야 하다: {elapsed_seconds}")
    return token_count / elapsed_seconds


def batch_throughput(batch: int, output_len: int, elapsed_seconds):
    """배치의 요청 수와 출력 길이로 전체 tokens/s를 계산한다."""
    if type(batch) is not int or batch < 1:
        raise ValueError(f"batch는 1 이상의 int여야 하다: {batch!r}")
    output_len = _output_len(output_len)
    return throughput(batch * output_len, elapsed_seconds)


def tokens_per_second(token_count, elapsed_seconds):
    return throughput(token_count, elapsed_seconds)


# ns 입력을 ms 출력으로 바꾸는 명시적 어댑터. 내부 측정은 ns를 유지한다.
def ttft_ns(arrival_ns, first_token_ns):
    return ttft(arrival_ns, first_token_ns)


def tpot_ns(first_token_ns, last_token_ns, output_len: int):
    return tpot(first_token_ns, last_token_ns, output_len)


def itl_ns(token_timestamps_ns: Sequence):
    return itl(token_timestamps_ns)


def itl_samples_ns(token_timestamps_ns: Sequence):
    return itl_samples(token_timestamps_ns)


def e2e_ns(ttft_value_ns, tpot_value_ns, output_len: int):
    return e2e(ttft_value_ns, tpot_value_ns, output_len)


def e2e_from_timestamps_ns(arrival_ns, end_ns):
    return e2e_from_timestamps(arrival_ns, end_ns)


def ttft_ms(arrival_ns, first_token_ns):
    return ttft(arrival_ns, first_token_ns) / 1e6


def tpot_ms(first_token_ns, last_token_ns, output_len: int):
    return tpot(first_token_ns, last_token_ns, output_len) / 1e6


def itl_ms(token_timestamps_ns: Sequence):
    return itl(token_timestamps_ns) / 1e6


def itl_samples_ms(token_timestamps_ns: Sequence):
    return [value / 1e6 for value in itl_samples(token_timestamps_ns)]


def e2e_ms(ttft_value_ns, tpot_value_ns, output_len: int):
    """ns 단위의 TTFT·TPOT을 받아 ms 단위의 E2E를 돌려준다."""
    return e2e(ttft_value_ns, tpot_value_ns, output_len) / 1e6


def e2e_from_timestamps_ms(arrival_ns, end_ns):
    return e2e_from_timestamps(arrival_ns, end_ns) / 1e6
