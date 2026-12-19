"""classic 히스토그램에서의 분위 추정: Prometheus histogram_quantile과 같은 계산.

Prometheus의 BucketQuantile(promql/quantile.go)을 그대로 따라 한다:
- 버킷은 오름차순 경계 + 마지막 +Inf, 개수는 누적 개수다.
- rank = q * total. rank를 넘는 첫 버킷에서 (아래 경계, 위 경계] 구간을 선형 보간한다.
- 첫 버킷의 아래 경계는 0으로 본다.
- rank가 +Inf 버킷에 닿으면 마지막 유한 경계를 돌려준다(위쪽 끝을 모른다는 뜻).
- q가 NaN → NaN, q < 0 → -Inf, q > 1 → +Inf. 이건 버킷 검증보다 먼저 본다
  (Prometheus BucketQuantile의 switch 순서와 같다).
- q가 0~1이고 버킷이 정상이지만 빈 첫 버킷에 rank가 닿으면 NaN
  (Go 부동소수 0/0과 같은 결과). q가 NaN·버킷 부족·총 개수 0·마지막이 +Inf 아닌
  입력은 NaN. 첫 버킷의 위 경계가 0 이하이면 보간하지 않고 그 경계를 돌려준다.
"""

from __future__ import annotations

import bisect
import math


def bucketize(bounds, values) -> list[int]:
    """값마다 속한 버킷 번호. 버킷 i는 (bounds[i-1], bounds[i]]이고 경계값은 그 버킷에 들어간다.

    모든 경계보다 큰 값은 len(bounds)번 버킷(+Inf)에 들어간다.
    예: bucketize([0.01, 0.1, 1.0], [0.005, 0.01, 0.05, 0.1, 2.0]) → [0, 0, 1, 1, 3].
    """
    bounds = list(bounds)
    if bounds != sorted(bounds):
        raise ValueError("경계는 오름차순이어야 한다")
    return [bisect.bisect_left(bounds, v) for v in values]


def histogram_quantile(q: float, bounds, cumulative_counts) -> float:
    """누적 개수 히스토그램의 분위. 경계 마지막은 +Inf, 개수는 누적 개수다."""
    bounds = list(bounds)
    counts = [int(c) for c in cumulative_counts]
    # q 검사는 버킷 검증보다 먼저 한다(Prometheus BucketQuantile의 switch 순서).
    if math.isnan(q):
        return math.nan
    if q < 0:
        return -math.inf
    if q > 1:
        return math.inf
    if len(bounds) < 2 or len(bounds) != len(counts):
        return math.nan
    if not math.isinf(bounds[-1]):
        return math.nan
    if bounds != sorted(bounds):
        return math.nan
    total = counts[-1]
    if total == 0:
        return math.nan
    rank = q * total
    previous_upper = 0.0
    previous_count = 0
    for index, (bound, count) in enumerate(zip(bounds, counts)):
        if count >= rank:
            if math.isinf(bound):
                return bounds[-2]
            if index == 0 and bound <= 0:
                return bound  # Prometheus: 첫 버킷 위 경계가 0 이하이면 보간하지 않는다
            if count == previous_count:
                # Prometheus(Go 부동소수 나눗셈)는 0/0에서 NaN을 돌려준다.
                # 누적 개수라 분자가 0이 아닌 경우는 여기서 발생하지 않는다.
                return math.nan
            width = bound - previous_upper
            return previous_upper + width * ((rank - previous_count) / (count - previous_count))
        previous_upper = bound
        previous_count = count
    return math.nan  # 누적 개수가 rank에 미치지 못하면(비현상 입력) 정의할 수 없다