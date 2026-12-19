"""ch15 창·sink·블록 축출과 heavy-hitter 시뮬레이터."""

__all__ = ["apply_sink_window", "apply_window", "block_indexes", "heavy_hitter_scores"]


def _positive(name: str, value: int) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name}는 1 이상의 정수여야 한다: {value!r}")
    return value


def apply_window(positions: list[int], window: int) -> list[int]:
    """입력 순서를 유지한 채 최근 window개만 남긴다."""
    _positive("window", window)
    return list(positions[-window:])


def apply_sink_window(positions: list[int], window: int, sinks: int) -> list[int]:
    """처음 sinks개와 최근 window개를 남기고 중복은 제거한다."""
    _positive("window", window)
    _positive("sinks", sinks)
    positions = list(positions)
    if len(positions) <= window + sinks:
        return positions
    # sink와 창이 겹치지 않는 일반 경우와 겹치는 경계를 함께 처리한다.
    return list(dict.fromkeys(positions[:sinks] + positions[-window:]))


def block_indexes(positions: list[int], block_size: int) -> list[int]:
    """원문 위치의 block_size/token 블록 번호를 첫 출현 순서로 Return한다."""
    _positive("block_size", block_size)
    if any(type(position) is not int or position < 0 for position in positions):
        raise ValueError("positions는 0 이상의 정수여야 한다")
    return list(dict.fromkeys(position // block_size for position in positions))


def heavy_hitter_scores(scores: list[float], k: int) -> list[int]:
    """점수가 큰 k개 토큰의 index를 점수 내림차순·index 오름차순으로 Return한다."""
    if type(k) is not int or k < 0 or k > len(scores):
        raise ValueError(f"k는 0부터 scores 길이까지여야 한다: {k!r}")
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
