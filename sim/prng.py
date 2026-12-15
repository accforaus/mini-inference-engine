"""mulberry32. kclee.dev 글의 브라우저 계산기(TypeScript)와 같은 수열을 내는 기준 구현."""

MASK = 0xFFFFFFFF


def _imul(a: int, b: int) -> int:
    # JS Math.imul과 같은 하위 32비트 곱(부호 없는 해석).
    return (a * b) & MASK


class Mulberry32:
    def __init__(self, seed: int):
        if type(seed) is not int:
            raise TypeError(f"seed는 int여야 한다: {seed!r}")
        if not 0 <= seed <= MASK:
            raise ValueError(f"seed는 0..2^32-1 범위여야 한다: {seed}")
        self.state = seed

    def next_u32(self) -> int:
        self.state = (self.state + 0x6D2B79F5) & MASK
        t = self.state
        t = _imul(t ^ (t >> 15), t | 1)
        t ^= (t + _imul(t ^ (t >> 7), t | 61)) & MASK
        return (t ^ (t >> 14)) & MASK

    def next_float(self) -> float:
        return self.next_u32() / 2**32
