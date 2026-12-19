"""ch10 오프라인 서빙 트레이스 생성·직렬화.

``mie trace make`` CLI의 뒤와 ``mie serve --offline``의 앞에 있다. 트레이스 한 건은
JSONL 한 줄이고, 첫 줄은 생성 인자 전체를 담은 header다. header만 있으면 같은 시드의
생성기를 다시 돌려 같은 트레이스를 재현할 수 있다(``trace_from_header``).

형식(``mie-trace-v1``)::

    {"format": "mie-trace-v1", "seed": 0, "n": 64, "prompt_tokens": 128,
     "output_len": 32, "shared_prefix_ratio": 0.8, "long_prompt_ratio": 0.0,
     "long_prompt_len": 2048, "vocab_limit": 4096}
    {"id": 0, "arrival": 0.0, "prompt_ids": [...], "output_len": 32, "long": false}
    ...

공통 앞부분(``shared_prefix_ratio``)은 시드 하나로 한 번 뽑은 토큰열을 긴 프롬프트가
아닌 모든 요청의 앞 부분에 그대로 넣는다. 긴 프롬프트(``long_prompt_ratio``)는
``1/ratio`` 주기의 요청만 완전히 무작인으로 ``long_prompt_len`` 만큼 뽑는다.
"""

from __future__ import annotations

import json
from pathlib import Path

from sim.prng import Mulberry32

TRACE_FORMAT = "mie-trace-v1"

__all__ = [
    "TRACE_FORMAT",
    "make_trace",
    "trace_to_text",
    "load_trace",
    "write_trace",
    "trace_from_header",
]


def _check_common(*, seed: int, n: int, prompt_tokens: int, output_len: int,
                  shared_prefix_ratio: float, long_prompt_ratio: float,
                  long_prompt_len: int, vocab_limit: int) -> None:
    if n < 1:
        raise ValueError(f"n은 1 이상이어야 한다: {n!r}")
    if prompt_tokens < 1:
        raise ValueError(f"prompt_tokens는 1 이상이어야 한다: {prompt_tokens!r}")
    if output_len < 1:
        raise ValueError(f"output_len은 1 이상이어야 한다: {output_len!r}")
    if not 0.0 <= shared_prefix_ratio <= 1.0:
        raise ValueError(f"shared_prefix_ratio는 0~1이어야 한다: {shared_prefix_ratio!r}")
    if not 0.0 <= long_prompt_ratio <= 1.0:
        raise ValueError(f"long_prompt_ratio는 0~1이어야 한다: {long_prompt_ratio!r}")
    if shared_prefix_ratio + long_prompt_ratio > 1.0 + 1e-12:
        raise ValueError("shared_prefix_ratio와 long_prompt_ratio의 합은 1을 넘을 수 없다")
    if long_prompt_len < 1:
        raise ValueError(f"long_prompt_len은 1 이상이어야 한다: {long_prompt_len!r}")
    if vocab_limit < 1:
        raise ValueError(f"vocab_limit은 1 이상이어야 한다: {vocab_limit!r}")


def make_trace(*, seed: int = 0, n: int = 64, prompt_tokens: int = 128,
               output_len: int = 32, shared_prefix_ratio: float = 0.0,
               long_prompt_ratio: float = 0.0, long_prompt_len: int = 2048,
               vocab_limit: int = 4096) -> dict:
    """의사 난수(Mulberry32)로 오프라인 서빙 트레이스 한 뭉치를 만든다.

    반환값은 ``{"header": {...}, "rows": [...]}`` 모양이고, header는 같은 인자로
    ``trace_from_header``를 부르면 row까지 같은 트레이스가 나온다.
    """
    _check_common(seed=seed, n=n, prompt_tokens=prompt_tokens, output_len=output_len,
                  shared_prefix_ratio=shared_prefix_ratio,
                  long_prompt_ratio=long_prompt_ratio,
                  long_prompt_len=long_prompt_len, vocab_limit=vocab_limit)

    rng = Mulberry32(seed)

    def rand_ids(count: int) -> list[int]:
        return [rng.next_u32() % vocab_limit for _ in range(count)]

    shared_len = int(shared_prefix_ratio * prompt_tokens)
    shared_prefix = rand_ids(shared_len) if shared_len > 0 else []

    long_period = max(1, round(1.0 / long_prompt_ratio)) if long_prompt_ratio > 0.0 else None

    rows = []
    for i in range(n):
        is_long = long_period is not None and i % long_period == 0
        if is_long:
            prompt_ids = rand_ids(long_prompt_len)
        else:
            rest = rand_ids(prompt_tokens - shared_len)
            prompt_ids = list(shared_prefix) + rest
        rows.append({
            "id": i,
            "arrival": 0.0,
            "prompt_ids": prompt_ids,
            "output_len": output_len,
            "long": is_long,
        })

    header = {
        "format": TRACE_FORMAT,
        "seed": seed,
        "n": n,
        "prompt_tokens": prompt_tokens,
        "output_len": output_len,
        "shared_prefix_ratio": shared_prefix_ratio,
        "long_prompt_ratio": long_prompt_ratio,
        "long_prompt_len": long_prompt_len,
        "vocab_limit": vocab_limit,
    }
    return {"header": header, "rows": rows}


def trace_to_text(trace: dict) -> str:
    """트레이스를 JSONL 텍스트로 바꾼다(header 한 줄 + row 별 한 줄)."""
    lines = [json.dumps(trace["header"], ensure_ascii=False)]
    lines.extend(json.dumps(row, ensure_ascii=False) for row in trace["rows"])
    return "\n".join(lines) + "\n"


def load_trace(text: str) -> dict:
    """JSONL 트레이스 텍스트를 ``{"header": ..., "rows": [...]}``로 되돌린다.

    빈 텍스트나 header가 아닌 첫 줄은 ValueError다(CLI는 이걸 종료 코드 2로 바꾼다).
    """
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("트레이스가 비어 있다")
    try:
        header = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        raise ValueError(f"첫 줄이 header JSON이 아니다: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("header는 JSON 객체여야 한다")
    rows = []
    for line in lines[1:]:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"row 줄이 JSON이 아니다: {exc}") from exc
    return {"header": header, "rows": rows}


def write_trace(trace: dict, path: str | Path) -> None:
    """트레이스를 path에 JSONL로 쓴다. 상위 폴더는 만들지 않는다(없으면 OSError)."""
    Path(path).write_text(trace_to_text(trace), encoding="utf-8")


def trace_from_header(header: dict) -> dict:
    """header에 적힌 생성 인자로 같은 트레이스를 다시 만든다."""
    return make_trace(
        seed=int(header.get("seed", 0)),
        n=int(header.get("n", 64)),
        prompt_tokens=int(header.get("prompt_tokens", 128)),
        output_len=int(header.get("output_len", 32)),
        shared_prefix_ratio=float(header.get("shared_prefix_ratio", 0.0)),
        long_prompt_ratio=float(header.get("long_prompt_ratio", 0.0)),
        long_prompt_len=int(header.get("long_prompt_len", 2048)),
        vocab_limit=int(header.get("vocab_limit", 4096)),
    )