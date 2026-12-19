"""ch08·ch10 오프라인 서빙 트레이스 생성, 검증, 직렬화.

ch10은 ``mie-trace-v1`` header와 ``rows``를 쓰고, ch08은 ``generator``·
``version`` header와 ``requests``를 쓴다. ``load_trace``는 입력이 JSONL 텍스트이거나
경로인지에 관계없이 두 형식을 읽고, header 형식에 matching하는 키를 돌려준다.
``write_trace``는 기존 ch10 순서 ``write_trace(trace, path)``와 ch09 순서
``write_trace(path, document)``를 모두 받는다.
"""

from __future__ import annotations

import json
from pathlib import Path

from sim.batching import generate_workload
from sim.prng import Mulberry32

TRACE_FORMAT = "mie-trace-v1"
HEADER_KEYS = ("generator", "version", "seed", "rate", "n", "len_dist", "prompt_len")
GENERATOR = "mie trace make"
VERSION = 1

__all__ = [
    "TRACE_FORMAT",
    "HEADER_KEYS",
    "GENERATOR",
    "VERSION",
    "make_trace",
    "trace_to_text",
    "load_trace",
    "write_trace",
    "trace_from_header",
]


def _parse_line(line: str, where: str) -> dict:
    try:
        row = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(f"{where}: JSON이 아니다: {error}") from error
    if not isinstance(row, dict):
        raise ValueError(f"{where}: JSON 객체가 아니다")
    return row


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
        raise ValueError(f"vocab_limit는 1 이상이어야 한다: {vocab_limit!r}")


def _make_ch08_trace(seed: int, rate: float, length_dist: str, *, n: int = 64,
                     prompt_len: int = 8) -> dict:
    requests = generate_workload(seed, rate, length_dist, n=n, prompt_len=prompt_len)
    header = {
        "generator": GENERATOR,
        "version": VERSION,
        "seed": seed,
        "rate": rate,
        "n": n,
        "len_dist": length_dist,
        "prompt_len": prompt_len,
    }
    return {"header": header, "requests": requests}


def _make_ch10_trace(*, seed: int = 0, n: int = 64, prompt_tokens: int = 128,
                     output_len: int = 32, shared_prefix_ratio: float = 0.0,
                     long_prompt_ratio: float = 0.0, long_prompt_len: int = 2048,
                     vocab_limit: int = 4096) -> dict:
    """의사 난수(Mulberry32)로 ch10 트레이스 한 뭉치를 만든다."""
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


def make_trace(seed: int = 0, rate: float | None = None, length_dist: str | None = None,
               *, n: int = 64, prompt_len: int = 8, prompt_tokens: int | None = None,
               output_len: int = 32, shared_prefix_ratio: float = 0.0,
               long_prompt_ratio: float = 0.0, long_prompt_len: int = 2048,
               vocab_limit: int = 4096) -> dict:
    """ch08의 위치 인자와 ch10의 키워드 인자를 모두 받아 트레이스를 만든다."""
    if rate is not None or length_dist is not None:
        if rate is None or length_dist is None:
            raise ValueError("ch08 트레이스에는 rate와 length_dist가 모두 필요하다")
        if prompt_tokens is not None:
            raise ValueError("ch08과 ch10의 prompt 옵션을 함께 쓸 수 없다")
        return _make_ch08_trace(seed, rate, length_dist, n=n, prompt_len=prompt_len)
    return _make_ch10_trace(
        seed=seed,
        n=n,
        prompt_tokens=128 if prompt_tokens is None else prompt_tokens,
        output_len=output_len,
        shared_prefix_ratio=shared_prefix_ratio,
        long_prompt_ratio=long_prompt_ratio,
        long_prompt_len=long_prompt_len,
        vocab_limit=vocab_limit,
    )


def trace_to_text(trace: dict) -> str:
    """header와 rows 또는 requests를 JSONL 텍스트로 바꾼다."""
    if not isinstance(trace, dict) or "header" not in trace:
        raise ValueError("trace 문서에 header가 필요하다")
    if "rows" in trace:
        rows = trace["rows"]
    elif "requests" in trace:
        rows = trace["requests"]
    else:
        raise ValueError("trace 문서에 rows 또는 requests가 필요하다")
    lines = [json.dumps(trace["header"], ensure_ascii=False)]
    lines.extend(json.dumps(row, ensure_ascii=False) for row in rows)
    return "\n".join(lines) + "\n"


def _load_ch08(header: dict, lines: list[str]) -> dict:
    missing = [key for key in HEADER_KEYS if key not in header]
    if missing:
        raise ValueError(f"트레이스 머리말에 키가 없다: {missing}")
    if header.get("generator") != GENERATOR or header.get("version") != VERSION:
        raise ValueError(
            f"트레이스 생성기/버전이 다르다: {header.get('generator')!r} "
            f"v{header.get('version')!r}"
        )
    requests: list[dict] = []
    ids: set[int] = set()
    for number, line in enumerate(lines[1:], 2):
        row = _parse_line(line, f"{number}번째 줄")
        for key in ("id", "arrival", "output_len", "prompt_ids"):
            if key not in row:
                raise ValueError(f"{number}번째 줄에 {key}가 없다")
        if type(row["id"]) is not int or row["id"] in ids:
            raise ValueError(f"{number}번째 줄 id가 정수가 아니거나 중복이다")
        if isinstance(row["arrival"], bool) or not isinstance(row["arrival"], (int, float)):
            raise ValueError(f"{number}번째 줄 arrival이 숫자가 아니다")
        if type(row["output_len"]) is not int or row["output_len"] < 1:
            raise ValueError(f"{number}번째 줄 output_len이 1 미만이거나 정수가 아니다")
        prompt_ids = row["prompt_ids"]
        if not isinstance(prompt_ids, list) or not prompt_ids \
                or any(type(token) is not int or token < 0 for token in prompt_ids):
            raise ValueError(f"{number}번째 줄 prompt_ids가 비어 있거나 잘못됐다")
        ids.add(row["id"])
        requests.append(row)
    if not requests:
        raise ValueError("트레이스에 요청이 없다")
    if type(header.get("n")) is not int or header["n"] != len(requests):
        raise ValueError("트레이스 머리말 n과 요청 행 수가 다르다")
    return {"header": header, "requests": requests}


def load_trace(source: str | Path) -> dict:
    """JSONL 텍스트 또는 경로를 읽어 ch08·ch10 형식을 되돌린다.

    ch10 header는 ``rows``를, ch08 header는 검증 후 ``requests``를 반환한다.
    """
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
    elif isinstance(source, str) and source == "":
        text = source
    elif isinstance(source, str) and ("\n" in source or "\r" in source
                                      or source.lstrip().startswith("{")):
        text = source
    else:
        text = Path(source).read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("트레이스가 비어 있다")
    header = _parse_line(lines[0], "첫 줄")
    is_ch08 = any(key in header for key in ("generator", "version", "rate", "len_dist", "prompt_len"))
    if is_ch08:
        return _load_ch08(header, lines)
    rows = [_parse_line(line, f"{number}번째 줄") for number, line in enumerate(lines[1:], 2)]
    return {"header": header, "rows": rows}


def write_trace(first=None, second=None, **kwargs) -> None:
    """두쪽 순서의 ``write_trace`` 호출을 받는다.

    ``write_trace(trace, path)``는 ch10의 기존 동작을 유지하고 상위 폴더를 만들지
    않는다. ``write_trace(path, document)``는 ch09 동작으로 상위 폴더를 만든다.
    키워드 ``trace=.../path=...``와 ``path=.../document=...``도 받는다.
    """
    if "trace" in kwargs:
        if first is not None:
            raise TypeError("trace를 두 번 지정할 수 없다")
        first = kwargs.pop("trace")
    if "document" in kwargs:
        if second is not None:
            raise TypeError("document를 두 번 지정할 수 없다")
        second = kwargs.pop("document")
    if "path" in kwargs:
        if first is None:
            first = kwargs.pop("path")
        elif second is None:
            second = kwargs.pop("path")
        else:
            raise TypeError("path를 두 번 지정할 수 없다")
    if kwargs:
        raise TypeError(f"지원하지 않는 인자: {sorted(kwargs)}")
    if isinstance(first, dict) and second is not None and not isinstance(second, dict):
        document, target = first, Path(second)
        make_parents = False
    elif isinstance(second, dict) and first is not None:
        document, target = second, Path(first)
        make_parents = True
    else:
        raise TypeError("write_trace는 trace·path 또는 path·document를 받아야 한다")
    if make_parents:
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(trace_to_text(document), encoding="utf-8")


def trace_from_header(header: dict) -> dict:
    """header에 적힌 생성 인자로 같은 ch08·ch10 트레이스를 다시 만든다."""
    if "format" in header or "prompt_tokens" in header:
        return _make_ch10_trace(
            seed=int(header.get("seed", 0)),
            n=int(header.get("n", 64)),
            prompt_tokens=int(header.get("prompt_tokens", 128)),
            output_len=int(header.get("output_len", 32)),
            shared_prefix_ratio=float(header.get("shared_prefix_ratio", 0.0)),
            long_prompt_ratio=float(header.get("long_prompt_ratio", 0.0)),
            long_prompt_len=int(header.get("long_prompt_len", 2048)),
            vocab_limit=int(header.get("vocab_limit", 4096)),
        )
    missing = [key for key in HEADER_KEYS if key not in header]
    if missing:
        raise ValueError(f"트레이스 머리말에 키가 없다: {missing}")
    if header.get("generator") != GENERATOR or header.get("version") != VERSION:
        raise ValueError(
            f"트레이스 생성기/버전이 다르다: {header.get('generator')!r} v{header.get('version')!r}"
        )
    doc = _make_ch08_trace(
        int(header["seed"]), float(header["rate"]), str(header["len_dist"]),
        n=int(header["n"]), prompt_len=int(header["prompt_len"]),
    )
    return {"header": dict(header), "requests": doc["requests"]}
