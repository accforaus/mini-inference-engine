"""ch08·ch10 오프라인 서빙 트레이스 생성, 검증, 직렬화.

ch10은 ``mie-trace-v1`` header와 ``rows``를 쓰고, ch08은 ``generator``·
``version`` header와 ``requests``를 쓴다. ``load_trace``는 입력이 JSONL 텍스트이거나
경로인지에 관계없이 두 형식을 읽고, header 형식에 matching하는 키를 돌려준다.
``write_trace``는 기존 ch10 순서 ``write_trace(trace, path)``와 ch09 순서
``write_trace(path, document)``를 모두 받는다.
"""

from __future__ import annotations

import json
import math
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
    "make_ch09_burst_trace",
    "trace_to_text",
    "load_trace",
    "write_trace",
    "trace_from_header",
    "poisson_arrivals",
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
                  long_prompt_len: int, long_shared_prefix_tokens: int,
                  vocab_limit: int) -> None:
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
    if long_shared_prefix_tokens < 0:
        raise ValueError(
            f"long_shared_prefix_tokens는 0 이상이어야 한다: {long_shared_prefix_tokens!r}"
        )
    if long_shared_prefix_tokens > long_prompt_len:
        raise ValueError(
            "long_shared_prefix_tokens는 long_prompt_len을 넘을 수 없다: "
            f"{long_shared_prefix_tokens!r} > {long_prompt_len!r}"
        )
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


def poisson_arrivals(seed: int, n: int, mean_interval: float = 1.0) -> list[float]:
    """시드 고정 포아송 과정의 도착 오프셋을 만든다."""
    if n < 1:
        raise ValueError(f"n은 1 이상이어야 한다: {n!r}")
    if not math.isfinite(mean_interval) or mean_interval <= 0:
        raise ValueError(f"arrival_mean_interval은 양의 유한한 수여야 한다: {mean_interval!r}")
    rng = Mulberry32(seed)
    arrivals = [0.0]
    for _ in range(n - 1):
        uniform = rng.next_float()
        interval = -math.log(max(1e-15, 1.0 - uniform)) * mean_interval
        if not math.isfinite(interval):
            raise ValueError(f"도착 간격이 유한하지 않다: {interval!r}")
        arrival = arrivals[-1] + interval
        if not math.isfinite(arrival):
            raise ValueError(f"도착 시각이 유한하지 않다: {arrival!r}")
        arrivals.append(arrival)
    return arrivals


def _make_ch10_trace(*, seed: int = 0, n: int = 64, prompt_tokens: int = 128,
                     output_len: int = 32, shared_prefix_ratio: float = 0.0,
                     long_prompt_ratio: float = 0.0, long_prompt_len: int = 2048,
                     long_shared_prefix_tokens: int = 0, vocab_limit: int = 4096,
                     arrival_mean_interval: float | None = None,
                     output_len_min: int | None = None,
                     output_len_max: int | None = None) -> dict:
    """의사 난수(Mulberry32)로 ch10 트레이스 한 뭉치를 만든다."""
    _check_common(seed=seed, n=n, prompt_tokens=prompt_tokens, output_len=output_len,
                  shared_prefix_ratio=shared_prefix_ratio,
                  long_prompt_ratio=long_prompt_ratio,
                  long_prompt_len=long_prompt_len,
                  long_shared_prefix_tokens=long_shared_prefix_tokens,
                  vocab_limit=vocab_limit)
    if (output_len_min is None) != (output_len_max is None):
        raise ValueError("output_len_min과 output_len_max는 함께 지정해야 한다")
    if output_len_min is not None:
        if type(output_len_min) is not int or output_len_min < 1:
            raise ValueError(f"output_len_min은 1 이상의 int여야 한다: {output_len_min!r}")
        if type(output_len_max) is not int or output_len_max < 1:
            raise ValueError(f"output_len_max은 1 이상의 int여야 한다: {output_len_max!r}")
        if output_len_min > output_len_max:
            raise ValueError("output_len_min은 output_len_max보다 클 수 없다")
    if arrival_mean_interval is not None \
            and (not math.isfinite(arrival_mean_interval) or arrival_mean_interval <= 0):
        raise ValueError(
            f"arrival_mean_interval은 양의 유한한 수여야 한다: {arrival_mean_interval!r}"
        )

    rng = Mulberry32(seed)

    def rand_ids(count: int) -> list[int]:
        return [rng.next_u32() % vocab_limit for _ in range(count)]

    shared_len = int(shared_prefix_ratio * prompt_tokens)
    shared_prefix = rand_ids(shared_len) if shared_len > 0 else []
    long_period = max(1, round(1.0 / long_prompt_ratio)) if long_prompt_ratio > 0.0 else None

    rows = []
    long_shared_prefix = None
    for i in range(n):
        is_long = long_period is not None and i % long_period == 0
        if is_long:
            generated = rand_ids(long_prompt_len)
            if long_shared_prefix_tokens:
                if long_shared_prefix is None:
                    long_shared_prefix = generated[:long_shared_prefix_tokens]
                prompt_ids = long_shared_prefix + generated[long_shared_prefix_tokens:]
            else:
                prompt_ids = generated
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

    if arrival_mean_interval is not None:
        arrivals = poisson_arrivals(seed, n, float(arrival_mean_interval))
        for row, arrival in zip(rows, arrivals):
            row["arrival"] = arrival

    nominal_output_len = output_len
    if output_len_min is not None:
        # 짝을 맞춰 뽑아 평균이 (최솟값+최댓값)/2가 되게 한다.
        for index in range(0, n - 1, 2):
            drawn = output_len_min + rng.next_u32() % (
                output_len_max - output_len_min + 1
            )
            rows[index]["output_len"] = drawn
            rows[index + 1]["output_len"] = output_len_min + output_len_max - drawn
        if n % 2:
            rows[-1]["output_len"] = (output_len_min + output_len_max) // 2
        nominal_output_len = (output_len_min + output_len_max) // 2

    header = {
        "format": TRACE_FORMAT,
        "seed": seed,
        "n": n,
        "prompt_tokens": prompt_tokens,
        "output_len": nominal_output_len,
        "shared_prefix_ratio": shared_prefix_ratio,
        "long_prompt_ratio": long_prompt_ratio,
        "long_prompt_len": long_prompt_len,
        "vocab_limit": vocab_limit,
    }
    if long_shared_prefix_tokens:
        header["long_shared_prefix_tokens"] = long_shared_prefix_tokens
    if arrival_mean_interval is not None:
        header["arrival_mean_interval"] = float(arrival_mean_interval)
    if output_len_min is not None:
        header["output_len_min"] = output_len_min
        header["output_len_max"] = output_len_max
    return {"header": header, "rows": rows}


def make_ch09_burst_trace(*, seed: int = 0, n: int = 32, vocab_limit: int = 4096,
                          prompt_len_min: int = 16, prompt_len_max: int = 256,
                          output_len_min: int = 16, output_len_max: int = 128) -> dict:
    """ch09 비교에 쓰는 모든 요청이 동시에 도착하는 고정 길이 분포를 만든다."""
    if type(n) is not int or n < 1:
        raise ValueError(f"n은 1 이상의 int여야 한다: {n!r}")
    if type(vocab_limit) is not int or vocab_limit < 1:
        raise ValueError(f"vocab_limit은 1 이상의 int여야 한다: {vocab_limit!r}")
    ranges = (
        ("prompt_len_min", prompt_len_min), ("prompt_len_max", prompt_len_max),
        ("output_len_min", output_len_min), ("output_len_max", output_len_max),
    )
    for name, value in ranges:
        if type(value) is not int or value < 1:
            raise ValueError(f"{name}은 1 이상의 int여야 한다: {value!r}")
    if prompt_len_min > prompt_len_max:
        raise ValueError("prompt_len_min은 prompt_len_max보다 클 수 없다")
    if output_len_min > output_len_max:
        raise ValueError("output_len_min은 output_len_max보다 클 수 없다")

    rng = Mulberry32(seed)
    prompt_lengths = [prompt_len_min + rng.next_u32() % (prompt_len_max - prompt_len_min + 1)
                      for _ in range(n)]
    output_lengths = [output_len_min + rng.next_u32() % (output_len_max - output_len_min + 1)
                      for _ in range(n)]
    rows = []
    for index, (prompt_len, output_len) in enumerate(zip(prompt_lengths, output_lengths)):
        prompt_ids = [rng.next_u32() % vocab_limit for _ in range(prompt_len)]
        rows.append({
            "id": index, "arrival": 0.0, "prompt_ids": prompt_ids,
            "output_len": output_len, "long": False,
        })
    header = {
        "format": TRACE_FORMAT,
        "trace_kind": "ch09-burst",
        "seed": seed,
        "n": n,
        "arrival": 0.0,
        "prompt_len_min": prompt_len_min,
        "prompt_len_max": prompt_len_max,
        "output_len_min": output_len_min,
        "output_len_max": output_len_max,
        "vocab_limit": vocab_limit,
    }
    return {"header": header, "rows": rows}


def make_trace(seed: int = 0, rate: float | None = None, length_dist: str | None = None,
               *, n: int = 64, prompt_len: int = 8, prompt_tokens: int | None = None,
               output_len: int = 32, shared_prefix_ratio: float = 0.0,
               long_prompt_ratio: float = 0.0, long_prompt_len: int = 2048,
               long_shared_prefix_tokens: int = 0, vocab_limit: int = 4096,
               arrival_mean_interval: float | None = None,
               output_len_min: int | None = None,
               output_len_max: int | None = None) -> dict:
    """ch08의 위치 인자와 ch10의 키워드 인자를 모두 받아 트레이스를 만든다."""
    if rate is not None or length_dist is not None:
        if output_len_min is not None or output_len_max is not None:
            raise ValueError("출력 길이 범위는 ch10 트레이스에만 쓸 수 있다")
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
        long_shared_prefix_tokens=long_shared_prefix_tokens,
        vocab_limit=vocab_limit,
        arrival_mean_interval=arrival_mean_interval,
        output_len_min=output_len_min,
        output_len_max=output_len_max,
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
    lines = [json.dumps(trace["header"], ensure_ascii=False, allow_nan=False)]
    lines.extend(json.dumps(row, ensure_ascii=False, allow_nan=False) for row in rows)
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
    """header에 적힌 생성 인자로 같은 ch08·ch09·ch10 트레이스를 다시 만든다."""
    if header.get("trace_kind") == "ch09-burst":
        required = (
            "format", "trace_kind", "seed", "n", "arrival", "prompt_len_min",
            "prompt_len_max", "output_len_min", "output_len_max", "vocab_limit",
        )
        missing = [key for key in required if key not in header]
        if missing:
            raise ValueError(f"ch09 트레이스 머리말에 키가 없다: {missing}")
        if header["format"] != TRACE_FORMAT:
            raise ValueError(f"ch09 트레이스 형식이 다르다: {header['format']!r}")
        if header["arrival"] != 0.0:
            raise ValueError("ch09-burst 트레이스의 arrival은 0.0이어야 한다")
        return make_ch09_burst_trace(
            seed=header["seed"], n=header["n"], vocab_limit=header["vocab_limit"],
            prompt_len_min=header["prompt_len_min"], prompt_len_max=header["prompt_len_max"],
            output_len_min=header["output_len_min"], output_len_max=header["output_len_max"],
        )
    if "format" in header or "prompt_tokens" in header:
        return _make_ch10_trace(
            seed=int(header.get("seed", 0)),
            n=int(header.get("n", 64)),
            prompt_tokens=int(header.get("prompt_tokens", 128)),
            output_len=int(header.get("output_len", 32)),
            shared_prefix_ratio=float(header.get("shared_prefix_ratio", 0.0)),
            long_prompt_ratio=float(header.get("long_prompt_ratio", 0.0)),
            long_prompt_len=int(header.get("long_prompt_len", 2048)),
            long_shared_prefix_tokens=int(header.get("long_shared_prefix_tokens", 0)),
            vocab_limit=int(header.get("vocab_limit", 4096)),
            arrival_mean_interval=(
                float(header["arrival_mean_interval"])
                if "arrival_mean_interval" in header else None
            ),
            output_len_min=header.get("output_len_min"),
            output_len_max=header.get("output_len_max"),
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
