"""시드 고정 트레이스(도착 시각, 출력 길이, 프롬프트 토큰) 생성과 파일 입출력."""

import json
from pathlib import Path

from sim.batching import generate_workload

__all__ = [
    "load_trace",
    "make_trace",
    "trace_from_header",
    "trace_to_text",
    "write_trace",
]

HEADER_KEYS = ("generator", "version", "seed", "rate", "n", "len_dist", "prompt_len")
GENERATOR = "mie trace make"
VERSION = 1


def make_trace(seed: int, rate: float, length_dist: str, *, n: int = 64,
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


def trace_to_text(doc: dict) -> str:
    lines = [json.dumps(doc["header"], ensure_ascii=False)]
    lines.extend(json.dumps(row, ensure_ascii=False) for row in doc["requests"])
    return "\n".join(lines) + "\n"


def write_trace(path: str | Path, doc: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(trace_to_text(doc), encoding="utf-8")


def _parse_line(line: str, where: str) -> dict:
    try:
        row = json.loads(line)
    except json.JSONDecodeError as e:
        raise ValueError(f"{where}: JSON이 아니다: {e}") from e
    if not isinstance(row, dict):
        raise ValueError(f"{where}: JSON 객체가 아니다")
    return row


def load_trace(path: str | Path) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("트레이스가 비어 있다")
    header = _parse_line(lines[0], "첫 줄")
    missing = [key for key in HEADER_KEYS if key not in header]
    if missing:
        raise ValueError(f"트레이스 머리말에 키가 없다: {missing}")
    if header.get("generator") != GENERATOR or header.get("version") != VERSION:
        raise ValueError(
            f"트레이스 생성기/버전이 다르다: {header.get('generator')!r} v{header.get('version')!r}"
        )
    requests = []
    for no, line in enumerate(lines[1:], 2):
        row = _parse_line(line, f"{no}번째 줄")
        for key in ("id", "arrival", "output_len", "prompt_ids"):
            if key not in row:
                raise ValueError(f"{no}번째 줄에 {key}가 없다")
        if row["output_len"] < 1:
            raise ValueError(f"{no}번째 줄 output_len이 1 미만이다: {row['output_len']!r}")
        if not row["prompt_ids"]:
            raise ValueError(f"{no}번째 줄 prompt_ids가 비어 있다")
        requests.append(row)
    if not requests:
        raise ValueError("트레이스에 요청이 없다")
    return {"header": header, "requests": requests}


def trace_from_header(header: dict) -> dict:
    missing = [key for key in HEADER_KEYS if key not in header]
    if missing:
        raise ValueError(f"트레이스 머리말에 키가 없다: {missing}")
    if header.get("generator") != GENERATOR or header.get("version") != VERSION:
        raise ValueError(
            f"트레이스 생성기/버전이 다르다: {header.get('generator')!r} v{header.get('version')!r}"
        )
    doc = make_trace(
        int(header["seed"]), float(header["rate"]), str(header["len_dist"]),
        n=int(header["n"]), prompt_len=int(header["prompt_len"]),
    )
    return {"header": dict(header), "requests": doc["requests"]}
