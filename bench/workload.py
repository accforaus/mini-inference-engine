"""ch08 형식 트레이스를 읽고 쓰는 최소 유틸리티."""

from __future__ import annotations

import json
from pathlib import Path

HEADER_KEYS = ("generator", "version", "seed", "rate", "n", "len_dist", "prompt_len")
GENERATOR = "mie trace make"
VERSION = 1

__all__ = ["HEADER_KEYS", "load_trace", "trace_to_text", "write_trace"]


def _parse_line(line: str, where: str) -> dict:
    try:
        row = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(f"{where}: JSON이 아니다: {error}") from error
    if not isinstance(row, dict):
        raise ValueError(f"{where}: JSON 객체가 아니다")
    return row


def trace_to_text(document: dict) -> str:
    """트레이스 문서을 ch08 형식의 JSONL 문자열로 만든다."""
    if not isinstance(document, dict) or "header" not in document or "requests" not in document:
        raise ValueError("trace 문서에 header와 requests가 필요하다")
    lines = [json.dumps(document["header"], ensure_ascii=False)]
    lines.extend(json.dumps(row, ensure_ascii=False) for row in document["requests"])
    return "\n".join(lines) + "\n"


def write_trace(path: str | Path, document: dict) -> None:
    """트레이스 문서을 UTF-8 JSONL 파일로 쓴다."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(trace_to_text(document), encoding="utf-8")


def load_trace(path: str | Path) -> dict:
    """ch08 형식 트레이스를 검증하고 ``{"header", "requests"}``로 돌려준다."""
    text = Path(path).read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("트레이스가 비어 있다")
    header = _parse_line(lines[0], "첫 줄")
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
