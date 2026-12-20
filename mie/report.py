"""표 레코드용 JSON 쓰기.

진입점의 `--table-out <이름>`은 이 이름을 $EVIDENCE_TABLE_DIR/<이름>에 쓴다.
이 경로는 증거 수집 도구가 실행마다 만들어 넘기는 임시 디렉터리다.
기본 write_table은 기존 동작을 유지한다. F170 대상처럼 meta를 표와 분리해야
하는 호출부는 write_table_with_meta_sidecar를 opt-in으로 사용한다.
"""

import json
import os
from pathlib import Path


def table_path(name: str) -> Path:
    """$EVIDENCE_TABLE_DIR/<name>. 변수가 없거나 이름에 경로 구분자가 있으면 오류다."""
    root = os.environ.get("EVIDENCE_TABLE_DIR")
    if not root:
        raise ValueError("EVIDENCE_TABLE_DIR 환경 변수가 없다")
    if not name or "/" in name or "\\" in name or Path(name).name != name:
        raise ValueError(f"표 이름은 경로 구분자 없는 파일 이름이어야 한다: {name!r}")
    return Path(root) / name


def write_table(name: str, columns: list[dict], rows: list[list], meta: dict | None = None) -> Path:
    """표 JSON을 쓰고 경로를 돌려준다. meta가 없으면 기존 스키마를 유지한다."""
    path = table_path(name)
    doc = {"columns": columns, "rows": rows}
    if meta is not None:
        doc["meta"] = meta
    text = json.dumps(doc, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def write_table_with_meta_sidecar(
    name: str, columns: list[dict], rows: list[list], meta: dict,
) -> Path:
    """Write columns/rows only and put meta in ``<name>.meta.json``."""
    path = write_table(name, columns, rows)
    meta_path = table_path(name + ".meta.json")
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )
    return path