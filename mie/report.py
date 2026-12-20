"""표 레코드용 JSON 쓰기.

진입점의 `--table-out <이름>`은 이 이름을 $EVIDENCE_TABLE_DIR/<이름>에 쓴다.
이 경로는 증거 수집 도구가 실행마다 만들어 넘기는 임시 디렉터리다.
표 파일 안에는 "columns"와 "rows"만 쓴다(증거 스키마가 이 두 키만 허용한다).
측정 명령이 meta를 주면 표 파일 안에 넣지 않고 같은 디렉터리의 형제 파일
`<이름>.meta.json`으로 쓴다. 증거 수집기는 실행 후 임시 디렉터리를 지우므로
형제 파일도 함께 사라진다. 재현성은 레코드의 command·env·lab.commit이 보장한다.
F170 엔진 호출부(ch11 일괄·ch12 비교)는 같은 모양을 명시적으로 고르는
write_table_with_meta_sidecar를 쓴다.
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
    """표 JSON(columns·rows만)을 쓰고 경로를 돌려준다.

    meta가 주어지면 표 옆 형제 파일 `<이름>.meta.json`에 따로 쓴다. 표 문서
    안에는 meta를 넣지 않는다(증거 스키마의 table은 columns·rows만 허용).
    """
    path = table_path(name)
    doc = {"columns": columns, "rows": rows}
    text = json.dumps(doc, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")
    if meta is not None:
        meta_path = table_path(name + ".meta.json")
        meta_path.write_text(json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8")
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