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
import statistics
from numbers import Real
from pathlib import Path


_STAGE_TIME_COLUMNS = ["combo", "prefill", "decode", "sched", "other", "total"]
_PHASE_COLUMNS = [
    "prompt_len", "batch", "n", "ttft_ms", "tpot_ms", "itl_ms", "e2e_ms",
    "tokens_per_second",
]


def table_path(name: str) -> Path:
    """$EVIDENCE_TABLE_DIR/<name>. 변수가 없거나 이름에 경로 구분자가 있으면 오류다."""
    root = os.environ.get("EVIDENCE_TABLE_DIR")
    if not root:
        raise ValueError("EVIDENCE_TABLE_DIR 환경 변수가 없다")
    if not name or "/" in name or "\\" in name or Path(name).name != name:
        raise ValueError(f"표 이름은 경로 구분자 없는 파일 이름이어야 한다: {name!r}")
    return Path(root) / name


def _validate_table_cells(columns: list[dict], rows: list[list]) -> None:
    """Reject cells whose JSON type is ambiguous for a measurement table."""
    names = [column.get("name", index) for index, column in enumerate(columns)]
    for row_index, row in enumerate(rows):
        row_name = row[0] if row else row_index
        for column_index, value in enumerate(row):
            if isinstance(value, (bool, list, dict)):
                column_name = (
                    names[column_index] if column_index < len(names) else column_index
                )
                raise ValueError(
                    f"표 행 {row_index}(행 이름 {row_name!r})의 {column_name!r} "
                    "열 셀은 bool·list·dict를 허용하지 않는다"
                )


def write_table(name: str, columns: list[dict], rows: list[list], meta: dict | None = None) -> Path:
    """표 JSON(columns·rows만)을 쓰고 경로를 돌려준다.

    meta가 주어지면 표 옆 형제 파일 `<이름>.meta.json`에 따로 쓴다. 표 문서
    안에는 meta를 넣지 않는다(증거 스키마의 table은 columns·rows만 허용).
    """
    _validate_table_cells(columns, rows)
    path = table_path(name)
    doc = {"columns": columns, "rows": rows}
    text = json.dumps(doc, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    if meta is not None:
        meta_path = table_path(name + ".meta.json")
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return path


def _median_whole_row_index(values: list, *, name: str) -> int:
    """Return the lower-middle value's trial, breaking ties by trial order."""
    numeric = [
        isinstance(value, Real) and not isinstance(value, bool)
        for value in values
    ]
    if not all(numeric):
        raise ValueError(f"{name} 칸은 모든 trial에서 숫자여야 한다")
    ordered_trials = sorted(
        range(len(values)),
        key=lambda trial_index: (float(values[trial_index]), trial_index),
    )
    selected_value = float(values[ordered_trials[(len(values) - 1) // 2]])
    return next(
        trial_index for trial_index in ordered_trials
        if float(values[trial_index]) == selected_value
    )


def _median_meta_numbers(values: list, name: str):
    if any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
        raise ValueError(f"trial마다 {name}은 숫자여야 한다")
    return statistics.median(values)


def _merge_warmup_meta(meta: dict, trial_metas: list[dict]) -> None:
    if any("min_warmup_s" in trial_meta for trial_meta in trial_metas):
        if not all("min_warmup_s" in trial_meta for trial_meta in trial_metas):
            raise ValueError("trial마다 min_warmup_s meta가 다르다")
        values = [trial_meta["min_warmup_s"] for trial_meta in trial_metas]
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
            raise ValueError("trial마다 min_warmup_s은 숫자여야 한다")
        if any(value != values[0] for value in values[1:]):
            raise ValueError("trial마다 min_warmup_s가 다르다")
        meta["min_warmup_s"] = values[0]

    if any("warmup_calls" in trial_meta for trial_meta in trial_metas):
        if not all("warmup_calls" in trial_meta for trial_meta in trial_metas):
            raise ValueError("trial마다 warmup_calls meta가 다르다")
        values = [trial_meta["warmup_calls"] for trial_meta in trial_metas]
        if all(isinstance(value, dict) for value in values):
            combos = set(values[0])
            if any(set(value) != combos for value in values[1:]):
                raise ValueError("trial마다 warmup_calls 행이 다르다")
            meta["warmup_calls"] = {
                combo: _median_meta_numbers(
                    [value[combo] for value in values], "warmup_calls"
                )
                for combo in values[0]
            }
        elif not any(isinstance(value, dict) for value in values):
            meta["warmup_calls"] = _median_meta_numbers(values, "warmup_calls")
        else:
            raise ValueError("trial마다 warmup_calls 형태가 다르다")


def median_trial_tables(tables: list[dict]) -> dict:
    """Repeat measurements into one table, retaining per-cell trial statistics.

    Numeric cells without null use the median of their values across trials. If
    any trial is null, the output cell is null and its sidecar stats retain the
    total/null counts and valid values. Other cells must be identical because
    they identify a row rather than measure a quantity. The exact stage-time and
    ch05 phase column axes are different: when every numeric cell is non-null,
    each row selects the whole trial row whose ``total`` or ``e2e_ms`` is the
    median (the lower middle value for even counts), preserving their part-sum
    or ratio relationships. If any numeric cell has null, including the selection
    key, the row uses cell-wise output instead. Hybrid rows are not produced.
    ``trials.selected`` lists only actual whole-row selections; fallback rows are
    omitted, so it does not represent every row. Ties use the earliest trial. The
    sidecar metadata contains the trial count, selected trial numbers, and the
    range of every numeric cell, as well as the range across all numeric cells.
    Per-combo
    ``measurements`` are concatenated in trial order. In that case ``repeats``
    is the total raw sample count per combo, while ``trials.n`` counts the outer
    trials.
    """
    if not tables:
        raise ValueError("trial 표가 비어 있다")
    columns = tables[0]["columns"]
    names = [column["name"] for column in columns]
    for table in tables[1:]:
        if [column["name"] for column in table["columns"]] != names:
            raise ValueError("trial마다 표 열이 다르다")
        if len(table["rows"]) != len(tables[0]["rows"]):
            raise ValueError("trial마다 행 수가 다르다")

    axis_columns = list((tables[0].get("meta") or {}).get("axis_columns") or [])
    for table in tables[1:]:
        current_axes = list((table.get("meta") or {}).get("axis_columns") or [])
        if current_axes != axis_columns:
            raise ValueError("trial마다 axis_columns가 다르다")
    if len(set(axis_columns)) != len(axis_columns):
        raise ValueError("axis_columns에 같은 열이 반복되면 안 된다")
    unknown_axes = [name for name in axis_columns if name not in names]
    if unknown_axes:
        raise ValueError(f"axis_columns에 표에 없는 열이 있다: {unknown_axes}")
    axis_names = set(axis_columns)

    stage_time = names == _STAGE_TIME_COLUMNS
    phase = names == _PHASE_COLUMNS
    selection_key = "total" if stage_time else "e2e_ms" if phase else None
    selection_index = names.index(selection_key) if selection_key is not None else None
    selected_trials = []
    rows = []
    cell_stats = []
    all_numeric = []
    for row_index, first_row in enumerate(tables[0]["rows"]):
        selected_row = None
        selected_index = None
        if selection_key is not None:
            selection_values = [
                table["rows"][row_index][selection_index] for table in tables
            ]
            if not any(value is None for value in selection_values):
                selected_index = _median_whole_row_index(
                    selection_values, name=selection_key,
                )
        output_row = []
        nullable_columns = set()
        for column_index, name in enumerate(names):
            values = [table["rows"][row_index][column_index] for table in tables]
            if name in axis_names:
                first_value = values[0]
                if any(
                    type(value) is not type(first_value) or value != first_value
                    for value in values[1:]
                ):
                    raise ValueError(f"trial {name!r} 축 값이 다르다")
                output_row.append(first_value)
                continue
            numeric = [
                isinstance(value, Real) and not isinstance(value, bool)
                for value in values
            ]
            n_null = sum(value is None for value in values)
            if any(numeric) or all(value is None for value in values):
                if not all(numeric):
                    if any(
                        value is not None
                        for value, is_numeric in zip(values, numeric)
                        if not is_numeric
                    ):
                        raise ValueError(f"trial {name!r} 칸의 타입이 섞여 있다")
                    numbers = [
                        float(value)
                        for value, is_numeric in zip(values, numeric)
                        if is_numeric
                    ]
                else:
                    numbers = [float(value) for value in values]
                if n_null:
                    nullable_columns.add(column_index)
                    output_row.append(None)
                    stats = {
                        "row": row_index,
                        "column": name,
                        "n": len(values),
                        "n_null": n_null,
                        "min": min(numbers) if numbers else None,
                        "max": max(numbers) if numbers else None,
                        "values": numbers,
                    }
                else:
                    output_row.append(statistics.median(values))
                    stats = {
                        "row": row_index,
                        "column": name,
                        "n": len(numbers),
                        "min": min(numbers),
                        "max": max(numbers),
                    }
                cell_stats.append(stats)
                all_numeric.extend(numbers)
            else:
                if any(value != values[0] for value in values[1:]):
                    raise ValueError(f"trial {name!r} 칸의 Identifiers가 다르다")
                output_row.append(values[0])
        if selected_index is not None and not nullable_columns:
            selected_row = list(tables[selected_index]["rows"][row_index])
            if stage_time:
                selected_trials.append({
                    "row": row_index,
                    "combo": first_row[0],
                    "trial": selected_index + 1,
                })
            else:
                selected_trials.append({
                    "row": row_index,
                    "prompt_len": first_row[0],
                    "batch": first_row[1],
                    "trial": selected_index + 1,
                })
        rows.append(selected_row if selected_row is not None else output_row)

    meta = dict(tables[0].get("meta") or {})
    trial_metas = [table.get("meta") or {} for table in tables]
    _merge_warmup_meta(meta, trial_metas)
    if any("measurements" in trial_meta for trial_meta in trial_metas):
        if not all(
            isinstance(trial_meta.get("measurements"), dict)
            for trial_meta in trial_metas
        ):
            raise ValueError("trial마다 measurements는 combo map이어야 한다")
        measurement_maps = [trial_meta["measurements"] for trial_meta in trial_metas]
        combos = set(measurement_maps[0])
        if any(set(measurement_map) != combos for measurement_map in measurement_maps[1:]):
            raise ValueError("trial마다 measurements의 combo가 다르다")
        combined_measurements = {}
        for measurement_map in measurement_maps:
            for combo, samples in measurement_map.items():
                if not isinstance(samples, (list, tuple)):
                    raise ValueError(f"{combo}의 측정 표본은 목록이어야 한다")
                combined_measurements.setdefault(combo, []).extend(samples)
        meta["measurements"] = combined_measurements
        if combined_measurements and "repeats" in meta:
            counts = {len(samples) for samples in combined_measurements.values()}
            if len(counts) != 1:
                raise ValueError("결합 후 combo별 원 측정 표본 수가 다르다")
            meta["repeats"] = counts.pop()
    trial_meta = {
        "n": len(tables),
        "min": min(all_numeric) if all_numeric else None,
        "max": max(all_numeric) if all_numeric else None,
        "cells": cell_stats,
    }
    if selection_key is not None:
        trial_meta["selected"] = selected_trials
    meta["trials"] = trial_meta
    return {"columns": columns, "rows": rows, "meta": meta}


def write_table_with_meta_sidecar(
    name: str, columns: list[dict], rows: list[list], meta: dict,
) -> Path:
    """Write columns/rows only and put meta in ``<name>.meta.json``."""
    _validate_table_cells(columns, rows)
    path = write_table(name, columns, rows)
    meta_path = table_path(name + ".meta.json")
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )
    return path