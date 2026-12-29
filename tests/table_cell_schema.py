"""공개 저장소 시험이 공유하는 표 셀 값과 스키마 오류 규칙."""

import math


MAX_SAFE_INTEGER = 2**53 - 1


def valid_cell(value):
    """Return whether one table cell has a supported scalar value."""
    if value is None or isinstance(value, str):
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return abs(value) <= MAX_SAFE_INTEGER
    if isinstance(value, float):
        if not math.isfinite(value):
            return False
        return not value.is_integer() or abs(value) <= MAX_SAFE_INTEGER
    return False


def _structure_error(record_index, message):
    return (record_index, None, None, message)


def schema_errors(document):
    """Return structural errors and invalid cells with their original positions."""
    errors = []
    for record_index, record in enumerate(document["records"]):
        table = record.get("table")
        if not isinstance(table, dict):
            errors.append(_structure_error(record_index, "table must be an object"))
            continue

        required = {"columns", "rows"}
        missing = sorted(required - table.keys())
        extra = sorted(set(table) - required)
        if missing:
            errors.append(_structure_error(
                record_index, f"missing table keys: {missing}"
            ))
        if extra:
            errors.append(_structure_error(
                record_index, f"unsupported table keys: {extra}"
            ))

        columns = table.get("columns")
        rows = table.get("rows")
        if not missing and not extra:
            if not isinstance(columns, list) or not isinstance(rows, list):
                errors.append(_structure_error(
                    record_index, "table columns and rows must be arrays"
                ))
            else:
                names = [
                    column.get("name") if isinstance(column, dict) else None
                    for column in columns
                ]
                if any(name is None for name in names):
                    errors.append(_structure_error(
                        record_index, "every column must have a name"
                    ))
                elif any(name in names[:index] for index, name in enumerate(names)):
                    errors.append(_structure_error(record_index, "duplicate column name"))
                else:
                    row_errors = [
                        _structure_error(
                            record_index,
                            f"row {row_index} length does not match column count",
                        )
                        for row_index, row in enumerate(rows)
                        if not isinstance(row, (list, tuple)) or len(row) != len(columns)
                    ]
                    if row_errors:
                        errors.extend(row_errors)

        if isinstance(rows, list):
            for row_index, row in enumerate(rows):
                if not isinstance(row, (list, tuple)):
                    continue
                for column_index, value in enumerate(row):
                    if not valid_cell(value):
                        errors.append((record_index, row_index, column_index, value))
    return errors
