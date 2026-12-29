"""Derive the ch12 Amdahl record from an injected stage-time JSON table."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

from bench.run_ch12_stage_time import COLUMNS as STAGE_COLUMNS
from bench.run_ch12_stage_time import coerce_stage_row, table_sha256
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from sim.amdahl import amdahl_limit, amdahl_speedup

INPUT_ID = "ch12-stage-time-smollm2-135m-cpu"
STAGE_COMMAND = (
    "python bench/run_ch12_stage_time.py --threads 4 --trials 5 "
    "--table-out ch12_stage_time.json"
)
COLUMNS = ("combo", "predicted_speedup", "measured_latency_ratio", "limit_speedup")
TARGET_STAGES = ("prefill", "decode", "sched")


def _rows(document: dict) -> list[dict]:
    if not isinstance(document, dict):
        raise TypeError("stage-time JSON은 객체여야 한다")
    columns = document.get("columns")
    if columns is not None:
        names = [column.get("name") if isinstance(column, dict) else column for column in columns]
        if tuple(names) != STAGE_COLUMNS:
            raise ValueError(f"stage-time 열 축이 고정된 형식과 다르다: {names!r}")
    raw_rows = document.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError("stage-time JSON에 행이 없다")
    return [coerce_stage_row(row) for row in raw_rows]


def _measurement_map(document: dict) -> dict:
    meta = document.get("meta") or {}
    raw = meta.get("measurements", document.get("measurements", {}))
    if isinstance(raw, dict):
        return raw
    grouped = {}
    for value in raw:
        row = coerce_stage_row(value)
        grouped.setdefault(row["combo"], []).append(row)
    return grouped


def _samples(raw: dict, row: dict) -> list[dict]:
    value = raw.get(row["combo"])
    if value is None:
        return [row]
    if isinstance(value, dict) and "samples" in value:
        value = value["samples"]
    if isinstance(value, dict):
        values = [value]
    elif isinstance(value, (list, tuple)):
        if len(value) == len(STAGE_COLUMNS) and not isinstance(value[0], (dict, list, tuple)):
            values = [value]
        else:
            values = list(value)
    else:
        raise TypeError(f"{row['combo']}의 측정 표본 형식이 올바르지 않다")
    if not values:
        raise ValueError(f"{row['combo']}의 측정 표본이 비어 있다")
    return [coerce_stage_row(sample, row["combo"]) for sample in values]


def _mean_and_spread(samples: list[dict], name: str) -> tuple[float, float]:
    values = [sample[name] for sample in samples]
    mean = math.fsum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    variance = math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(variance)


def _improved(baseline_samples, combo_samples, name: str) -> bool:
    baseline_mean, baseline_spread = _mean_and_spread(baseline_samples, name)
    combo_mean, combo_spread = _mean_and_spread(combo_samples, name)
    tolerance = max(baseline_spread, combo_spread)
    return combo_mean < baseline_mean - tolerance - 1e-12


def _validate_input(document: dict, input_id: str | None) -> None:
    meta = document.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("stage-time 입력에 meta가 없다")
    record_id = meta.get("inputs")
    if not isinstance(record_id, str) or not record_id:
        raise ValueError("stage-time 입력에 레코드 id가 없다")
    if input_id is not None and input_id != record_id:
        raise ValueError(f"stage-time 입력 id가 다르다: {input_id!r} != {record_id!r}")
    if meta.get("command") != STAGE_COMMAND:
        raise ValueError("stage-time 입력 명령이 기록된 레코드 명령과 다르다")
    if meta.get("batch_size") != 1:
        raise ValueError("Amdahl 계산은 배치 크기 1의 stage-time 입력만 받는다")
    if meta.get("sha256") != table_sha256(document):
        raise ValueError("stage-time 입력 sha256이 표 내용과 다르다")


def build_amdahl_table(document: dict, input_id: str | None = None) -> dict:
    """Build predicted, measured, and limit speedups from stage-time rows.

    Only improved ``prefill``, ``decode``, and ``sched`` stages enter the Amdahl
    sum.  ``other`` is deliberately excluded.  Repeat sample standard
    deviations provide the tolerance for the improvement decision; the row
    values remain the source of the fractions and measured combined speedups.
    """
    rows = _rows(document)
    _validate_input(document, input_id)
    measurements = _measurement_map(document)
    samples = {row["combo"]: _samples(measurements, row) for row in rows}
    baseline = rows[0]
    if baseline["total"] <= 0.0:
        raise ValueError("기준 판의 total은 양수여야 한다")

    output_rows = []
    included_stages = {}
    fraction_sums = {}
    null_reasons = []
    for index, row in enumerate(rows):
        if row["total"] <= 0.0:
            raise ValueError(f"{row['combo']}의 total은 양수여야 한다")
        fractions = []
        speedups = []
        included = []
        if index > 0:
            for name in TARGET_STAGES:
                if not _improved(samples[baseline["combo"]], samples[row["combo"]], name):
                    continue
                included.append(name)
                before = baseline[name]
                after = row[name]
                if after <= 0.0:
                    raise ValueError(f"개선된 {name} 단계 시간이 양수가 아니다")
                fractions.append(before / baseline["total"])
                speedups.append(before / after)
        included_stages[row["combo"]] = included
        fraction_sums[row["combo"]] = math.fsum(fractions)
        if index > 0 and not included:
            predicted = None
            limit = None
            null_reasons.append({
                "combo": row["combo"],
                "fields": ["predicted_speedup", "limit_speedup"],
                "reason": "no stage improved beyond the repeat-sample noise",
            })
        else:
            predicted = amdahl_speedup(fractions, speedups)
            limit = amdahl_limit(fractions)
        output_rows.append([
            row["combo"],
            predicted,
            baseline["total"] / row["total"],
            limit,
        ])

    meta = {
        key: value
        for key, value in (document.get("meta") or {}).items()
        if key != "measurements"
    }
    meta["inputs"] = input_id or meta.get("inputs") or INPUT_ID
    meta["batch_size"] = 1
    meta["included_stages"] = included_stages
    meta["fraction_sum"] = fraction_sums
    if null_reasons:
        meta["null_reasons"] = null_reasons
    return {
        "columns": [
            {"name": "combo"},
            *({"name": name, "unit": "x"} for name in COLUMNS[1:]),
        ],
        "rows": output_rows,
        "meta": meta,
    }


def run_amdahl(document: dict, input_id: str | None = None) -> dict:
    """Dependency-injection-friendly alias for the pure record builder."""
    return build_amdahl_table(document, input_id=input_id)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_ch12_amdahl.py", allow_abbrev=False)
    parser.add_argument(
        "--inputs", "--stage-time", "--input", dest="inputs", required=True, type=Path,
        help="stage-time JSON 입력 파일",
    )
    parser.add_argument("--input-id", default=None,
                        help="stage-time 레코드 ID. omitted이면 입력 meta의 ID를 사용한다")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS)
    parser.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    input_path = args.inputs
    if not input_path.is_file() and not input_path.is_absolute():
        table_dir = os.environ.get("EVIDENCE_TABLE_DIR")
        if table_dir:
            candidate = Path(table_dir) / input_path
            if candidate.is_file():
                input_path = candidate
    if not input_path.is_file():
        parser.error(f"--inputs 파일을 찾을 수 없다: {args.inputs}")
    try:
        with pinned_threads(args.threads):
            document = json.loads(input_path.read_text(encoding="utf-8"))
            if not isinstance(document, dict):
                raise TypeError("stage-time JSON은 객체여야 한다")
            sidecar_path = Path(str(input_path) + ".meta.json")
            if sidecar_path.is_file():
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                if not isinstance(sidecar, dict):
                    raise ValueError("stage-time meta sidecar는 객체여야 한다")
                inline_meta = document.get("meta") or {}
                if not isinstance(inline_meta, dict):
                    raise TypeError("stage-time JSON meta는 객체여야 한다")
                document = dict(document)
                document["meta"] = {**inline_meta, **sidecar}
            elif not isinstance(document.get("meta"), dict):
                raise ValueError(f"stage-time meta sidecar를 찾을 수 없다: {sidecar_path}")
            input_id = args.input_id or (document.get("meta") or {}).get("inputs")
            table = build_amdahl_table(document, input_id=input_id)
            table["meta"]["threads"] = thread_metadata(args.threads)
    except (OSError, TypeError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))
    if args.table_out is not None:
        from mie import report
        try:
            report.write_table(args.table_out, table["columns"], table["rows"], table.get("meta"))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    print(json.dumps(table, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
