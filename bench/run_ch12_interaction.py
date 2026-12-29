"""Derive the ch12 prefix-cache/chunked-prefill interaction record.

The input is the JSON table and metadata sidecar written by
``bench/run_ch12_ablation.py``.  No engine or model is loaded: the calculation
uses only the raw per-round samples retained in ``meta.measurements``.
"""

import argparse
import json
import math
from numbers import Real
import os
from pathlib import Path
from statistics import median
import sys

from bench.run_ch12_stage_time import table_sha256
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata


INPUT_ID = "ch12-ablation-smollm2-135m-sharedprefix-cpu"
INPUT_COMMAND = (
    "python bench/run_ch12_ablation.py --trace bench/traces/ch12-sharedprefix.jsonl "
    "--steps nocache,kv,static,continuous,paged,prefix,chunked --threads 4 --trials 5 "
    "--table-out ch12_ablation_sharedprefix.json"
)
METRICS = ("ttft_p50_s", "tpot_p95_s")
COLUMNS = ("metric", "median", "min", "max", "sign_changed")
WITHOUT_PREFIX_COMBO = "nocache+kv+static+continuous+paged+chunked"


def _validate_input(document: dict, input_id: str | None) -> None:
    if not isinstance(document, dict):
        raise TypeError("ablation JSON은 객체여야 한다")
    if "columns" not in document or "rows" not in document:
        raise ValueError("ablation 입력에 columns 또는 rows가 없다")
    meta = document.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("ablation 입력에 meta가 없다")
    record_id = meta.get("inputs")
    if not isinstance(record_id, str) or not record_id:
        raise ValueError("ablation 입력에 레코드 id가 없다")
    if record_id != INPUT_ID:
        raise ValueError(f"ablation 입력 id가 대상 레코드와 다르다: {record_id!r}")
    if input_id is not None and input_id != record_id:
        raise ValueError(f"ablation 입력 id가 다르다: {input_id!r} != {record_id!r}")
    if meta.get("command") != INPUT_COMMAND:
        raise ValueError("ablation 입력 명령이 기록된 레코드 명령과 다르다")
    if meta.get("sha256") != table_sha256(document):
        raise ValueError("ablation 입력 sha256이 표 내용과 다르다")


def _sample_list(group: dict, key: str, family: str) -> list:
    if key not in group:
        raise ValueError(f"{family} 측정에 {key}의 회차별 원값이 없다")
    samples = group[key]
    if not isinstance(samples, (list, tuple)) or not samples:
        raise ValueError(f"{family} 측정에 {key}의 회차별 원값이 비어 있다")
    return list(samples)


def _raw_samples(document: dict) -> dict[str, list]:
    meta = document.get("meta") or {}
    measurements = meta.get("measurements")
    if not isinstance(measurements, dict):
        raise ValueError("ablation 입력에 meta.measurements가 없다")
    cumulative = measurements.get("cumulative")
    removal = measurements.get("removal")
    if not isinstance(cumulative, dict) or not isinstance(removal, dict):
        raise ValueError("ablation 입력에 cumulative·removal 측정이 모두 필요하다")
    return {
        "paged": _sample_list(cumulative, "paged", "cumulative"),
        "prefix": _sample_list(cumulative, "prefix", "cumulative"),
        "without_prefix": _sample_list(removal, WITHOUT_PREFIX_COMBO, "removal"),
        "chunked": _sample_list(cumulative, "chunked", "cumulative"),
    }


def _number(sample, metric: str, config: str, round_index: int) -> float:
    if not isinstance(sample, dict):
        raise TypeError(f"{config} 회차 {round_index}의 측정은 객체여야 한다")
    if metric not in sample or sample[metric] is None:
        raise ValueError(f"{config} 회차 {round_index}에 {metric} 원값이 없다")
    value = sample[metric]
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{config}의 {metric}는 숫자여야 한다: {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{config}의 {metric}는 유한한 숫자여야 한다: {value!r}")
    return result


def _validate_round_order(document: dict, rounds: int) -> None:
    from bench.run_ch12_ablation import _extra_rows, _rotate, cumulative_configs

    meta = document.get("meta") or {}
    round_order = meta.get("round_order")
    if not isinstance(round_order, (list, tuple)):
        raise ValueError("ablation 입력에 meta.round_order가 없다")
    if len(round_order) != rounds:
        raise ValueError("meta.round_order의 회차 수와 원 표본 수가 다르다")
    steps = meta.get("steps")
    if not isinstance(steps, (list, tuple)) or not steps:
        raise ValueError("ablation 입력에 meta.steps가 없다")
    try:
        configs = cumulative_configs(steps)
        extras = _extra_rows(steps)
    except (TypeError, ValueError) as exc:
        raise ValueError("ablation 입력 meta.steps를 해석할 수 없다") from exc
    unique_configs = list(configs) + [config for _label, config in extras]
    base_order = [combo for _step, _flags, combo in unique_configs]
    for round_index, actual in enumerate(round_order):
        if not isinstance(actual, (list, tuple)):
            raise ValueError(f"meta.round_order 회차 {round_index}가 목록이 아니다")
        expected = _rotate(base_order, round_index)
        if list(actual) != expected:
            raise ValueError(
                f"meta.round_order 회차 {round_index}가 예상 조합 순서와 다르다"
            )


def _interaction_values(document: dict) -> dict[str, list[float]]:
    samples = _raw_samples(document)
    round_counts = {len(values) for values in samples.values()}
    if len(round_counts) != 1:
        raise ValueError("네 조건의 회차별 표본 수가 다르다")
    rounds = round_counts.pop()
    declared_rounds = (document.get("meta") or {}).get("rounds")
    if declared_rounds is not None and declared_rounds != rounds:
        raise ValueError("meta.rounds와 회차별 표본 수가 다르다")
    _validate_round_order(document, rounds)

    result = {metric: [] for metric in METRICS}
    for metric in METRICS:
        for round_index in range(rounds):
            values = {
                config: _number(
                    samples[config][round_index], metric, config, round_index,
                )
                for config in ("paged", "prefix", "without_prefix", "chunked")
            }
            result[metric].append(math.fsum((
                values["chunked"],
                -values["prefix"],
                -values["without_prefix"],
                values["paged"],
            )))
    return result


def compute_interactions(document: dict, input_id: str | None = None) -> dict[str, list[float]]:
    """Return one interaction value per round for each required metric."""
    _validate_input(document, input_id)
    return _interaction_values(document)


def _summary(values: list[float]) -> list:
    return [
        median(values),
        min(values),
        max(values),
        int(any(value < 0 for value in values) and any(value > 0 for value in values)),
    ]


def build_interaction_table(document: dict, input_id: str | None = None) -> dict:
    """Build median, range, and sign-change columns from per-round interactions."""
    values = compute_interactions(document, input_id=input_id)
    rows = [[metric, *_summary(values[metric])] for metric in METRICS]
    meta = {
        key: value
        for key, value in document["meta"].items()
        if key != "measurements"
    }
    meta["inputs"] = input_id or document["meta"].get("inputs") or INPUT_ID
    return {
        "columns": [
            {"name": "metric"},
            {"name": "median", "unit": "s"},
            {"name": "min", "unit": "s"},
            {"name": "max", "unit": "s"},
            {"name": "sign_changed"},
        ],
        "rows": rows,
        "meta": meta,
    }


def run_interaction(document: dict, input_id: str | None = None) -> dict:
    """Dependency-injection-friendly alias for the pure record builder."""
    return build_interaction_table(document, input_id=input_id)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_ch12_interaction.py", allow_abbrev=False)
    parser.add_argument(
        "--inputs", "--ablation", "--input", dest="inputs", required=True, type=Path,
        help="ablation JSON 입력 파일",
    )
    parser.add_argument(
        "--input-id", default=None,
        help="ablation 레코드 ID. omitted이면 입력 meta의 ID를 사용한다",
    )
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
                raise TypeError("ablation JSON은 객체여야 한다")
            sidecar_path = Path(str(input_path) + ".meta.json")
            if sidecar_path.is_file():
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                if not isinstance(sidecar, dict):
                    raise ValueError("ablation meta sidecar는 객체여야 한다")
                inline_meta = document.get("meta") or {}
                if not isinstance(inline_meta, dict):
                    raise TypeError("ablation JSON meta는 객체여야 한다")
                document = dict(document)
                document["meta"] = {**inline_meta, **sidecar}
            elif not isinstance(document.get("meta"), dict):
                raise ValueError(f"ablation meta sidecar를 찾을 수 없다: {sidecar_path}")
            input_id = args.input_id or (document.get("meta") or {}).get("inputs")
            table = build_interaction_table(document, input_id=input_id)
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
