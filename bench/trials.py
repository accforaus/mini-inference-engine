"""Repeat measurement commands and aggregate their tabular results."""

import io
import json
import math
import os
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from numbers import Real
from pathlib import Path
from statistics import median


def add_argument(parser) -> None:
    parser.add_argument(
        "--trials", type=int, default=1,
        help="측정 명령을 반복하고 칸별 중앙값을 낸다(기본값: 1)",
    )


def run_trials(parser, trials: int, measure):
    """Run one measurement callable and aggregate its tables when requested."""
    if trials < 1:
        parser.error(f"--trials는 1 이상이어야 한다(받은 것: {trials})")
    tables = [measure() for _ in range(trials)]
    if trials == 1:
        return tables[0]
    from mie.report import median_trial_tables

    try:
        return median_trial_tables(tables)
    except (KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


def _once_argv(argv: list[str]) -> list[str]:
    result = []
    index = 0
    while index < len(argv):
        value = argv[index]
        if value == "--":
            result.extend(argv[index:])
            break
        if value == "--trials":
            index += 2
            continue
        if value.startswith("--trials="):
            index += 1
            continue
        result.append(value)
        index += 1
    result.extend(["--trials", "1"])
    return result


def _read_trial_table(directory: str, name: str) -> dict:
    path = Path(directory) / name
    document = json.loads(path.read_text(encoding="utf-8"))
    meta = document.get("meta")
    sidecar = Path(directory) / (name + ".meta.json")
    if sidecar.is_file():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    table = {"columns": document["columns"], "rows": document["rows"]}
    if meta is not None:
        table["meta"] = meta
    return table


def _print_aggregated_table(first_stdout: str, table: dict) -> None:
    lines = [line for line in first_stdout.splitlines() if line.strip()]
    for line in reversed(lines):
        try:
            document = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(document, dict) and "columns" in document and "rows" in document:
            print(json.dumps(table, ensure_ascii=False, allow_nan=False))
            return
    summary = _summary_document(first_stdout)
    if summary is not None and len(table["rows"]) == 1:
        names = [column["name"] for column in table["columns"]]
        output = dict(summary)
        output.update(dict(zip(names, table["rows"][0])))
        output["meta"] = table.get("meta", summary["meta"])
        print(json.dumps(output, ensure_ascii=False, allow_nan=False))
        return
    print("  ".join(column["name"] for column in table["columns"]))
    for row in table["rows"]:
        print("  ".join(str(value) for value in row))


def _json_documents(stdout: str) -> list[dict]:
    documents = []
    for line in stdout.splitlines():
        try:
            document = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(document, dict):
            documents.append(document)
    if not documents and stdout.strip():
        try:
            document = json.loads(stdout)
        except json.JSONDecodeError:
            return []
        if isinstance(document, dict):
            documents.append(document)
    return documents


def _summary_document(stdout: str) -> dict | None:
    for document in reversed(_json_documents(stdout)):
        if (
            isinstance(document.get("meta"), dict)
            and "columns" not in document
            and "rows" not in document
            and "value" not in document
        ):
            return document
    return None


def _summary_table(document: dict) -> dict:
    names = [name for name in document if name != "meta"]
    return {
        "columns": [{"name": name} for name in names],
        "rows": [[document[name] for name in names]],
        "meta": document["meta"],
    }


def _table_from_documents(documents: list[dict]) -> tuple[dict | None, list[dict], dict | None]:
    for document in documents:
        if "columns" in document and "rows" in document:
            table = {"columns": document["columns"], "rows": document["rows"]}
            if document.get("meta") is not None:
                table["meta"] = document["meta"]
            return table, documents, document

    reserved = {"value", "unit", "params", "meta", "threads", "stats", "trials"}
    row_documents = [
        document for document in documents
        if "value" not in document and not reserved.intersection(document)
    ]
    if not row_documents:
        return None, documents, None
    names = list(row_documents[0])
    if any(list(document) != names for document in row_documents[1:]):
        raise ValueError("trial마다 JSON 행의 열이 다르다")
    table = {
        "columns": [{"name": name} for name in names],
        "rows": [[document[name] for name in names] for document in row_documents],
    }
    return table, documents, None


def _value_statistics(documents: list[dict]) -> tuple[float, dict]:
    values = []
    for document in documents:
        value = document.get("value")
        if isinstance(value, Real) and not isinstance(value, bool):
            if not math.isfinite(float(value)):
                raise ValueError("trial JSON value가 유한한 숫자가 아니다")
            values.append(float(value))
    if not values:
        raise ValueError("trial stdout에서 숫자 JSON value를 찾지 못했다")
    return median(values), {
        "n": len(values),
        "min": min(values),
        "max": max(values),
    }


def _aggregate_stdout(parser, outputs: list[str]) -> int:
    from mie.report import median_trial_tables

    try:
        documents_by_trial = [_json_documents(output) for output in outputs]
        if any(not documents for documents in documents_by_trial):
            raise ValueError("trial stdout에서 JSON 출력을 찾을 수 없다")
        summaries = [_summary_document(output) for output in outputs]
        if all(summary is not None for summary in summaries):
            aggregated = median_trial_tables([
                _summary_table(summary) for summary in summaries
            ])
            names = [column["name"] for column in aggregated["columns"]]
            output = dict(summaries[0])
            output.update(dict(zip(names, aggregated["rows"][0])))
            output["meta"] = aggregated["meta"]
            print(json.dumps(output, ensure_ascii=False, allow_nan=False))
            return 0
        first_documents = documents_by_trial[0]
        value_documents_by_trial = [
            [document for document in documents if "value" in document]
            for documents in documents_by_trial
        ]
        value_only = all(
            documents and all(
                "value" in document
                and "columns" not in document
                and "rows" not in document
                for document in documents
            )
            for documents in documents_by_trial
        )
        if value_only:
            if any(len(documents) != 1 for documents in value_documents_by_trial):
                raise ValueError("trial마다 숫자가 있는 JSON value를 정확히 하나씩 찾아야 한다")
            for documents in value_documents_by_trial:
                value = documents[0]["value"]
                if not isinstance(value, Real) or isinstance(value, bool):
                    raise ValueError("trial마다 숫자가 있는 JSON value를 정확히 하나씩 찾아야 한다")
                if not math.isfinite(float(value)):
                    raise ValueError("trial JSON value가 유한한 숫자가 아니다")
            value_documents = [documents[0] for documents in value_documents_by_trial]
            value_stats = _value_statistics(value_documents)
            aggregated = None
        else:
            table, _documents, table_template = _table_from_documents(first_documents)
            tables = []
            for documents in documents_by_trial:
                current_table, _documents, _template = _table_from_documents(documents)
                if current_table is None:
                    raise ValueError("trial마다 표 형태가 다르다")
                tables.append(current_table)
            aggregated = median_trial_tables(tables) if table is not None else None
            value_documents = [
                document for documents in documents_by_trial for document in documents
                if "value" in document
            ]
            value_stats = _value_statistics(value_documents) if value_documents else None
            if aggregated is None and value_stats is None:
                raise ValueError("trial stdout에서 표나 숫자가 있는 value를 찾지 못했다")
    except (KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    if aggregated is None:
        value, stats = value_stats
        print(json.dumps({"value": value, "stats": stats}, ensure_ascii=False, allow_nan=False))
        return 0

    if table_template is not None and len(first_documents) == 1:
        output = dict(table_template)
        output["columns"] = aggregated["columns"]
        output["rows"] = aggregated["rows"]
        if aggregated.get("meta") is not None:
            output["meta"] = aggregated["meta"]
        if value_stats is not None:
            value, stats = value_stats
            output["value"] = value
            output["stats"] = stats
        print(json.dumps(output, ensure_ascii=False, allow_nan=False))
        return 0

    names = [column["name"] for column in aggregated["columns"]]
    for row in aggregated["rows"]:
        print(json.dumps(dict(zip(names, row)), ensure_ascii=False, allow_nan=False))
    if value_stats is not None:
        value, stats = value_stats
        print(json.dumps({"value": value, "stats": stats}, ensure_ascii=False, allow_nan=False))
    return 0


def _run_stdout_command(main, argv, args, parser) -> int:
    original_argv = list(sys.argv[1:] if argv is None else argv)
    once_argv = _once_argv(original_argv)
    outputs = []
    for trial_index in range(args.trials):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = main(once_argv)
        if result != 0:
            parser.error(
                f"trial {trial_index + 1}이 종료 코드 {result}로 끝났다: "
                + (stderr.getvalue().strip() or stdout.getvalue().strip())
            )
        outputs.append(stdout.getvalue())
    return _aggregate_stdout(parser, outputs)


def _merge_ch16_meta(tables: list[dict]) -> dict:
    """ch16 trial meta를 server_load 첫 시작·마지막 끝과 원 값으로 합친다."""
    metas = [table.get("meta") or {} for table in tables]
    if any("server_load" not in meta for meta in metas):
        raise ValueError("trial마다 server_load가 있어야 한다")
    if any("p95_null_reasons" not in meta for meta in metas):
        raise ValueError("trial마다 p95_null_reasons가 있어야 한다")
    for meta in metas:
        server_load = meta["server_load"]
        if not isinstance(server_load, dict) or not {"start", "end"}.issubset(server_load):
            raise ValueError("trial server_load에는 start와 end가 있어야 한다")
        if not isinstance(meta["p95_null_reasons"], list):
            raise ValueError("trial p95_null_reasons는 목록이어야 한다")

    reasons = []
    for trial_index, meta in enumerate(metas, start=1):
        for reason in meta["p95_null_reasons"]:
            if not isinstance(reason, dict):
                raise ValueError("p95 null 사유는 객체여야 한다")
            reasons.append({**reason, "trial": trial_index})
    merged = {
        "server_load": {
            "start": metas[0]["server_load"]["start"],
            "end": metas[-1]["server_load"]["end"],
        },
        "p95_null_reasons": reasons,
    }
    if any("kv_pressure_trials" in meta for meta in metas):
        if not all(isinstance(meta.get("kv_pressure_trials"), list) for meta in metas):
            raise ValueError("trial마다 kv_pressure_trials가 목록이어야 한다")
        merged["kv_pressure_trials"] = [
            rows
            for meta in metas
            for rows in meta["kv_pressure_trials"]
        ]
    return merged


def run_command(main, argv, args, parser, *, merge_ch16_meta=False) -> int:
    """Run a command repeatedly, preserving its single-trial entry point."""
    trials = args.trials
    if trials < 1:
        parser.error(f"--trials는 1 이상이어야 한다(받은 것: {trials})")
    if trials == 1:
        return main(argv)

    table_out = getattr(args, "table_out", None)
    if table_out is None and not getattr(args, "json", False):
        if hasattr(args, "json"):
            parser.error("--trials가 2 이상이면 --table-out 또는 --json을 지정해야 합니다")
        parser.error("--trials가 2 이상이면 --table-out을 지정해야 합니다")
    if table_out is None:
        return _run_stdout_command(main, argv, args, parser)
    if "EVIDENCE_TABLE_DIR" not in os.environ:
        parser.error("실행에는 EVIDENCE_TABLE_DIR 임시 디렉터리가 필요하다")

    original_argv = list(sys.argv[1:] if argv is None else argv)
    once_argv = _once_argv(original_argv)
    original_directory = os.environ["EVIDENCE_TABLE_DIR"]
    tables = []
    first_stdout = ""
    try:
        for trial_index in range(trials):
            with tempfile.TemporaryDirectory(prefix=f"trial-{trial_index}-") as directory:
                os.environ["EVIDENCE_TABLE_DIR"] = directory
                stdout = io.StringIO()
                stderr = io.StringIO()
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    result = main(once_argv)
                if result != 0:
                    parser.error(
                        f"trial {trial_index + 1}이 종료 코드 {result}로 끝났다: "
                        + (stderr.getvalue().strip() or stdout.getvalue().strip())
                    )
                tables.append(_read_trial_table(directory, table_out))
                if trial_index == 0:
                    first_stdout = stdout.getvalue()
    finally:
        os.environ["EVIDENCE_TABLE_DIR"] = original_directory

    from mie import report

    try:
        table = report.median_trial_tables(tables)
        if merge_ch16_meta:
            table["meta"].update(_merge_ch16_meta(tables))
        report.write_table(
            table_out, table["columns"], table["rows"], table.get("meta"),
        )
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    _print_aggregated_table(first_stdout, table)
    return 0
