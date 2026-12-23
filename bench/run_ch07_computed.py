"""Compute ch07 memory records from existing JSON tables without running a model."""

import argparse
import json
import os
from pathlib import Path
import shlex
import sys

from mie.config import ModelConfig
from mie.models import load_specs, resolve
from mie.cost.memory import (
    RUNTIME_OVERHEAD_BYTES,
    activation_peak_estimate,
    kv_bytes_for,
    weight_bytes,
    weight_tensor_shapes,
)
from sim.kv_cache import DTYPE_BYTES
from sim.memory_budget import quantization_plan_comparison


STAGES = ("loaded", "prefill", "decode")
MEMORY_NAMES = ["stage", "rss_bytes", "allocated_bytes", "reserved_bytes", "plan_bytes", "diff_bytes"]
PLAN_NAMES = [
    "budget", "usable", "weights", "activation_assumed", "overhead_assumed", "kv_cache",
    "max_tokens", "requests_128", "requests_512", "requests_1024", "requests_2048",
]
ALLOC_NAMES = ["item", "requested_bytes", "rounded_bytes", "delta_bytes"]
KV_NAMES = ["delta_allocated_bytes", "kv_reserved_bytes", "input_ids_bytes", "residual_bytes"]
QUANT_NAMES = ["plan", "weights_bytes", "kv_bytes_per_token", "max_tokens"]

_ROUNDING_UNIT = 512
_LARGE_ROUNDING_UNIT = 2 * 2**20
_LARGE_ALLOCATION_THRESHOLD = 10 * 2**20
_ROOT = Path(__file__).resolve().parent.parent
_CONDITION_OPTIONS = {
    "memory": ("--model", "--device", "--dtype", "--seq"),
    "plan": ("--model", "--dtype", "--budget", "--util"),
}


def _columns(names):
    columns = []
    for name in names:
        column = {"name": name}
        if name == "max_tokens":
            column["unit"] = "token"
        elif name not in ("stage", "item", "plan"):
            column["unit"] = "B"
        columns.append(column)
    return columns


def _validate_document(document, expected_names):
    if not isinstance(document, dict):
        raise TypeError("입력 표는 JSON 객체여야 한다")
    columns = document.get("columns")
    if not isinstance(columns, list):
        raise ValueError("입력 표에 columns가 없다")
    names = [column.get("name") if isinstance(column, dict) else column for column in columns]
    if names != expected_names:
        raise ValueError(f"입력 표 열이 일치하지 않는다: {names!r}")
    rows = document.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("입력 표에 행이 없다")
    for row in rows:
        if not isinstance(row, list) or len(row) != len(names):
            raise ValueError("입력 표 행의 칸 수가 열 수와 다르다")
    return rows


def _stage_rows(document):
    rows = _validate_document(document, MEMORY_NAMES)
    result = {}
    names = []
    for row in rows:
        stage = row[0]
        if not isinstance(stage, str):
            raise ValueError(f"단계 이름은 문자열이어야 한다: {stage!r}")
        names.append(stage)
        if stage in result:
            raise ValueError(f"중복된 단계: {stage!r}")
        result[stage] = row
    missing = [stage for stage in STAGES if stage not in result]
    extra = [stage for stage in names if stage not in STAGES]
    if names != list(STAGES):
        raise ValueError(
            f"단계 이름과 순서가 일치하지 않는다: 누락={missing!r}, "
            f"추가={extra!r}, 순서={names!r}"
        )
    return result


def _plan_weights(document):
    rows = _validate_document(document, PLAN_NAMES)
    if len(rows) != 1:
        raise ValueError("plan 입력은 한 행이어야 한다")
    return rows[0][2]


def _resolve_input(path):
    path = Path(path)
    if not path.is_file() and not path.is_absolute():
        table_dir = os.environ.get("EVIDENCE_TABLE_DIR")
        if table_dir:
            candidate = Path(table_dir) / path
            if candidate.is_file():
                path = candidate
    if not path.is_file():
        raise OSError(f"입력 파일을 찾을 수 없다: {path}")
    return path


def _command_conditions(command, kind):
    """Read the measurement options that the computed command must verify."""
    try:
        tokens = shlex.split(command)
    except ValueError as exc:
        raise ValueError(f"입력 표에 측정 조건이 없다: command {exc}") from exc
    conditions = {}
    for option in _CONDITION_OPTIONS[kind]:
        values = []
        for index, token in enumerate(tokens):
            if token == option:
                if index + 1 >= len(tokens) or tokens[index + 1].startswith("-"):
                    values.append(None)
                else:
                    values.append(tokens[index + 1])
            elif token.startswith(option + "="):
                values.append(token.split("=", 1)[1])
        if len(values) != 1 or not values[0]:
            raise ValueError(f"입력 표에 측정 조건이 없다: {option}")
        conditions[option] = values[0]
    return conditions


def _read_input(path, expected_names, requested_id=None, *, kind="memory"):
    path = _resolve_input(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or set(document) != {"records"}:
        raise ValueError("입력은 evidence 레코드 JSON이어야 한다")
    records = document["records"]
    if not isinstance(records, list) or not records:
        raise ValueError("입력 레코드 JSON에 records가 비어 있다")
    if requested_id is None:
        if len(records) != 1:
            raise ValueError("입력 레코드 id를 지정해야 한다")
        requested_id = records[0].get("id") if isinstance(records[0], dict) else None
    matches = [
        record for record in records
        if isinstance(record, dict) and record.get("id") == requested_id
    ]
    if requested_id is None or len(matches) != 1:
        raise ValueError(f"입력 레코드 id가 정확히 하나가 아니다: {requested_id!r}")
    record = matches[0]
    if record.get("status") != "ok":
        raise ValueError(f"입력 레코드 status가 ok가 아니다: {record.get('status')!r}")
    command = record.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ValueError("입력 표에 측정 조건이 없다: command")
    conditions = _command_conditions(command, kind)
    table = record.get("table")
    if not isinstance(table, dict):
        raise TypeError("입력 레코드 table은 객체여야 한다")
    extra_table_keys = set(table) - {"columns", "rows"}
    if extra_table_keys:
        raise ValueError(f"입력 레코드 table에 허용되지 않은 키가 있다: {sorted(extra_table_keys)!r}")
    _validate_document(table, expected_names)
    result = dict(table)
    result["meta"] = {
        "id": record["id"],
        "command": command,
        "conditions": conditions,
        "lab": record.get("lab") if isinstance(record.get("lab"), dict) else {},
    }
    return result


def _input_id(document, requested, fallback=None):
    meta = document.get("meta") or {}
    recorded = meta.get("id")
    if requested is None:
        requested = recorded or meta.get("inputs") or fallback
    if recorded is not None and requested is not None and recorded != requested:
        raise ValueError(f"입력 레코드 id가 다르다: {recorded!r} != {requested!r}")
    return requested


def _config_model_key(cfg):
    """Match a config to a known models.toml entry without downloading weights."""
    matches = []
    for spec in load_specs().values():
        fixture = _ROOT / "tests" / "fixtures" / "configs" / spec.key
        if fixture.is_dir() and ModelConfig.from_hf(fixture) == cfg:
            matches.append(spec.key)
    if len(matches) != 1:
        raise ValueError("config 모델이 models.toml의 알려진 모델과 일치하지 않습니다")
    return matches[0]


def _input_model_key(document, config_key):
    model = document["meta"]["conditions"]["--model"]
    try:
        spec = resolve(model)
    except ValueError as exc:
        raise ValueError(f"입력 표 model(모델)이 models.toml에 없다: {model!r}") from exc
    if spec.key != config_key:
        raise ValueError(
            f"입력 표 model(모델)과 config 모델이 다르다: {model!r} != {config_key!r}"
        )
    return spec.key


def _validate_input_conditions(document, *, kind, config_key, own_seq=None, own_dtype=None):
    conditions = document["meta"]["conditions"]
    model_key = _input_model_key(document, config_key)
    dtype = conditions["--dtype"]
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"입력 표 dtype이 지원되지 않는다: {dtype!r}")
    if own_dtype is not None and dtype != own_dtype:
        raise ValueError(
            f"입력 표 dtype({dtype})과 계산 명령 --dtype({own_dtype})이 다르다"
        )
    result = {"model": model_key, "dtype": dtype}
    if kind == "memory":
        device = conditions["--device"]
        if device not in ("cpu", "cuda"):
            raise ValueError(f"입력 표 --device가 지원되지 않는다: {device!r}")
        try:
            seq = int(conditions["--seq"])
        except (TypeError, ValueError) as exc:
            raise ValueError("입력 표 측정 조건 --seq를 읽을 수 없다") from exc
        if seq < 1:
            raise ValueError(f"입력 표 --seq는 1 이상이어야 한다: {seq}")
        if own_seq is not None and seq != own_seq:
            raise ValueError(
                f"입력 표 --seq({seq})와 계산 명령 --seq({own_seq})이 다르다"
            )
        result["seq"] = seq
    else:
        try:
            budget_bytes = _parse_budget(conditions["--budget"])
            util = float(conditions["--util"])
        except (TypeError, ValueError) as exc:
            raise ValueError("입력 표 측정 조건 --budget 또는 --util를 읽을 수 없다") from exc
        if budget_bytes <= 0 or not 0 < util <= 1:
            raise ValueError("입력 표 --budget 또는 --util 값이 옳지 않다")
        result["budget_bytes"] = budget_bytes
        result["util"] = util
    return result


def _check_input_pair(alloc_conditions, plan_conditions):
    if alloc_conditions["model"] != plan_conditions["model"]:
        raise ValueError(
            f"두 입력 레코드 model이 다르다: {alloc_conditions['model']!r} != "
            f"{plan_conditions['model']!r}"
        )
    if alloc_conditions["dtype"] != plan_conditions["dtype"]:
        raise ValueError(
            f"두 입력 레코드 dtype이 다르다: {alloc_conditions['dtype']!r} != "
            f"{plan_conditions['dtype']!r}"
        )


def _warn_commit_difference(*documents):
    commits = [
        document.get("meta", {}).get("lab", {}).get("commit")
        for document in documents
    ]
    if all(commits) and len(set(commits)) > 1:
        print(
            "경고: 입력 레코드 lab.commit이 다르다; 같은 판에서 재측정한 입력인지 확인한다",
            file=sys.stderr,
        )


def _prod(shape):
    result = 1
    for dimension in shape:
        result *= dimension
    return result


def round_requested_bytes(requested_bytes):
    """Round a positive request to the allocator's 512-byte allocation unit."""
    if type(requested_bytes) is not int or requested_bytes < 0:
        raise ValueError(f"requested_bytes는 0 이상의 int여야 한다: {requested_bytes!r}")
    if requested_bytes == 0:
        return 0
    return max(_ROUNDING_UNIT, ((requested_bytes + _ROUNDING_UNIT - 1) // _ROUNDING_UNIT) * _ROUNDING_UNIT)


def large_block_padding(requested_bytes):
    """Return the unused part of a large 2 MiB allocation block."""
    rounded = round_requested_bytes(requested_bytes)
    if rounded < _LARGE_ALLOCATION_THRESHOLD:
        return 0
    allocation = ((rounded + _LARGE_ROUNDING_UNIT - 1) // _LARGE_ROUNDING_UNIT) * _LARGE_ROUNDING_UNIT
    return allocation - rounded


def _check_plan_weights(cfg, plan_document, dtype):
    planned = _plan_weights(plan_document)
    calculated = weight_bytes(cfg, dtype=dtype)
    if planned != calculated:
        raise ValueError(f"plan 가중치 바이트가 config 계산과 다르다: {planned} != {calculated}")
    return calculated


def build_alloc_rounding_table(alloc_document, plan_document, cfg, *, dtype="bf16",
                               input_id=None, plan_input_id=None):
    """Break the loaded allocated minus calculated weights into allocator rounding rows."""
    stages = _stage_rows(alloc_document)
    weights = _check_plan_weights(cfg, plan_document, dtype)
    input_id = _input_id(alloc_document, input_id)
    plan_input_id = _input_id(plan_document, plan_input_id)
    rows = []
    tensor_delta = 0
    large_block_padding_bytes = 0
    for name, shape in weight_tensor_shapes(cfg).items():
        requested_fraction = _prod(shape) * DTYPE_BYTES[dtype]
        if requested_fraction.denominator != 1:
            raise ValueError(f"텐서 요청 바이트가 정수가 아니다: {name}")
        requested = int(requested_fraction)
        rounded = round_requested_bytes(requested)
        delta = rounded - requested
        rows.append([name, requested, rounded, delta])
        tensor_delta += delta
        large_block_padding_bytes += large_block_padding(requested)
    observed_delta = stages["loaded"][2] - weights
    unexplained = observed_delta - tensor_delta - large_block_padding_bytes
    rows.append(["large_block_padding", 0, large_block_padding_bytes, large_block_padding_bytes])
    rows.append(["unexplained_remainder", 0, unexplained, unexplained])
    return {
        "columns": _columns(ALLOC_NAMES),
        "rows": rows,
        "meta": {
            "inputs": [input_id, plan_input_id],
            "input_id": input_id,
            "plan_input_id": plan_input_id,
            "loaded_allocated_bytes": stages["loaded"][2],
            "calculated_weight_bytes": weights,
            "observed_delta_bytes": observed_delta,
            "allocator": {
                "rounding_unit_bytes": _ROUNDING_UNIT,
                "large_rounding_unit_bytes": _LARGE_ROUNDING_UNIT,
                "source": "installed torch/include/c10/core/AllocatorConfig.h:15-24 (PyTorch 2.15.0+cpu); installed CUDACachingAllocator.cpp not present",
            },
        },
    }


def build_kv_delta_table(alloc_document, cfg, *, seq: int, dtype: str = "bf16", input_id=None):
    """Calculate the prefill allocated increase and its KV/input-ID components."""
    if type(seq) is not int or seq < 1:
        raise ValueError(f"seq는 1 이상이어야 한다: {seq!r}")
    stages = _stage_rows(alloc_document)
    input_id = _input_id(alloc_document, input_id)
    delta = stages["prefill"][2] - stages["loaded"][2]
    reserved = kv_bytes_for(cfg, seq=seq + 1, batch=1, dtype=dtype)
    input_ids = seq * 8
    residual = delta - reserved - input_ids
    return {
        "columns": _columns(KV_NAMES),
        "rows": [[delta, reserved, input_ids, residual]],
        "meta": {
            "inputs": input_id,
            "input_id": input_id,
            "seq": seq,
            "dtype": dtype,
            "gpu_rerun": False,
        },
    }


def _stage_plan(weights, cfg, stage, *, seq, dtype):
    if stage == "loaded":
        return weights + RUNTIME_OVERHEAD_BYTES
    tokens = seq if stage == "prefill" else seq + 1
    return (
        weights
        + kv_bytes_for(cfg, seq=tokens, batch=1, dtype=dtype)
        + activation_peak_estimate(cfg, seq=tokens, batch=1, dtype=dtype)
        + RUNTIME_OVERHEAD_BYTES
    )


def build_plan_vs_actual_table(alloc_document, plan_document, cfg, *, seq: int, dtype: str = "bf16",
                               input_id=None, plan_input_id=None):
    """Recompute the six-column plan-vs-actual table from injected tables."""
    if type(seq) is not int or seq < 1:
        raise ValueError(f"seq는 1 이상이어야 한다: {seq!r}")
    stages = _stage_rows(alloc_document)
    weights = _check_plan_weights(cfg, plan_document, dtype)
    input_id = _input_id(alloc_document, input_id)
    plan_input_id = _input_id(plan_document, plan_input_id)
    rows = []
    for stage in STAGES:
        source = stages[stage]
        plan = _stage_plan(weights, cfg, stage, seq=seq, dtype=dtype)
        rows.append([stage, source[1], source[2], source[3], plan, source[2] - plan])
    return {
        "columns": _columns(MEMORY_NAMES),
        "rows": rows,
        "meta": {
            "inputs": [input_id, plan_input_id],
            "input_id": input_id,
            "plan_input_id": plan_input_id,
            "seq": seq,
            "dtype": dtype,
            "gpu_rerun": False,
        },
    }


def build_quant_plan_table(cfg, *, budget_bytes, util="0.9", dtype="bf16",
                           weight_reduction="0.5", kv_reduction="0.5"):
    """Calculate four quantization plans from config values only."""
    rows = quantization_plan_comparison(
        budget_bytes=budget_bytes,
        util=util,
        weight_bytes=weight_bytes(cfg, dtype=dtype),
        activation_bytes=activation_peak_estimate(cfg, dtype=dtype),
        runtime_overhead_bytes=RUNTIME_OVERHEAD_BYTES,
        layers=cfg.num_hidden_layers,
        kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        dtype=dtype,
        weight_reduction=weight_reduction,
        kv_reduction=kv_reduction,
    )
    table_rows = [
        [row["plan"], row["weights_bytes"], row["kv_bytes_per_token"], row["max_tokens"]]
        for row in rows
    ]
    return {
        "columns": _columns(QUANT_NAMES),
        "rows": table_rows,
        "meta": {
            "budget_bytes": budget_bytes,
            "util": util,
            "dtype": dtype,
            "weight_reduction": float(weight_reduction),
            "kv_reduction": float(kv_reduction),
            "metadata_excluded": True,
            "available_bytes_clamped_before_reduction": False,
            "gpu_rerun": False,
        },
    }


def _parse_budget(value):
    text = str(value)
    units = (("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10), ("B", 1))
    for suffix, multiplier in units:
        if text.endswith(suffix):
            number = text[:-len(suffix)]
            if not number.isdigit():
                break
            return int(number) * multiplier
    if text.isdigit():
        return int(text)
    raise ValueError(f"예산을 읽을 수 없다: {value!r}")


def _add_common(parser, *, inputs=True, plan_input=False, seq=False):
    if inputs:
        parser.add_argument("--inputs", required=True, type=Path, help="allocated 표 입력 파일")
        parser.add_argument("--input-id", default=None)
    if plan_input:
        parser.add_argument("--plan-input", required=True, type=Path, help="plan 표 입력 파일")
        parser.add_argument("--plan-input-id", default=None)
    parser.add_argument("--config", required=True, type=Path, help="모델 config.json 또는 디렉터리")
    if seq:
        parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--table-out", default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--main", default=None)


def _parser():
    parser = argparse.ArgumentParser(prog="run_ch07_computed.py", allow_abbrev=False)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    alloc = subparsers.add_parser("alloc-rounding")
    _add_common(alloc, plan_input=True)
    kv = subparsers.add_parser("kv-delta")
    _add_common(kv, seq=True)
    plan = subparsers.add_parser("plan-vs-actual")
    _add_common(plan, plan_input=True, seq=True)
    quant = subparsers.add_parser("quant-plan")
    _add_common(quant, inputs=False)
    quant.add_argument("--budget", required=True, help="메모리 예산(예: 24GiB)")
    quant.add_argument("--util", default="0.9", help="예산 사용 비율")
    quant.add_argument("--weight-ratio", default="0.5", help="가중치 축소 비율")
    quant.add_argument("--kv-ratio", default="0.5", help="KV 캐시 축소 비율")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.main is not None and not args.json:
        parser.error("--main은 --json과 함께만 쓸 수 있다")
    if hasattr(args, "seq") and args.seq < 1:
        parser.error(f"--seq는 1 이상이어야 한다(받은 것: {args.seq})")
    try:
        cfg = ModelConfig.from_hf(args.config)
        if args.mode == "quant-plan":
            table = build_quant_plan_table(
                cfg,
                budget_bytes=_parse_budget(args.budget),
                util=args.util,
                dtype=args.dtype,
                weight_reduction=args.weight_ratio,
                kv_reduction=args.kv_ratio,
            )
        else:
            config_key = _config_model_key(cfg)
            if args.mode == "alloc-rounding":
                alloc_document = _read_input(
                    args.inputs, MEMORY_NAMES, args.input_id, kind="memory"
                )
                plan_document = _read_input(
                    args.plan_input, PLAN_NAMES, args.plan_input_id, kind="plan"
                )
                alloc_conditions = _validate_input_conditions(
                    alloc_document, kind="memory", config_key=config_key,
                    own_dtype=args.dtype,
                )
                plan_conditions = _validate_input_conditions(
                    plan_document, kind="plan", config_key=config_key,
                    own_dtype=args.dtype,
                )
                _check_input_pair(alloc_conditions, plan_conditions)
                _warn_commit_difference(alloc_document, plan_document)
                table = build_alloc_rounding_table(
                    alloc_document, plan_document, cfg, dtype=args.dtype,
                    input_id=args.input_id, plan_input_id=args.plan_input_id,
                )
            elif args.mode == "kv-delta":
                alloc_document = _read_input(
                    args.inputs, MEMORY_NAMES, args.input_id, kind="memory"
                )
                _validate_input_conditions(
                    alloc_document, kind="memory", config_key=config_key,
                    own_seq=args.seq, own_dtype=args.dtype,
                )
                table = build_kv_delta_table(
                    alloc_document, cfg, seq=args.seq, dtype=args.dtype, input_id=args.input_id,
                )
            else:
                alloc_document = _read_input(
                    args.inputs, MEMORY_NAMES, args.input_id, kind="memory"
                )
                plan_document = _read_input(
                    args.plan_input, PLAN_NAMES, args.plan_input_id, kind="plan"
                )
                alloc_conditions = _validate_input_conditions(
                    alloc_document, kind="memory", config_key=config_key,
                    own_seq=args.seq, own_dtype=args.dtype,
                )
                plan_conditions = _validate_input_conditions(
                    plan_document, kind="plan", config_key=config_key,
                    own_dtype=args.dtype,
                )
                _check_input_pair(alloc_conditions, plan_conditions)
                _warn_commit_difference(alloc_document, plan_document)
                table = build_plan_vs_actual_table(
                    alloc_document, plan_document, cfg, seq=args.seq, dtype=args.dtype,
                    input_id=args.input_id, plan_input_id=args.plan_input_id,
                )
    except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    if args.table_out is not None:
        from mie import report

        try:
            report.write_table(args.table_out, table["columns"], table["rows"], table.get("meta"))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    output = dict(table)
    if args.main is not None:
        names = [column["name"] for column in table["columns"]]
        if args.main not in names:
            parser.error(f"--main은 {names} 중 하나여야 한다: {args.main}")
        if not table["rows"]:
            parser.error("value를 출력할 행이 없다")
        output["value"] = table["rows"][0][names.index(args.main)]
    print(json.dumps(output, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
