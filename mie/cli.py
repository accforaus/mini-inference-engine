"""mie 명령. 하위 명령은 챕터마다 늘어난다."""

import argparse
import json
import sys
from pathlib import Path

from bench import sysinfo
from bench.run_ch03_bandwidth import (
    COPY_BYTES_DEFAULT,
    COPY_BYTES_QUICK,
    bandwidth_table,
    warmup_table,
)
from bench.run_ch03_gemm import gemm_sweep_table, sweep_sides
from mie import report
from mie.config import ModelConfig
from mie.cost.memory import DTYPE_BYTES, kv_bytes, max_context_for_budget
from mie.stats import MEDIAN_MIN_N
from sim.kv_cache import kv_bytes_per_token

QUICK_REPEAT = 10   # --quick의 반복 수. mie.stats.MEDIAN_MIN_N(중앙값 최소 표본 수)와 같다


def _cmd_env(args: argparse.Namespace) -> int:
    print(json.dumps(sysinfo.collect(), ensure_ascii=False, indent=2))
    return 0


def _resolve_config_mode(args: argparse.Namespace):
    """--config 방식이면 (cfg, layers, kv_heads, head_dim, batch)를 돌려준다."""
    cfg = None
    if args.config is not None:
        try:
            cfg = ModelConfig.from_hf(args.config)
        except (OSError, ValueError) as e:
            args.parser.error(f"config를 읽을 수 없다: {e}")
        for flag, name in (("layers", "--layers"), ("kv_heads", "--kv-heads"), ("head_dim", "--head-dim")):
            if getattr(args, flag) is not None:
                args.parser.error(f"--config는 {name}와 함께 쓸 수 없다")
        batch = 1 if args.batch is None else args.batch
        return cfg, cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, batch
    missing = [name for name in ("--layers", "--kv-heads", "--head-dim", "--batch")
               if getattr(args, name.lstrip("-").replace("-", "_")) is None]
    if missing:
        args.parser.error("정수 인자 방식에는 " + ", ".join(missing) + " 이(가) 필요하다")
    return None, args.layers, args.kv_heads, args.head_dim, args.batch


def _cmd_kv_bytes(args: argparse.Namespace) -> int:
    cfg, layers, kv_heads, head_dim, batch = _resolve_config_mode(args)

    modes = [
        bool(args.mha_ratio),
        args.budget_gib is not None,
        bool(args.head_dim_check),
        args.seq_list is not None,
    ]
    if sum(modes) > 1:
        args.parser.error("출력 모드 플래그(--mha-ratio, --budget-gib, --head-dim-check, --seq-list)는 하나만 쓴다")
    if args.seq is not None and args.seq_list is not None:
        args.parser.error("--seq와 --seq-list는 함께 쓸 수 없다")
    if (args.mha_ratio or args.budget_gib is not None or args.head_dim_check) and cfg is None:
        args.parser.error("--mha-ratio, --budget-gib, --head-dim-check는 --config가 필요하다")
    if args.json and (args.seq_list is not None or args.head_dim_check):
        args.parser.error("--json은 표 출력(--seq-list, --head-dim-check)과 함께 쓸 수 없다")
    if not (args.mha_ratio or args.budget_gib is not None or args.head_dim_check or args.seq_list is not None):
        if args.seq is None:
            args.parser.error("--seq가 필요하다")

    try:
        if args.mha_ratio:
            ratio = cfg.num_attention_heads / cfg.num_key_value_heads
            if isinstance(ratio, float) and ratio.is_integer():
                ratio = int(ratio)
            if args.json:
                print(json.dumps({"value": ratio, "unit": "배"}, ensure_ascii=False))
            else:
                print(ratio)
            return 0
        if args.budget_gib is not None:
            budget_bytes = int(args.budget_gib * 2**30)
            n = max_context_for_budget(cfg, budget_bytes=budget_bytes, batch=batch, dtype=args.dtype)
            if args.json:
                print(json.dumps({"value": n, "unit": "token"}, ensure_ascii=False))
            else:
                print(n)
            return 0
        if args.head_dim_check:
            derived = cfg.hidden_size // cfg.num_attention_heads
            print("head_dim_source\thead_dim\tbytes_per_token")
            for source, dim in (("explicit", cfg.head_dim), ("derived", derived)):
                per_token = kv_bytes_per_token(layers=layers, kv_heads=kv_heads,
                                               head_dim=dim, dtype=args.dtype)
                print(f"{source}\t{dim}\t{per_token}")
            return 0
        seqs = [args.seq] if args.seq is not None else _parse_seq_list(args.seq_list)
        if args.seq_list is not None:
            print("seq\tbytes")
            for seq in seqs:
                print(f"{seq}\t{_kv(layers, kv_heads, head_dim, seq, batch, args.dtype)}")
            return 0
        n = _kv(layers, kv_heads, head_dim, args.seq, batch, args.dtype)
    except (TypeError, ValueError) as e:
        args.parser.error(str(e))
    if args.json:
        # 출력의 마지막 줄 JSON을 읽는 외부 수집 도구(evidence run)가 value를 가져간다. 그래서 한 줄로 낸다.
        params = {"layers": layers, "kv_heads": kv_heads, "head_dim": head_dim,
                  "seq": args.seq, "batch": batch, "dtype": args.dtype}
        print(json.dumps({"value": n, "unit": "B", "params": params}))
    else:
        print(n)
    return 0


def _kv(layers, kv_heads, head_dim, seq, batch, dtype) -> int:
    return kv_bytes(layers=layers, kv_heads=kv_heads, head_dim=head_dim, seq=seq, batch=batch, dtype=dtype)


def _parse_seq_list(text: str) -> list[int]:
    try:
        seqs = [int(part) for part in text.split(",")]
    except ValueError:
        raise ValueError(f"--seq-list는 쉼표로 끊은 정수 목록이어야 한다: {text!r}")
    if not seqs:
        raise ValueError("--seq-list가 비어 있다")
    return seqs


def _emit_table(parser: argparse.ArgumentParser, table: dict, table_out: str | None) -> None:
    """표는 stdout에 낸다. --table-out이 있으면 $EVIDENCE_TABLE_DIR/<이름>에도 쓴다."""
    if table_out:
        try:
            report.write_table(table_out, table["columns"], table["rows"])
        except ValueError as e:
            parser.error(str(e))
    names = [column["name"] for column in table["columns"]]
    print("  ".join(names))
    for row in table["rows"]:
        print("  ".join(str(value) for value in row))


def _repeat_or_error(parser: argparse.ArgumentParser, repeat: int, quick: bool) -> int:
    repeat = QUICK_REPEAT if quick else repeat
    if repeat < MEDIAN_MIN_N:
        parser.error(f"repeat은 {MEDIAN_MIN_N} 이상이어야 한다(받은 것: {repeat})")
    return repeat


def _cmd_bench_bandwidth(args: argparse.Namespace) -> int:
    nbytes = COPY_BYTES_QUICK if args.quick else args.size
    if nbytes < 1:
        args.parser.error(f"size는 1 바이트 이상이어야 한다(받은 것: {nbytes})")
    repeat = _repeat_or_error(args.parser, args.repeat, args.quick)
    table = bandwidth_table(nbytes, warmup=args.warmup, repeat=repeat)
    _emit_table(args.parser, table, args.table_out)
    return 0


def _cmd_bench_gemm(args: argparse.Namespace) -> int:
    llc, reason = sysinfo.read_llc(Path("/sys"))
    if llc is None:
        args.parser.error(f"LLC를 읽지 못했다: {reason}")
    repeat = _repeat_or_error(args.parser, args.repeat, args.quick)
    sides = None
    if not args.sweep:
        # 스윕이 아니면 그 모드의 가장 큰 변 한 개만 돌린다.
        sides = [sweep_sides(llc["size_bytes"], mode=args.size_mode)[-1]]
    table = gemm_sweep_table(
        llc["size_bytes"], mode=args.size_mode, quick=args.quick,
        warmup=args.warmup, repeat=repeat, sides=sides,
    )
    _emit_table(args.parser, table, args.table_out)
    return 0


def _cmd_bench_warmup(args: argparse.Namespace) -> int:
    repeat = _repeat_or_error(args.parser, args.repeat, args.quick)
    # 워밍업 효과를 보려고 워밍업 호출은 표본에 섞지 않는다(warmup=0).
    table = warmup_table(warmup=0, repeat=repeat)
    _emit_table(args.parser, table, args.table_out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mie")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("env", help="실험 환경 정보를 JSON으로 출력한다")
    p.set_defaults(func=_cmd_env, parser=p)

    p = sub.add_parser("kv-bytes", help="KV 캐시 바이트 수를 정수로 출력한다")
    p.add_argument("--config", type=Path, default=None, help="모델 config.json(또는 그 디렉터리)을 읽어 쓴다")
    for flag in ("--layers", "--kv-heads", "--head-dim", "--seq", "--batch"):
        p.add_argument(flag, type=int, required=False)
    p.add_argument("--seq-list", default=None, help="쉼표로 끊은 seq 목록. 길이에 따라 표를 출력한다")
    p.add_argument("--mha-ratio", action="store_true",
                   help="KV 헤드를 Q 헤드 수로 바꾼 값의 비(H/H_kv)를 출력한다. --config가 필요하다")
    p.add_argument("--budget-gib", type=float, default=None,
                   help="가중치를 뺀 예산(GiB, 2^30바이트)으로 들어가는 최대 문맥 토큰 수. --config가 필요하다")
    p.add_argument("--head-dim-check", action="store_true",
                   help="명시 head_dim과 파생 head_dim의 토큰당 바이트를 두 행으로 출력한다. --config가 필요하다")
    p.add_argument("--dtype", required=True, choices=list(DTYPE_BYTES))
    p.add_argument("--json", action="store_true", help="evidence run 형식의 JSON 한 줄로 출력한다")
    p.set_defaults(func=_cmd_kv_bytes, parser=p)

    p = sub.add_parser("bench", help="ch03 측정을 돌린다(bandwidth, gemm, warmup)")
    bench_sub = p.add_subparsers(dest="bench_command", required=True)

    p = bench_sub.add_parser("bandwidth", help="복사 대역폭을 측정한다")
    p.add_argument("--size", type=int, default=COPY_BYTES_DEFAULT, help="복사 크기(바이트)")
    p.add_argument("--warmup", type=int, default=3, help="측정 전에 버리는 호출 수")
    p.add_argument("--repeat", type=int, default=30, help="측정 반복 수")
    p.add_argument("--quick", action="store_true", help="작은 크기와 적은 반복으로 돌린다(CI용)")
    p.add_argument("--table-out", help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    p.set_defaults(func=_cmd_bench_bandwidth, parser=p)

    p = bench_sub.add_parser("gemm", help="GEMM 성능을 측정한다")
    p.add_argument("--sweep", action="store_true",
                   help="여러 크기로 훑는다(없으면 그 모드의 가장 큰 변 한 개)")
    p.add_argument("--size-mode", choices=["llc", "rotate", "resident"], default="llc",
                   help="크기 정하기 방식")
    p.add_argument("--warmup", type=int, default=3, help="측정 전에 버리는 호출 수")
    p.add_argument("--repeat", type=int, default=30, help="측정 반복 수")
    p.add_argument("--quick", action="store_true", help="작은 변과 적은 반복으로 돌린다(CI용)")
    p.add_argument("--table-out", help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    p.set_defaults(func=_cmd_bench_gemm, parser=p)

    p = bench_sub.add_parser("warmup", help="반복별 지연으로 워밍업 효과를 본다")
    p.add_argument("--repeat", type=int, default=30, help="측정 반복 수(행 수)")
    p.add_argument("--quick", action="store_true", help="반복을 줄인다(CI용)")
    p.add_argument("--table-out", help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    p.set_defaults(func=_cmd_bench_warmup, parser=p)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())