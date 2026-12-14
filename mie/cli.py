"""mie 명령. 하위 명령은 챕터마다 늘어난다."""

import argparse
import json
import sys

from bench import sysinfo
from mie.cost.memory import DTYPE_BYTES, kv_bytes


def _cmd_env(args: argparse.Namespace) -> int:
    print(json.dumps(sysinfo.collect(), ensure_ascii=False, indent=2))
    return 0


def _cmd_kv_bytes(args: argparse.Namespace) -> int:
    try:
        n = kv_bytes(
            layers=args.layers,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            seq=args.seq,
            batch=args.batch,
            dtype=args.dtype,
        )
    except (TypeError, ValueError) as e:
        args.parser.error(str(e))
    if args.json:
        # 출력의 마지막 줄 JSON을 읽는 외부 수집 도구(evidence run)가 value를 가져간다. 그래서 한 줄로 낸다.
        params = {k: getattr(args, k) for k in ("layers", "kv_heads", "head_dim", "seq", "batch", "dtype")}
        print(json.dumps({"value": n, "unit": "B", "params": params}))
    else:
        print(n)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mie")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("env", help="실험 환경 정보를 JSON으로 출력한다")
    p.set_defaults(func=_cmd_env, parser=p)

    p = sub.add_parser("kv-bytes", help="KV 캐시 바이트 수를 정수로 출력한다")
    for flag in ("--layers", "--kv-heads", "--head-dim", "--seq", "--batch"):
        p.add_argument(flag, type=int, required=True)
    p.add_argument("--dtype", required=True, choices=list(DTYPE_BYTES))
    p.add_argument("--json", action="store_true", help="evidence run 형식의 JSON 한 줄로 출력한다")
    p.set_defaults(func=_cmd_kv_bytes, parser=p)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
