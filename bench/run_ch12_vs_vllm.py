"""Command-line skeleton for a future ch12 vLLM comparison.

This module intentionally does not pull an image, start a server, or run a GPU.
"""

import argparse
import sys


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_ch12_vs_vllm.py",
        allow_abbrev=False,
        description="GPU comparison command skeleton; execution is a follow-up ticket.",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="model key or repository name")
    parser.add_argument("--trace", default="bench/traces/ch08.jsonl", help="input trace path")
    parser.add_argument("--table-out", default=None, help="future table output path")
    parser.add_argument("--vllm-image", default=None, help="future pinned vLLM image")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    parser.parse_args(argv)
    parser.error("GPU comparison execution is implemented in a follow-up ticket")
    return 2


if __name__ == "__main__":
    sys.exit(main())
