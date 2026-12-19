"""Generate the ch12 flag-equivalence record.

The comparison is the same greedy comparison as ``tests/test_ch12_flags.py``:
every Boolean combination is run through ``Engine`` and compared with a direct
full-sequence greedy decode.  The record has exactly three columns: combo,
match, and tokens.  A failing combination is recorded as a mismatch instead of
making the other combinations disappear from the record.
"""

import argparse
from itertools import product
import json
import sys

from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from mie.prompts import FIXED_PROMPT


FLAG_NAMES = ("kv_cache", "continuous", "paged", "prefix_cache", "chunked_prefill")
COLUMNS = ["combo", "match", "tokens"]


def combo_name(values) -> str:
    """Return the stable, human-readable name for one Boolean combination."""
    values = list(values)
    if len(values) != len(FLAG_NAMES):
        raise ValueError(f"플래그 값은 {len(FLAG_NAMES)}개여야 한다: {values!r}")
    return "-".join(
        f"{name}={int(bool(value))}" for name, value in zip(FLAG_NAMES, values)
    )


def config_for_combo(combo: str) -> dict[str, bool]:
    """Decode a combo name without dropping or swapping any flag axis."""
    parts = combo.split("-")
    if len(parts) != len(FLAG_NAMES):
        raise ValueError(f"combo는 플래그 {len(FLAG_NAMES)}개 여야 한다: {combo!r}")
    flags = {}
    for name, part in zip(FLAG_NAMES, parts):
        prefix = f"{name}="
        if not part.startswith(prefix) or part[len(prefix):] not in ("0", "1"):
            raise ValueError(f"combo의 {name} 값이 0 또는 1이 아니다: {part!r}")
        flags[name] = part[len(prefix):] == "1"
    return flags


def flag_combinations() -> list[tuple[str, dict[str, bool]]]:
    """Return all 32 combinations in the same order as the repository test."""
    return [
        (combo_name(values), dict(zip(FLAG_NAMES, values)))
        for values in product((False, True), repeat=len(FLAG_NAMES))
    ]


def _direct_greedy(model, prompt_ids, output_len):
    """Decode without an Engine cache, using the test's full-sequence rule."""
    import torch

    ids = list(prompt_ids)
    generated = []
    device = getattr(model, "device", "cpu")
    with torch.no_grad():
        for _ in range(output_len):
            output = model(torch.tensor([ids], dtype=torch.long, device=device))
            if hasattr(output, "logits"):
                logits = output.logits
            elif isinstance(output, (tuple, list)):
                logits = output[0]
            else:
                logits = output
            token = int(torch.argmax(logits[0, -1]).item())
            generated.append(token)
            ids.append(token)
    return generated


def compare_flag_combinations(
    model,
    prompt_ids,
    output_len: int,
    *,
    engine_cls=None,
    config_factory=None,
    direct_greedy_fn=None,
    config_kwargs: dict | None = None,
    errors: list[str] | None = None,
) -> list[dict]:
    """Run every flag combination and return ``combo``/``match``/``tokens`` rows.

    ``tokens`` is the number of reference tokens compared, not the number of
    tokens returned by a possibly failing combination.  Dependency injection is
    intentional: the record logic can be tested without downloading a model.
    """
    if engine_cls is None:
        from mie.engine.engine import Engine

        engine_cls = Engine
    if config_factory is None:
        from mie.engine.engine import EngineConfig

        config_factory = EngineConfig
    if direct_greedy_fn is None:
        direct_greedy_fn = _direct_greedy
    config_kwargs = {} if config_kwargs is None else dict(config_kwargs)
    expected = list(direct_greedy_fn(model, prompt_ids, output_len))
    rows = []
    for combo, flags in flag_combinations():
        try:
            config = config_factory(**flags, **config_kwargs)
            actual = list(engine_cls(model, config).generate(prompt_ids, output_len))
            match = int(actual == expected)
        except Exception as exc:  # a record must retain failing combinations
            match = 0
            if errors is not None:
                errors.append(f"{combo}: {type(exc).__name__}: {exc}")
        rows.append({"combo": combo, "match": match, "tokens": len(expected)})
    return rows


def flag_table(rows, meta: dict | None = None) -> dict:
    """Wrap record rows without adding columns beyond the three fixed names."""
    table = {
        "columns": [{"name": name} for name in COLUMNS],
        "rows": [[row[name] for name in COLUMNS] for row in rows],
    }
    if meta is not None:
        table["meta"] = meta
    return table


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_ch12_flags.py", allow_abbrev=False)
    parser.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    parser.add_argument("--prompt", default=FIXED_PROMPT, help="비교할 프롬프트")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS)
    parser.add_argument("--token-budget", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-blocks", type=int, default=2048)
    parser.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    for option, value in (
        ("--max-new-tokens", args.max_new_tokens),
        ("--token-budget", args.token_budget),
        ("--block-size", args.block_size),
        ("--num-blocks", args.num_blocks),
    ):
        if value < 1:
            parser.error(f"{option}는 1 이상이어야 하다: {value}")
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)",
                  file=sys.stderr)
            return 1

    try:
        with pinned_threads(args.threads):
            from mie.cli import _load_engine_and_tokenizer

            model, _cfg, tokenizer = _load_engine_and_tokenizer(
                args.model, args.dtype, args.device
            )
            prompt_ids = tokenizer.encode(args.prompt)
            if not prompt_ids:
                raise ValueError("프롬프트의 토큰 인코딩이 비어 있다")
            errors: list[str] = []
            rows = compare_flag_combinations(
                model,
                prompt_ids,
                args.max_new_tokens,
                config_kwargs={
                    "token_budget": args.token_budget,
                    "block_size": args.block_size,
                    "num_blocks": args.num_blocks,
                },
                errors=errors,
            )
            meta = thread_metadata(args.threads)
            if errors:
                meta["errors"] = errors
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    table = flag_table(rows, meta)
    if args.table_out is not None:
        from mie import report

        try:
            report.write_table(args.table_out, table["columns"], table["rows"], meta)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    print(json.dumps(table, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
