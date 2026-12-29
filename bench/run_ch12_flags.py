"""Generate the ch12 flag-equivalence record.

Every Boolean flag combination is replayed through ``replay_offline`` with two
requests that share a prefix and arrive at different times.  A fixed
``step_cost_ns`` makes the virtual clock deterministic, block size 4 and token
budget 4 make prefix hits and chunked prefill happen.  Both requests' outputs
are compared with a direct full-sequence greedy decode made without a cache.
The record has combo, match, tokens, prefix_hit_tokens, prefill_chunks, and
effective columns.  A combination with ``kv_cache`` and ``prefix_cache`` on must
record a positive prefix hit, otherwise the record fails.
"""

import argparse
from itertools import product
import json
import sys

from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from mie.prompts import FIXED_PROMPT


FLAG_NAMES = ("kv_cache", "continuous", "paged", "prefix_cache", "chunked_prefill")
COLUMNS = ["combo", "match", "tokens", "prefix_hit_tokens", "prefill_chunks", "effective"]
BLOCK_SIZE = 4
TOKEN_BUDGET = 4
NUM_BLOCKS = 64
STEP_COST_NS = 1_000_000
MAX_BATCH = 2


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


def _shared_prefix_prompts(prompt_ids, block_size: int):
    prompt_ids = list(prompt_ids)
    if len(prompt_ids) <= block_size:
        raise ValueError(
            f"프롬프트 토큰 수({len(prompt_ids)})가 블록 크기({block_size})보다 커야 한다"
        )
    prefix_len = ((len(prompt_ids) - 1) // block_size) * block_size
    prefix_len = max(block_size, prefix_len)
    if prefix_len >= len(prompt_ids):
        prefix_len -= block_size
    return prompt_ids[:prefix_len], prompt_ids


def _arrival_gap(prefix_prompt, *, token_budget: int, step_cost_ns: int) -> float:
    steps = max(1, (len(prefix_prompt) + token_budget - 1) // token_budget)
    return (steps + 0.5) * step_cost_ns / 1e9


def _replay_options(
    flags, *, max_batch: int, block_size: int, token_budget: int,
    num_blocks: int, step_cost_ns: int,
):
    from mie.engine.scheduler import ContinuousScheduler, StaticScheduler

    kv_cache = flags["kv_cache"]
    uses_paged = kv_cache and (
        flags["paged"] or flags["prefix_cache"] or flags["chunked_prefill"]
    )
    kv = ("paged" if uses_paged else "contiguous") if kv_cache else "none"
    scheduler_kv = "paged" if kv == "paged" else "contiguous"
    scheduler_cls = ContinuousScheduler if flags["continuous"] else StaticScheduler
    scheduler = scheduler_cls(max_batch, kv=scheduler_kv, block_size=block_size)
    options = {
        "step_cost_ns": step_cost_ns,
        "kv": kv,
        "block_size": block_size,
        "num_blocks": num_blocks,
        "prefix_cache": bool(kv_cache and flags["prefix_cache"]),
        "token_budget": (
            token_budget if kv_cache and flags["chunked_prefill"] else None
        ),
    }
    return scheduler, options


def _effective_config(scheduler, options) -> str:
    """Return the dependency-resolved replay configuration as a JSON string."""
    return json.dumps({
        **options,
        "max_batch": scheduler.max_batch,
        "scheduler": type(scheduler).__name__,
        "scheduler_kv": scheduler.kv,
    }, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _prefix_hit_allows_no_split(
    requests, hit_tokens_by_request, token_budget: int,
) -> bool:
    """Return whether every request has at most one remaining budget chunk."""
    if not isinstance(hit_tokens_by_request, dict):
        return False
    if type(token_budget) is not int or token_budget < 0:
        return False
    request_ids = {request.id for request in requests}
    if set(hit_tokens_by_request) != request_ids:
        return False
    for request in requests:
        hit_tokens = hit_tokens_by_request[request.id]
        prompt_tokens = len(request.prompt_ids)
        if type(hit_tokens) is not int or not 0 <= hit_tokens <= prompt_tokens:
            return False
        remaining_tokens = prompt_tokens - hit_tokens
        if not 0 <= remaining_tokens <= token_budget:
            return False
    return True


def compare_flag_combinations(
    model,
    prompt_ids,
    output_len: int,
    *,
    request_cls=None,
    replay_fn=None,
    direct_greedy_fn=None,
    block_size: int = BLOCK_SIZE,
    token_budget: int = TOKEN_BUDGET,
    num_blocks: int = NUM_BLOCKS,
    step_cost_ns: int = STEP_COST_NS,
    max_batch: int = MAX_BATCH,
    errors: list[str] | None = None,
) -> list[dict]:
    """Replay every flag combination with two requests and compare outputs.

    The two requests share a prefix and arrive at different virtual times.  A
    combination that enables ``kv_cache`` and ``prefix_cache`` must report a
    positive prefix hit, otherwise a ``RuntimeError`` is raised.  Dependency
    injection is intentional so the record logic can be tested without a model.
    """
    if request_cls is None:
        from mie.engine.request import Request

        request_cls = Request
    if replay_fn is None:
        from mie.engine.offline import replay_offline

        replay_fn = replay_offline
    if direct_greedy_fn is None:
        direct_greedy_fn = _direct_greedy

    prompts = _shared_prefix_prompts(prompt_ids, block_size)
    expected = [
        list(direct_greedy_fn(model, prompt, output_len)) for prompt in prompts
    ]
    compared_tokens = sum(len(tokens) for tokens in expected)
    prompt_tokens = sum(len(prompt) for prompt in prompts)
    arrival_gap = _arrival_gap(
        prompts[0], token_budget=token_budget, step_cost_ns=step_cost_ns,
    )
    rows = []
    for combo, flags in flag_combinations():
        scheduler, options = _replay_options(
            flags, max_batch=max_batch, block_size=block_size,
            token_budget=token_budget, num_blocks=num_blocks,
            step_cost_ns=step_cost_ns,
        )
        requests = [
            request_cls(0, 0.0, list(prompts[0]), output_len),
            request_cls(1, arrival_gap, list(prompts[1]), output_len),
        ]
        hit_tokens_by_request = None
        try:
            result = replay_fn(model, requests, scheduler, **options)
            summary = result.get("summary", {}) if isinstance(result, dict) else {}
            hit_tokens_by_request = (
                result.get("prefix_hit_tokens_by_request")
                if isinstance(result, dict) else None
            )
            actual = [list(getattr(request, "generated", [])) for request in requests]
            match = int(all(
                got == want for got, want in zip(actual, expected)
            ))
            rate = summary.get("prefix_hit_rate")
            hit_tokens = int(round(rate * prompt_tokens)) if rate is not None else 0
            chunks = summary.get("prefill_chunks")
            prefill_chunks = int(chunks) if chunks is not None else 0
        except Exception as exc:  # a record must retain failing combinations
            match = 0
            hit_tokens = 0
            prefill_chunks = 0
            if errors is not None:
                errors.append(f"{combo}: {type(exc).__name__}: {exc}")
        if flags["kv_cache"] and flags["prefix_cache"] and hit_tokens <= 0:
            detail = f" ({'; '.join(errors)})" if errors else ""
            raise RuntimeError(
                f"적중 조합 {combo}에서 prefix_hit_tokens가 0이다{detail}"
            )
        if (
            options["token_budget"] is not None
            and prefill_chunks <= len(requests)
        ):
            prefix_hit_exemption = options["prefix_cache"] and _prefix_hit_allows_no_split(
                requests, hit_tokens_by_request, options["token_budget"],
            )
            if not prefix_hit_exemption:
                raise RuntimeError(
                    f"청크 prefill이 실제 켜진 조합 {combo}에서 prefill_chunks"
                    f"({prefill_chunks})가 요청 수({len(requests)})보다 크지 않습니다"
                )
        rows.append({
            "combo": combo,
            "match": match,
            "tokens": compared_tokens,
            "prefix_hit_tokens": hit_tokens,
            "prefill_chunks": prefill_chunks,
            "effective": _effective_config(scheduler, options),
        })
    return rows


def flag_table(rows, meta: dict | None = None) -> dict:
    """Wrap record rows using the fixed record column names."""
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
    parser.add_argument("--token-budget", type=int, default=TOKEN_BUDGET)
    parser.add_argument("--block-size", type=int, default=BLOCK_SIZE)
    parser.add_argument("--num-blocks", type=int, default=NUM_BLOCKS)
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
                token_budget=args.token_budget,
                block_size=args.block_size,
                num_blocks=args.num_blocks,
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
