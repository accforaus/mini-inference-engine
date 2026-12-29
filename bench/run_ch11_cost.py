"""Direct ch11 draft/target decode cost-ratio measurement."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

from mie.generate import _sync_if_cuda

COLUMNS = ["context", "target", "tokens", "median_ns", "n", "ratio"]
CONTEXTS = (32, 256)


def cost_ratio_table(
    samples: dict[str, list[int]], gamma: int, context: int = 32,
) -> dict:
    """Build rows whose ratio is each median divided by target one-token decode."""
    if gamma < 1:
        raise ValueError(f"gamma는 1 이상이어야 하다: {gamma}")
    keys = ("target_decode", "draft_decode", "verify")
    if any(not samples.get(key) for key in keys):
        raise ValueError("모든 측정 대상에 표본이 필요하다")
    medians = {key: statistics.median(samples[key]) for key in keys}
    target = medians["target_decode"]
    if target <= 0:
        raise ValueError("대상 모델 decode 중앙값은 0보다 커야 한다")
    rows = [
        [
            context, "draft_decode", 1, medians["draft_decode"],
            len(samples["draft_decode"]), medians["draft_decode"] / target,
        ],
        [context, "target_decode", 1, target, len(samples["target_decode"]), 1.0],
        [
            context, "verify", gamma + 1, medians["verify"],
            len(samples["verify"]), medians["verify"] / target,
        ],
    ]
    return {
        "columns": [{"name": name} for name in COLUMNS],
        "rows": rows,
    }


def measure_cost_samples(
    target_model,
    draft_model,
    target_cache,
    draft_cache,
    prompt_ids: list[int],
    verify_ids: list[int],
    *,
    gamma: int,
    warmup: int = 1,
    repeat: int = 10,
    device: str = "cpu",
) -> dict[str, list[int]]:
    """Measure cache-full decodes and verification without recording warmup samples."""
    import torch

    if not prompt_ids:
        raise ValueError("prompt_ids가 비어 있다")
    if gamma < 1 or len(verify_ids) != gamma + 1:
        raise ValueError("verify_ids는 gamma+1개여야 한다")
    if warmup < 0 or repeat < 1:
        raise ValueError("warmup은 0 이상, repeat는 1 이상이어야 한다")

    prompt = torch.tensor([prompt_ids], device=device)
    decode = torch.tensor([[prompt_ids[-1]]], device=device)
    verify = torch.tensor([verify_ids], device=device)
    prompt_len = len(prompt_ids)

    def invoke(model, cache, ids):
        cache.truncate(prompt_len)
        with torch.no_grad():
            model(ids, cache=cache, start_pos=prompt_len)

    def timed(model, cache, ids) -> int:
        cache.truncate(prompt_len)
        _sync_if_cuda(device)
        start = time.perf_counter_ns()
        with torch.no_grad():
            model(ids, cache=cache, start_pos=prompt_len)
        _sync_if_cuda(device)
        stop = time.perf_counter_ns()
        return stop - start

    with torch.no_grad():
        target_model(prompt, cache=target_cache, start_pos=0)
        draft_model(prompt, cache=draft_cache, start_pos=0)

    items = (
        ("target_decode", target_model, target_cache, decode),
        ("draft_decode", draft_model, draft_cache, decode),
        ("verify", target_model, target_cache, verify),
    )
    for _ in range(warmup):
        for _name, model, cache, ids in items:
            invoke(model, cache, ids)

    samples = {"target_decode": [], "draft_decode": [], "verify": []}
    for round_index in range(repeat):
        for offset in range(len(items)):
            name, model, cache, ids = items[(round_index + offset) % len(items)]
            samples[name].append(timed(model, cache, ids))
    return samples


def _load_pair(target_name: str, draft_name: str, dtype_name: str, device: str,
               prompt_text: str):
    """Load the target and draft models and check their tokenizer contract."""
    import torch

    from mie.cli import _load_engine_and_tokenizer

    torch.set_num_threads(4)
    model, cfg, tokenizer = _load_engine_and_tokenizer(target_name, dtype_name, device)
    draft_model, draft_cfg, draft_tokenizer = _load_engine_and_tokenizer(
        draft_name, dtype_name, device,
    )
    if draft_cfg.vocab_size != cfg.vocab_size:
        raise ValueError("target and draft vocabularies differ")
    if draft_tokenizer.encode(prompt_text) != tokenizer.encode(prompt_text):
        raise ValueError("target and draft prompt encodings differ")
    return model, cfg, tokenizer, draft_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_ch11_cost.py", allow_abbrev=False)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M")
    parser.add_argument("--draft-model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--gamma", type=int, default=4)
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--quick", action="store_true", help="repeat를 1회로 줄인다")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--table-out", default=None)
    args = parser.parse_args(argv)

    if args.gamma < 1:
        parser.error("--gamma는 1 이상이어야 하다")
    if args.warmup < 0:
        parser.error("--warmup은 0 이상이어야 한다")
    repeat = 1 if args.quick else args.repeat
    if repeat < 1:
        parser.error("--repeat는 1 이상이어야 한다")
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            print("cuda를 쓸 수 없다", file=sys.stderr)
            return 1

    if args.prompt is None:
        from mie.prompts import FIXED_PROMPT

        args.prompt = FIXED_PROMPT
    model, cfg, tokenizer, draft_model = _load_pair(
        args.model, args.draft_model, args.dtype, args.device, args.prompt,
    )
    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        parser.error("프롬프트가 토큰을 하나도 만들지 않는다")

    import torch

    from mie.kv.contiguous import ContiguousKVCache
    from mie.report import write_table

    torch_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    rows = []
    for context in CONTEXTS:
        context_ids = [prompt_ids[index % len(prompt_ids)] for index in range(context)]
        verify_ids = [context_ids[-1]] * (args.gamma + 1)
        max_seq = context + args.gamma + 1
        target_cache = ContiguousKVCache(
            cfg, batch=1, dtype=torch_dtype, impl="prealloc", max_seq=max_seq,
            device=args.device,
        )
        draft_cache = ContiguousKVCache(
            draft_model.cfg, batch=1, dtype=torch_dtype, impl="prealloc",
            max_seq=max_seq, device=args.device,
        )
        samples = measure_cost_samples(
            getattr(model, "forward", model), getattr(draft_model, "forward", draft_model),
            target_cache, draft_cache, context_ids, verify_ids,
            gamma=args.gamma, warmup=args.warmup, repeat=repeat, device=args.device,
        )
        rows.extend(cost_ratio_table(samples, args.gamma, context)["rows"])
    table = {"columns": [{"name": name} for name in COLUMNS], "rows": rows}
    meta = {
        "prompt_tokens": len(prompt_ids),
        "contexts": list(CONTEXTS),
        "gamma": args.gamma,
        "warmup": args.warmup,
        "warmup_included": False,
        "repeat": repeat,
        "device": args.device,
        "measurement_order": "rotating_target_draft_verify",
    }
    if args.table_out:
        write_table(args.table_out, table["columns"], table["rows"], meta)
    if args.json:
        print(json.dumps(table, ensure_ascii=False, allow_nan=False))
    else:
        print("  ".join(column["name"] for column in table["columns"]))
        for row in table["rows"]:
            print("  ".join(str(value) for value in row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
