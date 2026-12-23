"""ch13 양자화 비교 실측 진입점: 퍼플렉서티, greedy 일치율, 단계 지연, KV int8 로짓 오차.

측정 조건: SmolLM2-135M, CPU 스레드 4, 고정 프롬프트, greedy. 표 출력은 --table-out으로
$EVIDENCE_TABLE_DIR/<이름>에 쓰고 스칼라 모드(--json)는 마지막 줄에 JSON 한 줄을 낸다.

사용법(컨테이너 안에서):
    uv run python bench/run_ch13_quant.py --mode ppl --weights fp32,bf16,int8 --table-out ppl.json
    uv run python bench/run_ch13_quant.py --mode decode-step --weights fp32,bf16,int8 --table-out decode_step.json
"""

import argparse
import json
import sys

import torch

from bench import trials
from bench.threads import pinned_threads
from mie.eval import greedy_agree, kv_logits_maxabs, perplexity
from mie.generate import CPU_THREADS, generate
from mie.prompts import FIXED_PROMPT
from mie.report import write_table
from mie.sampling import SamplingConfig
from mie.stats import position_table

WEIGHT_NAMES = ("fp32", "bf16", "int8")


def _parse_weights_list(text: str) -> list[str]:
    if not isinstance(text, str) or text == "":
        raise ValueError("--weights가 비어 있다")
    parts = text.split(",")
    for part in parts:
        if part not in WEIGHT_NAMES:
            raise ValueError(f"--weights 값은 fp32, bf16, int8 중 하나여야 한다: {part!r}")
    if len(set(parts)) != len(parts):
        raise ValueError(f"--weights에 같은 값이 둘 이상 있다: {text!r}")
    return parts


def _load(name: str, weight_name: str, *, scheme: str = "symmetric", group_size: int = 128):
    from mie.config import ModelConfig
    from mie.models import snapshot
    from mie.tokenizer import Tokenizer
    from mie.weights import load_weights

    path = snapshot(name)
    cfg = ModelConfig.from_hf(path)
    tokenizer = Tokenizer.from_pretrained(path)
    if weight_name == "int8":
        from mie.model.quantized import QuantizedTransformer

        weights = load_weights(path, cfg, dtype=torch.float32)
        model = QuantizedTransformer(
            cfg, weights, scheme=scheme, group_size=group_size).eval()
    else:
        from mie.model.transformer import Transformer

        dtype = torch.float32 if weight_name == "fp32" else torch.bfloat16
        model = Transformer(cfg, load_weights(path, cfg, dtype=dtype)).eval()
    return cfg, model, tokenizer


def _emit_table(parser, table, table_out) -> None:
    if table_out:
        try:
            write_table(table_out, table["columns"], table["rows"])
        except ValueError as e:
            parser.error(str(e))
    print("  ".join(column["name"] for column in table["columns"]))
    for row in table["rows"]:
        print("  ".join(str(value) for value in row))


def _mode_ppl(args, weights) -> int:
    rows = []
    for weight_name in weights:
        _cfg, model, tokenizer = _load(
            args.model, weight_name, scheme=args.scheme, group_size=args.group_size)
        rows.append([weight_name, "full", perplexity(model, tokenizer)])
        if args.kv_dtype is not None:
            rows.append([weight_name, args.kv_dtype,
                         perplexity(model, tokenizer, kv_dtype=args.kv_dtype)])
    table = {
        "columns": [
            {"name": "weights"},
            {"name": "kv_dtype"},
            {"name": "ppl", "unit": "ppl"},
        ],
        "rows": rows,
    }
    _emit_table(args.parser, table, args.table_out)
    return 0


def _mode_greedy_agree(args, weights) -> int:
    if len(weights) != 1:
        args.parser.error("--mode greedy-agree는 --weights 하나만 받는다")
    _cfg, base_model, tokenizer = _load(
        args.model, args.base_weights, scheme=args.scheme, group_size=args.group_size)
    _cfg, cand_model, _tokenizer = _load(
        args.model, weights[0], scheme=args.scheme, group_size=args.group_size)
    result = greedy_agree(
        base_model, cand_model, tokenizer, prompt=FIXED_PROMPT,
        max_new_tokens=args.max_new_tokens)
    record = {
        "value": result["rate"],
        "unit": "ratio",
        "matches": result["matches"],
        "n": result["n"],
        "weights": weights[0],
        "base_weights": args.base_weights,
        "threads": CPU_THREADS,
    }
    print(json.dumps(record, ensure_ascii=False))
    return 0


def _mode_decode_step(args, weights) -> int:
    models = {}
    tokenizer = None
    for weight_name in weights:
        _cfg, model, tokenizer = _load(
            args.model, weight_name, scheme=args.scheme, group_size=args.group_size)
        models[weight_name] = model
    prompt_ids = tokenizer.encode(FIXED_PROMPT)
    greedy = SamplingConfig(temperature=0.0)
    samples = {weight_name: [] for weight_name in weights}
    for r in range(args.warmup + args.repeat):
        offset = r % len(weights)
        order = weights[offset:] + weights[:offset]
        for weight_name in order:
            model = models[weight_name]

            def forward(ids, model=model):
                with torch.no_grad():
                    return model(ids)

            result = generate(
                forward, prompt_ids, max_new_tokens=args.max_new_tokens,
                sampling=greedy, eos_id=None, mode="none",
            )
            if r >= args.warmup:
                samples[weight_name].append(result.step_ns)
    table = position_table(samples, first_position=len(prompt_ids) + 1)
    units = {"position": "token", "n": "count", "median": "ms", "p95": "ms", "max": "ms"}
    table = {
        "columns": [
            {"name": name, **({"unit": units[name]} if name in units else {})}
            for name in table["columns"]
        ],
        "rows": table["rows"],
    }
    _emit_table(args.parser, table, args.table_out)
    return 0


def _mode_logits_maxabs_kv(args, weights) -> int:
    if args.kv_dtype != "int8":
        args.parser.error("--mode logits-maxabs-kv는 --kv-dtype int8이 필요하다")
    if len(weights) != 1:
        args.parser.error("--mode logits-maxabs-kv는 --weights 하나만 받는다")
    _cfg, model, tokenizer = _load(
        args.model, weights[0], scheme=args.scheme, group_size=args.group_size)
    prompt_ids = tokenizer.encode(FIXED_PROMPT)
    from mie.kv.contiguous import ContiguousKVCache

    cache = ContiguousKVCache(
        model.cfg, batch=1, dtype=model.dtype, impl="prealloc",
        max_seq=len(prompt_ids) + args.max_new_tokens, device=model.device,
    )
    result = generate(
        model.forward, prompt_ids, max_new_tokens=args.max_new_tokens,
        sampling=SamplingConfig(temperature=0.0), eos_id=None, mode="prealloc",
        cache=cache, device=model.device,
    )
    ids = prompt_ids + result.new_ids
    value = kv_logits_maxabs(model, ids, prompt_len=len(prompt_ids))
    record = {
        "value": value,
        "unit": "logit",
        "weights": weights[0],
        "kv_dtype": args.kv_dtype,
        "max_new_tokens": len(result.new_ids),
        "threads": CPU_THREADS,
    }
    print(json.dumps(record, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="ch13 양자화 비교 실측", allow_abbrev=False)
    parser.add_argument("--mode", required=True,
                        choices=["ppl", "greedy-agree", "decode-step", "logits-maxabs-kv"])
    parser.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    parser.add_argument("--weights", default="fp32,bf16,int8", help="fp32,bf16,int8의 쉼표 목록")
    parser.add_argument("--base-weights", default="fp32", choices=list(WEIGHT_NAMES))
    parser.add_argument("--kv-dtype", choices=["int8"], default=None)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--scheme", choices=["symmetric", "asymmetric"], default="symmetric")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    parser.add_argument("--json", action="store_true", help="마지막 줄에 JSON 한 줄을 낸다")
    trials.add_argument(parser)
    args = parser.parse_args(argv)
    if args.trials != 1:
        return trials.run_command(main, argv, args, parser)
    args.parser = parser
    if args.group_size < 1:
        parser.error(f"--group-size는 1 이상이어야 한다: {args.group_size}")
    if args.max_new_tokens < 1:
        parser.error(f"--max-new-tokens는 1 이상이어야 한다: {args.max_new_tokens}")
    if args.warmup < 0 or args.repeat < 1:
        parser.error("--warmup은 0 이상, --repeat는 1 이상이어야 한다")
    try:
        weights = _parse_weights_list(args.weights)
    except ValueError as e:
        parser.error(str(e))
    if args.json and args.mode in ("ppl", "decode-step"):
        parser.error("--json은 스칼라 모드(greedy-agree, logits-maxabs-kv)에만 쓴다")

    with pinned_threads(CPU_THREADS):
        if args.mode == "ppl":
            return _mode_ppl(args, weights)
        if args.mode == "greedy-agree":
            return _mode_greedy_agree(args, weights)
        if args.mode == "decode-step":
            return _mode_decode_step(args, weights)
        return _mode_logits_maxabs_kv(args, weights)


if __name__ == "__main__":
    sys.exit(main())
