"""ch13 양자화 비교 실측 진입점: 퍼플렉서티, greedy 일치율, 단계 지연, KV int8 로짓 오차.

측정 조건: SmolLM2-135M, CPU 스레드 4, 고정 프롬프트, greedy. 표 출력은 --table-out으로
$EVIDENCE_TABLE_DIR/<이름>에 쓰고 스칼라 모드(--json)는 마지막 줄에 JSON 한 줄을 낸다.

사용법(컨테이너 안에서):
    uv run python bench/run_ch13_quant.py --mode ppl --weights fp32,bf16,int8 --table-out ppl.json
    uv run python bench/run_ch13_quant.py --mode decode-step --weights fp32,bf16,int8 --table-out decode_step.json
"""

import argparse
from itertools import permutations
import json
from statistics import median
import sys

import torch

from bench import trials
from bench.threads import pinned_threads
from mie.eval import (
    EVAL_TEXT, activation_outlier_table, greedy_agree, kv_logits_maxabs,
    perplexity_details,
)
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
        details = perplexity_details(model, tokenizer)
        full_row = [weight_name, "full", details["ppl"], details["n_tokens"]]
        if args.kv_dtype is not None:
            full_row.append(0)
        rows.append(full_row)
        if args.kv_dtype is not None:
            details = perplexity_details(
                model, tokenizer, kv_dtype=args.kv_dtype,
                group_size=args.kv_group_size,
            )
            rows.append([
                weight_name, args.kv_dtype, details["ppl"], details["n_tokens"],
                details["k_quantized_tokens"],
            ])
    columns = [
        {"name": "weights"},
        {"name": "kv_dtype"},
        {"name": "ppl", "unit": "ppl"},
        {"name": "n_tokens", "unit": "token"},
    ]
    if args.kv_dtype is not None:
        columns.append({"name": "k_quantized_tokens", "unit": "token"})
    table = {
        "columns": columns,
        "rows": rows,
    }
    _emit_table(args.parser, table, args.table_out)
    return 0


def _mode_activation_outliers(args, weights) -> int:
    if len(weights) != 1:
        args.parser.error("--mode activation-outliers는 --weights 하나만 받는다")
    _cfg, model, tokenizer = _load(
        args.model, weights[0], scheme=args.scheme, group_size=args.group_size)
    ids = [int(token) for token in tokenizer.encode(EVAL_TEXT)]
    if not ids:
        args.parser.error("고정 평가 문장의 토큰이 비어 있다")
    ids_t = torch.tensor([ids], dtype=torch.long, device=model.device)
    layers = model.cfg.num_hidden_layers
    with torch.no_grad():
        _logits, projection_inputs = model(ids_t, return_projection_inputs=True)
    if len(projection_inputs) != layers or any(len(inputs) != 3 for inputs in projection_inputs):
        args.parser.error("모델이 PDF 7쪽 대상 projection 입력을 반환하지 않는다")
    # 각 층의 q/k/v·output projection·FFN expansion 입력을 토큰 축으로 합친다.
    hidden = [torch.cat(inputs, dim=1) for inputs in projection_inputs]
    table = activation_outlier_table(hidden, n_tokens=len(ids))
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


def _decode_step_order(weights, trial_index: int, repeat_index: int) -> list[str]:
    """회차와 반복마다 가중치 측정 순서를 바꾼다."""
    orders = list(permutations(weights))
    order = list(orders[trial_index % len(orders)])
    offset = repeat_index % len(order)
    return order[offset:] + order[:offset]


def _decode_step_table(args, weights, trial_index: int = 0) -> dict:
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
        order = _decode_step_order(weights, trial_index, r)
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
    names = ["position", "mode", "n", "median"]
    indexes = [table["columns"].index(name) for name in names]
    units = {"position": "token", "n": "count", "median": "ms"}
    return {
        "columns": [
            {"name": name, **({"unit": units[name]} if name in units else {})}
            for name in names
        ],
        "rows": [[row[index] for index in indexes] for row in table["rows"]],
    }


def _aggregate_decode_step_tables(tables: list[dict]) -> dict:
    """회차별 중앙값과 회차 간 최소·최댓값을 한 표로 만든다."""
    if not tables:
        raise ValueError("decode-step 회차 표가 비어 있다")
    names = ["position", "mode", "n", "median"]
    for table in tables:
        if [column["name"] for column in table["columns"]] != names:
            raise ValueError("decode-step 회차 표의 열이 다르다")
    rows = []
    for row_index, first_row in enumerate(tables[0]["rows"]):
        identifier = first_row[:3]
        medians = []
        for table in tables:
            if len(table["rows"]) != len(tables[0]["rows"]):
                raise ValueError("decode-step 회차 표의 행 수가 다르다")
            row = table["rows"][row_index]
            if row[:3] != identifier:
                raise ValueError("decode-step 회차 표의 행 식별자가 다르다")
            medians.append(row[3])
        rows.append([*identifier, median(medians), min(medians), max(medians)])
    return {
        "columns": [
            *tables[0]["columns"],
            {"name": "trial_min", "unit": "ms"},
            {"name": "trial_max", "unit": "ms"},
        ],
        "rows": rows,
    }


def _mode_decode_step(args, weights) -> int:
    if args.trials > 1 and args.table_out is None:
        args.parser.error("--trials가 2 이상이면 --table-out을 지정해야 합니다")
    tables = [
        _decode_step_table(args, weights, trial_index=trial_index)
        for trial_index in range(args.trials)
    ]
    table = _aggregate_decode_step_tables(tables)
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
    value = kv_logits_maxabs(
        model, ids, prompt_len=len(prompt_ids), group_size=args.kv_group_size)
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
                        choices=["ppl", "activation-outliers", "greedy-agree", "decode-step", "logits-maxabs-kv"])
    parser.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    parser.add_argument("--weights", default="fp32,bf16,int8", help="fp32,bf16,int8의 쉼표 목록")
    parser.add_argument("--base-weights", default="fp32", choices=list(WEIGHT_NAMES))
    parser.add_argument("--kv-dtype", choices=["int8"], default=None)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--kv-group-size", type=int, default=32,
                        help="KV int8 K 묶음의 토큰 수(기본값: 32)")
    parser.add_argument("--scheme", choices=["symmetric", "asymmetric"], default="symmetric")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    parser.add_argument("--json", action="store_true", help="마지막 줄에 JSON 한 줄을 낸다")
    trials.add_argument(parser)
    args = parser.parse_args(argv)
    if args.trials != 1 and args.mode != "decode-step":
        return trials.run_command(main, argv, args, parser)
    args.parser = parser
    if args.trials < 1:
        parser.error(f"--trials는 1 이상이어야 한다(받은 것: {args.trials})")
    if args.group_size < 1:
        parser.error(f"--group-size는 1 이상이어야 한다: {args.group_size}")
    if args.kv_group_size < 1:
        parser.error(f"--kv-group-size는 1 이상이어야 한다: {args.kv_group_size}")
    if args.max_new_tokens < 1:
        parser.error(f"--max-new-tokens는 1 이상이어야 한다: {args.max_new_tokens}")
    if args.warmup < 0 or args.repeat < 1:
        parser.error("--warmup은 0 이상, --repeat는 1 이상이어야 한다")
    try:
        weights = _parse_weights_list(args.weights)
    except ValueError as e:
        parser.error(str(e))
    if args.json and args.mode in ("ppl", "activation-outliers", "decode-step"):
        parser.error("--json은 스칼라 모드(greedy-agree, logits-maxabs-kv)에만 쓴다")

    with pinned_threads(CPU_THREADS):
        if args.mode == "ppl":
            return _mode_ppl(args, weights)
        if args.mode == "activation-outliers":
            return _mode_activation_outliers(args, weights)
        if args.mode == "greedy-agree":
            return _mode_greedy_agree(args, weights)
        if args.mode == "decode-step":
            return _mode_decode_step(args, weights)
        return _mode_logits_maxabs_kv(args, weights)


if __name__ == "__main__":
    sys.exit(main())
