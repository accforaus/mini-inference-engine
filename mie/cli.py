"""mie 명령. 하위 명령은 챕터마다 늘어난다."""

import argparse
import json
import sys

from bench import sysinfo
from mie.cost.memory import DTYPE_BYTES, kv_bytes
from mie.prompts import FIXED_PROMPT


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


def _load_model_and_tokenizer(name: str, dtype_name: str):
    """models.toml의 고정 revision으로 모델을 내려받고 (모델, 토크나이저)를 돌려준다.

    dtype은 fp32·bf16 중 하나다. attn_implementation은 "eager"로 고정한다(ch02와 같은 조건).
    """
    import torch
    from transformers import AutoModelForCausalLM

    from mie.models import snapshot
    from mie.tokenizer import Tokenizer

    path = snapshot(name)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="eager")
    model.eval()
    return model, Tokenizer.from_pretrained(path)


def _cmd_tokenize(args: argparse.Namespace) -> int:
    from mie.models import snapshot
    from mie.tokenizer import Tokenizer

    tokenizer = Tokenizer.from_pretrained(snapshot(args.model))
    ids = tokenizer.encode(args.text)
    print(f"n_tokens: {len(ids)}")
    print("ids: " + json.dumps(ids))
    if args.show_ids:
        for i, (token_id, text) in enumerate(zip(ids, tokenizer.token_strings(ids))):
            print(f"{i}\t{token_id}\t{text!r}")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    import torch

    from mie.generate import CPU_THREADS, generate
    from mie.report import write_table
    from mie.sampling import SamplingConfig
    from mie.stats import position_table

    torch.set_num_threads(CPU_THREADS)
    model, tokenizer = _load_model_and_tokenizer(args.model, args.dtype)

    def forward(ids):
        with torch.no_grad():
            return model(input_ids=ids).logits

    prompt = args.prompt if args.prompt is not None else FIXED_PROMPT
    prompt_ids = tokenizer.encode(prompt)
    sampling = SamplingConfig(
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, seed=args.seed
    )

    if args.timing:
        # --timing: eos를 무시하고(eos_id=None) 항상 max_new_tokens개를 만든다.
        # 반복마다 decode 단계 수가 같아야 위치마다 표본 수가 같다.
        for _ in range(args.warmup):
            generate(
                forward, prompt_ids, max_new_tokens=args.max_new_tokens,
                sampling=sampling, eos_id=None,
            )
        runs = [
            generate(
                forward, prompt_ids, max_new_tokens=args.max_new_tokens,
                sampling=sampling, eos_id=None,
            )
            for _ in range(args.repeat)
        ]
        table = position_table(
            {"none": [run.step_ns for run in runs]},
            first_position=len(prompt_ids) + 1,
        )
        units = {"position": "token", "n": "count", "median": "ms", "p95": "ms", "max": "ms"}
        columns = [
            {"name": name, **({"unit": units[name]} if name in units else {})}
            for name in table["columns"]
        ]
        write_table(args.table_out, columns, table["rows"])
        print(tokenizer.decode(runs[-1].new_ids))
        return 0

    # --timing이 없으면 eos에서 멈춘다.
    result = generate(
        forward, prompt_ids, max_new_tokens=args.max_new_tokens,
        sampling=sampling, eos_id=tokenizer.eos_id,
    )
    if args.show_ids:
        for token_id, text in zip(result.new_ids, tokenizer.token_strings(result.new_ids)):
            print(f"{token_id}\t{text!r}")
        print(f"new_tokens: {len(result.new_ids)}")
    else:
        print(tokenizer.decode(result.new_ids))
    return 0


def _cmd_flops(args: argparse.Namespace) -> int:
    from types import SimpleNamespace

    from transformers import AutoConfig

    from mie.cost.flops import model_forward_flops
    from mie.models import snapshot
    from mie.report import write_table

    config = AutoConfig.from_pretrained(snapshot(args.model, config_only=True))
    # SmolLM2 config.json에는 head_dim이 없어 hidden_size / num_attention_heads 파생값을 쓴다.
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    cfg_like = SimpleNamespace(
        n_layers=config.num_hidden_layers,
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        head_dim=head_dim,
        intermediate_size=config.intermediate_size,
        vocab_size=config.vocab_size,
    )
    try:
        n_ctx_list = [int(part) for part in args.n_ctx_list.split(",")]
    except ValueError:
        args.parser.error(f"--n-ctx-list는 쉼표로 구분한 정수 목록이어야 하다: {args.n_ctx_list!r}")
    for n_ctx in n_ctx_list:
        if n_ctx < 1:
            args.parser.error(f"n_ctx는 1 이상이어야 하다: {n_ctx}")
    rows = []
    for n_ctx in n_ctx_list:
        r = model_forward_flops(cfg_like, n_ctx=n_ctx)
        rows.append([n_ctx, r["2N"], r["lm_head"], r["attention"], r["total"], r["lm_head"] / r["2N"]])
    # 단위가 섞이므로(토큰·FLOPs·무차원) 열마다 unit을 적는다. 차트는 y를 명시한다.
    columns = [
        {"name": "n_ctx", "unit": "token"},
        {"name": "2N", "unit": "FLOPs"},
        {"name": "lm_head", "unit": "FLOPs"},
        {"name": "attention", "unit": "FLOPs"},
        {"name": "total", "unit": "FLOPs"},
        {"name": "lm_head_over_2N"},
    ]
    if args.table_out:
        write_table(args.table_out, columns, rows)
    else:
        print(json.dumps({"columns": columns, "rows": rows}, ensure_ascii=False))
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

    p = sub.add_parser("tokenize", help="텍스트의 토큰 수와 id 목록을 출력한다")
    p.add_argument("--text", required=True)
    p.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    p.add_argument("--show-ids", action="store_true", help="토큰마다 id와 문자열을 더 출력한다")
    p.set_defaults(func=_cmd_tokenize, parser=p)

    p = sub.add_parser("generate", help="캐시 없는 토큰 생성(ch01: 순전파는 HF 모델)")
    p.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    p.add_argument("--prompt", default=None, help=f"기본값은 FIXED_PROMPT: {FIXED_PROMPT!r}")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0, help="0이면 greedy")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--cache-impl", choices=["none"], default="none",
                   help="ch01에는 캐시가 없으므로 none만 받는다")
    p.add_argument("--timing", action="store_true",
                   help="eos를 무시하고 반복 측정한 뒤 위치별 지연 표를 --table-out에 쓴다")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    p.add_argument("--show-ids", action="store_true",
                   help="토큰마다 id와 문자열 한 줄, 끝에 생성 수 한 줄을 출력한다")
    p.set_defaults(func=_cmd_generate, parser=p)

    p = sub.add_parser("flops", help="토큰당 순전파 FLOPs 표를 낸다")
    p.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    p.add_argument("--n-ctx-list", required=True, help="쉼표로 구분한 정수 목록(예: 1,64)")
    p.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    p.set_defaults(func=_cmd_flops, parser=p)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "generate":
        if args.warmup < 0 or args.repeat < 1:
            args.parser.error("--warmup은 0 이상, --repeat는 1 이상이어야 하다")
        if args.timing and not args.table_out:
            args.parser.error("--timing은 --table-out과 함께 써야 하다")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())