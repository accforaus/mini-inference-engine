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
from mie.prompts import FIXED_PROMPT
from mie.stats import MEDIAN_MIN_N
from sim.kv_cache import kv_bytes_per_token

QUICK_REPEAT = 10   # --quick의 반복 수. mie.stats.MEDIAN_MIN_N(중앙값 최소 표본 수)와 같다


def _cmd_env(args: argparse.Namespace) -> int:
    print(json.dumps(sysinfo.collect(), ensure_ascii=False, indent=2))
    return 0


def _resolve_config_mode(args: argparse.Namespace):
    """--config 또는 --model 방식이면 (cfg, layers, kv_heads, head_dim, batch)를 돌려준다.

    둘 다 없으면 정수 인자 방식이고 cfg는 None이다.
    """
    if args.config is not None and args.model is not None:
        args.parser.error("--config와 --model은 함께 쓸 수 없다")
    for flag, name in (("layers", "--layers"), ("kv_heads", "--kv-heads"), ("head_dim", "--head-dim")):
        if getattr(args, flag) is not None and args.config is not None:
            args.parser.error(f"--config는 {name}와 함께 쓸 수 없다")
        if getattr(args, flag) is not None and args.model is not None:
            args.parser.error(f"--model은 {name}와 함께 쓸 수 없다")
    if args.config is not None:
        try:
            cfg = ModelConfig.from_hf(args.config)
        except (OSError, ValueError) as e:
            args.parser.error(f"config를 읽을 수 없다: {e}")
        batch = 1 if args.batch is None else args.batch
        return cfg, cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, batch
    if args.model is not None:
        # models.toml의 고정 revision에서 config와 index만 받는다(가중치는 받지 않는다, 토큰 없이).
        from mie.models import snapshot
        try:
            path = snapshot(args.model, config_only=True, with_index=True)
        except Exception as e:
            args.parser.error(f"모델을 받을 수 없다: {e}")
        try:
            cfg = ModelConfig.from_hf(path)
        except (OSError, ValueError) as e:
            args.parser.error(f"config를 읽을 수 없다: {e}")
        batch = 1 if args.batch is None else args.batch
        return cfg, cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, batch
    missing = [name for name in ("--layers", "--kv-heads", "--head-dim", "--batch")
               if getattr(args, name.lstrip("-").replace("-", "_")) is None]
    if missing:
        args.parser.error("정수 인자 방식에는 " + ", ".join(missing) + " 이(가) 필요하다")
    return None, args.layers, args.kv_heads, args.head_dim, args.batch


def _require_dtype(args: argparse.Namespace) -> str:
    """dtype에 의존하는 모드만 받는다(--mha-ratio은 dtype을 쓰지 않는다)."""
    if args.dtype is None:
        args.parser.error("--dtype이 필요하다")
    return args.dtype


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
        args.parser.error("--mha-ratio, --budget-gib, --head-dim-check는 --config 또는 --model이 필요하다")
    if args.json and (args.seq_list is not None or args.head_dim_check):
        args.parser.error("--json은 표 출력(--seq-list, --head-dim-check)과 함께 쓸 수 없다")
    if args.table_out is not None and not (args.seq_list is not None or args.head_dim_check):
        args.parser.error("--table-out은 --seq-list 또는 --head-dim-check 표에만 쓸 수 있다")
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
            dtype = _require_dtype(args)
            budget_bytes = int(args.budget_gib * 2**30)
            n = max_context_for_budget(cfg, budget_bytes=budget_bytes, batch=batch, dtype=dtype)
            if args.json:
                print(json.dumps({"value": n, "unit": "token"}, ensure_ascii=False))
            else:
                print(n)
            return 0
        if args.head_dim_check:
            dtype = _require_dtype(args)
            derived = cfg.hidden_size // cfg.num_attention_heads
            rows = []
            for source, dim in (("explicit", cfg.head_dim), ("derived", derived)):
                per_token = kv_bytes_per_token(layers=layers, kv_heads=kv_heads,
                                               head_dim=dim, dtype=dtype)
                rows.append([source, dim, per_token])
            if args.table_out:
                columns = [{"name": "head_dim_source"}, {"name": "head_dim"},
                           {"name": "bytes_per_token", "unit": "B"}]
                report.write_table(args.table_out, columns, rows)
            print("head_dim_source\thead_dim\tbytes_per_token")
            for source, dim, per_token in rows:
                print(f"{source}\t{dim}\t{per_token}")
            return 0
        seqs = [args.seq] if args.seq is not None else _parse_seq_list(args.seq_list)
        if args.seq_list is not None:
            dtype = _require_dtype(args)
            rows = [[seq, _kv(layers, kv_heads, head_dim, seq, batch, dtype)] for seq in seqs]
            if args.table_out:
                # 표(증거 레코드)의 행 순서는 seq 오름차순이다. stdout은 입력 순서를 유지한다.
                columns = [{"name": "seq", "unit": "token"}, {"name": "bytes", "unit": "B"}]
                report.write_table(args.table_out, columns, sorted(rows, key=lambda row: row[0]))
            print("seq\tbytes")
            for seq, byte_count in rows:
                print(f"{seq}\t{byte_count}")
            return 0
        dtype = _require_dtype(args)
        n = _kv(layers, kv_heads, head_dim, args.seq, batch, dtype)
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
    p.add_argument("--config", type=Path, default=None, help="모델 config.json(또는 그 디렉터리)을 읽어 쓴다")
    p.add_argument("--model", default=None,
                   help="models.toml 키 또는 repo 이름. 고정 revision에서 config와 index만 받는다(가중치는 받지 않는다)")
    for flag in ("--layers", "--kv-heads", "--head-dim", "--seq", "--batch"):
        p.add_argument(flag, type=int, required=False)
    p.add_argument("--seq-list", default=None, help="쉼표로 끊은 seq 목록. 길이에 따라 표를 출력한다")
    p.add_argument("--mha-ratio", action="store_true",
                   help="KV 헤드를 Q 헤드 수로 바꾼 값의 비(H/H_kv)를 출력한다. --config 또는 --model이 필요하다")
    p.add_argument("--budget-gib", type=float, default=None,
                   help="가중치를 뺀 예산(GiB, 2^30바이트)으로 들어가는 최대 문맥 토큰 수. --config 또는 --model이 필요하다")
    p.add_argument("--head-dim-check", action="store_true",
                   help="명시 head_dim과 파생 head_dim의 토큰당 바이트를 두 행으로 출력한다. --config 또는 --model이 필요하다")
    p.add_argument("--dtype", default=None, choices=list(DTYPE_BYTES),
                   help="값을 세는 모드(--seq, --seq-list, --budget-gib, --head-dim-check)에서 필요하다. --mha-ratio는 dtype을 쓰지 않는다")
    p.add_argument("--table-out", default=None,
                   help="--seq-list·--head-dim-check 표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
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