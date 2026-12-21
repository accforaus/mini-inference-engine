"""ch10 chunked prefill 실험 진입점.

레코드 ch10-itl-p95-chunked-smollm2-135m-cpu, ch10-ttft-long-chunked-smollm2-135m-cpu,
ch10-serving-qwen3-8b-gpu의 진입점이다. 트레이스는 긴 프롬프트가 섞인
ch10-long.jsonl(또는 같은 인자로 만든 트레이스)을 쓴다.

모드:
    itl-budget-sweep   토큰 예산별로 조각 prefill을 켠 서빙을 돌려 다른 요청(긴
                       프롬프트 아님)의 p95 ITL을 낸다.
    ttft-long-compare  같은 트레이스로 chunked prefill 켜기·끄기를 비교한다.
                       열: chunked_prefill, 긴 프롬프트 TTFT p50·p95, 다른 요청 p95 ITL.
    compare            ttft-long-compare와 같은 실험을 --model·--dtype·--device로
                       고른 장치에서 돌린다(GPU 레코드). 열: config, ...

사용:
    uv run python bench/run_ch10_chunked.py --mode itl-budget-sweep --budgets 128,256,512 --table-out t.json
    uv run python bench/run_ch10_chunked.py --mode ttft-long-compare --token-budget 256 --table-out t.json
    uv run python bench/run_ch10_chunked.py --mode compare --model qwen3-8b --dtype bf16 --device cuda --table-out t.json
"""

import argparse
import json
import sys
from pathlib import Path

from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata

ROOT = Path(__file__).resolve().parents[1]
LONG_TRACE = ROOT / "bench" / "traces" / "ch10-long.jsonl"


def _load_model(args):
    import torch

    from mie.config import ModelConfig
    from mie.model.transformer import Transformer
    from mie.models import snapshot
    from mie.weights import load_weights

    if args.device == "cuda" and not torch.cuda.is_available():
        print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)",
              file=sys.stderr)
        sys.exit(1)
    path = snapshot(args.model)
    cfg = ModelConfig.from_hf(path)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    model = Transformer(cfg, load_weights(path, cfg, dtype=dtype, device=args.device)).eval()
    return model, cfg, dtype


def _long_trace():
    """커밋된 ch10-long.jsonl을 쓰거나, 같은 인자로 새로 만든다."""
    from bench.workload import load_trace, make_trace

    if LONG_TRACE.is_file():
        return load_trace(LONG_TRACE.read_text(encoding="utf-8"))
    return make_trace(seed=0, n=64, long_prompt_ratio=0.1, long_prompt_len=2048)


def _metrics(results):
    """(긴 프롬프트 TTFT p50, p95, 다른 요청 p95 ITL, 다른 요청 ITL 표본 수)."""
    from mie.engine.paged_serve import percentile

    long_ttft = [r.ttft_s for r in results if r.long]
    other_itl = [x for r in results if not r.long for x in r.itl_s]
    if not long_ttft:
        raise ValueError("트레이스에 긴 프롬프트 요청이 없다")
    if not other_itl:
        raise ValueError("트레이스에 다른(짧은) 요청이 없다")
    return {
        "ttft_long_p50_s": percentile(long_ttft, 50),
        "ttft_long_p95_s": percentile(long_ttft, 95),
        "itl_p95_s": percentile(other_itl, 95),
    }


def _emit(table: dict, table_out: str | None) -> None:
    if table_out:
        from mie.report import write_table

        write_table(table_out, table["columns"], table["rows"], table.get("meta"))
    else:
        print(json.dumps(table, ensure_ascii=False, indent=2))


def _budgets(text: str) -> list[int]:
    try:
        values = [int(part) for part in text.split(",")]
    except ValueError:
        raise ValueError(f"--budgets는 쉼표로 끊은 정수 목록이어야 한다: {text!r}")
    if not values or any(v < 1 for v in values):
        raise ValueError(f"--budgets는 1 이상의 정수만 받는다: {text!r}")
    return values


def _itl_budget_sweep(args) -> int:
    with pinned_threads(args.threads):
        from mie.engine.paged_serve import serve_offline

        model, cfg, dtype = _load_model(args)
        trace = _long_trace()
        columns = [
            {"name": "token_budget"},
            {"name": "itl_p95_s", "unit": "s"},
        ]
        rows = []
        for budget in _budgets(args.budgets):
            results = serve_offline(model, cfg, trace, prefix_cache=False,
                                    chunked_prefill=True, token_budget=budget,
                                    dtype=dtype, device=args.device)
            rows.append([budget, _metrics(results)["itl_p95_s"]])
        meta = thread_metadata(args.threads)
    _emit({"columns": columns, "rows": rows, "meta": meta}, args.table_out)
    return 0


def _compare_rows(model, cfg, dtype, trace, args, *, config_column: str,
                  flag_column: str | None) -> list[list]:
    from mie.engine.paged_serve import serve_offline

    rows = []
    for chunked in (False, True):
        results = serve_offline(model, cfg, trace, prefix_cache=False,
                                chunked_prefill=chunked,
                                token_budget=args.token_budget if chunked else None,
                                dtype=dtype, device=args.device)
        m = _metrics(results)
        if flag_column:
            rows.append(["on" if chunked else "off", m["ttft_long_p50_s"],
                         m["ttft_long_p95_s"], m["itl_p95_s"]])
        else:
            rows.append([f"chunked-{'on' if chunked else 'off'}",
                         m["itl_p95_s"], m["ttft_long_p50_s"], m["ttft_long_p95_s"]])
    return rows


def _ttft_long_compare(args) -> int:
    with pinned_threads(args.threads):
        model, cfg, dtype = _load_model(args)
        trace = _long_trace()
        columns = [
            {"name": "chunked_prefill"},
            {"name": "ttft_long_p50_s", "unit": "s"},
            {"name": "ttft_long_p95_s", "unit": "s"},
            {"name": "itl_p95_other_s", "unit": "s"},
        ]
        rows = _compare_rows(model, cfg, dtype, trace, args,
                             config_column="chunked_prefill", flag_column="chunked_prefill")
        meta = thread_metadata(args.threads)
    _emit({"columns": columns, "rows": rows, "meta": meta}, args.table_out)
    return 0


def _compare(args) -> int:
    with pinned_threads(args.threads):
        model, cfg, dtype = _load_model(args)
        trace = _long_trace()
        columns = [
            {"name": "config"},
            {"name": "itl_p95_s", "unit": "s"},
            {"name": "ttft_long_p50_s", "unit": "s"},
            {"name": "ttft_long_p95_s", "unit": "s"},
        ]
        rows = _compare_rows(model, cfg, dtype, trace, args,
                             config_column="config", flag_column=None)
        meta = thread_metadata(args.threads)
    _emit({"columns": columns, "rows": rows, "meta": meta}, args.table_out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_ch10_chunked.py")
    parser.add_argument("--mode", required=True,
                        choices=["itl-budget-sweep", "ttft-long-compare", "compare"])
    parser.add_argument("--budgets", default=None,
                        help="itl-budget-sweep의 쉼표 목록(예: 128,256,512)")
    parser.add_argument("--token-budget", type=int, default=256,
                        help="조각 prefill의 단계당 토큰 예산(기본 256)")
    parser.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                        help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    parser.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    args = parser.parse_args(argv)

    if args.mode == "itl-budget-sweep":
        if not args.budgets:
            parser.error("--itl-budget-sweep에는 --budgets가 필요하다")
        if not args.table_out:
            parser.error("--itl-budget-sweep에는 --table-out이 필요하다")
        try:
            return _itl_budget_sweep(args)
        except ValueError as exc:
            parser.error(str(exc))
    if not args.table_out:
        parser.error(f"--{args.mode}에는 --table-out이 필요하다")
    if args.token_budget < 1:
        parser.error(f"--token-budget은 1 이상이어야 하다: {args.token_budget}")
    if args.mode == "ttft-long-compare":
        return _ttft_long_compare(args)
    return _compare(args)


if __name__ == "__main__":
    sys.exit(main())