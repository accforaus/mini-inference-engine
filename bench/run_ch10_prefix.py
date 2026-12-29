"""ch10 prefix cache 적중률·TTFT 실험 진입점.

레코드 ch10-hit-rate-model(계산), ch10-hit-rate-cpu(계산 스칼라),
ch10-ttft-vs-prefix-ratio-smollm2-135m-cpu(실측 표)의 진입점이다.

모드:
    hit-rate-model  공통 앞부분 비율별 기대 적중률 표(계산). 설계의 적중률 모델
                    floor(L_shared/k)·k / L_prompt를 mie.kv.prefix_cache의
                    expected_hit_rate로 낸다.
    hit-rate        커밋된 트레이스(ch10-prefix.jsonl)로 prefix cache를 켠 서빙을
                    돌려 첫 요청 빗나감을 포함한 계산 적중률을 stdout JSON으로 낸다.
    ttft-sweep      공통 앞부분 비율을 바꿔 가며 TTFT 분위수 표를 낸다.

사용:
    uv run python bench/run_ch10_prefix.py --mode hit-rate-model --table-out t.json
    uv run python bench/run_ch10_prefix.py --mode hit-rate
    uv run python bench/run_ch10_prefix.py --mode ttft-sweep --table-out t.json
"""

import argparse
import json
import sys
from pathlib import Path

from bench import trials
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata

ROOT = Path(__file__).resolve().parents[1]
PREFIX_TRACE = ROOT / "bench" / "traces" / "ch10-prefix.jsonl"

# hit-rate-model의 축. 설계 트레이스와 같은 프롬프트 128토큰, 블록 16.
MODEL_RATIOS = [0.0, 0.25, 0.5, 0.75, 0.8, 1.0]
MODEL_PROMPT_TOKENS = 128
MODEL_BLOCK_SIZE = 16

# ttft-sweep의 축. 레코드 명령에 인자가 없으므로 여기에서 고른다(설계: 변수는 비율).
SWEEP_RATIOS = [0.0, 0.25, 0.5, 0.8]
SWEEP_N = 32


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


def _prefix_trace():
    """커밋된 ch10-prefix.jsonl을 쓰거나, 같은 인자로 새로 만든다."""
    from bench.workload import load_trace, make_trace

    if PREFIX_TRACE.is_file():
        return load_trace(PREFIX_TRACE.read_text(encoding="utf-8"))
    return make_trace(seed=0, n=64, shared_prefix_ratio=0.8)


def _hit_rate_model() -> dict:
    from mie.kv.prefix_cache import expected_hit_rate

    columns = [
        {"name": "shared_prefix_ratio"},
        {"name": "expected_hit_rate", "unit": "ratio"},
    ]
    rows = []
    for ratio in MODEL_RATIOS:
        shared = int(ratio * MODEL_PROMPT_TOKENS)
        rows.append([ratio, expected_hit_rate(shared, MODEL_PROMPT_TOKENS, MODEL_BLOCK_SIZE)])
    return {"columns": columns, "rows": rows}


def _emit(table: dict, table_out: str | None) -> None:
    if table_out:
        from mie.report import write_table

        write_table(table_out, table["columns"], table["rows"], table.get("meta"))
    else:
        print(json.dumps(table, ensure_ascii=False, indent=2))


def _hit_rate_from_results(results, block_size=None) -> float:
    """첫 요청 빗나감을 포함해 `(n−1)/n · r`로 계산한다."""
    if block_size is None:
        from mie.engine.paged_serve import DEFAULT_BLOCK_SIZE
        block_size = DEFAULT_BLOCK_SIZE
    if not results:
        raise ValueError("적중률 계산에는 요청 결과가 필요하다")
    if len(results) == 1:
        return 0.0
    subsequent = results[1:]
    prompt_tokens = sum(result.prompt_len for result in subsequent)
    if prompt_tokens <= 0:
        raise ValueError("적중률 계산에는 이후 요청의 프롬프트 토큰이 필요하다")
    hit_tokens = sum(result.hit_blocks for result in subsequent) * block_size
    subsequent_rate = hit_tokens / prompt_tokens
    return (len(results) - 1) / len(results) * subsequent_rate


def _hit_rate(args) -> int:
    with pinned_threads(args.threads):
        from mie.engine.paged_serve import DEFAULT_BLOCK_SIZE, serve_offline

        model, cfg, dtype = _load_model(args)
        trace = _prefix_trace()
        results = serve_offline(model, cfg, trace, prefix_cache=True,
                                dtype=dtype, device=args.device)
        hit_rate = _hit_rate_from_results(results)
        hit_tokens = sum(r.hit_blocks for r in results) * DEFAULT_BLOCK_SIZE
        prompt_tokens = sum(r.prompt_len for r in results)
        meta = thread_metadata(args.threads)
    print(json.dumps({"hit_rate": hit_rate,
                      # stdout.value 계약(evidence.py 285-299): 주값은 hit_rate(unit ratio).
                      "value": hit_rate,
                      "hit_blocks": sum(r.hit_blocks for r in results),
                      "prompt_tokens": prompt_tokens,
                      "meta": meta}, ensure_ascii=False))
    return 0


def _ttft_sweep(args) -> int:
    trial_count = getattr(args, "trials", 1)
    if trial_count < 1:
        raise ValueError(f"--trials는 1 이상이어야 한다(받은 것: {trial_count})")

    with pinned_threads(args.threads):
        from bench.workload import make_trace
        from mie.engine.paged_serve import (
            DEFAULT_BLOCK_SIZE, percentile, serve_offline,
        )
        from mie.report import median_trial_tables

        model, cfg, dtype = _load_model(args)
        columns = [
            {"name": "shared_prefix_ratio"},
            {"name": "prefix_cache"},
            {"name": "ttft_p50_s", "unit": "s"},
            {"name": "ttft_p95_s", "unit": "s"},
            {"name": "prefill_p50_s", "unit": "s"},
            {"name": "prefill_p95_s", "unit": "s"},
            {"name": "hit_token_ratio", "unit": "ratio"},
        ]
        conditions = [
            (ratio, enabled)
            for ratio in SWEEP_RATIOS
            for enabled in (False, True)
        ]

        # 모델과 캐시를 준비하는 실행은 측정 표에 넣지 않는다.
        warmup_trace = make_trace(
            seed=0, n=1, shared_prefix_ratio=conditions[0][0],
        )
        serve_offline(
            model, cfg, warmup_trace, prefix_cache=False, round_robin=True,
            max_batch=1, dtype=dtype, device=args.device,
        )

        trial_tables = []
        for trial_index in range(trial_count):
            # 비율마다 한 트레이스를 만들고 끔/켬 조건에 같은 객체를 쓴다.
            traces = {
                ratio: make_trace(seed=0, n=SWEEP_N, shared_prefix_ratio=ratio)
                for ratio in SWEEP_RATIOS
            }
            rows_by_condition = {}
            order = conditions if trial_index % 2 == 0 else list(reversed(conditions))
            for ratio, enabled in order:
                results = serve_offline(
                    model, cfg, traces[ratio], prefix_cache=enabled,
                    round_robin=True, max_batch=1, dtype=dtype, device=args.device,
                )
                ttfts = [r.ttft_s for r in results]
                prefills = [r.prefill_s for r in results]
                if any(value is None for value in prefills):
                    raise ValueError("재생 결과에 prefill_s가 없다")
                hit_tokens = sum(r.hit_blocks for r in results) * DEFAULT_BLOCK_SIZE
                prompt_tokens = sum(r.prompt_len for r in results)
                rows_by_condition[(ratio, enabled)] = [
                    ratio,
                    json.dumps(enabled),
                    percentile(ttfts, 50),
                    percentile(ttfts, 95),
                    percentile(prefills, 50),
                    percentile(prefills, 95),
                    hit_tokens / prompt_tokens if prompt_tokens else 0.0,
                ]
            trial_tables.append({
                "columns": columns,
                "rows": [rows_by_condition[condition] for condition in conditions],
            })

        meta = thread_metadata(args.threads)
        for table in trial_tables:
            table["meta"] = dict(meta)
        table = (
            trial_tables[0] if trial_count == 1
            else median_trial_tables(trial_tables)
        )
    _emit(table, args.table_out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_ch10_prefix.py")
    parser.add_argument("--mode", required=True,
                        choices=["hit-rate-model", "hit-rate", "ttft-sweep"])
    parser.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                        help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    parser.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    trials.add_argument(parser)
    args = parser.parse_args(argv)
    if args.mode == "ttft-sweep":
        if not args.table_out:
            parser.error("--ttft-sweep에는 --table-out이 필요하다")
        # 조건 순서를 회차마다 바꾸고 표도 한 번에 집계해야 한다.
        return _ttft_sweep(args)
    if args.trials != 1:
        return trials.run_command(main, argv, args, parser)

    if args.mode == "hit-rate-model":
        _emit(_hit_rate_model(), args.table_out)
        return 0
    if args.mode == "hit-rate":
        return _hit_rate(args)
    raise AssertionError(f"도달할 수 없는 모드: {args.mode}")


if __name__ == "__main__":
    sys.exit(main())