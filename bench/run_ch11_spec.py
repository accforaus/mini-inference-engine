"""ch11 투기적 디코딩 측정 진입점(티켓 F146).

대상 모델 단독 기준선과 투기적 디코딩을 γ·온도별로 돌리고 수용률,
검증당 토큰 수, tokens/s, 속도 향상(tokens/s 비)을 낸다.
CPU 스레드 수는 torch.set_num_threads(4)로 고정한다(지연 레코드 실측과
같은 조건, mie.generate.CPU_THREADS).

표 레코드(S14)의 열: gamma, temperature, acceptance, tokens_per_verify,
tokens_per_s, speedup. --table-out이면 $EVIDENCE_TABLE_DIR/<이름>에도 쓴다.
--json이면 행마다 JSON 한 줄을 낸다. --json과 --main <열>을 함께 주면
마지막 줄에 첫 행의 그 열 값을 {"value": ...}로 낸다(증거 계약 주값).

--expected 모드는 계산 레코드 진입점이다: 측정 수용률 α와 γ를 넣으면
검증당 기대 토큰 수 (1-α^(γ+1))/(1-α)를 JSON 한 줄로 낸다.
"""

import argparse
import json
import sys
import time

from bench import trials

COLUMNS = ["gamma", "temperature", "acceptance", "tokens_per_verify",
           "tokens_per_s", "speedup"]


def _parse_int_list(text: str, name: str) -> list[int]:
    try:
        values = [int(part) for part in text.split(",")]
    except ValueError:
        raise ValueError(f"{name}은 쉼표로 끊은 정수 목록이어야 하다: {text!r}")
    if not values:
        raise ValueError(f"{name}이 비어 있다")
    return values


def _parse_float_list(text: str, name: str) -> list[float]:
    try:
        values = [float(part) for part in text.split(",")]
    except ValueError:
        raise ValueError(f"{name}은 쉼표로 끊은 실수 목록이어야 하다: {text!r}")
    if not values:
        raise ValueError(f"{name}이 비어 있다")
    return values


def _load_pair(target_name: str, draft_name: str, dtype_name: str, device: str,
               prompt_text: str):
    """대상·초안 모델과 토크나이저를 ours 엔진으로 읽는다.

    토크나이저가 같은지 어휘 크기(vocab_size)와 프롬프트 인코딩으로 확인한다.
    """
    import torch

    from mie.cli import _load_engine_and_tokenizer

    torch.set_num_threads(4)  # CPU_THREADS. 측정 조건을 고정한다.
    model, cfg, tokenizer = _load_engine_and_tokenizer(target_name, dtype_name, device)
    draft_model, draft_cfg, draft_tokenizer = _load_engine_and_tokenizer(
        draft_name, dtype_name, device)
    if draft_cfg.vocab_size != cfg.vocab_size:
        raise ValueError(
            f"토크나이저가 다르다: {target_name} vocab {cfg.vocab_size}, "
            f"{draft_name} vocab {draft_cfg.vocab_size}")
    if draft_tokenizer.encode(prompt_text) != tokenizer.encode(prompt_text):
        raise ValueError(f"프롬프트 인코딩이 다르다: {target_name} vs {draft_name}")
    return model, cfg, tokenizer, draft_model, draft_tokenizer


def _baseline_run(model, tokenizer, prompt_ids, temperature, *, max_new_tokens, seed,
                  dtype_name, device):
    """대상 모델 단독 decode 기준선. 캐시 판 prealloc으로 돌린다."""
    import torch

    from mie.generate import generate
    from mie.kv.contiguous import ContiguousKVCache
    from mie.sampling import SamplingConfig

    torch_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    cache = ContiguousKVCache(model.cfg, batch=1, dtype=torch_dtype, impl="prealloc",
                              max_seq=len(prompt_ids) + max_new_tokens, device=device)
    start = time.perf_counter_ns()
    with torch.no_grad():
        result = generate(
            model.forward, prompt_ids, max_new_tokens=max_new_tokens,
            sampling=SamplingConfig(temperature=temperature, seed=seed),
            eos_id=tokenizer.eos_id, mode="prealloc", cache=cache, device=device,
        )
    wall_ns = time.perf_counter_ns() - start
    return len(result.new_ids), wall_ns


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_ch11_spec.py", allow_abbrev=False)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M",
                        help="대상 모델(models.toml 키 또는 repo)")
    parser.add_argument("--draft-model", default="HuggingFaceTB/SmolLM2-135M",
                        help="초안 모델(models.toml 키 또는 repo)")
    parser.add_argument("--gammas", default="1,2,4,8", help="쉼표로 끊은 추측 길이 목록")
    parser.add_argument("--temps", default="0,1", help="쉼표로 끊은 온도 목록")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--table-out", default=None,
                        help="표를 $EVIDENCE_TABLE_DIR/<이름>에 쓴다")
    parser.add_argument("--json", action="store_true", help="행마다 JSON 한 줄을 낸다")
    parser.add_argument("--main", default=None,
                        help="--json과 함께 쓰면 stdout 마지막 줄에 첫 행의 이 열 값을 "
                             "{'value': ...}로 낸다(증거 계약 주값, 열은 COLUMNS 중 하나)")
    parser.add_argument("--expected", action="store_true",
                        help="계산 모드: --alpha·--gamma로 검증당 기대 토큰 수를 낸다")
    parser.add_argument("--alpha", type=float, default=None, help="--expected에서 쓰는 측정 수용률")
    parser.add_argument("--gamma", type=int, default=None, help="--expected에서 쓰는 추측 길이")
    trials.add_argument(parser)
    args = parser.parse_args(argv)
    if args.trials != 1:
        return trials.run_command(main, argv, args, parser)

    if args.main is not None:
        if not args.json:
            parser.error("--main은 --json과 함께만 쓸 수 있다")
        if args.main not in COLUMNS:
            parser.error(f"--main은 {COLUMNS} 중 하나여야 하다: {args.main}")

    if args.expected:
        if args.main is not None:
            parser.error("--main은 --expected 모드에서 쓸 수 없다")
        from sim.spec_decode import expected_tokens_per_step

        if args.alpha is None or args.gamma is None:
            parser.error("--expected에는 --alpha와 --gamma가 필요하다")
        try:
            value = expected_tokens_per_step(args.alpha, args.gamma)
        except ValueError as e:
            parser.error(str(e))
        print(json.dumps({"value": value, "unit": "token",
                          "params": {"alpha": args.alpha, "gamma": args.gamma}}))
        return 0
    if args.alpha is not None or args.gamma is not None:
        parser.error("--alpha·--gamma는 --expected와 함께만 쓸 수 있다")
    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다(CPU로 바꾸지 않는다)",
                  file=sys.stderr)
            return 1

    try:
        gammas = _parse_int_list(args.gammas, "--gammas")
        temps = _parse_float_list(args.temps, "--temps")
    except ValueError as e:
        parser.error(str(e))
    for gamma in gammas:
        if gamma < 1:
            parser.error(f"--gammas는 1 이상이어야 하다: {gamma}")
    for temperature in temps:
        if temperature < 0:
            parser.error(f"--temps는 0 이상이어야 하다: {temperature}")

    from mie.prompts import FIXED_PROMPT
    from mie.spec.spec_engine import spec_generate

    model, cfg, tokenizer, draft_model, _draft_tokenizer = _load_pair(
        args.model, args.draft_model, args.dtype, args.device, FIXED_PROMPT)
    prompt_ids = tokenizer.encode(FIXED_PROMPT)

    import torch

    from mie.kv.contiguous import ContiguousKVCache

    torch_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    rows = []
    baseline_cache: dict[float, tuple[int, int]] = {}
    for temperature in temps:
        if temperature not in baseline_cache:
            baseline_cache[temperature] = _baseline_run(
                model, tokenizer, prompt_ids, temperature,
                max_new_tokens=args.max_new_tokens, seed=args.seed,
                dtype_name=args.dtype, device=args.device)
        base_tokens, base_ns = baseline_cache[temperature]
        base_tps = base_tokens / (base_ns / 1e9)
        for gamma in gammas:
            max_seq = len(prompt_ids) + args.max_new_tokens + gamma + 2
            target_cache = ContiguousKVCache(cfg, batch=1, dtype=torch_dtype,
                                             impl="prealloc", max_seq=max_seq,
                                             device=args.device)
            draft_cache = ContiguousKVCache(draft_model.cfg, batch=1, dtype=torch_dtype,
                                            impl="prealloc", max_seq=max_seq,
                                            device=args.device)
            result = spec_generate(
                model, target_cache, draft_model, draft_cache, prompt_ids,
                gamma=gamma, temperature=temperature, seed=args.seed,
                max_new_tokens=args.max_new_tokens, eos_id=tokenizer.eos_id,
                device=args.device,
            )
            spec_tps = result.tokens_per_s
            rows.append([gamma, temperature, result.acceptance,
                         result.tokens_per_verify, spec_tps, spec_tps / base_tps])

    table = {"columns": [{"name": name} for name in COLUMNS], "rows": rows}
    if args.table_out:
        from mie.report import write_table

        write_table(args.table_out, table["columns"], table["rows"])
    if args.json:
        for row in rows:
            print(json.dumps(dict(zip(COLUMNS, row)), ensure_ascii=False))
        if args.main is not None:
            # stdout.value 계약(evidence.py 285-299): 주값은 첫 행의 지정 열 값.
            # 행 순서는 명령 인자 순서(outer temperature, inner gamma)이며
            # 첫 행은 gamma=gammas[0], temperature=temps[0]이다(S14 행 순서).
            first = dict(zip(COLUMNS, rows[0]))
            print(json.dumps({"value": first[args.main]}, ensure_ascii=False))
    else:
        print("  ".join(COLUMNS))
        for row in rows:
            print("  ".join(f"{value:.6g}" if isinstance(value, float) else str(value)
                            for value in row))
    return 0


if __name__ == "__main__":
    sys.exit(main())