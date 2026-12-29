"""ch11 speculative-decoding measurements and tabular records.

The baseline and speculative paths are measured as pairs. Temperature-1 trials
use the trial number as their seed; temperature-0 trials repeat ``--seed``.
"""

import argparse
import json
import statistics
import sys
import time

from bench import trials


PROMPTS = (
    "KV caching speeds up autoregressive decoding because",
    "Explain speculative decoding in one sentence.",
    "Write a short greeting for a research team.",
    "Summarize the purpose of a KV cache.",
    "Give three reasons to measure throughput.",
    "Describe a simple batching scheduler.",
    "Write a haiku about inference.",
    "Explain temperature zero sampling.",
)

BASE_COLUMNS = [
    "gamma", "temperature",
    "acceptance", "acceptance_min", "acceptance_max",
    "tokens_per_verify", "tokens_per_verify_min", "tokens_per_verify_max",
    "tokens_per_s", "speedup", "speedup_min", "speedup_max", "decode_speedup",
    "decode_speedup_min", "decode_speedup_max",
    "expected_iid", "first_diff", "complete_tokens_per_verify", "p_hat",
    "complete_p_hat", "complete_rounds", "complete_tokens",
    "truncated_rounds", "eos_rounds",
]
_POSITION_KINDS = (
    "reviewed", "accepted", "complete_reviewed", "complete_accepted",
)


def _columns_for_gamma(max_gamma: int) -> list[str]:
    position_columns = [
        f"{kind}_pos_{position}"
        for position in range(1, max_gamma + 1)
        for kind in _POSITION_KINDS
    ]
    return [*BASE_COLUMNS, *position_columns, "base_tokens", "spec_tokens"]


COLUMNS = _columns_for_gamma(8)


def _first_diff(base_ids, spec_ids):
    """Return the zero-based first differing generated-token index, or None."""
    if base_ids is None or spec_ids is None:
        return None
    for index, (base_token, spec_token) in enumerate(zip(base_ids, spec_ids)):
        if base_token != spec_token:
            return index
    if len(base_ids) != len(spec_ids):
        return min(len(base_ids), len(spec_ids))
    return None


def _spec_metrics(result, gamma: int) -> dict:
    """Expose measured and prediction values without changing legacy metrics."""
    from sim.spec_decode import expected_tokens_per_step

    reviewed = list(getattr(result, "reviewed_by_position", []))
    accepted = list(getattr(result, "accepted_by_position", []))
    complete_reviewed = list(getattr(result, "complete_reviewed_by_position", []))
    complete_accepted = list(getattr(result, "complete_accepted_by_position", []))
    has_complete_counts = bool(complete_reviewed or complete_accepted)
    rounds = getattr(result, "rounds", 0)
    has_complete_rounds = hasattr(result, "complete_rounds")
    complete_rounds = getattr(result, "complete_rounds", rounds)

    p_hat = getattr(result, "p_hat", None)
    if p_hat is None:
        reviewed_total = sum(reviewed)
        p_hat = (sum(accepted) / reviewed_total) if reviewed_total else None
    complete_p_hat = getattr(result, "complete_p_hat", None)
    if complete_p_hat is None and not has_complete_counts and not has_complete_rounds:
        complete_p_hat = p_hat

    expected_iid = (
        expected_tokens_per_step(complete_p_hat, gamma)
        if complete_p_hat is not None else None
    )
    new_ids = getattr(result, "new_ids", [])
    complete_tokens_per_verify = getattr(result, "complete_tokens_per_verify", None)
    if (
        complete_tokens_per_verify is None
        and not has_complete_counts
        and not has_complete_rounds
    ):
        complete_tokens_per_verify = getattr(result, "tokens_per_verify", None)
    acceptance = getattr(result, "acceptance", None)
    tokens_per_verify = getattr(result, "tokens_per_verify", None)

    return {
        "acceptance": acceptance,
        "acceptance_min": acceptance,
        "acceptance_max": acceptance,
        "tokens_per_verify": tokens_per_verify,
        "tokens_per_verify_min": tokens_per_verify,
        "tokens_per_verify_max": tokens_per_verify,
        "reviewed_by_position": reviewed,
        "accepted_by_position": accepted,
        "complete_reviewed_by_position": complete_reviewed,
        "complete_accepted_by_position": complete_accepted,
        "complete_rounds": complete_rounds,
        "complete_tokens": getattr(result, "complete_tokens", len(new_ids)),
        "truncated_rounds": getattr(result, "truncated_rounds", 0),
        "eos_rounds": getattr(result, "eos_rounds", 0),
        "p_hat": p_hat,
        "complete_p_hat": complete_p_hat,
        "expected_iid": expected_iid,
        "complete_tokens_per_verify": complete_tokens_per_verify,
    }


def _alternating_measure(
    baseline, speculative, *, warmup: int, repeat: int, start_round: int = 0,
) -> dict:
    """Warm up both paths and alternate their order in every measured round."""
    for _ in range(warmup):
        baseline()
        speculative()
    samples = {"base": [], "spec": []}
    for round_index in range(start_round, start_round + repeat):
        if round_index % 2 == 0:
            samples["spec"].append(speculative())
            samples["base"].append(baseline())
        else:
            samples["base"].append(baseline())
            samples["spec"].append(speculative())
    return samples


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
    """Load both models and check that their tokenizers agree."""
    import torch

    from mie.cli import _load_engine_and_tokenizer

    torch.set_num_threads(4)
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
                  dtype_name, device, detailed=False):
    """Run target-only decoding with a fresh prealloc cache."""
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
            eos_id=None, mode="prealloc", cache=cache, device=device,
        )
    wall_ns = time.perf_counter_ns() - start
    if not detailed:
        return len(result.new_ids), wall_ns
    prefill_ns = getattr(result, "prefill_ns", 0)
    return {
        "tokens": len(result.new_ids),
        "decode_tokens": len(result.step_ns),
        "new_ids": list(result.new_ids),
        "wall_ns": wall_ns,
        "prefill_ns": prefill_ns,
        "decode_ns": wall_ns - prefill_ns,
    }


def _spec_run(model, cfg, draft_model, tokenizer, prompt_ids, *, gamma, temperature,
              max_new_tokens, seed, dtype_name, device):
    """Run one speculative-decoding measurement with fresh caches."""
    import torch

    from mie.kv.contiguous import ContiguousKVCache
    from mie.spec.spec_engine import spec_generate

    torch_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    max_seq = len(prompt_ids) + max_new_tokens + gamma + 2
    target_cache = ContiguousKVCache(cfg, batch=1, dtype=torch_dtype,
                                     impl="prealloc", max_seq=max_seq,
                                     device=device)
    draft_cache = ContiguousKVCache(draft_model.cfg, batch=1, dtype=torch_dtype,
                                    impl="prealloc", max_seq=max_seq,
                                    device=device)
    result = spec_generate(
        model, target_cache, draft_model, draft_cache, prompt_ids,
        gamma=gamma, temperature=temperature, seed=seed,
        max_new_tokens=max_new_tokens, eos_id=None,
        device=device,
    )
    if not hasattr(result, "new_ids") or not hasattr(result, "wall_ns"):
        return {"legacy": result}
    return {"result": result}


def _normalize_baseline(value) -> dict:
    if isinstance(value, dict):
        result = dict(value)
        result.setdefault("prefill_ns", 0)
        result.setdefault("decode_ns", result["wall_ns"] - result["prefill_ns"])
        return result
    tokens, wall_ns = value
    return {
        "tokens": tokens, "wall_ns": wall_ns,
        "prefill_ns": 0, "decode_ns": wall_ns,
    }


def _ratio(numerator, denominator):
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def _aggregate_baseline(samples: list[dict]) -> dict:
    tokens = sum(sample["tokens"] for sample in samples)
    decode_tokens = sum(
        sample.get("decode_tokens", sample["tokens"]) for sample in samples
    )
    wall_ns = sum(sample["wall_ns"] for sample in samples)
    decode_ns = sum(sample["decode_ns"] for sample in samples)
    return {
        "tokens": tokens,
        "wall_ns": wall_ns,
        "decode_ns": decode_ns,
        "tokens_per_s": tokens / (wall_ns / 1e9) if wall_ns > 0 else None,
        "decode_tokens_per_s": (
            decode_tokens / (decode_ns / 1e9)
            if decode_tokens > 0 and decode_ns > 0 else None
        ),
    }


def _sum_positions(results, name: str, gamma: int) -> list[int]:
    totals = [0] * gamma
    for result in results:
        counts = getattr(result, name, [])
        for position in range(min(gamma, len(counts))):
            totals[position] += counts[position]
    return totals


def _aggregate_spec_results(results, gamma: int) -> dict:
    """Aggregate counts across results while keeping truncated rounds out of predictions."""
    from sim.spec_decode import expected_tokens_per_step

    proposed = sum(result.proposed for result in results)
    accepted = sum(result.accepted for result in results)
    rounds = sum(result.rounds for result in results)
    tokens = sum(len(result.new_ids) for result in results)
    decode_tokens = sum(max(len(result.new_ids) - 1, 0) for result in results)
    wall_ns = sum(result.wall_ns for result in results)
    decode_ns = sum(result.decode_ns for result in results)
    reviewed = _sum_positions(results, "reviewed_by_position", gamma)
    accepted_by_position = _sum_positions(results, "accepted_by_position", gamma)
    complete_reviewed = _sum_positions(results, "complete_reviewed_by_position", gamma)
    complete_accepted = _sum_positions(results, "complete_accepted_by_position", gamma)
    complete_rounds = sum(result.complete_rounds for result in results)
    complete_tokens = sum(result.complete_tokens for result in results)
    truncated_rounds = sum(result.truncated_rounds for result in results)
    eos_rounds = sum(result.eos_rounds for result in results)
    reviewed_total = sum(reviewed)
    complete_reviewed_total = sum(complete_reviewed)
    p_hat = accepted / reviewed_total if reviewed_total else None
    complete_p_hat = (
        sum(complete_accepted) / complete_reviewed_total
        if complete_reviewed_total else None
    )
    complete_tokens_per_verify = (
        complete_tokens / complete_rounds if complete_rounds else None
    )
    expected_iid = (
        expected_tokens_per_step(complete_p_hat, gamma)
        if complete_p_hat is not None else None
    )
    return {
        "acceptance": accepted / proposed if proposed else 0.0,
        "tokens_per_verify": decode_tokens / rounds if rounds else 0.0,
        "tokens_per_s": tokens / (wall_ns / 1e9) if wall_ns > 0 else None,
        "decode_tokens_per_s": (
            decode_tokens / (decode_ns / 1e9)
            if decode_tokens > 0 and decode_ns > 0 else None
        ),
        "expected_iid": expected_iid,
        "complete_tokens_per_verify": complete_tokens_per_verify,
        "p_hat": p_hat,
        "complete_p_hat": complete_p_hat,
        "complete_rounds": complete_rounds,
        "complete_tokens": complete_tokens,
        "truncated_rounds": truncated_rounds,
        "eos_rounds": eos_rounds,
        "reviewed": reviewed,
        "accepted": accepted_by_position,
        "complete_reviewed": complete_reviewed,
        "complete_accepted": complete_accepted,
        "wall_ns": wall_ns,
        "decode_ns": decode_ns,
        "token_count": tokens,
        "round_count": rounds,
        "proposed_count": proposed,
        "accepted_count": accepted,
    }


def _row_for_columns(gamma: int, temperature: float, metrics: dict,
                     columns: list[str], max_gamma: int) -> list:
    values = dict(metrics)
    values.update({"gamma": gamma, "temperature": temperature})
    for position in range(1, max_gamma + 1):
        for kind in _POSITION_KINDS:
            counts = metrics.get(kind)
            values[f"{kind}_pos_{position}"] = (
                counts[position - 1]
                if position <= gamma and counts is not None and position <= len(counts)
                else None
            )
    return [values.get(name) for name in columns]


def _paired_speedup(base_sample: dict, spec_result) -> float | None:
    base_wall = base_sample.get("wall_ns", 0)
    spec_wall = getattr(spec_result, "wall_ns", 0)
    base_tokens = base_sample.get("tokens", 0)
    spec_tokens = len(spec_result.new_ids)
    if base_wall <= 0 or spec_wall <= 0 or base_tokens <= 0:
        return None
    base_tps = base_tokens / (base_wall / 1e9)
    spec_tps = spec_tokens / (spec_wall / 1e9)
    return _ratio(spec_tps, base_tps)


def _paired_decode_speedup(base_sample: dict, spec_result) -> float | None:
    """Return one prompt+trial pair's decode-rate ratio, excluding prefill tokens."""
    base_decode_tokens = base_sample.get("decode_tokens", base_sample.get("tokens", 0))
    spec_decode_tokens = max(len(spec_result.new_ids) - 1, 0)
    base_decode_ns = base_sample.get("decode_ns", 0)
    spec_decode_ns = getattr(spec_result, "decode_ns", 0)
    if (
        base_decode_tokens <= 0 or spec_decode_tokens <= 0
        or base_decode_ns <= 0 or spec_decode_ns <= 0
    ):
        return None
    base_rate = base_decode_tokens / (base_decode_ns / 1e9)
    spec_rate = spec_decode_tokens / (spec_decode_ns / 1e9)
    return _ratio(spec_rate, base_rate)


def _legacy_metrics(legacy, base: dict) -> dict:
    acceptance = getattr(legacy, "acceptance", None)
    tokens_per_verify = getattr(legacy, "tokens_per_verify", None)
    spec_tps = getattr(legacy, "tokens_per_s", None)
    speedup = _ratio(spec_tps, base["tokens_per_s"])
    return {
        "acceptance": acceptance,
        "acceptance_min": acceptance,
        "acceptance_max": acceptance,
        "tokens_per_verify": tokens_per_verify,
        "tokens_per_verify_min": tokens_per_verify,
        "tokens_per_verify_max": tokens_per_verify,
        "tokens_per_s": spec_tps,
        "speedup": speedup,
        "speedup_min": speedup,
        "speedup_max": speedup,
        "decode_speedup": None,
        "decode_speedup_min": None,
        "decode_speedup_max": None,
        "eos_rounds": getattr(legacy, "eos_rounds", 0),
        "first_diff": None,
    }


def _range(values: list):
    numeric = [value for value in values if value is not None]
    if not numeric:
        return None, None
    return min(numeric), max(numeric)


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
                             "{'value': ...}로 낸다(증거 계약 주값)")
    parser.add_argument("--expected", action="store_true",
                        help="계산 모드: --p-hat·--gamma로 검증당 기대 토큰 수를 낸다")
    parser.add_argument("--p-hat", type=float, default=None,
                        help="--expected에서 쓰는 전체 심사 대비 수용률")
    parser.add_argument("--alpha", type=float, default=None,
                        help="--p-hat의 이전 별칭")
    parser.add_argument("--gamma", type=int, default=None, help="--expected에서 쓰는 추측 길이")
    trials.add_argument(parser)
    args = parser.parse_args(argv)
    if args.trials < 1:
        parser.error(f"--trials는 1 이상이어야 한다(받은 것: {args.trials})")
    if args.expected and args.trials != 1:
        return trials.run_command(main, argv, args, parser)
    if args.trials > 1 and args.table_out is None and not args.json:
        parser.error("--trials가 2 이상이면 --table-out 또는 --json을 지정해야 합니다")

    if args.main is not None and not args.json:
        parser.error("--main은 --json과 함께만 쓸 수 있다")
    if args.expected and args.main is not None:
        parser.error("--main은 --expected 모드에서 쓸 수 없다")

    if args.expected:
        from sim.spec_decode import expected_tokens_per_step

        if args.p_hat is not None and args.alpha is not None and args.p_hat != args.alpha:
            parser.error("--p-hat과 --alpha를 함께 주면 값이 같아야 한다")
        p_hat = args.p_hat if args.p_hat is not None else args.alpha
        if p_hat is None or args.gamma is None:
            parser.error("--expected에는 --p-hat(--alpha 별칭)와 --gamma가 필요하다")
        try:
            value = expected_tokens_per_step(p_hat, args.gamma)
        except ValueError as e:
            parser.error(str(e))
        print(json.dumps({"value": value, "unit": "token",
                          "params": {"p_hat": p_hat, "gamma": args.gamma}}))
        return 0
    if args.alpha is not None or args.p_hat is not None or args.gamma is not None:
        parser.error("--alpha·--p-hat·--gamma는 --expected와 함께만 쓸 수 있다")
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
            parser.error(f"--temps는 0 이상이어야 한다: {temperature}")
    columns = _columns_for_gamma(max(gammas))
    if args.main is not None and args.main not in columns:
        parser.error(f"--main은 {columns} 중 하나여야 한다")

    if not PROMPTS:
        parser.error("측정 프롬프트가 비어 있다")
    model, cfg, tokenizer, draft_model, draft_tokenizer = _load_pair(
        args.model, args.draft_model, args.dtype, args.device, PROMPTS[0])
    prompt_ids = []
    for prompt in PROMPTS:
        ids = tokenizer.encode(prompt)
        if draft_tokenizer.encode(prompt) != ids:
            raise ValueError(f"프롬프트 인코딩이 다르다: {args.model} vs {args.draft_model}")
        prompt_ids.append(ids)

    rows = []
    max_gamma = max(gammas)
    for temperature in temps:
        for gamma in gammas:
            pairs = []
            legacy_results = []
            for prompt_index, ids in enumerate(prompt_ids):
                for trial_index in range(args.trials):
                    seed = args.seed if temperature == 0 else trial_index

                    def baseline(ids=ids, seed=seed, temperature=temperature):
                        return _normalize_baseline(_baseline_run(
                            model, tokenizer, ids, temperature,
                            max_new_tokens=args.max_new_tokens, seed=seed,
                            dtype_name=args.dtype, device=args.device, detailed=True,
                        ))

                    def speculative(ids=ids, seed=seed, gamma=gamma, temperature=temperature):
                        return _spec_run(
                            model, cfg, draft_model, tokenizer, ids,
                            gamma=gamma, temperature=temperature,
                            max_new_tokens=args.max_new_tokens, seed=seed,
                            dtype_name=args.dtype, device=args.device,
                        )

                    samples = _alternating_measure(
                        baseline, speculative,
                        warmup=1 if prompt_index == 0 and trial_index == 0 else 0,
                        repeat=1, start_round=prompt_index + trial_index,
                    )
                    base_sample = _normalize_baseline(samples["base"][0])
                    spec_sample = samples["spec"][0]
                    pair = {
                        "prompt": prompt_index,
                        "trial": trial_index,
                        "base": base_sample,
                    }
                    if "legacy" in spec_sample:
                        legacy_results.append(spec_sample["legacy"])
                    else:
                        spec_result = spec_sample["result"]
                        spec_token_count = len(spec_result.new_ids)
                        if (
                            base_sample["tokens"] != args.max_new_tokens
                            or spec_token_count != args.max_new_tokens
                        ):
                            raise ValueError(
                                f"프롬프트 {prompt_index} 생성 토큰 수가 고정 길이와 다르다: "
                                f"max_new_tokens={args.max_new_tokens}, "
                                f"base={base_sample['tokens']}, spec={spec_token_count}"
                            )
                        pair["result"] = spec_result
                    pairs.append(pair)

            if legacy_results and any("result" in pair for pair in pairs):
                raise ValueError("레거시와 새 측정 결과가 한 표에 섞여 있다")
            if legacy_results and args.trials > 1:
                raise ValueError(
                    "레거시 결과는 회차별 개수와 토큰열이 없어 다중 회차 집계를 할 수 없다"
                )
            base_samples = [pair["base"] for pair in pairs]
            base = _aggregate_baseline(base_samples)
            if legacy_results:
                metrics = _legacy_metrics(legacy_results[0], base)
                metrics["base_tokens"] = base["tokens"]
                metrics["spec_tokens"] = None
            else:
                results = [pair["result"] for pair in pairs]
                metrics = _aggregate_spec_results(results, gamma)
                trial_metrics = []
                for trial_index in range(args.trials):
                    trial_results = [
                        pair["result"] for pair in pairs if pair["trial"] == trial_index
                    ]
                    if trial_results:
                        trial_metrics.append(_aggregate_spec_results(trial_results, gamma))
                for name in ("acceptance", "tokens_per_verify"):
                    minimum, maximum = _range([item[name] for item in trial_metrics])
                    metrics[f"{name}_min"] = minimum
                    metrics[f"{name}_max"] = maximum
                paired_ratios = [
                    _paired_speedup(pair["base"], pair["result"]) for pair in pairs
                ]
                numeric_ratios = [value for value in paired_ratios if value is not None]
                metrics["speedup"] = (
                    statistics.median(numeric_ratios) if numeric_ratios else None
                )
                metrics["speedup_min"], metrics["speedup_max"] = _range(paired_ratios)
                decode_paired_ratios = [
                    _paired_decode_speedup(pair["base"], pair["result"])
                    for pair in pairs
                ]
                numeric_decode_ratios = [
                    value for value in decode_paired_ratios if value is not None
                ]
                metrics["decode_speedup"] = (
                    statistics.median(numeric_decode_ratios)
                    if numeric_decode_ratios else None
                )
                metrics["decode_speedup_min"], metrics["decode_speedup_max"] = _range(
                    decode_paired_ratios
                )
                first_diff = None
                if temperature == 0:
                    for pair in pairs:
                        difference = _first_diff(
                            pair["base"].get("new_ids"), pair["result"].new_ids,
                        )
                        if difference is not None:
                            first_diff = difference
                            break
                metrics["first_diff"] = first_diff
                metrics["base_tokens"] = base["tokens"]
                metrics["spec_tokens"] = sum(len(result.new_ids) for result in results)
            rows.append(_row_for_columns(
                gamma, temperature, metrics, columns, max_gamma,
            ))

    table = {"columns": [{"name": name} for name in columns], "rows": rows}
    if args.table_out:
        from mie.report import write_table

        write_table(args.table_out, table["columns"], table["rows"], {
            "prompt_count": len(prompt_ids),
            "warmup": 1,
            "trials": args.trials,
            "seed": args.seed,
            "measurement_order": "alternating_by_prompt_trial",
        })
    if args.json:
        for row in rows:
            print(json.dumps(dict(zip(columns, row)), ensure_ascii=False))
        if args.main is not None:
            first = dict(zip(columns, rows[0]))
            print(json.dumps({"value": first[args.main]}, ensure_ascii=False))
    else:
        print("  ".join(columns))
        for row in rows:
            print("  ".join(f"{value:.6g}" if isinstance(value, float) else str(value)
                            for value in row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
