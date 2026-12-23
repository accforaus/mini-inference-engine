"""ch05 prefill·decode 단계의 프롬프트 길이와 배치 스윕.

측정은 모델 가중치를 한 번만 읽고, 각 반복마다 새 KV 캐시를 만든다. 내부 시각은
ns를 유지하고 표에는 TTFT·TPOT·ITL·E2E를 ms, 처리량을 tokens/s로 낸다.
프롬프트는 고정 문장의 토큰 id를 반복·잘라 정확히 요청한 길이로 만든다.
"""

import argparse
import json
import time

import torch

from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from bench.metrics import (
    batch_throughput,
    e2e_from_timestamps,
    itl,
    tpot,
    ttft,
)
from mie.generate import decode_step, prefill
from mie.kv.contiguous import ContiguousKVCache
from mie.prompts import FIXED_PROMPT

__all__ = [
    "batch_sweep",
    "parse_positive_int_list",
    "prompt_ids_for_length",
    "prompt_sweep",
    "run_phases",
    "summarize_phase_samples",
]

METRIC_KEYS = ("ttft_ms", "tpot_ms", "itl_ms", "e2e_ms", "tokens_per_second")


def _positive_int(name: str, value) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name}는 1 이상의 정수여야 하다: {value!r}")
    return value


def _nonnegative_int(name: str, value) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name}는 0 이상의 정수여야 하다: {value!r}")
    return value


def parse_positive_int_list(text: str, *, option: str) -> list[int]:
    """쉼표로 끊은 양의 정수 목록을 고친다. 빈 항목과 0·음수는 오류다."""
    if not isinstance(text, str):
        raise ValueError(f"{option}은 쉼표로 끊은 정수 목록이어야 한다: {text!r}")
    parts = text.split(",")
    if not parts or any(not part.strip() for part in parts):
        raise ValueError(f"{option}에 빈 항목이 있다: {text!r}")
    try:
        values = [int(part.strip()) for part in parts]
    except ValueError as exc:
        raise ValueError(f"{option}은 쉼표로 끊은 정수 목록이어야 한다: {text!r}") from exc
    for value in values:
        _positive_int(option, value)
    return values


def _positive_list(values, *, option: str) -> list[int]:
    if isinstance(values, str):
        return parse_positive_int_list(values, option=option)
    return [_positive_int(option, value) for value in values]


def prompt_ids_for_length(tokenizer, prompt_len: int) -> list[int]:
    """고정 프롬프트의 id를 반복·잘라 ``prompt_len``개로 만든다."""
    prompt_len = _positive_int("prompt_len", prompt_len)
    base = tokenizer.encode(FIXED_PROMPT)
    if not base:
        raise ValueError("고정 프롬프트의 토큰이 비어 있다")
    return [base[index % len(base)] for index in range(prompt_len)]


def summarize_phase_samples(samples: list[dict]) -> dict:
    """E2E가 중앙값인 반복 한 개의 지표 전체와 측정 반복 수 ``n``을 만든다.

    짝수 회면 가운데 두 값 중 E2E가 작은 반복을 고르고, 같은 E2E가 여러 개면
    가장 앞의 반복을 고른다. 칸마다 따로 중앙값을 내지 않아 부분의 합과 비율이
    선택된 반복 안에서 유지된다.
    """
    if not samples:
        raise ValueError("phase 샘플이 비어 있다")
    missing = [key for key in METRIC_KEYS if any(key not in sample for sample in samples)]
    if missing:
        raise ValueError(f"phase 샘플에 지표가 없다: {missing}")
    ordered = sorted(
        range(len(samples)),
        key=lambda index: (samples[index]["e2e_ms"], index),
    )
    selected_e2e = samples[ordered[(len(samples) - 1) // 2]]["e2e_ms"]
    selected_index = next(
        index for index in ordered if samples[index]["e2e_ms"] == selected_e2e
    )
    selected = samples[selected_index]
    return {
        "n": len(samples),
        **{key: selected[key] for key in METRIC_KEYS}
    }


def _dtype(torch_dtype: str):
    if torch_dtype == "fp32":
        return torch.float32
    if torch_dtype == "bf16":
        return torch.bfloat16
    raise ValueError(f"지원하지 않는 dtype이다: {torch_dtype!r}")


def _load_engine(name: str, dtype_name: str, device: str):
    """고정 revision의 모델과 토크나이저를 한 번 읽는다."""
    from mie.config import ModelConfig
    from mie.model.variants import build_model
    from mie.models import snapshot
    from mie.tokenizer import Tokenizer
    from mie.weights import load_weights

    path = snapshot(name)
    cfg = ModelConfig.from_hf(path)
    torch_dtype = _dtype(dtype_name)
    weights = load_weights(path, cfg, dtype=torch_dtype, device=device)
    model = build_model(cfg, weights).eval()
    return model, cfg, Tokenizer.from_pretrained(path)


def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def _generate_once(
    model,
    cfg,
    prompt_ids: list[int],
    *,
    batch: int,
    max_new_tokens: int,
    dtype_name: str,
    device: str,
) -> dict:
    """한 요청 묶음의 지표를 측정한다. greedy로 출력 길이를 고정한다."""
    prompt_len = len(prompt_ids)
    cache = ContiguousKVCache(
        cfg,
        batch=batch,
        dtype=_dtype(dtype_name),
        impl="prealloc",
        max_seq=prompt_len + max_new_tokens,
        device=device,
    )
    ids = torch.tensor([prompt_ids] * batch, dtype=torch.long, device=device)
    with torch.no_grad():
        _sync(device)
        arrival = time.perf_counter_ns()
        logits = prefill(model, ids, cache)
        next_tokens = logits[:, -1, :].argmax(dim=-1)
        _sync(device)
        first_token = time.perf_counter_ns()
        timestamps = [first_token]
        for _ in range(1, max_new_tokens):
            _sync(device)
            logits = decode_step(model, next_tokens, cache)
            next_tokens = logits[:, -1, :].argmax(dim=-1)
            _sync(device)
            timestamps.append(time.perf_counter_ns())
    end = timestamps[-1]
    elapsed_seconds = (end - arrival) / 1e9
    return {
        "ttft_ms": ttft(arrival, first_token) / 1e6,
        "tpot_ms": tpot(first_token, end, max_new_tokens) / 1e6,
        "itl_ms": itl(timestamps) / 1e6,
        "e2e_ms": e2e_from_timestamps(arrival, end) / 1e6,
        "tokens_per_second": batch_throughput(batch, max_new_tokens, elapsed_seconds),
    }


def _measure_phase(
    model,
    cfg,
    prompt_ids: list[int],
    *,
    batch: int,
    max_new_tokens: int,
    repeat: int,
    warmup: int,
    dtype_name: str,
    device: str,
) -> dict:
    for _ in range(warmup):
        _generate_once(
            model, cfg, prompt_ids, batch=batch, max_new_tokens=max_new_tokens,
            dtype_name=dtype_name, device=device,
        )
    samples = [
        _generate_once(
            model, cfg, prompt_ids, batch=batch, max_new_tokens=max_new_tokens,
            dtype_name=dtype_name, device=device,
        )
        for _ in range(repeat)
    ]
    return summarize_phase_samples(samples)


def _columns() -> list[dict]:
    return [
        {"name": "prompt_len", "unit": "token"},
        {"name": "batch"},
        {"name": "n"},
        {"name": "ttft_ms", "unit": "ms"},
        {"name": "tpot_ms", "unit": "ms"},
        {"name": "itl_ms", "unit": "ms"},
        {"name": "e2e_ms", "unit": "ms"},
        {"name": "tokens_per_second", "unit": "tokens/s"},
    ]


def run_phases(
    name: str,
    *,
    prompt_lens,
    batches,
    max_new_tokens: int = 32,
    repeat: int = 3,
    warmup: int = 3,
    dtype: str = "fp32",
    device: str = "cpu",
    threads: int = DEFAULT_THREADS,
    engine=None,
) -> dict:
    """프롬프트 길이와 배치의 교차곱을 측정해 표를 돌려준다.

    ``engine``은 시험에서 미리 로드한 ``(model, cfg, tokenizer)``를 넣기 위한
    선택 인자다. 일반 명령은 고정 revision에서 한 번만 읽는다.
    """
    prompt_lens = _positive_list(prompt_lens, option="--prompt-lens")
    batches = _positive_list(batches, option="--batch")
    max_new_tokens = _positive_int("max_new_tokens", max_new_tokens)
    repeat = _positive_int("repeat", repeat)
    warmup = _nonnegative_int("warmup", warmup)
    if device not in ("cpu", "cuda"):
        raise ValueError(f"device는 cpu 또는 cuda여야 한다: {device!r}")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다")
    _dtype(dtype)
    with pinned_threads(threads):
        if engine is None:
            engine = _load_engine(name, dtype, device)
        model, cfg, tokenizer = engine
        rows = []
        for prompt_len in prompt_lens:
            prompt_ids = prompt_ids_for_length(tokenizer, prompt_len)
            for batch in batches:
                summary = _measure_phase(
                    model, cfg, prompt_ids, batch=batch, max_new_tokens=max_new_tokens,
                    repeat=repeat, warmup=warmup, dtype_name=dtype, device=device,
                )
                rows.append([
                    prompt_len,
                    batch,
                    summary["n"],
                    *(summary[key] for key in METRIC_KEYS),
                ])
        meta = thread_metadata(threads)
    return {"columns": _columns(), "rows": rows, "meta": meta}


def prompt_sweep(name: str, prompt_lens, **kwargs) -> dict:
    """배치 1에서 프롬프트 길이별 TTFT·TPOT을 측정한다."""
    kwargs["batches"] = [1]
    return run_phases(name, prompt_lens=prompt_lens, **kwargs)


def batch_sweep(name: str, batches, prompt_lens, **kwargs) -> dict:
    """고정 프롬프트 길이에서 배치별 TPOT·처리량을 측정한다."""
    return run_phases(name, prompt_lens=prompt_lens, batches=batches, **kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_ch05_phases.py")
    parser.add_argument("--model", default="smollm2-135m")
    parser.add_argument("--prompt-lens", default="128")
    parser.add_argument("--batch", default="1")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--table-out", default=None)
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                        help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    args = parser.parse_args(argv)
    try:
        table = run_phases(
            args.model,
            prompt_lens=args.prompt_lens,
            batches=args.batch,
            max_new_tokens=args.max_new_tokens,
            repeat=args.repeat,
            warmup=args.warmup,
            dtype=args.dtype,
            device=args.device,
            threads=args.threads,
        )
        if args.table_out:
            from mie.report import write_table

            write_table(args.table_out, table["columns"], table["rows"], table.get("meta"))
        else:
            print(json.dumps(table, ensure_ascii=False))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
