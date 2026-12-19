"""ch04 로짓 동등성 실측: 캐시 없는 판(none)과 prealloc 판의 teacher forcing 비교.

먼저 prealloc 판으로 greedy 생성해 토큰열을 얻고, 그 토큰열을 고정 입력으로
teacher_forced_logits를 none과 prealloc으로 각각 구해 위치별 로짓의 최대 절대
차이를 낸다(메모 6.2절). 레코드 값은 전체 위치의 최댓값 하나다.

측정 조건(메모 6.6절): SmolLM2-135M(고정 revision), 스레드 4, FIXED_PROMPT, greedy.
장치 옵션은 쓰지 않는다(기본 cpu).

사용법(컨테이너 안에서):
    uv run python bench/run_ch04_equivalence.py --teacher-forcing --json
    uv run python bench/run_ch04_equivalence.py            # greedy 토큰열 대조만
"""

import argparse
import json
import sys

from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from mie.prompts import FIXED_PROMPT


def _load(name: str, dtype_name: str):
    import torch

    from mie.config import ModelConfig
    from mie.model.transformer import Transformer
    from mie.models import snapshot
    from mie.tokenizer import Tokenizer
    from mie.weights import load_weights

    path = snapshot(name)
    cfg = ModelConfig.from_hf(path)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    model = Transformer(cfg, load_weights(path, cfg, dtype=dtype)).eval()
    return cfg, model, Tokenizer.from_pretrained(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="ch04 로짓 동등성 실측")
    parser.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--teacher-forcing", action="store_true",
                        help="위치별 로짓 최대 절대 오차를 낸다")
    parser.add_argument("--json", action="store_true", help="마지막 줄에 JSON 한 줄을 낸다")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                        help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    args = parser.parse_args(argv)

    with pinned_threads(args.threads):
        import torch

        from mie.generate import ContiguousKVCache, generate, teacher_forced_logits
        from mie.sampling import SamplingConfig

        cfg, model, tokenizer = _load(args.model, args.dtype)
        prompt_ids = tokenizer.encode(FIXED_PROMPT)
        greedy = SamplingConfig(temperature=0.0)

        with torch.no_grad():
            cache = ContiguousKVCache(cfg, batch=1, dtype=model.dtype, impl="prealloc",
                                      max_seq=len(prompt_ids) + args.max_new_tokens)
            cached = generate(model.forward, prompt_ids, max_new_tokens=args.max_new_tokens,
                              sampling=greedy, eos_id=None, mode="prealloc", cache=cache)
            plain = generate(model.forward, prompt_ids, max_new_tokens=args.max_new_tokens,
                             sampling=greedy, eos_id=None, mode="none")

        identical = plain.new_ids == cached.new_ids
        if not identical:
            print(f"경고: greedy 토큰열이 판마다 다르다 none={plain.new_ids} prealloc={cached.new_ids}",
                  file=sys.stderr)

        if not args.teacher_forcing:
            print(json.dumps({"greedy_tokens_identical": identical,
                              "n_tokens": len(cached.new_ids),
                              "meta": thread_metadata(args.threads)}, ensure_ascii=False))
            return 0 if identical else 1

        ids = prompt_ids + cached.new_ids
        with torch.no_grad():
            logits_none = teacher_forced_logits(model, ids, prompt_len=len(prompt_ids), mode="none")
            logits_pre = teacher_forced_logits(model, ids, prompt_len=len(prompt_ids), mode="prealloc")
        if logits_none.shape != logits_pre.shape:
            print(f"오류: 로짓 모양 불일치 {logits_none.shape} vs {logits_pre.shape}", file=sys.stderr)
            return 1
        max_abs = torch.max(torch.abs(logits_none - logits_pre)).item()

        if args.json:
            # 증거 수집 도구가 읽을 값은 마지막 줄 JSON의 value다(단위: logit).
            print(json.dumps({"value": max_abs, "unit": "logit",
                              "n_positions": logits_none.shape[0],
                              "greedy_tokens_identical": identical,
                              "meta": thread_metadata(args.threads)}, ensure_ascii=False))
        else:
            print(f"teacher forcing 위치별 로짓 최대 절대 오차: {max_abs:.3e} (logit)")
            print(f"위치 수: {logits_none.shape[0]}, greedy 토큰열 일치: {identical}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
