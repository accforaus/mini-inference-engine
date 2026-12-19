"""ch04 GPU 할당 증가량 진입점(메모 6.1, 6.2, 티켓 F55, F86).

GPU 전용이다. --device에는 기본값이 없고 cuda만 받는다.
torch.cuda.is_available()이 거짓이면 모델을 읽기 전에 0이 아닌 종료 코드와
이유 한 줄로 끝낸다. 조용히 CPU에서 잰 값이 GPU 레코드가 되지 않게 하려는 것이다.

반복마다 prealloc KV 캐시를 만들어(seq 토큰 prefill) 생성 전후의
torch.cuda.memory_allocated 차이를 잰다. 로짓은 동기화 전에 놓고, 캐시는
after를 읽을 때까지 살아 있게 둔다(다음 반복의 before 전에는 놓는다).
torch.cuda.synchronize를 before 앞과 after 앞에 부른다.
stdout의 마지막 줄은 alloc_delta_record(deltas)가 만든
{"value": 중앙값(B), "stats": …} 한 줄이다(단위 B, scale 1).
"""

import argparse
import json
import sys

from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from mie.stats import summarize, to_evidence_stats

__all__ = ["alloc_delta_record", "main"]


def alloc_delta_record(deltas: list[int]) -> dict:
    """할당 증가량(B)의 증거 레코드 한 줄. value는 중앙값, stats는 to_evidence_stats 규칙(scale 1)."""
    stats = summarize(deltas)
    return {"value": stats.median, "stats": to_evidence_stats(stats, scale=1.0)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_ch04_alloc_delta.py")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="models.toml 키 또는 repo 이름")
    parser.add_argument("--device", required=True, choices=["cuda"],
                        help="GPU 전용. 기본값이 없고 cuda만 받는다")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--seq", type=int, required=True, help="생성할 토큰 수(프롬프트 길이)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--json", action="store_true", help="마지막 줄에 record JSON 한 줄을 낸다(증거 수집 도구가 읽는다)")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                        help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    args = parser.parse_args(argv)

    with pinned_threads(args.threads):
        import torch

        if not torch.cuda.is_available():
            print("cuda를 쓸 수 없다: torch.cuda.is_available()이 거짓이다. CPU 값은 GPU 레코드가 아니다",
                  file=sys.stderr)
            return 1
        if args.seq < 1:
            print(f"--seq는 1 이상이어야 한다: {args.seq}", file=sys.stderr)
            return 1

        from mie.config import ModelConfig
        from mie.kv.contiguous import ContiguousKVCache
        from mie.model.transformer import Transformer
        from mie.models import snapshot
        from mie.weights import load_weights

        path = snapshot(args.model)
        cfg = ModelConfig.from_hf(path)
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
        model = Transformer(cfg, load_weights(path, cfg, dtype=dtype, device="cuda")).eval()
        ids = torch.randint(0, cfg.vocab_size, (1, args.seq), device="cuda")

        def run():
            # prealloc 캐시를 만들어 seq 토큰을 prefill한다. 로짓은 여기서 놓고,
            # 캐시만 돌려준다(호출자가 after를 읽을 때까지 살린다).
            with torch.no_grad():
                cache = ContiguousKVCache(cfg, batch=1, dtype=dtype, impl="prealloc",
                                          max_seq=args.seq, device="cuda")
                logits = model(ids, cache=cache, start_pos=0)
                del logits
            return cache

        for _ in range(args.warmup):
            run()

        deltas: list[int] = []
        for _ in range(args.repeat):
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            cache = run()
            torch.cuda.synchronize()
            after = torch.cuda.memory_allocated()
            deltas.append(after - before)
            del cache  # 다음 반복의 before 전에 저장소를 놓는다

        record = alloc_delta_record(deltas)
        record["meta"] = thread_metadata(args.threads)
    if not args.json:
        print(f"할당 증가량 중앙값: {record['value']} B (n={record['stats']['n']})")
    print(json.dumps(record, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
