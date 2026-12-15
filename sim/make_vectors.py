"""시험 벡터 생성기. --check는 재생성 결과와 커밋된 파일을 바이트 단위로 대조한다."""

import argparse
import json
import sys
from pathlib import Path

from sim.kv_cache import kv_breakdown, kv_bytes_per_token, max_context_for_budget
from sim.prng import Mulberry32

GENERATOR = "sim/make_vectors.py"
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "vectors"

# 0과 2^31은 TS의 `| 0`, `>>> 0` 처리 차이가 드러나기 쉬운 경계값이다.
# 0x6D2B79F5는 첫 갱신에서 상태가 증분의 2배가 되는 seed다.
PRNG_SEEDS = [0, 1, 42, 0x6D2B79F5, 2**31, 2**32 - 1]
# 상태 갱신 오류는 수십 단계 뒤에 드러날 수 있어 100개를 담는다.
PRNG_COUNT = 100

# 정수 결과라서 정확히 같아야 한다.
EXACT = {"abs": 0, "rel": 0}

# (이름, 입력). 경계값(0, 1, 큰 값)과 MHA/GQA/MQA, dtype 차이를 담는다.
KV_CASES = [
    ("smollm2-135m-bf16-seq2048", dict(layers=30, kv_heads=3, head_dim=64, seq=2048, batch=1, dtype="bf16")),
    ("smollm2-135m-bf16-seq0", dict(layers=30, kv_heads=3, head_dim=64, seq=0, batch=1, dtype="bf16")),
    ("smollm2-135m-fp16-seq1", dict(layers=30, kv_heads=3, head_dim=64, seq=1, batch=1, dtype="fp16")),
    ("smollm2-135m-fp32-seq2048", dict(layers=30, kv_heads=3, head_dim=64, seq=2048, batch=1, dtype="fp32")),
    ("all-ones-fp32", dict(layers=1, kv_heads=1, head_dim=1, seq=1, batch=1, dtype="fp32")),
    ("all-ones-int4", dict(layers=1, kv_heads=1, head_dim=1, seq=1, batch=1, dtype="int4")),
    ("mha-12x12-fp32-batch4", dict(layers=12, kv_heads=12, head_dim=64, seq=1024, batch=4, dtype="fp32")),
    ("mqa-1kv-fp8-batch8", dict(layers=24, kv_heads=1, head_dim=128, seq=4096, batch=8, dtype="fp8")),
    ("gqa-8kv-int4-seq32768", dict(layers=36, kv_heads=8, head_dim=128, seq=32768, batch=1, dtype="int4")),
    ("gqa-8kv-bf16-large-batch", dict(layers=36, kv_heads=8, head_dim=128, seq=131072, batch=64, dtype="bf16")),
    # 결과가 정확히 2^53-1(허용 최대값). 6361 * 69431 * 20394401 = 2^53-1.
    ("max-safe-integer-int4", dict(layers=6361, kv_heads=69431, head_dim=20394401, seq=1, batch=1, dtype="int4")),
    # Qwen3-8B: L=36, KV 헤드 8, head_dim 128. seq 40960은 max_position_embeddings다.
    ("qwen3-8b-bf16-seq40960", dict(layers=36, kv_heads=8, head_dim=128, seq=40960, batch=1, dtype="bf16")),
    ("qwen3-8b-bf16-seq0", dict(layers=36, kv_heads=8, head_dim=128, seq=0, batch=1, dtype="bf16")),
    ("qwen3-8b-bf16-seq1", dict(layers=36, kv_heads=8, head_dim=128, seq=1, batch=1, dtype="bf16")),
    # Qwen3-0.6B: head_dim 128을 명시한다(hidden_size // heads = 64와 다름).
    ("qwen3-0.6b-bf16-seq2048-explicit-head-dim", dict(layers=28, kv_heads=8, head_dim=128, seq=2048, batch=1, dtype="bf16")),
]

# 토큰당 바이트(배치 없음) case. func가 없어 kv_breakdown으로 읽는 옛 case와 구분한다.
PER_TOKEN_CASES = [
    ("smollm2-135m-bf16-per-token", dict(layers=30, kv_heads=3, head_dim=64, dtype="bf16")),
    ("smollm2-135m-fp32-per-token", dict(layers=30, kv_heads=3, head_dim=64, dtype="fp32")),
    ("qwen3-8b-bf16-per-token", dict(layers=36, kv_heads=8, head_dim=128, dtype="bf16")),
    ("qwen3-0.6b-bf16-per-token-explicit-head-dim", dict(layers=28, kv_heads=8, head_dim=128, dtype="bf16")),
]

# 예산 경계 case. 토큰당 바이트는 2*36*8*128*2 = 147456(bf16)이므로
# weight 1_000_000에 7토큰을 더한 예산은 정확히 경계(7), 1 부족한 예산은 6을 낸다.
MAX_CONTEXT_CASES = [
    ("max-context-budget-below-weight", dict(layers=36, kv_heads=8, head_dim=128, batch=1, dtype="bf16",
                                             budget_bytes=1_000, weight_bytes=2_000)),
    ("max-context-budget-exact-boundary", dict(layers=36, kv_heads=8, head_dim=128, batch=1, dtype="bf16",
                                               budget_bytes=1_000_000 + 7 * 147_456, weight_bytes=1_000_000)),
    ("max-context-budget-one-short", dict(layers=36, kv_heads=8, head_dim=128, batch=1, dtype="bf16",
                                          budget_bytes=1_000_000 + 7 * 147_456 - 1, weight_bytes=1_000_000)),
]


def _dump(doc: dict) -> str:
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


def _doc(cases: list[dict]) -> dict:
    # 생성 커밋은 넣지 않는다. 넣으면 --check가 커밋마다 실패한다.
    return {"version": 1, "generator": GENERATOR, "tolerance": EXACT, "cases": cases}


def build() -> dict[str, str]:
    prng_cases = []
    for seed in PRNG_SEEDS:
        rng = Mulberry32(seed)
        u32 = [rng.next_u32() for _ in range(PRNG_COUNT)]
        prng_cases.append({
            "name": f"mulberry32-seed-{seed}",
            "input": {"seed": seed, "count": PRNG_COUNT},
            # float = u32 / 2^32. float64로 정확해서 tolerance 0으로 대조한다.
            "expected": {"u32": u32, "float": [u / 2**32 for u in u32]},
        })
    kv_cases = [
        {"name": name, "input": inp, "expected": kv_breakdown(**inp)}
        for name, inp in KV_CASES
    ]
    kv_cases += [
        {"name": name, "input": inp, "func": "kv_bytes_per_token",
         "expected": kv_bytes_per_token(**inp)}
        for name, inp in PER_TOKEN_CASES
    ]
    kv_cases += [
        {"name": name, "input": inp, "func": "max_context_for_budget",
         "expected": max_context_for_budget(**inp)}
        for name, inp in MAX_CONTEXT_CASES
    ]
    return {
        "prng.json": _dump(_doc(prng_cases)),
        "kv_cache.json": _dump(_doc(kv_cases)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="make_vectors.py")
    parser.add_argument("--check", action="store_true", help="쓰지 않고 대조만 한다")
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args(argv)

    files = build()
    if args.check:
        bad = []
        for name, text in files.items():
            path = args.dir / name
            if not path.is_file() or path.read_bytes() != text.encode():
                bad.append(str(path))
        # 생성기가 만들지 않는 낡은 파일도 실패로 본다(사이트가 디렉터리째 읽을 수 있다).
        if args.dir.is_dir():
            bad += [str(p) for p in sorted(args.dir.iterdir()) if p.name not in files]
        for path in bad:
            print(f"vectors mismatch: {path}", file=sys.stderr)
        return 1 if bad else 0

    args.dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (args.dir / name).write_bytes(text.encode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
