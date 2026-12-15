"""시험 벡터 생성기. --check는 재생성 결과와 커밋된 파일을 바이트 단위로 대조한다."""

import argparse
import json
import sys
from pathlib import Path

import torch

from mie.sampling import (
    SamplingConfig,
    apply_temperature,
    sample,
    sample_index,
    top_k_filter,
    top_p_filter,
)
from sim.kv_cache import kv_breakdown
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

# 실수 벡터(sampling.json)의 기본 허용 오차. float64 두 구현 대조에 쓴다.
# 토큰 id처럼 정수인 case는 case별 tolerance 0을 쓴다.
FLOAT_TOLERANCE = {"abs": 1e-12, "rel": 1e-12}

# (이름, 입력). 경계값(0, 1, 큰 값)과 MHA/GQA/MQA, dtype 차이를 담는다.
KV_CASES = [
    ("smollm2-135m-bf16-seq2048", dict(layers=30, kv_heads=3, head_dim=64, seq=2048, batch=1, dtype="bf16")),
    ("smollm2-135m-bf16-seq0", dict(layers=30, kv_heads=3, head_dim=64, seq=0, batch=1, dtype="bf16")),
    ("smollm2-135m-fp16-seq1", dict(layers=30, kv_heads=3, head_dim=64, seq=1, batch=1, dtype="fp16")),
    ("all-ones-fp32", dict(layers=1, kv_heads=1, head_dim=1, seq=1, batch=1, dtype="fp32")),
    ("all-ones-int4", dict(layers=1, kv_heads=1, head_dim=1, seq=1, batch=1, dtype="int4")),
    ("mha-12x12-fp32-batch4", dict(layers=12, kv_heads=12, head_dim=64, seq=1024, batch=4, dtype="fp32")),
    ("mqa-1kv-fp8-batch8", dict(layers=24, kv_heads=1, head_dim=128, seq=4096, batch=8, dtype="fp8")),
    ("gqa-8kv-int4-seq32768", dict(layers=36, kv_heads=8, head_dim=128, seq=32768, batch=1, dtype="int4")),
    ("gqa-8kv-bf16-large-batch", dict(layers=36, kv_heads=8, head_dim=128, seq=131072, batch=64, dtype="bf16")),
    # 결과가 정확히 2^53-1(허용 최대값). 6361 * 69431 * 20394401 = 2^53-1.
    ("max-safe-integer-int4", dict(layers=6361, kv_heads=69431, head_dim=20394401, seq=1, batch=1, dtype="int4")),
]


def _dump(doc: dict) -> str:
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


def _doc(cases: list[dict]) -> dict:
    # 생성 커밋은 넣지 않는다. 넣으면 --check가 커밋마다 실패한다.
    return {"version": 1, "generator": GENERATOR, "tolerance": EXACT, "cases": cases}


def _t64(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def _json_logits(logits: torch.Tensor) -> list:
    """float64 로짓을 JSON list로. -inf는 JSON에 못 넣으므로 null로 적는다."""
    return [None if v == float("-inf") else v for v in logits.tolist()]


def _sampling_cases() -> list[dict]:
    """mie/sampling.py의 표본 추출 벡터. 사이트 sampling.ts(applyTopK·applyTopP·sampleWithSeed)
    와 같은 수치를 대조하기 위한 것이다. case 키는 종류를 가른다:
    apply_temperature·top_k_filter·top_p_filter는 로짓(list, -inf는 null),
    sample_index·sample은 정수 index(허용 오차 0)를 expected로 둔다.
    sample의 난수는 sim/prng.py의 Mulberry32(seed)에서 나온다."""
    cases: list[dict] = []
    for temperature in (0.5, 2.0):
        logits = _t64(1.5, -2.0, 0.25, 3.0)
        cases.append({
            "name": f"apply-temperature-{temperature}",
            "case": "apply_temperature",
            "input": {"logits": logits.tolist(), "temperature": temperature},
            "expected": {"logits": _json_logits(apply_temperature(logits, temperature))},
        })
    for name, values, k in [
        ("top-k-2", (0.5, 3.0, 1.0, 2.0), 2),
        ("top-k-1-tie", (2.0, 2.0, 1.0), 1),   # k번째 값과 동점이면 함께 남는다(HF 규칙)
        ("top-k-all", (1.0, 2.0, 3.0), 3),
    ]:
        logits = _t64(*values)
        cases.append({
            "name": name,
            "case": "top_k_filter",
            "input": {"logits": logits.tolist(), "k": k},
            "expected": {"logits": _json_logits(top_k_filter(logits, k))},
        })
    for name, values, p in [
        ("top-p-half-uniform", (0.0, 0.0, 0.0, 0.0), 0.5),  # 누적이 경계(1-p)와 같은 토큰은 지워진다
        ("top-p-0.9", (0.0, 1.0, 2.0, 3.0), 0.9),
        ("top-p-tiny", (0.5, 3.0, 1.0, 2.0), 1e-9),
    ]:
        logits = _t64(*values)
        cases.append({
            "name": name,
            "case": "top_p_filter",
            "input": {"logits": logits.tolist(), "p": p},
            "expected": {"logits": _json_logits(top_p_filter(logits, p))},
        })
    probs = _t64(0.2, 0.3, 0.4, 0.1)
    for u in (0.0, 0.35, 0.9):
        # u=0.9는 누적값 경계(0.9)와 같은 경계 사례다.
        cases.append({
            "name": f"sample-index-u-{u}",
            "case": "sample_index",
            "input": {"probs": probs.tolist(), "u": u},
            "expected": {"index": sample_index(probs, u)},
            "tolerance": EXACT,
        })
    for name, temperature, top_k, top_p, seed in [
        ("sample-seed-0", 1.0, None, None, 0),
        ("sample-seed-42-top-k-2", 1.0, 2, None, 42),
        ("sample-seed-7-top-p-0.8", 0.8, None, 0.8, 7),
    ]:
        logits = _t64(0.0, 1.0, 2.0, 3.0)
        cfg = SamplingConfig(temperature=temperature, top_k=top_k, top_p=top_p, seed=seed)
        cases.append({
            "name": name,
            "case": "sample",
            "input": {
                "logits": logits.tolist(), "temperature": temperature,
                "top_k": top_k, "top_p": top_p, "seed": seed,
            },
            "expected": {"index": sample(logits, cfg, Mulberry32(seed))},
            "tolerance": EXACT,
        })
    return cases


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
    sampling_doc = {
        "version": 1,
        "generator": GENERATOR,
        "tolerance": FLOAT_TOLERANCE,
        "cases": _sampling_cases(),
    }
    return {
        "prng.json": _dump(_doc(prng_cases)),
        "kv_cache.json": _dump(_doc(kv_cases)),
        "sampling.json": _dump(sampling_doc),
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
