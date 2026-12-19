"""ch02 HF 대조 실측: 로짓 최대 절대 오차와 greedy 일치율.

SmolLM2-135M(고정 revision)과 HF 기준 구현(transformers, attn_implementation="eager")을
비교한다. fp32와 bf16을 같은 명령으로 돌려 볼 수 있다.

- 레이어별 hidden 최대 절대 오차를 출력한다(실습 1단계의 「레이어별 값」).
- greedy 일치율은 같은 시작 입력에서 두 엔진이 각 단계에 같은 토큰을 고른 비율이다.
  두 엔진 모두 KV 캐시 없이 전체 문맥을 다시 실행한다(문맥이 짧으므로 느리지 않다).

fp32 허용 오차는 결정 Q6: 이 명령의 첫 실측 값을 시험 상수로 박는다.
bf16은 시험으로 고정하지 않고 레코드로만 남긴다.

사용법(컨테이너 안에서):
    uv run python bench/run_ch02_maxabs.py --dtype fp32
    uv run python bench/run_ch02_maxabs.py --dtype bf16 --steps 16
"""

import argparse
import json

from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata

# 고정 입력. 어텐션·로짓 대조와 greedy 시작 문맥으로 쓴다(8토큰, vocab_size=49152 안).
IDS = [1, 499, 29892, 3189, 492, 960, 29892, 311]

DTYPES = ("fp32", "bf16")


def _greedy_tokens(model_fn, ids: list[int], steps: int) -> list[int]:
    """KV 캐시 없이 매 단계 전체 문맥을 다시 실행하며 argmax 토큰을 steps개 뽑는다."""
    import torch

    tokens = list(ids)
    out = []
    for _ in range(steps):
        logits = model_fn(torch.tensor([tokens]))
        out.append(int(torch.argmax(logits[0, -1])))
        tokens.append(out[-1])
    return out


def run(dtype_name: str, steps: int) -> dict:
    import torch

    from mie.config import ModelConfig
    from mie.model.transformer import Transformer
    from mie.models import snapshot
    from mie.weights import load_weights

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    path = snapshot("smollm2-135m")
    cfg = ModelConfig.from_hf(path)
    ours = Transformer(cfg, load_weights(path, cfg, dtype=dtype)).eval()
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(path, attn_implementation="eager").to(dtype).eval()

    ids = torch.tensor([IDS])
    with torch.no_grad():
        logits, hidden = ours(ids, return_hidden=True)
        hf_out = hf(ids, output_hidden_states=True)
    # transformers 5.25.0의 hidden_states는 임베딩 + 블록 0~(L-2) 출력 + 최종 norm 뒤다.
    # 마지막 블록(L-1)의 블록 출력은 기록하지 않으므로, 우리 hidden은
    # [0..L-1]을 hidden_states[0..L-1]와, 마지막(최종 norm 뒤)을 hidden_states[-1]와 대조한다.
    layers = cfg.num_hidden_layers
    hidden_maxabs = [
        torch.max(torch.abs(hidden[i].float() - hf_out.hidden_states[i].float())).item()
        for i in range(layers)
    ]
    hidden_maxabs.append(
        torch.max(torch.abs(hidden[-1].float() - hf_out.hidden_states[-1].float())).item()
    )
    logits_maxabs = torch.max(torch.abs(logits.float() - hf_out.logits.float())).item()

    def ours_logits(batch):
        return ours(batch)

    def hf_logits(batch):
        return hf(batch).logits

    ours_tokens = _greedy_tokens(ours_logits, IDS, steps)
    hf_tokens = _greedy_tokens(hf_logits, IDS, steps)
    agree = sum(1 for a, b in zip(ours_tokens, hf_tokens) if a == b)
    return {
        "model": "smollm2-135m",
        "dtype": dtype_name,
        "steps": steps,
        "hidden_maxabs_by_layer": hidden_maxabs,
        "hidden_maxabs_worst": max(hidden_maxabs),
        "logits_maxabs": logits_maxabs,
        "greedy": {"agree": agree, "total": steps, "rate": agree / steps},
    }


def main() -> int:
    parser = argparse.ArgumentParser(prog="run_ch02_maxabs.py")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="fp32")
    parser.add_argument("--steps", type=int, default=16, help="greedy 일치율을 잴 토큰 수")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                        help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    args = parser.parse_args()
    with pinned_threads(args.threads):
        result = run(args.dtype, args.steps)
        result["meta"] = thread_metadata(args.threads)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())