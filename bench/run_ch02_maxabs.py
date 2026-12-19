"""ch02 HF 대조 실측: 로짓 최대 절대 오차와 greedy 일치율.

SmolLM2-135M(고정 revision)과 HF 기준 구현(transformers, attn_implementation="eager")을
비교한다. fp32와 bf16을 같은 명령으로 돌려 볼 수 있다.

- 레이어별 hidden 최대 절대 오차를 출력한다(실습 1단계의 「레이어별 값」).
- greedy 일치율은 같은 시작 입력에서 두 엔진이 각 단계에 같은 토큰을 고른 비율이다.
  두 엔진 모두 KV 캐시 없이 전체 문맥을 다시 실행한다(문맥이 짧으므로 느리지 않다).
- --same-context: 기준 토큰열(우리 엔진의 독립 생성 greedy 토큰열)을 고정하고,
  단계마다 같은 문맥(teacher forcing)을 양쪽에 넣어 argmax를 비교한다. 첫 불일치
  단계의 상위 2개 로짓과 차이(margin), 동점 표시도 낸다.
- --layer-table: 레이어별 hidden 오차 표(layer, max_abs, mean_abs)를 낸다.
  대응 범위는 우리 hidden 32개(임베딩 + 블록 0..29 + 블록 30 + 최종 norm)와
  HF hidden_states 31개(임베딩 + 블록 0..28 출력 + 최종 norm)다. ours[0..29] ↔
  hf[0..29], ours[31] ↔ hf[30]이고 ours[30](마지막 블록 출력)은 HF hidden_states에
  대응 항목이 없다. 이 대응은 코드와 출력(hidden_mapping)에 함께 적는다.

fp32 허용 오차는 결정 Q6: 이 명령의 첫 실측 값을 시험 상수로 박는다.
bf16은 시험으로 고정하지 않고 레코드로만 남긴다.

사용법(컨테이너 안에서):
    uv run python bench/run_ch02_maxabs.py --dtype fp32
    uv run python bench/run_ch02_maxabs.py --dtype bf16 --steps 16
    uv run python bench/run_ch02_maxabs.py --dtype bf16 --threads 4 --same-context
    uv run python bench/run_ch02_maxabs.py --dtype bf16 --threads 4 --layer-table
"""

from __future__ import annotations

import argparse
import json
import os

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


def _top2(row: torch.Tensor) -> dict:
    """한 위치 로짓의 상위 2개 토큰·값과 그 차이. 상위 두 값이 같으면 동점이다."""
    import torch

    values, tokens = torch.topk(row.float(), 2)
    top1, top2 = float(values[0]), float(values[1])
    token_ids = [int(t) for t in tokens.tolist()]
    if top1 == top2 and token_ids[0] > token_ids[1]:
        # 동점이면 argmax처럼 작은 토큰 id를 먼저 둔다(topk의 동점 순서는 정해져 있지 않다).
        token_ids.reverse()
    return {
        "tokens": token_ids,
        "logits": [top1, top2],
        "margin": top1 - top2,
        "tie": top1 == top2,
    }


def same_context_compare(
    ours_logits, hf_logits, ids: list[int], reference_tokens: list[int]
) -> dict:
    """같은 문맥 비교. 기준 토큰열을 고정하고 단계마다 양쪽 argmax를 비교한다.

    단계 i의 문맥은 ids + reference_tokens[:i] 하나이고 양쪽 모델에 같은 문맥을 넣는다.
    첫 불일치 단계의 상위 2개 로짓·차이·동점 여부를 함께 낸다.
    """
    import torch

    agree = 0
    first_mismatch = None
    with torch.no_grad():
        for step in range(len(reference_tokens)):
            context = list(ids) + list(reference_tokens[:step])
            batch = torch.tensor([context])
            ours_row = ours_logits(batch)[0, -1]
            hf_row = hf_logits(batch)[0, -1]
            ours_token = int(torch.argmax(ours_row))
            hf_token = int(torch.argmax(hf_row))
            if ours_token == hf_token:
                agree += 1
                continue
            if first_mismatch is None:
                ours_top2 = _top2(ours_row)
                hf_top2 = _top2(hf_row)
                tie = ours_top2["tie"] or hf_top2["tie"]
                first_mismatch = {
                    "step": step,
                    "ours_token": ours_token,
                    "hf_token": hf_token,
                    "ours_top2": ours_top2,
                    "hf_top2": hf_top2,
                    "tie": tie,
                    "tie_label": "동점" if tie else None,
                }
    total = len(reference_tokens)
    return {
        "reference": "ours_greedy",
        "reference_tokens": list(reference_tokens),
        "agree": agree,
        "total": total,
        "rate": agree / total if total else 0.0,
        "first_mismatch_step": first_mismatch["step"] if first_mismatch else None,
        "first_mismatch": first_mismatch,
    }


def _hidden_mapping(num_layers: int, ours_count: int, hf_count: int) -> dict:
    """우리 hidden(32)과 HF hidden_states(31)의 대응. last block 출력은 HF에 없다."""
    pairs = [
        {"layer": i, "ours_index": i, "hf_index": i}
        for i in range(num_layers)
    ]
    pairs.append({"layer": "final_norm", "ours_index": num_layers + 1, "hf_index": num_layers})
    mapped_ours = {pair["ours_index"] for pair in pairs}
    unmapped = [i for i in range(ours_count) if i not in mapped_ours]
    description = (
        f"ours[0..{num_layers - 1}] ↔ hf.hidden_states[0..{num_layers - 1}], "
        f"ours[{num_layers + 1}] ↔ hf.hidden_states[{num_layers}]; "
        f"ours[{num_layers}]은 HF hidden_states에 대응 항목이 없다."
    )
    return {
        "ours_count": ours_count,
        "hf_count": hf_count,
        "pairs": pairs,
        "ours_unmapped": unmapped,
        "description": description,
    }


def hidden_layer_error(ours_hidden: list[torch.Tensor], hf_hidden: list[torch.Tensor],
                       num_layers: int) -> dict:
    """레이어별 hidden 오차 표와 대응 범위. 각 행은 layer, max_abs, mean_abs를 가진다."""
    mapping = _hidden_mapping(num_layers, len(ours_hidden), len(hf_hidden))
    rows = []
    for pair in mapping["pairs"]:
        diff = (ours_hidden[pair["ours_index"]].float()
                - hf_hidden[pair["hf_index"]].float()).abs()
        rows.append({
            "layer": pair["layer"],
            "ours_index": pair["ours_index"],
            "hf_index": pair["hf_index"],
            "max_abs": diff.max().item(),
            "mean_abs": diff.mean().item(),
        })
    return {"hidden_mapping": mapping, "layer_error": rows}


def run(dtype_name: str, steps: int, *, same_context: bool = False,
        layer_table: bool = False, threads: int | None = None) -> dict:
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
    # 마지막 블록(L-1)의 블록 출력은 기록하지 않으므로, 우리 hidden[0..L-1]을
    # hidden_states[0..L-1]와, 마지막(최종 norm 뒤, ours[L+1])을 hidden_states[-1]와 대조한다.
    # ours[L](마지막 블록 출력)은 HF hidden_states에 대응 항목이 없다.
    layers = cfg.num_hidden_layers
    layer_info = hidden_layer_error(hidden, hf_out.hidden_states, layers)
    hidden_maxabs = [row["max_abs"] for row in layer_info["layer_error"]]
    logits_maxabs = torch.max(torch.abs(logits.float() - hf_out.logits.float())).item()

    def ours_logits(batch):
        return ours(batch)

    def hf_logits(batch):
        return hf(batch).logits

    ours_tokens = _greedy_tokens(ours_logits, IDS, steps)
    hf_tokens = _greedy_tokens(hf_logits, IDS, steps)
    agree = sum(1 for a, b in zip(ours_tokens, hf_tokens) if a == b)
    result = {
        "model": "smollm2-135m",
        "dtype": dtype_name,
        "steps": steps,
        "hidden_maxabs_by_layer": hidden_maxabs,
        "hidden_maxabs_worst": max(hidden_maxabs),
        "logits_maxabs": logits_maxabs,
        "greedy": {"agree": agree, "total": steps, "rate": agree / steps},
    }
    if same_context:
        result["same_context"] = same_context_compare(
            ours_logits, hf_logits, IDS, ours_tokens
        )
    if layer_table:
        result["hidden_mapping"] = layer_info["hidden_mapping"]
        result["layer_error"] = layer_info["layer_error"]
    if threads is not None:
        result["threads"] = {
            "requested": threads,
            "torch_threads": torch.get_num_threads(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(prog="run_ch02_maxabs.py")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="fp32")
    parser.add_argument("--steps", type=int, default=16, help="greedy 일치율을 잴 토큰 수")
    parser.add_argument("--same-context", action="store_true",
                        help="기준 토큰열을 고정한 같은 문맥(teacher forcing) 비교를 낸다")
    parser.add_argument("--layer-table", action="store_true",
                        help="레이어별 hidden 오차 표(layer, max_abs, mean_abs)를 낸다")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                        help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    args = parser.parse_args()
    with pinned_threads(args.threads):
        result = run(args.dtype, args.steps, same_context=args.same_context,
                     layer_table=args.layer_table, threads=args.threads)
        result["meta"] = thread_metadata(args.threads)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
