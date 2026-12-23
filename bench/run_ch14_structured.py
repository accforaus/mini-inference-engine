"""ch14 구조화 출력 실험과 레코드 표 생성(티켓 F153).

세 모드:
- --valid-rate: 정규식 제약 유무별 형식 일치율(ch14-regex-valid-rate-… 표 레코드).
- --index-build: 패턴별 어휘 색인 구축 시간과 상태 수(ch14-index-build-time-… 표 레코드).
- --tpot: 제약 유무별 스텝당 지연(`mie bench structured` CLI가 이 함수를 쓴다).

CPU 레코드는 공통 pinned_threads로 스레드 수를 고정하고 meta에 기록한다.
생성은 캐시 없고, TPOT은 eos로 멈추지 않는다
(항상 고정 길이, --timing과 같은 규칙). 형식 검증은 FSM으로 데코드된 글자열을
글자 단위로 옮겨 수락 여부로 판정한다(re 모듈을 쓰지 않는다).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from bench import trials
from bench.threads import DEFAULT_THREADS, pinned_threads, thread_count, thread_metadata
from mie.constrained_decoding import (
    apply_mask,
    build_vocab_index,
    compile_fsm,
    is_accept,
    step_fsm,
)
from mie.prompts import FIXED_PROMPT
from mie.sampling import SamplingConfig, sample
from mie.stats import MEDIAN_MIN_N, summarize
from sim.prng import Mulberry32

DEFAULT_MODEL = "smollm2-135m"
DEFAULT_PATTERNS = ["[0-9]+", "[a-zA-Z_][a-zA-Z0-9_]*", "(ab|cd)+"]

VALID_RATE_COLUMNS = [
    {"name": "constraint"},
    {"name": "valid_rate"},
    {"name": "n_samples", "unit": "count"},
]
INDEX_BUILD_COLUMNS = [
    {"name": "pattern"},
    {"name": "n_states", "unit": "count"},
    {"name": "build_ms", "unit": "ms"},
]
TPOT_COLUMNS = [
    {"name": "constraint"},
    {"name": "tpot_ms", "unit": "ms"},
    {"name": "n_steps", "unit": "count"},
]


def load_trace(path: Path, limit: int) -> list[list[int]]:
    """트레이스 JSONL에서 요청의 prompt_ids 목록을 앞쪽 limit개 끊어 돌려준다.

    ch08 형식: 첫 줄은 헤더("generator" 키), 그 뒤 행이 {"id", "arrival",
    "output_len", "prompt_ids"}이다. 헤더와 prompt_ids 없는 행은 건너뛴다.
    """
    prompts: list[list[int]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            if "generator" in doc:
                continue
            prompt_ids = doc.get("prompt_ids")
            if prompt_ids is None:
                continue
            prompts.append(list(prompt_ids))
            if len(prompts) >= limit:
                break
    if not prompts:
        raise ValueError(f"트레이스에 요청이 없다: {path}")
    return prompts


def _load_model(name: str = DEFAULT_MODEL):
    """HF 경로의 모델을 읽는다(cli._load_model_and_tokenizer와 같은 조건, fp32·cpu)."""
    from transformers import AutoModelForCausalLM

    from mie.models import snapshot
    from mie.tokenizer import Tokenizer

    path = snapshot(name)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    return model, Tokenizer.from_pretrained(path)


def _vocab(tokenizer):
    """(token id 오름차순 목록, 같은 순서의 문자열 목록).

    문자열은 raw 어휘 문자열이 아니라 토큰이 실제로 디코드되는 글자다
    (raw를 FSM에 넣으면 최종 출력과 다른 텍스트를 제약한다).
    """
    decoded = tokenizer.decoded_token_texts()
    ids = sorted(decoded)
    return ids, [decoded[i] for i in ids]


def generate_stepwise(model, prompt_ids, *, max_new_tokens, sampling, rng,
                      fsm=None, index=None, tok_str=None, timed=False):
    """캐시 없는 단계별 생성. (새 토큰 id 목록, decode 단계 시간 ns 목록)을 돌려준다.

    fsm·index·tok_str이 주어지면 매 단계 허용 토큰에 마스크를 적용하고 FSM
    상태를 글자 단위로 옮긴다(제약 경로). timed가 참이면 decode 단계 시간을
    재고 prefill은 뺀다. 단계 하나의 정의는 제약 유무가 같다: 마스크 + 표본
    추출 + 다음 순전파(제약 비용이 TPOT에 포함된다, H3).
    eos로 멈추지 않고 항상 max_new_tokens개를 만든다. 단계 수는
    max_new_tokens - 1이다(첫 토큰은 prefill이 낸다).
    """
    device = next(model.parameters()).device
    ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    new_ids: list[int] = []
    step_ns: list[int] = []
    states = fsm.start if fsm is not None else None
    with torch.no_grad():
        logits = model(input_ids=ids).logits
        while len(new_ids) < max_new_tokens:
            t0 = time.perf_counter_ns() if timed else 0
            last = logits[0, -1]
            if fsm is not None:
                last = apply_mask(last, index.index[states])
            token = sample(last, sampling, rng)
            new_ids.append(token)
            if len(new_ids) == max_new_tokens:
                break
            for ch in tok_str[token]:
                states = step_fsm(fsm, states, ch)
            ids = torch.tensor([list(prompt_ids) + new_ids], dtype=torch.long, device=device)
            logits = model(input_ids=ids).logits
            if timed:
                step_ns.append(time.perf_counter_ns() - t0)
    return new_ids, step_ns


def _text_valid(fsm, text: str) -> bool:
    """데코드된 글자열을 FSM으로 옮겨 수락 여부로 판정한다."""
    states = fsm.start
    for ch in text:
        states = step_fsm(fsm, states, ch)
        if states is None:
            return False
    return is_accept(fsm, states)


def valid_rate_table(regex: str, *, samples: int = 8, max_new_tokens: int = 32,
                     threads: int = DEFAULT_THREADS) -> dict:
    """제약 유무별 형식 일치율 표. 행: [constraint, valid_rate, n_samples]."""
    with pinned_threads(threads):
        model, tokenizer = _load_model()
        vocab_ids, vocab = _vocab(tokenizer)
        tok_str = dict(zip(vocab_ids, vocab))
        fsm = compile_fsm(regex)
        index = build_vocab_index(fsm, vocab)

        prompt_ids = tokenizer.encode(FIXED_PROMPT)
        rows = []
        for constraint in ("unconstrained", "constrained"):
            rng = Mulberry32(0)
            ok = 0
            for _ in range(samples):
                new_ids, _step_ns = generate_stepwise(
                    model, prompt_ids, max_new_tokens=max_new_tokens,
                    sampling=SamplingConfig(temperature=0.0), rng=rng,
                    fsm=fsm if constraint == "constrained" else None,
                    index=index if constraint == "constrained" else None,
                    tok_str=tok_str,
                )
                if _text_valid(fsm, tokenizer.decode(new_ids)):
                    ok += 1
            rows.append([constraint, round(ok / samples, 4), samples])
        meta = thread_metadata(threads)
    return {"columns": VALID_RATE_COLUMNS, "rows": rows, "meta": meta}


def index_build_table(patterns: list[str] | None = None, *,
                      threads: int = DEFAULT_THREADS) -> dict:
    """패턴별 어휘 색인 구축 시간 표. 행: [pattern, n_states, build_ms].

    구축은 전체 어휘(모델 토크나이저의 모든 토큰)에 대해 한 번이다.
    """
    with pinned_threads(threads):
        from mie.models import snapshot
        from mie.tokenizer import Tokenizer

        tokenizer = Tokenizer.from_pretrained(snapshot(DEFAULT_MODEL))
        _ids, vocab = _vocab(tokenizer)
        patterns = DEFAULT_PATTERNS if patterns is None else patterns
        rows = []
        for pattern in patterns:
            fsm = compile_fsm(pattern)
            t0 = time.perf_counter_ns()
            index = build_vocab_index(fsm, vocab)
            build_ms = (time.perf_counter_ns() - t0) / 1e6
            rows.append([pattern, len(index.states), round(build_ms, 1)])
        meta = thread_metadata(threads)
    return {"columns": INDEX_BUILD_COLUMNS, "rows": rows, "meta": meta}


def tpot_table(trace_path: Path, *, limit: int = 4, max_new_tokens: int = 32,
               regex: str = "[0-9]+", threads: int = DEFAULT_THREADS) -> dict:
    """제약 유무별 TPOT 표. 행: [constraint, tpot_ms, n_steps].

    트레이스의 앞쪽 limit개 요청에 대해 제약 유무로 각각 생성하고, decode
    단계 시간의 중앙값(ms)을 TPOT로 보고한다. 중앙값은 표본이 최소
    MEDIAN_MIN_N개일 때만 유효하다(mie.stats.summarize).
    """
    prompts = load_trace(trace_path, limit)
    n_steps_expected = limit * (max_new_tokens - 1)
    if n_steps_expected < MEDIAN_MIN_N:
        raise ValueError(
            f"TPOT 표본이 최소 {MEDIAN_MIN_N}개 필요한데 {n_steps_expected}개다"
            f"(--limit × (--max-new-tokens - 1)): {limit} × {max_new_tokens - 1}")
    with pinned_threads(threads):
        model, tokenizer = _load_model()
        vocab_ids, vocab = _vocab(tokenizer)
        tok_str = dict(zip(vocab_ids, vocab))
        fsm = compile_fsm(regex)
        index = build_vocab_index(fsm, vocab)

        rows = []
        for constraint in ("unconstrained", "constrained"):
            rng = Mulberry32(0)
            steps: list[int] = []
            for prompt_ids in prompts:
                _new_ids, step_ns = generate_stepwise(
                    model, prompt_ids, max_new_tokens=max_new_tokens,
                    sampling=SamplingConfig(temperature=0.0), rng=rng,
                    fsm=fsm if constraint == "constrained" else None,
                    index=index if constraint == "constrained" else None,
                    tok_str=tok_str, timed=True,
                )
                steps.extend(step_ns)
            median_ms = summarize(steps).median / 1e6
            rows.append([constraint, round(median_ms, 3), len(steps)])
        meta = thread_metadata(threads)
    return {"columns": TPOT_COLUMNS, "rows": rows, "meta": meta}


def _print_table(table: dict, as_json: bool, threads: int) -> None:
    if as_json:
        doc = {"columns": table["columns"], "rows": table["rows"], "threads": threads}
        if table.get("value") is not None:
            # stdout.value 계약(evidence.py 285-299): 마지막 줄의 주값.
            doc["value"] = table["value"]
        if table.get("meta") is not None:
            doc["meta"] = table["meta"]
        print(json.dumps(doc, ensure_ascii=False))
        return
    names = [column["name"] for column in table["columns"]]
    print("  ".join(names))
    for row in table["rows"]:
        print("  ".join(str(value) for value in row))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_ch14_structured.py")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--valid-rate", action="store_true",
                      help="정규식 제약 유무별 형식 일치율 표")
    mode.add_argument("--index-build", action="store_true",
                      help="패턴별 어휘 색인 구축 시간 표")
    mode.add_argument("--tpot", action="store_true",
                      help="제약 유무별 TPOT 표(--trace 필요)")
    parser.add_argument("--regex", default="[0-9]+", help="제약 정규식(기본 [0-9]+)")
    parser.add_argument("--samples", type=int, default=8, help="--valid-rate의 표본 수")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="요청당 생성 토큰 수")
    parser.add_argument("--trace", type=Path, default=None, help="--tpot의 트레이스 JSONL")
    parser.add_argument("--limit", type=int, default=4, help="--tpot의 요청 수")
    parser.add_argument("--json", action="store_true", help="JSON 한 줄로 출력한다")
    parser.add_argument("--main", default=None,
                        help="--index-build --json과 함께 첫 행의 이 열 값을 value로 출력한다")
    parser.add_argument("--threads", type=thread_count, default=DEFAULT_THREADS,
                        help="측정용 torch·BLAS·OpenMP 스레드 수(기본값: 4)")
    trials.add_argument(parser)
    args = parser.parse_args(argv)
    if args.trials != 1:
        return trials.run_command(main, argv, args, parser)
    if args.main is not None and (not args.index_build or not args.json):
        parser.error("--main은 --index-build --json과 함께만 쓸 수 있다")

    if args.samples < 1:
        parser.error(f"--samples는 1 이상이어야 하다(받은 것: {args.samples})")
    if args.max_new_tokens < 1:
        parser.error(f"--max-new-tokens는 1 이상이어야 하다(받은 것: {args.max_new_tokens})")
    if args.tpot:
        if args.trace is None:
            parser.error("--tpot에는 --trace가 필요하다")
        if not args.trace.is_file():
            parser.error(f"트레이스 파일이 없다: {args.trace}")
        if args.limit < 1:
            parser.error(f"--limit은 1 이상이어야 하다(받은 것: {args.limit})")
    try:
        compile_fsm(args.regex)
    except ValueError as e:
        parser.error(f"--regex를 FSM으로 만들 수 없다: {e}")

    try:
        if args.valid_rate:
            table = valid_rate_table(args.regex, samples=args.samples,
                                     max_new_tokens=args.max_new_tokens, threads=args.threads)
        elif args.index_build:
            table = index_build_table(threads=args.threads)
        else:
            table = tpot_table(args.trace, limit=args.limit,
                               max_new_tokens=args.max_new_tokens, regex=args.regex,
                               threads=args.threads)
    except ValueError as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1
    if args.index_build and args.main is not None:
        names = [column["name"] for column in INDEX_BUILD_COLUMNS]
        if args.main not in names:
            parser.error(f"--main은 {names} 중 하나여야 한다: {args.main}")
        if not table["rows"]:
            parser.error("value를 출력할 행이 없다")
        table["value"] = table["rows"][0][names.index(args.main)]
    if args.valid_rate and args.json and table["rows"]:
        # stdout.value 계약(evidence.py 285-299): 주값은 제약 행(regex 제약이
        # 걸린 행)의 valid_rate(unit ratio)다. unconstrained 행은 대조용이다.
        names = [column["name"] for column in VALID_RATE_COLUMNS]
        constraint_col = names.index("constraint")
        rate_col = names.index("valid_rate")
        constrained = [row for row in table["rows"]
                       if row[constraint_col] == "constrained"]
        if len(constrained) != 1:
            parser.error("주값을 내려면 제약 행이 정확히 1개여야 한다")
        table["value"] = constrained[0][rate_col]
    _print_table(table, args.json, args.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())