"""ch14 구조화 출력 실험과 레코드 표 생성(티켓 F153, F199).

네 모드:
- --valid-rate: 정규식 제약 유무별 형식 일치율(ch14-regex-valid-rate-… 표 레코드).
  서로 다른 프롬프트 8개 이상 × 시드 5개 이상, temperature 1.0으로 표본을 낸다
  (F199 결정 1). 같은 (프롬프트, 시드) 쌍을 제약 유무 양쪽에 적용한다. 생성은
  EOS 앞에서 끝나고, 길이 한도에서 끝난 출력은 n_length_limited로 따로 센다.
  일치율은 EOS로 끝난 일치만 사용한다.
- --json-valid-rate: 객체·enum·숫자 스키마별 JSON 유효율(ch14-json-valid-rate-…
  표 레코드). 생성에는 스키마 FSM·어휘 색인·마스크를 쓰지만, 일치 판정은
  json.loads와 mie.schema.validate_instance를 차례로 통과한 경우만 센다(F199 결정 6).
- --index-build: 패턴별 어휘 색인 구축 시간과 상태 수(ch14-index-build-time-… 표
  레코드). 패턴마다 내부 회차 동안 구축 시간을 재고 표에 회차 중앙값·최솟값·
  최댓값, DFA 상태 수, 어휘 크기를 낸다(F199 결정 3). 외부 반복은 등록 명령의
  --trials 5(bench/trials.py)가 맡는다.
- --tpot: 제약 유무별 스텝당 지연(`mie bench structured` CLI가 이 함수를 쓴다).
  요청마다 제약 생성(그리디)으로 참조 토큰열 하나를 만들고, 회차마다 같은
  토큰열을 양쪽에 강제 재생하며 회차마다 제약 유무 순서를 바꾼다. 마스크 전용
  시간(허용 토큰 조회+마스크 생성·적용)과 전체 TPOT를 함께 내고, 차이의 부호를
  미리 정하지 않는다(F199 결정 2).

CPU 레코드는 공통 pinned_threads로 스레드 수를 고정하고 meta에 기록한다.
생성은 캐시 없고, TPOT만 EOS를 제외한 참조 토큰열을 고정 길이로 재생한다.
정규식 valid-rate 모드의 형식 검증은
FSM으로 데코드된 글자열을 글자 단위로 옮겨 수락 여부로 판정한다(re 모듈을 쓰지 않는다).
JSON valid-rate 모드는 생성 제약에만 스키마 FSM을 쓰고, 일치 판정은 독립 검사만 쓴다.
제약이 없으면 마스크는 항등이다: 무제약 경로는 apply_mask를 부르지 않고
출력은 기존과 같다(F199 결정 7).
"""

import argparse
import decimal
import json
import statistics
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
from mie.sampling import SamplingConfig, sample
from mie.schema import SchemaError, _parse_json_float, compile_schema, validate_instance
from mie.stats import MEDIAN_MIN_N
from sim.prng import Mulberry32

DEFAULT_MODEL = "smollm2-135m"
DEFAULT_PATTERNS = ["[0-9]+", "[a-zA-Z_][a-zA-Z0-9_]*", "(ab|cd)+"]

# F199 결정 1: 형식 일치율 표본 계약. 서로 다른 프롬프트 8개 이상 × 시드 5개
# 이상, temperature 1.0. 프롬프트는 이 목록의 앞쪽 n개이고, 시드는 0..n-1이다.
VALID_RATE_PROMPTS = [
    "Answer with only the non-negative integer 2 + 3:",
    "Answer with only the non-negative integer 7 - 4:",
    "Answer with only the non-negative integer 6 * 2:",
    "Answer with only the non-negative integer 20 / 4:",
    "Answer with only the non-negative integer 11 + 9:",
    "Answer with only the non-negative integer 8 * 3:",
    "Answer with only the non-negative integer 30 - 12:",
    "Answer with only the non-negative integer 5 + 5:",
]
# JSON 프롬프트는 결과를 보기 전에 고정한 템플릿이다. 스키마별 형식과 예시는
# 아래 _json_prompt가 같은 템플릿에만 채운다.
JSON_VALID_RATE_PROMPTS = [
    "Return only JSON. Format: {format}. Example: {example}",
    "Output a JSON value, not prose. Format: {format}. Example: {example}",
    "Give the requested JSON value with no explanation. Format: {format}. Example: {example}",
    "Respond with compact JSON only. Format: {format}. Example: {example}",
    "Use this JSON shape and value type: {format}. Example: {example}",
    "Write one JSON value that matches: {format}. Example: {example}",
    "Return the following kind of JSON, followed by nothing else: {format}. Example: {example}",
    "Provide valid JSON only. Required format: {format}. Example: {example}",
]
VALID_RATE_MIN_PROMPTS = 8
VALID_RATE_MIN_SEEDS = 5
VALID_RATE_TEMPERATURE = 1.0
DEFAULT_MAX_NEW_TOKENS = 64
# F199 결정 2·3: 한 실행 안의 내부 회차 수(회차마다 순서 교대·재측정).
DEFAULT_ROUNDS = 3

# F199 결정 6: 생성 제약과 독립 유효성 검사를 각각 적용할 기본 스키마.
DEFAULT_JSON_SCHEMAS = [
    {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
        },
        "required": ["name", "age"],
    },
    {"enum": ["red", "green", "blue"]},
    {"type": "number"},
]

VALID_RATE_COLUMNS = [
    {"name": "pattern"},
    {"name": "constraint"},
    {"name": "n_prompts", "unit": "count"},
    {"name": "n_seeds", "unit": "count"},
    {"name": "n_samples", "unit": "count"},
    {"name": "n_matched_eos", "unit": "count"},
    {"name": "n_matched_at_limit", "unit": "count"},
    {"name": "valid_rate", "unit": "ratio"},
    {"name": "n_length_limited", "unit": "count"},
]
JSON_VALID_RATE_COLUMNS = [
    {"name": "schema"},
    {"name": "constraint"},
    {"name": "n_prompts", "unit": "count"},
    {"name": "n_seeds", "unit": "count"},
    {"name": "n_samples", "unit": "count"},
    {"name": "n_matched_eos", "unit": "count"},
    {"name": "n_matched_at_limit", "unit": "count"},
    {"name": "valid_rate", "unit": "ratio"},
    {"name": "n_length_limited", "unit": "count"},
]
INDEX_BUILD_COLUMNS = [
    {"name": "pattern"},
    {"name": "n_states", "unit": "count"},
    {"name": "vocab_size", "unit": "count"},
    {"name": "build_ms", "unit": "ms"},
    {"name": "build_min_ms", "unit": "ms"},
    {"name": "build_max_ms", "unit": "ms"},
]
TPOT_COLUMNS = [
    {"name": "constraint"},
    {"name": "tpot_median_ms", "unit": "ms"},
    {"name": "tpot_min_ms", "unit": "ms"},
    {"name": "tpot_max_ms", "unit": "ms"},
    {"name": "mask_median_ms", "unit": "ms"},
    {"name": "mask_min_ms", "unit": "ms"},
    {"name": "mask_max_ms", "unit": "ms"},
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


_EOS_UNSET = object()


def _resolve_eos_id(tokenizer, eos_id):
    """생성 호출이 EOS 중단을 사용할지 결정한다. 명시적 None은 고정 길이다."""
    if eos_id is _EOS_UNSET:
        return getattr(tokenizer, "eos_id", None) if tokenizer is not None else None
    return eos_id


def _content_ids(new_ids, eos_id):
    """EOS 앞의 토큰만 남긴다. EOS 뒤 토큰은 판정에 사용하지 않는다."""
    content = []
    for token_id in new_ids:
        if eos_id is not None and token_id == eos_id:
            break
        content.append(token_id)
    return content


def _schema_example(schema):
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type")
    if kind == "object":
        return {
            key: _schema_example(value)
            for key, value in schema.get("properties", {}).items()
        }
    return {
        "string": "x",
        "integer": 1,
        "number": 1.5,
        "boolean": True,
    }.get(kind, None)


def _json_prompt(schema, template):
    """고정된 JSON 프롬프트 템플릿에 스키마의 형식과 예를 채운다."""
    if "enum" in schema:
        values = [json.dumps(value, ensure_ascii=False) for value in schema["enum"]]
        format_text = "one of " + ", ".join(values)
    elif schema.get("type") == "object":
        properties = schema.get("properties", {})
        format_text = "an object with " + ", ".join(
            f"{json.dumps(key, ensure_ascii=False)}: "
            f"{json.dumps(value.get('type', 'value'), ensure_ascii=False)}"
            for key, value in properties.items()
        )
    elif schema.get("type") in ("string", "integer", "number", "boolean"):
        format_text = f"a JSON {schema['type']}"
    else:
        format_text = "a JSON value matching " + json.dumps(
            schema, ensure_ascii=False, separators=(",", ":"))
    example = json.dumps(
        _schema_example(schema), ensure_ascii=False, separators=(",", ":"))
    return template.replace("{format}", format_text).replace("{example}", example)


def _make_vocab_index(fsm, model, tokenizer, *, include_eos=True):
    """모델의 실제 token ID와 어휘 크기로 색인을 한 번 구축한다."""
    vocab_ids, vocab = _vocab(tokenizer)
    config = getattr(model, "config", None) or getattr(model, "cfg", None)
    vocab_size = getattr(config, "vocab_size", None)
    eos_id = getattr(tokenizer, "eos_id", None)
    if vocab_size is None:
        highest = vocab_ids + ([eos_id] if eos_id is not None else [])
        vocab_size = max(highest, default=-1) + 1
    device = "cpu"
    if model is not None and hasattr(model, "parameters"):
        device = next(model.parameters()).device
    return build_vocab_index(
        fsm,
        vocab,
        token_ids=vocab_ids,
        eos_id=eos_id if include_eos else None,
        vocab_size=vocab_size,
        device=device,
    )


def generate_stepwise(model, prompt_ids, *, max_new_tokens, sampling, rng,
                      fsm=None, index=None, tok_str=None, timed=False,
                      tokenizer=None, eos_id=_EOS_UNSET):
    """캐시 없는 단계별 생성과 EOS 중단을 처리한다.

    제약 경로는 구축된 상태별 불리언 마스크와 상태×토큰 전이만 조회한다.
    토큰별 전체 어휘 탐색과 스트리밍 디코더는 사용하지 않는다. eos_id를 명시적
    None으로 주면 TPOT의 고정 길이 재생처럼 EOS를 마스크에서 제외한다.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens는 1 이상이어야 한다")
    if fsm is not None and index is None:
        raise ValueError("제약 생성에는 구축된 어휘 색인이 필요하다")
    eos_id = _resolve_eos_id(tokenizer, eos_id)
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
                mask = index.mask(states, device=last.device, include_eos=eos_id is not None)
                if mask.shape != last.shape:
                    raise ValueError("색인 어휘 크기와 모델 로짓 크기가 다르다")
                last = last.masked_fill(~mask, float("-inf"))
            if not torch.isfinite(last).any():
                raise ValueError("현재 FSM 상태에 허용할 토큰이 없다")
            token = int(sample(last, sampling, rng))
            new_ids.append(token)
            if eos_id is not None and token == eos_id:
                break
            if fsm is not None:
                states = index.next_state(states, token)
                if states is None:
                    raise ValueError("허용되지 않은 토큰으로 FSM이 전이됐다")
            if len(new_ids) == max_new_tokens:
                break
            ids = torch.tensor([list(prompt_ids) + new_ids], dtype=torch.long, device=device)
            logits = model(input_ids=ids).logits
            if timed:
                step_ns.append(time.perf_counter_ns() - t0)
    return new_ids, step_ns


def _classify_text(fsm, text: str) -> str:
    """데코드된 글자열을 FSM으로 옮겨 판정 분류를 돌려준다.

    - "match": 끝 상태에서 수락(형식 일치).
    - "died": 글자 중간에 FSM이 죽은 불일치(형식이 영원히 완성될 수 없다).
    - "length_limited": 끝 상태에서 살아 있지만 미수락. 길이 한도에 도달했지만
      형식이 완성되지 않은 출력이다(F199 결정 1: 제약을 켜도 불일치로 센다).
    """
    states = fsm.start
    for ch in text:
        states = step_fsm(fsm, states, ch)
        if states is None:
            return "died"
    return "match" if is_accept(fsm, states) else "length_limited"


def _text_valid(fsm, text: str) -> bool:
    """데코드된 글자열을 FSM으로 옮겨 수락 여부로 판정한다."""
    return _classify_text(fsm, text) == "match"


def valid_rate_table(regex: str, *, prompts: int = VALID_RATE_MIN_PROMPTS,
                     seeds: int = VALID_RATE_MIN_SEEDS,
                     max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                     threads: int = DEFAULT_THREADS) -> dict:
    """EOS로 끝난 일치와 길이 한도 일치를 구분한 형식 일치율 표.

    valid_rate는 n_matched_eos / n_samples만 사용한다. EOS 없이 길이 한도에
    도달한 샘플은 n_length_limited에 넣고, 그중 형식이 맞는 샘플만
    n_matched_at_limit에 넣는다. 두 제약 경로는 같은 프롬프트·시드 쌍을 쓴다.
    """
    if prompts < VALID_RATE_MIN_PROMPTS:
        raise ValueError(
            f"프롬프트 수는 {VALID_RATE_MIN_PROMPTS} 이상이어야 한다(받은 것: {prompts})")
    if seeds < VALID_RATE_MIN_SEEDS:
        raise ValueError(
            f"시드 수는 {VALID_RATE_MIN_SEEDS} 이상이어야 한다(받은 것: {seeds})")
    if prompts > len(VALID_RATE_PROMPTS):
        raise ValueError(
            f"정의된 프롬프트는 {len(VALID_RATE_PROMPTS)}개다(받은 것: {prompts})")
    with pinned_threads(threads):
        model, tokenizer = _load_model()
        vocab_ids, vocab = _vocab(tokenizer)
        tok_str = dict(zip(vocab_ids, vocab))
        fsm = compile_fsm(regex)
        index = _make_vocab_index(fsm, model, tokenizer)
        eos_id = getattr(tokenizer, "eos_id", None)

        rows = []
        for constraint in ("unconstrained", "constrained"):
            matched_eos = 0
            matched_at_limit = 0
            n_length_limited = 0
            for prompt_text in VALID_RATE_PROMPTS[:prompts]:
                prompt_ids = tokenizer.encode(prompt_text)
                for seed in range(seeds):
                    new_ids, _step_ns = generate_stepwise(
                        model, prompt_ids, max_new_tokens=max_new_tokens,
                        sampling=SamplingConfig(temperature=VALID_RATE_TEMPERATURE),
                        rng=Mulberry32(seed),
                        fsm=fsm if constraint == "constrained" else None,
                        index=index if constraint == "constrained" else None,
                        tok_str=tok_str, tokenizer=tokenizer, eos_id=eos_id,
                    )
                    ended_eos = bool(
                        eos_id is not None and new_ids and new_ids[-1] == eos_id)
                    at_limit = len(new_ids) >= max_new_tokens
                    if not ended_eos and at_limit:
                        n_length_limited += 1
                    verdict = _classify_text(
                        fsm, tokenizer.decode(_content_ids(new_ids, eos_id)))
                    if verdict == "match":
                        if ended_eos:
                            matched_eos += 1
                        elif at_limit:
                            matched_at_limit += 1
            n_samples = prompts * seeds
            rows.append([
                regex, constraint, prompts, seeds, n_samples, matched_eos,
                matched_at_limit, round(matched_eos / n_samples, 4), n_length_limited,
            ])
        meta = thread_metadata(threads)
    return {"columns": VALID_RATE_COLUMNS, "rows": rows, "meta": meta}


def _json_length_limited(fsm, text: str) -> bool:
    """JSON 파싱 실패가 길이 한도에서 끝난 스키마 접두사인지 판정한다.

    이 함수는 n_length_limited 집계에만 쓴다. FSM이 죽은 텍스트는 malformed
    mismatch이고, 끝 상태가 살아 있지만 accept 상태에 닿지 않은 텍스트는
    더 이어 쓸 수 있는 불완전한 접두사다. FSM 수락 여부로 JSON 일치를 판정하지
    않는다; 일치 여부는 아래 _classify_json_text의 독립 검사로만 정한다.
    """
    states = fsm.start
    for ch in text:
        states = step_fsm(fsm, states, ch)
        if states is None:
            return False
    return states.isdisjoint(fsm.accept)


def _classify_json_text(schema: dict, fsm, text: str) -> str:
    """JSON 출력을 match·length_limited·mismatch로 분류한다.

    match는 json.loads와 mie.schema.validate_instance가 모두 통과할 때만
    반환한다. 파싱 실패 때만 스키마 FSM을 접두사 분류에 사용하고, 변환한
    정규식이나 FSM 수락 여부를 일치 판정에 재사용하지 않는다.
    """
    try:
        try:
            value = json.loads(text, parse_float=decimal.Decimal)
        except decimal.InvalidOperation:
            value = json.loads(text, parse_float=_parse_json_float)
    except (ValueError, decimal.DecimalException):
        if _json_length_limited(fsm, text):
            return "length_limited"
        return "mismatch"
    try:
        validate_instance(schema, value)
    except SchemaError:
        return "mismatch"
    return "match"


def json_valid_rate_table(schemas: list[dict] | None = None, *,
                          prompts: int = VALID_RATE_MIN_PROMPTS,
                          seeds: int = VALID_RATE_MIN_SEEDS,
                          max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                          threads: int = DEFAULT_THREADS) -> dict:
    """스키마와 제약 유무별 JSON 유효율 표.

    각 스키마·각 제약 경로는 고정된 JSON 프롬프트 8개와 시드 5개를 사용한다.
    유효성 판정은 EOS 앞의 텍스트에 대해서만 json.loads와 독립 검사기를 쓰고,
    valid_rate는 EOS로 끝난 일치만 센다. 길이 한도에 도달한 샘플은
    n_length_limited에 포함하고, 이때 독립 검사를 통과한 경우는
    n_matched_at_limit에 따로 기록한다.
    """
    if prompts < VALID_RATE_MIN_PROMPTS:
        raise ValueError(
            f"프롬프트 수는 {VALID_RATE_MIN_PROMPTS} 이상이어야 한다(받은 것: {prompts})")
    if seeds < VALID_RATE_MIN_SEEDS:
        raise ValueError(
            f"시드 수는 {VALID_RATE_MIN_SEEDS} 이상이어야 한다(받은 것: {seeds})")
    if prompts > len(JSON_VALID_RATE_PROMPTS):
        raise ValueError(
            f"정의된 JSON 프롬프트는 {len(JSON_VALID_RATE_PROMPTS)}개다(받은 것: {prompts})")
    schemas = DEFAULT_JSON_SCHEMAS if schemas is None else schemas
    with pinned_threads(threads):
        model, tokenizer = _load_model()
        vocab_ids, vocab = _vocab(tokenizer)
        tok_str = dict(zip(vocab_ids, vocab))
        eos_id = getattr(tokenizer, "eos_id", None)
        rows = []
        for schema in schemas:
            fsm = compile_schema(schema)
            index = _make_vocab_index(fsm, model, tokenizer)
            prompt_ids = [
                tokenizer.encode(_json_prompt(schema, template))
                for template in JSON_VALID_RATE_PROMPTS[:prompts]
            ]
            schema_text = json.dumps(
                schema, ensure_ascii=False, separators=(",", ":"))
            for constraint in ("unconstrained", "constrained"):
                matched_eos = 0
                matched_at_limit = 0
                n_length_limited = 0
                for ids in prompt_ids:
                    for seed in range(seeds):
                        new_ids, _step_ns = generate_stepwise(
                            model, ids, max_new_tokens=max_new_tokens,
                            sampling=SamplingConfig(temperature=VALID_RATE_TEMPERATURE),
                            rng=Mulberry32(seed),
                            fsm=fsm if constraint == "constrained" else None,
                            index=index if constraint == "constrained" else None,
                            tok_str=tok_str, tokenizer=tokenizer, eos_id=eos_id,
                        )
                        ended_eos = bool(
                            eos_id is not None and new_ids and new_ids[-1] == eos_id)
                        at_limit = len(new_ids) >= max_new_tokens
                        if not ended_eos and at_limit:
                            n_length_limited += 1
                        text = tokenizer.decode(_content_ids(new_ids, eos_id))
                        verdict = _classify_json_text(schema, fsm, text)
                        if verdict == "match":
                            if ended_eos:
                                matched_eos += 1
                            elif at_limit:
                                matched_at_limit += 1
                n_samples = prompts * seeds
                rows.append([
                    schema_text, constraint, prompts, seeds, n_samples,
                    matched_eos, matched_at_limit, round(matched_eos / n_samples, 4),
                    n_length_limited,
                ])
        meta = thread_metadata(threads)
    return {"columns": JSON_VALID_RATE_COLUMNS, "rows": rows, "meta": meta}


def index_build_table(patterns: list[str] | None = None, *,
                      rounds: int = DEFAULT_ROUNDS,
                      threads: int = DEFAULT_THREADS) -> dict:
    """패턴별 어휘 색인 구축 시간 표(F199 결정 3).

    행: [pattern, n_states, vocab_size, build_ms, build_min_ms, build_max_ms].
    build_ms는 회차 중앙값이다(등록 계약 `--main build_ms` 유지). n_states는
    색인에 들어간 DFA 상태 수이고 vocab_size는 전체 디코드 어휘 크기다. 구축은
    전체 어휘(모델 토크나이저의 모든 토큰)에 대해 한 번이고, 패턴마다 rounds회
    재고 표에 회차 중앙값·최솟값·최댓값을 낸다.
    """
    if rounds < 1:
        raise ValueError(f"회차 수는 1 이상이어야 한다(받은 것: {rounds})")
    with pinned_threads(threads):
        from mie.models import snapshot
        from mie.tokenizer import Tokenizer

        tokenizer = Tokenizer.from_pretrained(snapshot(DEFAULT_MODEL))
        vocab_ids, vocab = _vocab(tokenizer)
        patterns = DEFAULT_PATTERNS if patterns is None else patterns
        rows = []
        for pattern in patterns:
            fsm = compile_fsm(pattern)
            build_ms: list[float] = []
            for _ in range(rounds):
                t0 = time.perf_counter_ns()
                eos_id = getattr(tokenizer, "eos_id", None)
                highest = vocab_ids + ([eos_id] if eos_id is not None else [])
                index = build_vocab_index(
                    fsm, vocab, token_ids=vocab_ids, eos_id=eos_id,
                    vocab_size=max(highest, default=-1) + 1,
                )
                build_ms.append((time.perf_counter_ns() - t0) / 1e6)
            rows.append([pattern, len(index.states), len(vocab),
                         round(statistics.median(build_ms), 3),
                         round(min(build_ms), 3), round(max(build_ms), 3)])
        meta = thread_metadata(threads)
    return {"columns": INDEX_BUILD_COLUMNS, "rows": rows, "meta": meta}


def _replay_stepwise(model, prompt_ids, token_ids, *, fsm=None, index=None,
                     tok_str=None, timed=False, tokenizer=None):
    """고정된 토큰열을 색인 조회만으로 재생하고 마스크 시간을 따로 잰다.

    TPOT는 EOS를 제외하고 고정 길이 토큰열을 사용한다. 모델 forward는 전체
    단계 시간에만 포함한다. 마스크 시간에는 상태의 마스크 조회와 masked_fill
    적용만 넣으며, 다음 상태로 옮기는 index.next_state 조회는 포함하지 않는다.
    """
    if fsm is not None and index is None:
        raise ValueError("재생에는 구축된 어휘 색인이 필요하다")
    device = next(model.parameters()).device
    prompt = list(prompt_ids)
    ids = torch.tensor([prompt], dtype=torch.long, device=device)
    step_ns: list[int] = []
    mask_ns: list[int] = []
    states = fsm.start if fsm is not None else None
    with torch.no_grad():
        logits = model(input_ids=ids).logits
        for j in range(len(token_ids)):
            t0 = time.perf_counter_ns() if timed else 0
            if fsm is not None:
                tm0 = time.perf_counter_ns() if timed else 0
                last = logits[0, -1]
                mask = index.mask(states, device=last.device, include_eos=False)
                last = last.masked_fill(~mask, float("-inf"))
                if timed and j < len(token_ids) - 1:
                    # 마지막 토큰은 다음 forward가 없으므로 TPOT 단계 표본에 넣지 않는다.
                    mask_ns.append(time.perf_counter_ns() - tm0)
                states = index.next_state(states, token_ids[j])
                if states is None:
                    raise ValueError("재생 토큰열이 FSM 전이를 위반했다")
            if j == len(token_ids) - 1:
                break
            ids = torch.tensor([prompt + list(token_ids[: j + 1])],
                               dtype=torch.long, device=device)
            logits = model(input_ids=ids).logits
            if timed:
                step_ns.append(time.perf_counter_ns() - t0)
    return step_ns, mask_ns


def tpot_table(trace_path: Path, *, limit: int = 4,
               max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
               regex: str = "[0-9]+", rounds: int = DEFAULT_ROUNDS,
               threads: int = DEFAULT_THREADS) -> dict:
    """같은 고정 길이 토큰열을 재생한 TPOT와 마스크 전용 시간 표.

    참조는 EOS를 제외한 제약 생성으로 만들고, 양쪽은 그 토큰열을 그대로 재생한다.
    마스크 시간에는 모델 forward를 넣지 않고 제약 유무 순서는 회차마다 바꾼다.
    """
    if rounds < 1:
        raise ValueError(f"회차 수는 1 이상이어야 한다(받은 것: {rounds})")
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
        # TPOT는 고정 길이이므로 EOS를 색인과 마스크에서 제외한다.
        index = _make_vocab_index(fsm, model, tokenizer, include_eos=False)

        refs = []
        for prompt_ids in prompts:
            new_ids, _step_ns = generate_stepwise(
                model, prompt_ids, max_new_tokens=max_new_tokens,
                sampling=SamplingConfig(temperature=0.0), rng=Mulberry32(0),
                fsm=fsm, index=index, tok_str=tok_str,
                tokenizer=tokenizer, eos_id=None,
            )
            ref = _content_ids(new_ids, None)
            if len(ref) != max_new_tokens:
                raise ValueError("TPOT 참조 토큰열이 고정 길이가 아니다")
            refs.append(ref)

        tpot_rounds = {"unconstrained": [], "constrained": []}
        mask_rounds: list[float] = []
        n_steps = 0
        for round_index in range(rounds):
            order = (("unconstrained", "constrained") if round_index % 2 == 0
                     else ("constrained", "unconstrained"))
            for side in order:
                constrained = side == "constrained"
                steps: list[int] = []
                masks: list[int] = []
                for prompt_ids, ref in zip(prompts, refs):
                    step_ns, mask_ns = _replay_stepwise(
                        model, prompt_ids, ref,
                        fsm=fsm if constrained else None,
                        index=index if constrained else None,
                        tok_str=tok_str, timed=True,
                    )
                    steps.extend(step_ns)
                    masks.extend(mask_ns)
                n_steps = len(steps)
                tpot_rounds[side].append(statistics.median(steps) / 1e6)
                if constrained:
                    mask_rounds.append(statistics.median(masks) / 1e6)
        rows = []
        for side in ("unconstrained", "constrained"):
            tpot = tpot_rounds[side]
            if side == "constrained":
                mask = mask_rounds
                mask_cells = [round(statistics.median(mask), 3),
                              round(min(mask), 3), round(max(mask), 3)]
            else:
                mask_cells = [0.0, 0.0, 0.0]
            rows.append([side, round(statistics.median(tpot), 3),
                         round(min(tpot), 3), round(max(tpot), 3),
                         *mask_cells, n_steps])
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
    mode.add_argument("--json-valid-rate", action="store_true",
                      help="JSON 스키마별 독립 유효성 검사 일치율 표")
    mode.add_argument("--index-build", action="store_true",
                      help="패턴별 어휘 색인 구축 시간 표")
    mode.add_argument("--tpot", action="store_true",
                      help="제약 유무별 TPOT 표(--trace 필요)")
    parser.add_argument("--regex", default="[0-9]+", help="제약 정규식(기본 [0-9]+)")
    parser.add_argument("--prompts", type=int, default=VALID_RATE_MIN_PROMPTS,
                        help=f"--valid-rate·--json-valid-rate의 서로 다른 프롬프트 수"
                             f"({VALID_RATE_MIN_PROMPTS} 이상, 기본 {VALID_RATE_MIN_PROMPTS})")
    parser.add_argument("--seeds", type=int, default=VALID_RATE_MIN_SEEDS,
                        help=f"--valid-rate·--json-valid-rate의 시드 수"
                             f"({VALID_RATE_MIN_SEEDS} 이상, 기본 {VALID_RATE_MIN_SEEDS})")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS,
                        help=f"요청당 생성 토큰 수(기본 {DEFAULT_MAX_NEW_TOKENS})")
    parser.add_argument("--trace", type=Path, default=None, help="--tpot의 트레이스 JSONL")
    parser.add_argument("--limit", type=int, default=4, help="--tpot의 요청 수")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS,
                        help=f"--tpot·--index-build의 내부 회차 수(기본 {DEFAULT_ROUNDS}). "
                             "회차마다 제약 유무 순서를 바꾸고 같은 토큰열을 재생한다")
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

    if args.prompts < VALID_RATE_MIN_PROMPTS:
        parser.error(f"--prompts는 {VALID_RATE_MIN_PROMPTS} 이상이어야 한다"
                     f"(받은 것: {args.prompts})")
    if args.seeds < VALID_RATE_MIN_SEEDS:
        parser.error(f"--seeds는 {VALID_RATE_MIN_SEEDS} 이상이어야 한다"
                     f"(받은 것: {args.seeds})")
    if args.prompts > len(VALID_RATE_PROMPTS):
        parser.error(f"--prompts는 정의된 프롬프트 수 {len(VALID_RATE_PROMPTS)} 이하여야 한다"
                     f"(받은 것: {args.prompts})")
    if args.rounds < 1:
        parser.error(f"--rounds는 1 이상이어야 한다(받은 것: {args.rounds})")
    if args.max_new_tokens < 1:
        parser.error(f"--max-new-tokens는 1 이상이어야 한다(받은 것: {args.max_new_tokens})")
    if args.tpot:
        if args.trace is None:
            parser.error("--tpot에는 --trace가 필요하다")
        if not args.trace.is_file():
            parser.error(f"트레이스 파일이 없다: {args.trace}")
        if args.limit < 1:
            parser.error(f"--limit은 1 이상이어야 한다(받은 것: {args.limit})")
    if not args.json_valid_rate:
        try:
            compile_fsm(args.regex)
        except ValueError as e:
            parser.error(f"--regex를 FSM으로 만들 수 없다: {e}")

    try:
        if args.valid_rate:
            table = valid_rate_table(args.regex, prompts=args.prompts,
                                     seeds=args.seeds,
                                     max_new_tokens=args.max_new_tokens,
                                     threads=args.threads)
        elif args.json_valid_rate:
            table = json_valid_rate_table(
                schemas=None, prompts=args.prompts, seeds=args.seeds,
                max_new_tokens=args.max_new_tokens, threads=args.threads)
        elif args.index_build:
            table = index_build_table(threads=args.threads, rounds=args.rounds)
        else:
            table = tpot_table(args.trace, limit=args.limit,
                               max_new_tokens=args.max_new_tokens, regex=args.regex,
                               rounds=args.rounds, threads=args.threads)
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
    if args.json_valid_rate and args.json and table["rows"]:
        # stdout.value는 반올림한 행 비율의 평균이 아니라 모든 행의 총계다.
        names = [column["name"] for column in JSON_VALID_RATE_COLUMNS]
        matched_col = names.index("n_matched_eos")
        samples_col = names.index("n_samples")
        total_matched = sum(row[matched_col] for row in table["rows"])
        total_samples = sum(row[samples_col] for row in table["rows"])
        table["value"] = total_matched / total_samples if total_samples else 0.0
    _print_table(table, args.json, args.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())