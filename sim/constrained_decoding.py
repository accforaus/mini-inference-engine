"""ch14 벡터 생성 모듈: 작은 가상 어휘의 상태별 허용 토큰과 마스크 전후 확률.

숫자는 mie.constrained_decoding(파이썬 구현)이 계산한다. 사이트
constrainedDecoding.ts(stepFsm·allowedTokens·applyMask)와 같은 수치를
대조하기 위한 것이다. case 키는 종류를 가른다:
- allowed_tokens: 패턴·어휘·걸음 글자열을 넣으면 시작 상태와 걸음 뒤 상태의
  허용 토큰 index 목록을 기대값으로 둔다(정수라 정확 일치).
- apply_mask: 로짓과 허용 집합을 넣으면 -inf는 null로 적힌 마스킹 로짓을
  기대값으로 둔다(실수라 FLOAT_TOLERANCE).
"""

import torch

from mie.constrained_decoding import allowed_tokens, apply_mask, compile_fsm, step_fsm

# (이름, 패턴, 어휘, 걸음 글자열). 걸음은 시작 상태에서 차례로 옮긴 글자다.
ALLOWED_CASES = [
    ("allowed-digits-plus", "[0-9]+", ["0", "12", "a", " 5", "x0"], ["1", "5"]),
    ("allowed-ab-empty-token", "ab", ["", "a", "b", "ab", "c"], ["a"]),
    ("allowed-alternation", "yes|no", ["yes", "no", "y", "n"], ["y"]),
]

# (이름, 로짓, 허용 집합). 재정규화·균일 분포·단일 토큰을 담는다.
MASK_CASES = [
    ("mask-renormalize", [2.0, 1.0, 0.5, 0.0, -1.0], [0, 2]),
    ("mask-uniform-half", [0.0, 0.0, 0.0, 0.0], [1, 3]),
    ("mask-single", [1.0, 2.0, 3.0], [1]),
]


def allowed_case(name: str, pattern: str, vocab: list[str], steps: list[str]) -> dict:
    """상태별 허용 토큰 case. expected.allowed[k]는 걸음 k개 뒤 상태의 목록."""
    fsm = compile_fsm(pattern)
    states = fsm.start
    allowed = [allowed_tokens(fsm, states, vocab)]
    for ch in steps:
        states = step_fsm(fsm, states, ch)
        allowed.append(allowed_tokens(fsm, states, vocab))
    return {
        "name": name,
        "case": "allowed_tokens",
        "input": {"pattern": pattern, "vocab": vocab, "steps": steps},
        "expected": {"allowed": allowed},
        "tolerance": {"abs": 0, "rel": 0},
    }


def mask_case(name: str, logits: list[float], allowed: list[int], json_logits) -> dict:
    """마스크 재정규화 case. expected.logits는 -inf가 null로 적힌 마스킹 로짓."""
    masked = apply_mask(torch.tensor(logits, dtype=torch.float64), allowed)
    return {
        "name": name,
        "case": "apply_mask",
        "input": {"logits": logits, "allowed": allowed},
        "expected": {"logits": json_logits(masked)},
    }