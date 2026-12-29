"""ch14 JSON 스키마 부분집합 → 컴팩트 JSON 정규식 변환과 독립 검사기(티켓 F199 결정 4·6).

변환 규칙 출처: dottxt-ai/outlines-core 고정 커밋
116a7c381b446814fdfc9b2b28bea7ca4f900aae(Apache License 2.0,
"Copyright 2023- The Outlines developers")의 src/json_schema/parsing.rs와
src/json_schema/types.rs. 이 모듈은 그 코드를 복사하지 않고 같은 언어로
직접 작성했다.

지원하는 스키마(이 lab의 부분집합):
- 스칼라 ``type``: "string", "integer", "number", "boolean"("null"은 거부).
- 객체 ``type``: "object" + ``properties`` + 선택 ``required``.
- 스칼라 ``enum``: 문자열·정수·불리언·유한 실수 값만, 다른 키워드와 함께 쓸 수 없다.
- 지원하지 않는 키워드($ref, anyOf, 배열, 중첩 객체, additionalProperties,
  const, 길이·범위 제약 등)와 잘못된 스키마는 모두 SchemaError로 거부한다.

출력 정규식은 컴팩트 JSON 형식만 생성 제약으로 받는다: 문자열 밖 공백은 어디에
없고, 문자열 안의 공백은 그대로 허용한다. 문자열 내부는 RFC 8259 §7을 따른다:
이스케이프 없는 따옴표·역슬래시·제어 문자(U+0000~U+001F)를 거부하고, JSON
이스케이프(\\" \\\\ \\/ \\b \\f \\n \\r \\t \\uXXXX)와 리터럴 유니코드(DEL 포함)를
받는다. outlines-core의 STRING_INNER와 달리 \\uXXXX 이스케이프를 받고 DEL을
거부하지 않는다(이 lab 계약이 명시한다).

숫자는 outlines-core의 INTEGER·NUMBER와 같은 언어다: 정수 ``-?(0|[1-9][0-9]*)``
(앞자리 0 거부), 숫자는 지수 부호 필수(``[eE][-+][0-9]+``). RFC 8259는 지수
부호를 선택으로 두지만 outlines-core를 따랐다.

객체 키는 ``properties`` 선언 순서를 유지하며 추가 키와 순서 변경을 거부한다.
필수 키와 선택 키의 출력 순서: 선언 순서 중 마지막 필수 키를 쉼표 없는 기준
(앵커)으로 둔다. 그 앞의 키는 뒤에 쉼표를 붙이고(선택 키는 ``(...,)?`` 그룹
안), 그 뒤의 키는 앞에 쉼표를 붙인다(선택 키는 ``(,...)?`` 그룹 안). 필수 키가
하나도 없으면 "마지막으로 나오는 키"별 가지와 빈 객체를 잇는 합으로 만든다.

``validate_instance``는 정규식·FSM을 쓰지 않는 독립 검사다(결정 6):
json.loads가 만든 값의 의미 일관성(타입·키 집합과 순서·enum 소속)만 본다.
형식(컴팩트 여부·이스케이프·앞자리 0 등)은 변환 정규식 경계가 맡는다. 그래서
같은 스키마라도 정규식은 거부하지만 검사기는 받는 텍스트가 있다(문서화된
편차): 공백 형식, 키·enum 문자열의 \\u-이스케이프 형식, 중복 키 텍스트가 접힌
값, 지수 부호가 없는 숫자, integer 타입의 값 1.0(enum 소속은 별도 규칙).
반대로 정규식이 받는 텍스트는 검사기도 받아야 한다(건전성: 변환이 거짓말하지
않는다).

상한은 한 곳에 정의한다: MAX_SCHEMA_BYTES(스키마의 컴팩트 JSON UTF-8 바이트
수), MAX_OBJECT_KEYS(properties 키 수), MAX_ENUM_VALUES(enum 값 수),
MAX_DFA_STATES(DFA 상태 수). DFA 상태 상한은 변환 정규식을 결정화한 뒤
도달 가능한 DFA 상태 수(필요한 동등 클래스로 나눈 알파벳 위의 부분 집합
구성, 어휘 불필요)에 적용하고, schema_to_regex와 compile_schema 모두에서
초과를 거부한다(계획: 변환과 HTTP 모두에서 거부). 어휘 기준 DFA 상태 수
(색인 구축 표의 n_states 열)는 측정 경로(bench)의 지표로 남는다.
"""

from __future__ import annotations

import json
import math
from decimal import Decimal, InvalidOperation

from mie.constrained_decoding import (
    FSMError,
    _count_reachable_dfa_states,
    compile_fsm,
)

__all__ = [
    "SchemaError",
    "schema_to_regex",
    "compile_schema",
    "validate_instance",
    "MAX_SCHEMA_BYTES",
    "MAX_OBJECT_KEYS",
    "MAX_ENUM_VALUES",
    "MAX_DFA_STATES",
]


class SchemaError(ValueError):
    """스키마가 이 부분집합에 없거나 상한을 넘을 때."""


# ── 상한(한 곳 정의) ───────────────────────────────────────────────────────
MAX_SCHEMA_BYTES = 4096
MAX_OBJECT_KEYS = 8
MAX_ENUM_VALUES = 16
MAX_DFA_STATES = 256

# ── 변환 정규식 조각(출처: outlines-core types.rs의 같은 언어) ─────────────
# 문자열 내부는 세 갈래: 이스케이프 없는 안전한 글자(RFC 8259 §7: 따옴표
# 0x22·역슬래시 0x5C·제어 문자 0x00~0x1F 제외, DEL은 포함), 두 글자 이스케이프,
# \uXXXX 이스케이프. 큰 범위는 문자 집합이 아니라 범위 predicate로 옮기므로
# FSM 확장이 필요하다(mie.constrained_decoding의 범위·\u 이스케이프).
_STRING_SAFE_CLASS = (
    r"[\u0020-\u0021\u0023-\u005B\u005D-\U0010FFFF]")
# 클래스 안에서 따옴표는 일반 글자다(이스케이프 불필요): ["\\/bfnrt]
_STRING_ESCAPE_ALT = r'\\["\\/bfnrt]'
_STRING_UNICODE_ALT = r"\\u[0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]"
_STRING_REGEX = '"' + "(" + "|".join(
    (_STRING_SAFE_CLASS, _STRING_ESCAPE_ALT, _STRING_UNICODE_ALT)) + ')*"'
_INTEGER_REGEX = "-?(0|[1-9][0-9]*)"
_NUMBER_REGEX = "(-?(0|[1-9][0-9]*))(\\.[0-9]+)?([eE][-+][0-9]+)?"
_BOOLEAN_REGEX = "(true|false)"

_SCALAR_REGEXES = {
    "string": _STRING_REGEX,
    "integer": _INTEGER_REGEX,
    "number": _NUMBER_REGEX,
    "boolean": _BOOLEAN_REGEX,
}

_ALLOWED_KEYWORDS = frozenset({"type", "properties", "required", "enum"})
_TYPES = frozenset({"string", "integer", "number", "boolean", "object"})
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")

# 리터럴 텍스트를 이 FSM 부분집합 정규식으로 옮길 때의 글자 분류:
# - 역슬래시 이스케이프로 보호하는 글자(_LITERAL_ESCAPES에 있는 것들).
# - 이스케이프 원자·짧은 클래스 표현이 파서에 없어 한 글자 클래스로 감싼 글자:
#   '['는 클러스 시작, '$'·'{'는 앵커·반복 기호로 해석되므로 리터럴로 쓸 수 없다.
_REGEX_LITERAL_ESCAPE_CHARS = frozenset(".+*?()|\\^-")
_REGEX_CLASS_WRAP_CHARS = frozenset("[$[{")


# ── 스키마 검증 ────────────────────────────────────────────────────────────

def _validate_schema(schema):
    if not isinstance(schema, dict):
        raise SchemaError("스키마는 JSON 객체여야 한다")
    try:
        size = len(json.dumps(schema, ensure_ascii=False,
                              separators=(",", ":")).encode("utf-8"))
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"스키마를 JSON으로 직렬화할 수 없다: {exc}") from exc
    if size > MAX_SCHEMA_BYTES:
        raise SchemaError(
            f"스키마가 {size}바이트로 상한 {MAX_SCHEMA_BYTES}바이트를 넘는다")
    unknown = set(schema) - _ALLOWED_KEYWORDS
    if unknown:
        raise SchemaError(
            f"지원하지 않는 키워드: {sorted(unknown, key=str)!r}")
    if "enum" in schema:
        _validate_enum(schema)
        return
    if "type" not in schema:
        raise SchemaError("스키마에 type 또는 enum이 있어야 한다")
    kind = schema["type"]
    if not isinstance(kind, str) or kind not in _TYPES:
        raise SchemaError(f"지원하지 않는 type: {kind!r}")
    if kind == "object":
        _validate_object(schema)
    elif "properties" in schema or "required" in schema:
        raise SchemaError("properties·required는 object type에서만 쓴다")


def _validate_enum(schema):
    if len(schema) != 1:
        raise SchemaError("enum은 다른 키워드와 함께 쓸 수 없다")
    values = schema["enum"]
    if not isinstance(values, list) or not values:
        raise SchemaError("enum은 비어 있지 않은 목록이어야 한다")
    if len(values) > MAX_ENUM_VALUES:
        raise SchemaError(
            f"enum 값이 {len(values)}개로 상한 {MAX_ENUM_VALUES}개를 넘는다")
    for value in values:
        if (isinstance(value, bool) or isinstance(value, str)
                or isinstance(value, int)):
            continue
        if isinstance(value, float) and math.isfinite(value):
            continue
        raise SchemaError(f"지원하지 않는 enum 값: {value!r}")


def _validate_object(schema):
    if "properties" not in schema:
        raise SchemaError("object type에는 properties가 있어야 한다")
    properties = schema["properties"]
    if not isinstance(properties, dict) or not properties:
        raise SchemaError("properties는 비어 있지 않은 객체여야 한다")
    if len(properties) > MAX_OBJECT_KEYS:
        raise SchemaError(
            f"키가 {len(properties)}개로 상한 {MAX_OBJECT_KEYS}개를 넘는다")
    for key, sub in properties.items():
        if not isinstance(key, str):
            raise SchemaError("property 이름은 문자열이어야 한다")
        if not isinstance(sub, dict):
            raise SchemaError(f"property {key!r}의 스키마가 객체가 아니다")
        if sub.get("type") == "object":
            raise SchemaError(f"중첩 객체는 지원하지 않는다: {key!r}")
        _validate_schema(sub)
    if "required" in schema:
        required = schema["required"]
        if (not isinstance(required, list)
                or any(not isinstance(item, str) for item in required)):
            raise SchemaError("required는 문자열 목록이어야 한다")
        if len(set(required)) != len(required):
            raise SchemaError("required에 중복 키가 있다")
        missing = [item for item in required if item not in properties]
        if missing:
            raise SchemaError(f"required의 키가 properties에 없다: {missing!r}")


# ── 변환: 스키마 → 컴팩트 JSON 정규식 ──────────────────────────────────────

def _json_text(text):
    """문자열 한 개의 JSON 텍스트 안쪽(따옴표 제외)을 이스케이프해 만들어낸다.

    따옴표·역슬래시·제어 문자(0x00~0x1F)만 이스케이프한다: DEL(0x7F)과 리터럴
    유니코드는 그대로 둔다(변환 정규식의 문자 내부 클래스와 같은 경계).
    """
    out = []
    for ch in text:
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return "".join(out)


def _regex_escape(text):
    """리터럴 텍스트를 이 FSM 부분집합의 정규식으로 옮긴다."""
    out = []
    for ch in text:
        if ch in _REGEX_LITERAL_ESCAPE_CHARS:
            out.append("\\" + ch)
        elif ch in _REGEX_CLASS_WRAP_CHARS:
            out.append("[" + ch + "]")
        else:
            out.append(ch)
    return "".join(out)


def _json_literal_regex(text):
    """enum·objects key 리터럴에 JSON의 짧은 이스케이프 대안을 붙인다.

    비ASCII 리터럴은 기존처럼 Literal form만 받는다(문서화된 편차 유지).
    백스페이스·폼피드와 슬래시는 canonical \\u 형식뿐 아니라 \\b·\\f·\\/도 받는다.
    """
    out = []
    for ch in text:
        if ch == "\b":
            out.append(r"(\\u0008|\\b)")
        elif ch == "\f":
            out.append(r"(\\u000c|\\f)")
        elif ch == "/":
            out.append(r"(/|\\/)")
        else:
            out.append(_regex_escape(_json_text(ch)))
    return "".join(out)


def _key_regex(key):
    return '"' + _json_literal_regex(key) + '"'


def _enum_value_regex(value):
    if isinstance(value, str):
        return '"' + _json_literal_regex(value) + '"'
    if isinstance(value, bool):
        return "true" if value else "false"
    # 정수·유한 실수: 표준 JSON 텍스트를 리터럴로 옮긴다.
    return _regex_escape(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _scalar_regex(schema):
    if "enum" in schema:
        return "(" + "|".join(_enum_value_regex(v)
                              for v in schema["enum"]) + ")"
    return _SCALAR_REGEXES[schema["type"]]


def _object_regex(schema):
    properties = schema["properties"]
    required = schema.get("required")
    # 키+콜론+값: 키는 리터럴 텍스트(이스케이프 형식 텍스트는 거부), 값은 부분집합 정규식.
    # 여는 중괄호는 파서가 반복 기호로 해석하는 글자라 한 글자 클래스로 옮긴다.
    pairs = [(key, _key_regex(key) + ":" + _scalar_regex(properties[key]))
             for key in properties]
    if not required:
        # 선택 키만 있는 객체: "마지막으로 나오는 키"별 가지의 합에 빈 객체.
        branches = []
        for i in range(len(pairs)):
            head = "".join(f"({pattern},)?" for _, pattern in pairs[:i])
            branches.append(head + pairs[i][1])
        return "[{](" + "|".join(branches) + ")?}"
    required_set = set(required)
    last = max(i for i, (key, _) in enumerate(pairs) if key in required_set)
    parts = []
    for i, (key, pattern) in enumerate(pairs):
        optional = key not in required_set
        if i < last:
            parts.append(f"({pattern},)?" if optional else pattern + ",")
        elif i == last:
            parts.append(pattern)
        else:
            parts.append(f"(,{pattern})?" if optional else "," + pattern)
    return "[{]" + "".join(parts) + "}"


def _check_dfa_state_limit(regex):
    """변환 정규식의 도달 DFA 상태 수가 MAX_DFA_STATES를 넘으면 SchemaError.

    NFA 상태 수가 아니라 결정화 후 도달 가능한 DFA 상태 수를 센다
    (_count_reachable_dfa_states: 어휘 없이도 전체 알파벳에 대한 수이고,
    상한을 넘는 순간 계산을 멈춘다).
    """
    try:
        fsm = compile_fsm(regex)
    except FSMError as exc:
        raise SchemaError(f"변환 정규식을 FSM으로 만들 수 없다: {exc}") from exc
    try:
        _count_reachable_dfa_states(fsm, MAX_DFA_STATES)
    except FSMError as exc:
        raise SchemaError(f"스키마의 DFA 상태 수 상한 초과: {exc}") from exc


def schema_to_regex(schema):
    """스키마를 컴팩트 JSON 전용 정규식 문자열로 변환한다. 잘못된 스키마는 SchemaError.

    MAX_DFA_STATES 상한도 여기서 검사한다: 변환 정규식의 도달 DFA 상태 수를
    넘으면 거부한다(계획은 변환과 HTTP 모두에서 상한 초과는 거부를 요구한다).
    """
    _validate_schema(schema)
    if schema.get("type") == "object":
        regex = _object_regex(schema)
    else:
        regex = _scalar_regex(schema)
    _check_dfa_state_limit(regex)
    return regex


def compile_schema(schema):
    """변환 정규식을 FSM으로 컴파일한다.

    MAX_DFA_STATES 상한은 schema_to_regex가 이미 검사한다(지표는 NFA 상태
    수가 아니라 결정화 후 도달 가능한 DFA 상태 수). 변환 정규식을 FSM으로
    만들 수 없으면(FSMError) SchemaError로 감싼다.
    """
    regex = schema_to_regex(schema)
    try:
        return compile_fsm(regex)
    except FSMError as exc:
        raise SchemaError(f"변환 정규식을 FSM으로 만들 수 없다: {exc}") from exc


# ── 독립 검사기(결정 6): 정규식·FSM을 쓰지 않는다 ──────────────────────────

def validate_instance(schema, value):
    """json.loads가 만든 값이 스키마와 맞는지 독립적으로 검사한다.

    형식(컴팩트 여부·이스케이프·앞자리 0 등)은 변환 정규식 경계가 맡고, 이
    검사는 파싱된 값의 의미 일관성(타입·키 집합과 순서·enum 소속)만 본다.
    """
    _validate_schema(schema)
    _check_value(schema, value)


def _check_value(schema, value):
    if "enum" in schema:
        if not any(_enum_member(value, member) for member in schema["enum"]):
            raise SchemaError(f"값이 enum에 없다: {value!r}")
        return
    _check_typed(schema, value)


def _parse_unbounded_int(text):
    """자릿수 제한 없이 부호 있는 십진 정수를 만든다."""
    sign = 1
    if text.startswith(("+", "-")):
        if text[0] == "-":
            sign = -1
        text = text[1:]
    value = 0
    for offset in range(0, len(text), 9):
        chunk = text[offset:offset + 9]
        value = value * (10 ** len(chunk)) + int(chunk)
    return sign * value


class _ExactNumber:
    """Decimal 범위를 벗어난 JSON 숫자를 정확한 자릿수와 지수로 보관한다."""

    __slots__ = ("sign", "digits", "exponent")

    def __init__(self, text):
        mantissa, marker, exponent_text = text.lower().partition("e")
        exponent = _parse_unbounded_int(exponent_text) if marker else 0
        negative = mantissa.startswith("-")
        if negative:
            mantissa = mantissa[1:]
        integer, _dot, fraction = mantissa.partition(".")
        digits = (integer + fraction).lstrip("0")
        exponent -= len(fraction)
        if not digits:
            self.sign = 0
            self.digits = "0"
            self.exponent = 0
            return
        trailing = len(digits) - len(digits.rstrip("0"))
        if trailing:
            digits = digits[:-trailing]
            exponent += trailing
        self.sign = -1 if negative else 1
        self.digits = digits
        self.exponent = exponent


def _parse_json_float(text):
    """Decimal이 표현할 수 있는 수는 유지하고 범위 초과 지수만 fallback한다."""
    try:
        return Decimal(text)
    except InvalidOperation:
        return _ExactNumber(text)


def _decimal_key(value):
    parts = value.as_tuple()
    digits = "".join(str(digit) for digit in parts.digits).lstrip("0")
    if not digits:
        return (0, "0", 0)
    exponent = int(parts.exponent)
    trailing = len(digits) - len(digits.rstrip("0"))
    if trailing:
        digits = digits[:-trailing]
        exponent += trailing
    return (-1 if parts.sign else 1, digits, exponent)


def _number_key(value):
    """유한한 숫자의 정확한 비교 키를 만들고 비숫자·비유한 값은 None으로 둔다."""
    if isinstance(value, _ExactNumber):
        return (value.sign, value.digits, value.exponent)
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        return None
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        decimal_value = value
    elif isinstance(value, float):
        if not math.isfinite(value):
            return None
        decimal_value = Decimal(str(value))
    else:
        decimal_value = Decimal(value)
    return _decimal_key(decimal_value)


def _check_typed(schema, value):
    kind = schema["type"]
    if kind == "string":
        if not isinstance(value, str):
            raise SchemaError(f"문자열이 아니다: {value!r}")
    elif kind == "integer":
        # 불리언은 정수가 아니다(Python의 True == 1 함정). 부분집합의 정수
        # 형식은 실수 텍스트를 받지 않으므로 검사도 정수만 받는다.
        if isinstance(value, bool) or not isinstance(value, int):
            raise SchemaError(f"정수가 아니다: {value!r}")
    elif kind == "number":
        if isinstance(value, bool) or not isinstance(
                value, (int, float, Decimal, _ExactNumber)):
            raise SchemaError(f"숫자가 아니다: {value!r}")
        if _number_key(value) is None:
            raise SchemaError(f"유한한 숫자가 아니다: {value!r}")
    elif kind == "boolean":
        if not isinstance(value, bool):
            raise SchemaError(f"불리언이 아니다: {value!r}")
    else:  # "object"
        _check_object(schema, value)


def _check_object(schema, value):
    if not isinstance(value, dict):
        raise SchemaError(f"객체가 아니다: {value!r}")
    properties = schema["properties"]
    keys = list(value)
    expected = [key for key in properties if key in value]
    if keys != expected:
        raise SchemaError(
            "키 집합·순서가 properties 선언 순서와 다르다"
            "(추가 키·키 순서 변경은 거부한다)")
    required = schema.get("required") or ()
    missing = [key for key in required if key not in value]
    if missing:
        raise SchemaError(f"필수 키가 없다: {missing!r}")
    for key, sub in value.items():
        _check_value(properties[key], sub)


def _enum_member(value, member):
    # JSON 숫자 동등: 1 == 1.0. 불리언은 숫자와 타입이 다르다(True ≠ 1).
    if isinstance(value, bool) or isinstance(member, bool):
        return (isinstance(value, bool) and isinstance(member, bool)
                and value == member)
    if isinstance(value, str) or isinstance(member, str):
        return (isinstance(value, str) and isinstance(member, str)
                and value == member)
    if (isinstance(value, (int, float, Decimal, _ExactNumber))
            and isinstance(member, (int, float, Decimal, _ExactNumber))):
        value_number = _number_key(value)
        member_number = _number_key(member)
        return (value_number is not None and member_number is not None
                and value_number == member_number)
    return False