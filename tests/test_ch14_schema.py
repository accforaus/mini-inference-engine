"""ch14 JSON 스키마 부분집합과 독립 검사기 시험(티켓 F199 결정 4·6).

schema_to_regex/compile_schema 변환과 validate_instance 독립 검사를 다룬다.
변환 규칙 출처는 dottxt-ai/outlines-core 고정 커밋
116a7c381b446814fdfc9b2b28bea7ca4f900aae(Apache License 2.0,
"Copyright 2023- The Outlines developers")이다. 이 시험은 변환 구현을
따라하지 않고 손으로 적은 표로 맞는 문자열과 틀린 문자열을 가른다(계획 Review Focus).

문서화된 경계(변환 정규식과 독립 검사가 일부러 다르게 판정하는 자리):
- 정규식은 컴팩트 JSON 형식만 생성 제약으로 받지만, 검사는 json.loads가 만든
  값의 의미 일관성만 본다. 그래서 "1.00"은 enum [1.0]에서 정규식은 거부하지만
  검사는 받는다(값이 1.0이므로).
- 키의 \\u-이스케이프 형식 텍스트는 정규식이 거부하고 검사기는 받는다(의미 검사).
- 중복 키 텍스트는 정규식이 거부하고, json.loads가 접은 뒤의 값은 검사기가 받는다.
"""

import json
import math

import pytest

from mie.constrained_decoding import FSM, is_accept, step_fsm
from mie.schema import (
    MAX_DFA_STATES,
    MAX_ENUM_VALUES,
    MAX_OBJECT_KEYS,
    MAX_SCHEMA_BYTES,
    SchemaError,
    compile_schema,
    schema_to_regex,
    validate_instance,
)


def _walk(fsm, text):
    """시작 상태에서 문자열을 한 글자씩 옮긴 뒤 상태를 돌려준다(죽으면 None)."""
    states = fsm.start
    for ch in text:
        states = step_fsm(fsm, states, ch)
        if states is None:
            return None
    return states


def _accepts(fsm, text):
    return is_accept(fsm, _walk(fsm, text))


# ── 손으로 적은 스키마 ─────────────────────────────────────────────────────

SCHEMA_STR = {"type": "string"}
SCHEMA_INT = {"type": "integer"}
SCHEMA_NUM = {"type": "number"}
SCHEMA_BOOL = {"type": "boolean"}
SCHEMA_OBJ = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "city": {"type": "string"},
    },
    "required": ["name", "age"],
}
SCHEMA_MID_OPT = {
    "type": "object",
    "properties": {
        "a": {"type": "integer"},
        "b": {"type": "string"},
        "c": {"type": "integer"},
    },
    "required": ["a", "c"],
}
SCHEMA_ALL_OPT = {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
}
SCHEMA_ENUM_STR = {"enum": ["red", "green", "blue"]}
SCHEMA_ENUM_INT = {"enum": [1, 2, 3]}
SCHEMA_ENUM_MIX = {"enum": ["a", 1, True, 2.5]}
SCHEMA_ENUM_FLOAT = {"enum": [1.5]}
SCHEMA_ENUM_EMPTY = {"enum": [""]}
SCHEMA_SPECIAL = {
    "type": "object",
    "properties": {
        "a.b": {"type": "integer"},
        "a$b": {"type": "integer"},
        "a{c}": {"type": "integer"},
        'a"b': {"type": "integer"},
    },
    "required": ["a.b"],
}
SCHEMA_UNI_KEY = {
    "type": "object",
    "properties": {"한": {"type": "integer"}},
    "required": ["한"],
}


# ── 문자열: 손으로 적은 표 ─────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    '""',                     # 빈 문자열
    '"abc"',
    '"한글"',                 # 리터럴 유니코드
    '"\\ud83c\\udf89"',       # 유니코드 이스케이프(쌍)
    '"\\u0041"',              # 유니코드 이스케이프(A)
    '"a\\"b"',                # 따옴표 이스케이프
    '"a\\\\b"',               # 역슬래시 이스케이프
    '"a\\/b"',                # 슬래시 이스케이프
    '"a\\nb"',                # 줄바꿈 이스케이프
    '"a\\tb"',                # 탭 이스케이프
    '" tab inside "',         # 문자열 안의 공백은 그대로 허용
    '"a\\u00e9"',             # é 이스케이프
    '"a\\u123456"',           # 이스케이프 뒤 리터럴 글자(유효한 JSON)
    '"a' + chr(0x7f) + 'b"',  # DEL: RFC 8259의 제어 문자(U+001F까지)가 아니다
])
def test_string_regex_accepts(text):
    assert _accepts(compile_schema(SCHEMA_STR), text), repr(text)


@pytest.mark.parametrize("text", [
    "abc",                     # 따옴표 없다
    "",                        # 빈 텍스트
    '"a"b"',                   # 가운데 이스케이프 없는 따옴표
    '"a\x01b"',                # raw 제어 문자 U+0001(이스케이프 없이 못 쓴다)
    '"a\nb"',                  # raw 줄바꿈
    '"a\tb"',                  # raw 탭
    '"a\\qb"',                 # 모르는 이스케이프 \q
    '"a\\u004"',               # 잘린 \u 이스케이프
    '"a\\uZZZZ"',              # 16진수가 아닌 \u 이스케이프
    '"a" ',                    # 닫는 따옴표 뒤 공백(컴팩트 JSON 아님)
    ' "a"',                    # 시작 공백
    '"a"b" ',                  # 이스케이프 없는 따옴표 뒤 공백
])
def test_string_regex_rejects(text):
    assert not _accepts(compile_schema(SCHEMA_STR), text), repr(text)


@pytest.mark.parametrize("text", [
    '""', '"abc"', '"한글"', '"\\ud83c\\udf89"', '"\\u0041"', '"a\\"b"',
    '"a\\\\b"', '"a\\/b"', '"a\\nb"', '"a\\tb"', '" tab "', '"\\t"', '"\\r"',
    '"\\b"', '"\\f"', '"a\\u00e9"', '"a' + chr(0x7f) + 'b"', '"\\ud800"',
    '"abc', "abc", '"a\x01b"', '"a\nb"', '"a\tb"', '"a\\qb"', '"a\\u004"',
    '"a\\uZZZZ"', '"a"b"', "", '"\\u123456"',
])
def test_string_regex_agrees_with_json_loads(text):
    # 문자열은 예외 없이 정규식과 json.loads가 같은 판정을 내야 한다.
    # (고아 서러게이트 이스케이프 \ud800은 두 쪽 다 받는다: Python json의 경계.)
    # 앞·뒤 공백 텍스트('"a" ', ' "a"')는 여기 없다: json.loads는 앞·뒤 공백을
    # 받아주지만 변환 정규식은 컴팩트 JSON만 받는다(문서화된 편차, 거부 표는
    # test_string_regex_rejects가 덮는다).
    accepted = _accepts(compile_schema(SCHEMA_STR), text)
    try:
        json_ok = isinstance(json.loads(text), str)
    except ValueError:
        json_ok = False
    assert accepted == json_ok, repr(text)


# ── 정수·숫자·불리언: 손으로 적은 표 ───────────────────────────────────────

@pytest.mark.parametrize("schema,good,bad", [
    (SCHEMA_INT,
     ["0", "5", "-5", "42", "-0", "123456789"],
     ["01", "007", "-01", "+5", "5.0", ".5", "5.", "1e5", " 5", "5 ",
      "true", "", "0x1", "١٢٣", "１", "--5", "- 5", "5e"]),
    (SCHEMA_NUM,
     ["0", "-0", "3.14", "2E-5", "-0.5e+10", "12", "0.0", "-0.5E-10"],
     ["01", "00.5", ".5", "5.", "1e", "e5", "+5", "0x10", "NaN", "Infinity",
      "1.0.0", "--5", "1e+5e5", "5e", "5e+", "-.5", " 1", "1 ",
      "1e10", "1E5"]),
    (SCHEMA_BOOL,
     ["true", "false"],
     ["True", "TRUE", "truee", "1", "0", "t", "", "true "]),
])
def test_scalar_type_tables(schema, good, bad):
    fsm = compile_schema(schema)
    for text in good:
        assert _accepts(fsm, text), repr(text)
    for text in bad:
        assert not _accepts(fsm, text), repr(text)


def test_scalar_regex_shapes():
    # 손으로 적은 계약 형태(출처 types.rs의 INTEGER·NUMBER·BOOLEAN과 같은 언어).
    assert schema_to_regex(SCHEMA_BOOL) == "(true|false)"
    assert schema_to_regex(SCHEMA_INT) == "-?(0|[1-9][0-9]*)"
    assert schema_to_regex(SCHEMA_NUM) == "(-?(0|[1-9][0-9]*))(\\.[0-9]+)?([eE][-+][0-9]+)?"


# ── 객체: 키 순서·필수·선택·컴팩트 공백 ────────────────────────────────────

@pytest.mark.parametrize("schema,good,bad", [
    (SCHEMA_OBJ,
     ['{"name":"a","age":1}',
      '{"name":"a","age":1,"city":"c"}',
      '{"name":"","age":0}',
      '{"name":"\\ud55c","age":1,"city":"c"}'],
     ['{}',
      '{"name":"a"}',                      # 필수 age 없다
      '{"age":1,"name":"a"}',              # 키 순서
      '{"name":"a","age":1,"x":2}',        # 추가 키
      '{"name": "a","age":1}',             # 콜론 뒤 공백(컴팩트 아님)
      '{ "name":"a","age":1}',             # 시작 공백
      '{"name":"a","age":1} ',             # 끝 공백
      '{"name":"a","age":1,"city":}',      # 빈 값
      '{"name":1,"age":1}',                # name 타입
      '{"name":"a","age":"1"}',            # age 타입
      '{"name":"a","age":true}',           # age 타입
      '{"city":"c"}',                      # 필수 키 없다
      '{"name":"a","age":1,"city":"c","name":"b"}']),  # 중복 키
    (SCHEMA_MID_OPT,
     ['{"a":1,"c":3}', '{"a":1,"b":"x","c":3}'],
     ['{"a":1,"c":3,"b":"x"}',             # b가 c 뒤: 선언 순서
      '{"b":"x","a":1,"c":3}',             # b가 a 앞: 선언 순서
      '{"a":1,"b":"x"}',                   # 필수 c 없다
      '{"c":3}']),                         # 필수 a 없다
    (SCHEMA_ALL_OPT,
     ['{}', '{"a":1}', '{"b":"x"}', '{"a":1,"b":"x"}'],
     ['{"b":"x","a":1}', '{"c":1}', '{"a":1,"a":2}', '{"a":"x"}']),
])
def test_object_regex_tables(schema, good, bad):
    fsm = compile_schema(schema)
    for text in good:
        assert _accepts(fsm, text), repr(text)
    for text in bad:
        assert not _accepts(fsm, text), repr(text)


@pytest.mark.parametrize("text,expected", [
    ('{"name":"a","age":1}', True),
    ('{"name":"a","age":1,"city":"c"}', True),
    ('{"name":"a"}', False),
    ('{"age":1,"name":"a"}', False),
    ('{"name":"a","age":1,"x":2}', False),
    ('{"name": "a","age":1}', False),
    ('{}', False),
    ('{"name":"한","age":1}', True),
    ('{"name":"a","age":1,}', False),
])
def test_object_regex_agrees_with_validator(text, expected):
    # 건전성: 정규식이 수락하는 텍스트는 독립 검사도 받아야 한다(변환이 거짓말하지 않는다).
    # 반대 방향은 문서화된 편차라 주장하지 않는다: 공백 형식 같은 텍스트는
    # 정규식은 거부하지만 검사기(의미 검사)는 받는다.
    accepted = _accepts(compile_schema(SCHEMA_OBJ), text)
    assert accepted == expected
    if accepted:
        validate_instance(SCHEMA_OBJ, json.loads(text))


def test_special_character_keys():
    # 키의 . $ { } 따옴표는 정규식 리터럴로 이스케이프되어 원문과 일치한다.
    fsm = compile_schema(SCHEMA_SPECIAL)
    assert _accepts(fsm, '{"a.b":1}')
    assert _accepts(fsm, '{"a.b":1,"a$b":2}')
    assert _accepts(fsm, '{"a.b":1,"a{c}":2}')
    assert _accepts(fsm, '{"a.b":1,"a\\"b":2}')
    assert not _accepts(fsm, '{"a.b":1,"aXb":2}')
    validate_instance(SCHEMA_SPECIAL, {"a.b": 1, "a$b": 2})
    with pytest.raises(SchemaError):
        validate_instance(SCHEMA_SPECIAL, {"a.b": 1, "aXb": 2})


def test_unicode_key_regex_matches_literal_form_only():
    # 문서화된 편차: 정규식은 키의 리터럴 유니코드 형식만 받는다. \u-이스케이프
    # 형식 텍스트는 정규식이 거부하지만 검사기(의미 검사)는 받는다.
    fsm = compile_schema(SCHEMA_UNI_KEY)
    assert _accepts(fsm, '{"한":1}')
    assert not _accepts(fsm, '{"\\ud55c":1}')
    validate_instance(SCHEMA_UNI_KEY, json.loads('{"\\ud55c":1}'))


# ── enum ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("schema,good,bad", [
    (SCHEMA_ENUM_STR,
     ['"red"', '"green"', '"blue"'],
     ['"red ', '"RED"', "red", '"yello"', '"redred"', "1", "true", '""',
      '"red" ']),
    (SCHEMA_ENUM_INT,
     ["1", "2", "3"],
     ["0", "4", "12", "-1", "1.0", "true", "", " 1", "1 "]),
    (SCHEMA_ENUM_MIX,
     ['"a"', "1", "true", "2.5"],
     ['"b"', "0", "True", "false", "2.50", "null", "[1]"]),
    (SCHEMA_ENUM_FLOAT,
     ["1.5"],
     ["1.50", "1.5e0", "15", ".5", "1.", "1.6", "1"]),
    (SCHEMA_ENUM_EMPTY,
     ['""'],
     ['"x"', "", "''"]),
])
def test_enum_regex_tables(schema, good, bad):
    fsm = compile_schema(schema)
    for text in good:
        assert _accepts(fsm, text), repr(text)
    for text in bad:
        assert not _accepts(fsm, text), repr(text)


@pytest.mark.parametrize("schema,text", [
    ({"enum": ["\b"]}, '"\\b"'),
    ({"enum": ["\b"]}, '"\\u0008"'),
    ({"enum": ["\f"]}, '"\\f"'),
    ({"enum": ["\f"]}, '"\\u000c"'),
    ({"enum": ["a/b"]}, '"a/b"'),
    ({"enum": ["a/b"]}, '"a\\/b"'),
    ({"type": "object", "properties": {"\b": {"type": "integer"}},
      "required": ["\b"]}, '{"\\b":1}'),
    ({"type": "object", "properties": {"\f": {"type": "integer"}},
      "required": ["\f"]}, '{"\\f":1}'),
    ({"type": "object", "properties": {"a/b": {"type": "integer"}},
      "required": ["a/b"]}, '{"a\\/b":1}'),
])
def test_enum_and_object_key_accept_json_short_escapes(schema, text):
    # enum 값과 객체 키도 문자열과 같은 JSON 이스케이프를 받아야 한다.
    assert _accepts(compile_schema(schema), text), repr(text)
    validate_instance(schema, json.loads(text))


# ── 지원하지 않는 키워드·상한 거부 ─────────────────────────────────────────

BAD_SCHEMAS = [
    5, "x", None, [1], True,
    {},
    {"$ref": "#/$defs/x"},
    {"anyOf": [{"type": "string"}]},
    {"oneOf": [{"type": "string"}]},
    {"allOf": [{"type": "string"}]},
    {"type": "array"},
    {"type": "null"},
    {"type": "unknown"},
    {"type": 5},
    {"type": ["string"]},                       # 타입 배열은 이 부분집합에 없다
    {"const": "x"},
    {"foo": "bar"},
    {"type": "string", "minLength": 1},
    {"type": "string", "maxLength": 3},
    {"type": "string", "pattern": "^a"},
    {"type": "string", "format": "email"},
    {"type": "string", "description": "x"},
    {"type": "integer", "minimum": 0},
    {"type": "integer", "maximum": 9},
    {"type": "number", "exclusiveMinimum": 0},
    {"type": "object", "properties": {"a": {"type": "array"}}},
    {"type": "object", "properties": {"a": {"type": "object",
                                       "properties": {"b": {"type": "string"}}}}},
    {"type": "object", "properties": {"a": {"type": "string"}},
     "additionalProperties": False},
    {"type": "object", "properties": {}},
    {"type": "object", "properties": "x"},
    {"type": "object", "properties": {"a": "x"}},
    {"type": "object", "properties": {"a": {"type": "string"}}, "required": "a"},
    {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["b"]},
    {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a", "a"]},
    {"type": "object", "properties": {"a": {"type": "string"}}, "foo": 1},
    {"type": "object", "required": ["a"]},      # properties 없다
    {"enum": ["a"], "type": "string"},
    {"enum": []},
    {"enum": [[1]]},
    {"enum": [{"a": 1}]},
    {"enum": [None]},
    {"enum": [float("nan")]},
    {"enum": [float("inf")]},
    {"enum": "a"},
    {"enum": {"a": 1}},
]


@pytest.mark.parametrize("schema", BAD_SCHEMAS)
def test_unsupported_schemas_rejected(schema):
    with pytest.raises(SchemaError):
        schema_to_regex(schema)
    with pytest.raises(SchemaError):
        compile_schema(schema)


def test_schema_byte_limit():
    schema = {"enum": ["x" * 4500]}
    size = len(json.dumps(schema, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8"))
    assert size > MAX_SCHEMA_BYTES
    with pytest.raises(SchemaError):
        schema_to_regex(schema)
    with pytest.raises(SchemaError):
        compile_schema(schema)
    schema_to_regex({"enum": ["x" * 100]})      # 같은 모양의 작은 스키마는 통과


def test_object_key_limit():
    nine = {"type": "object",
            "properties": {f"k{i}": {"type": "integer"}
                           for i in range(MAX_OBJECT_KEYS + 1)}}
    with pytest.raises(SchemaError):
        schema_to_regex(nine)
    eight = {"type": "object",
             "properties": {f"k{i}": {"type": "integer"}
                            for i in range(MAX_OBJECT_KEYS)}}
    schema_to_regex(eight)                       # 8개 키는 통과


def test_enum_value_limit():
    with pytest.raises(SchemaError):
        schema_to_regex({"enum": list(range(MAX_ENUM_VALUES + 1))})
    schema_to_regex({"enum": list(range(MAX_ENUM_VALUES))})   # 16개 값은 통과


def test_dfa_state_limit():
    # 공통 접두사 없는 enum 문자열 16개×140자: 스키마 바이트는 MAX_SCHEMA_BYTES
    # 공통 접두사 없는 enum 문자열 16개×140자: 스키마 바이트는 MAX_SCHEMA_BYTES
    # 안에 머물지만 결정화 후 도달 가능한 DFA 상태 수(약 2243개)가
    # MAX_DFA_STATES를 넘어야 한다(변환 거부). 상한의 지표는 NFA 상태 수가
    # 아니라 DFA 상태 수다(test_dfa_state_limit_counts_reachable_dfa_states).
    values = [chr(0x61 + i) + chr(0x41 + (i * 7) % 26) * 139
              for i in range(MAX_ENUM_VALUES)]
    schema = {"enum": values}
    size = len(json.dumps(schema, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8"))
    assert size < MAX_SCHEMA_BYTES
    with pytest.raises(SchemaError):
        compile_schema(schema)


def test_dfa_state_limit_counts_reachable_dfa_states():
    # 상한은 DFA 상태 수이지 NFA 상태 수가 아니다. 공통 접두사를 크게 공유하는
    # enum 16개×140자: NFA 상태 수(약 4500개)는 MAX_DFA_STATES를 넘지만
    # 결정화 후 도달 가능한 DFA 상태 수는 약 160개라 수락해야 한다.
    values = ["P" * 139 + chr(0x61 + i) for i in range(MAX_ENUM_VALUES)]
    schema = {"enum": values}
    size = len(json.dumps(schema, ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8"))
    assert size < MAX_SCHEMA_BYTES
    fsm = compile_schema(schema)
    assert fsm.n_states > MAX_DFA_STATES   # NFA는 상한을 넘지만…
    assert _accepts(fsm, '"' + values[0] + '"')    # …도달 DFA 상태 수는 상한 안이다
    assert _accepts(fsm, '"' + values[15] + '"')
    assert not _accepts(fsm, '"' + "P" * 139 + "z" + '"')


def test_schema_to_regex_enforces_dfa_state_limit():
    # 계획: 상한 초과를 변환과 HTTP 모두에서 거부한다. 변환 경계인
    # schema_to_regex도 도달 DFA 상태 수 상한을 넘으면 SchemaError를 내야 한다.
    values = [chr(0x61 + i) + chr(0x41 + (i * 7) % 26) * 139
              for i in range(MAX_ENUM_VALUES)]
    with pytest.raises(SchemaError):
        schema_to_regex({"enum": values})


# ── validate_instance: 독립 검사 ───────────────────────────────────────────

@pytest.mark.parametrize("schema,value,ok", [
    (SCHEMA_STR, "x", True), (SCHEMA_STR, "", True), (SCHEMA_STR, "한", True),
    (SCHEMA_STR, 1, False), (SCHEMA_STR, True, False), (SCHEMA_STR, None, False),
    (SCHEMA_STR, ["x"], False), (SCHEMA_STR, {"a": 1}, False),
    (SCHEMA_INT, 0, True), (SCHEMA_INT, 42, True), (SCHEMA_INT, -7, True),
    (SCHEMA_INT, True, False),      # Python의 True == 1 함정: 불리언은 정수가 아니다
    (SCHEMA_INT, 1.0, False),       # 부분집합 정규식이 1.0 형식 텍스트를 거부하므로 검사기도 거부
    (SCHEMA_INT, "1", False), (SCHEMA_INT, None, False),
    (SCHEMA_NUM, 5, True), (SCHEMA_NUM, 5.5, True), (SCHEMA_NUM, -0.0, True),
    (SCHEMA_NUM, True, False), (SCHEMA_NUM, "1", False),
    (SCHEMA_NUM, float("nan"), False), (SCHEMA_NUM, float("inf"), False),
    (SCHEMA_BOOL, True, True), (SCHEMA_BOOL, False, True),
    (SCHEMA_BOOL, 1, False), (SCHEMA_BOOL, 0, False), (SCHEMA_BOOL, "true", False),
])
def test_validate_instance_scalars(schema, value, ok):
    if ok:
        validate_instance(schema, value)
    else:
        with pytest.raises(SchemaError):
            validate_instance(schema, value)


@pytest.mark.parametrize("schema,value,ok", [
    (SCHEMA_ENUM_INT, 1, True), (SCHEMA_ENUM_INT, 2, True), (SCHEMA_ENUM_INT, 3, True),
    (SCHEMA_ENUM_INT, True, False),   # 불리언은 정수 enum에 없다
    (SCHEMA_ENUM_INT, 1.0, True),     # JSON 숫자 동등: 1.0 == 1
    (SCHEMA_ENUM_INT, 4, False), (SCHEMA_ENUM_INT, "1", False),
    (SCHEMA_ENUM_INT, None, False),
    (SCHEMA_ENUM_STR, "red", True), (SCHEMA_ENUM_STR, "green", True),
    (SCHEMA_ENUM_STR, "RED", False), (SCHEMA_ENUM_STR, "red ", False),
    (SCHEMA_ENUM_STR, 1, False), (SCHEMA_ENUM_STR, True, False),
    (SCHEMA_ENUM_MIX, "a", True), (SCHEMA_ENUM_MIX, 1, True),
    (SCHEMA_ENUM_MIX, True, True), (SCHEMA_ENUM_MIX, 2.5, True),
    (SCHEMA_ENUM_MIX, "b", False), (SCHEMA_ENUM_MIX, 0, False),
    (SCHEMA_ENUM_MIX, None, False),
    (SCHEMA_ENUM_FLOAT, 1.5, True), (SCHEMA_ENUM_FLOAT, 1, False),
    (SCHEMA_ENUM_FLOAT, 2, False),
    (SCHEMA_ENUM_EMPTY, "", True), (SCHEMA_ENUM_EMPTY, "x", False),
])
def test_validate_instance_enums(schema, value, ok):
    if ok:
        validate_instance(schema, value)
    else:
        with pytest.raises(SchemaError):
            validate_instance(schema, value)


@pytest.mark.parametrize("schema,value,ok", [
    (SCHEMA_OBJ, {"name": "a", "age": 1}, True),
    (SCHEMA_OBJ, {"name": "a", "age": 1, "city": "c"}, True),
    (SCHEMA_OBJ, {"name": "", "age": 0}, True),
    (SCHEMA_OBJ, {"name": "a"}, False),             # 필수 age 없다
    (SCHEMA_OBJ, {"age": 1, "name": "a"}, False),   # 키 순서
    (SCHEMA_OBJ, {"name": "a", "age": 1, "x": 2}, False),   # 추가 키
    (SCHEMA_OBJ, {"name": 1, "age": 1}, False),
    (SCHEMA_OBJ, {"name": "a", "age": True}, False),
    (SCHEMA_OBJ, {"name": "a", "age": 1.0}, False),
    (SCHEMA_OBJ, "a", False), (SCHEMA_OBJ, {}, False), (SCHEMA_OBJ, [], False),
    (SCHEMA_MID_OPT, {"a": 1, "b": "x", "c": 3}, True),
    (SCHEMA_MID_OPT, {"a": 1, "c": 3}, True),
    (SCHEMA_MID_OPT, {"a": 1, "c": 3, "b": "x"}, False),  # b가 c 뒤: 선언 순서
    (SCHEMA_MID_OPT, {"b": "x", "a": 1, "c": 3}, False),  # b가 a 앞: 선언 순서
    (SCHEMA_ALL_OPT, {}, True), (SCHEMA_ALL_OPT, {"a": 1}, True),
    (SCHEMA_ALL_OPT, {"b": "x", "a": 1}, False),
])
def test_validate_instance_objects(schema, value, ok):
    if ok:
        validate_instance(schema, value)
    else:
        with pytest.raises(SchemaError):
            validate_instance(schema, value)


def test_validate_instance_rejects_bad_schema():
    with pytest.raises(SchemaError):
        validate_instance({"$ref": "x"}, "y")
    with pytest.raises(SchemaError):
        validate_instance(5, "y")
    with pytest.raises(SchemaError):
        validate_instance({"type": "object", "properties": {}}, {})


def test_validate_instance_does_not_use_regex_or_fsm(monkeypatch):
    # 결정 6: 형식 판정은 변환 정규식·FSM을 쓰지 않는 독립 검사다. 변환 진입점을
    # 모두 터뜨려도 validate_instance는 동작해야 하고, 잘못된 값은 여전히 거부한다.
    import mie.constrained_decoding as cd
    import mie.schema as schema_mod

    def boom(*args, **kwargs):
        raise AssertionError("validate_instance가 정규식/FSM 경로를 불렀다")

    monkeypatch.setattr(schema_mod, "schema_to_regex", boom)
    monkeypatch.setattr(schema_mod, "compile_schema", boom)
    for name in ("compile_fsm", "step_fsm", "is_accept",
                 "build_vocab_index", "allowed_tokens"):
        monkeypatch.setattr(cd, name, boom)
        if hasattr(schema_mod, name):
            monkeypatch.setattr(schema_mod, name, boom)

    validate_instance(SCHEMA_OBJ, {"name": "a", "age": 1})
    validate_instance(SCHEMA_ENUM_INT, 2)
    validate_instance(SCHEMA_UNI_KEY, json.loads('{"\\ud55c":1}'))
    with pytest.raises(SchemaError):
        validate_instance(SCHEMA_OBJ, {"age": 1})
    with pytest.raises(SchemaError):
        validate_instance(SCHEMA_ENUM_INT, True)


def test_compile_schema_returns_fsm():
    fsm = compile_schema(SCHEMA_OBJ)
    assert isinstance(fsm, FSM)
    assert fsm.pattern == schema_to_regex(SCHEMA_OBJ)
    assert _accepts(fsm, '{"name":"a","age":1}')
    assert not _accepts(fsm, '{"name":"a"}')
    assert isinstance(compile_schema(SCHEMA_STR), FSM)


def test_number_finiteness_guard():
    # json.loads가 받는 NaN·Infinity(Python 확장)는 부분집합 스키마에서 거부한다.
    with pytest.raises(SchemaError):
        validate_instance(SCHEMA_NUM, float("nan"))
    with pytest.raises(SchemaError):
        validate_instance(SCHEMA_NUM, float("inf"))
    assert math.isfinite(1.0)


# ── 상수 한 곳 정의 ────────────────────────────────────────────────────────

def test_limits_are_constants():
    assert MAX_SCHEMA_BYTES == 4096
    assert MAX_OBJECT_KEYS == 8
    assert MAX_ENUM_VALUES == 16
    assert MAX_DFA_STATES == 256
