"""F199 fix4: Decimal JSON numbers and schema cache key order."""

import json
import random
import re
from decimal import Decimal
from types import SimpleNamespace

import pytest
import torch

from bench import run_ch14_structured as runner
from mie.engine import api
from mie.schema import SchemaError, compile_schema, schema_to_regex, validate_instance


NUMBER_SCHEMA = {"type": "number"}
INTEGER_SCHEMA = {"type": "integer"}
NUMERIC_ENUM_SCHEMA = {"enum": [0.1, 1.0, -2]}
OBJECT_NUMBER_SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "number"}},
    "required": ["value"],
}


def _classify(schema, text):
    return runner._classify_json_text(schema, compile_schema(schema), text)


@pytest.mark.parametrize("text", [
    "1E+999",
    "-1e+5000",
    "1.5E-999",
    "1e-9999999999999999999",
    "1e+9999999999999999999",
    "821.1309567478575579e-172743404570833506250989316507904865927347",
])
def test_json_valid_rate_accepts_finite_decimal_exponents(text):
    assert _classify(NUMBER_SCHEMA, text) == "match"


@pytest.mark.parametrize("value", [
    Decimal("1E+999"), Decimal("-1e+5000"), Decimal("1.5E-999"),
])
def test_validate_instance_accepts_finite_decimal_numbers(value):
    validate_instance(NUMBER_SCHEMA, value)


@pytest.mark.parametrize("text", ["NaN", "Infinity", "inf"])
def test_json_valid_rate_rejects_non_finite_or_malformed_numbers(text):
    assert _classify(NUMBER_SCHEMA, text) == "mismatch"


@pytest.mark.parametrize("value", [
    float("nan"), float("inf"), Decimal("NaN"), Decimal("Infinity"),
])
def test_validate_instance_rejects_non_finite_numbers(value):
    with pytest.raises(SchemaError):
        validate_instance(NUMBER_SCHEMA, value)


@pytest.mark.parametrize("text", [
    "1.0",
    "1e+5",
    "1E+999",
    "1.5E-999",
    "1e+9999999999999999999",
    "1.0e-9999999999999999999",
])
def test_integer_rejects_decimal_and_exponent_notation(text):
    assert _classify(INTEGER_SCHEMA, text) == "mismatch"


@pytest.mark.parametrize("text", ["0.1", "1.0", "1", "-2"])
def test_numeric_enum_accepts_decimal_and_integer_equivalents(text):
    assert _classify(NUMERIC_ENUM_SCHEMA, text) == "match"


@pytest.mark.parametrize("text", [
    "0e+9999999999999999999",
    "-0.000e-9999999999999999999",
])
def test_huge_exponent_zero_matches_only_zero_enum(text):
    assert _classify({"enum": [0.0]}, text) == "match"
    assert _classify({"enum": [1.0]}, text) == "mismatch"
    assert _classify({"enum": [0.0]}, "1e+9999999999999999999") == "mismatch"
    assert _classify({"enum": [1.0]}, "1e+9999999999999999999") == "mismatch"


def test_exact_number_validation_and_enum_equality():
    from mie import schema as schema_module

    exact_number = getattr(schema_module, "_ExactNumber", None)
    assert exact_number is not None
    positive = exact_number("1e+9999999999999999999")
    equivalent = exact_number("10e+9999999999999999998")
    negative = exact_number("1e-9999999999999999999")
    negative_equivalent = exact_number("0.1e-9999999999999999998")
    zero = exact_number("-0.000e+9999999999999999999")

    validate_instance(NUMBER_SCHEMA, positive)
    validate_instance(NUMBER_SCHEMA, negative)
    with pytest.raises(SchemaError):
        validate_instance(INTEGER_SCHEMA, positive)
    assert schema_module._enum_member(positive, equivalent)
    assert schema_module._enum_member(negative, negative_equivalent)
    assert not schema_module._enum_member(
        positive, exact_number("2e+9999999999999999999"))
    assert not schema_module._enum_member(
        positive, exact_number("1e+9999999999999999998"))
    assert not schema_module._enum_member(positive, negative)
    assert schema_module._enum_member(zero, 0.0)
    assert not schema_module._enum_member(positive, 1.0)
    assert not schema_module._enum_member(positive, True)


@pytest.mark.parametrize("schema,text", [
    ({"enum": [-2]}, "2"),
    ({"enum": [0.1]}, "-0.1"),
    ({"enum": [1.0]}, "-1.0"),
])
def test_numeric_enum_rejects_opposite_sign(schema, text):
    assert _classify(schema, text) == "mismatch"
    value = json.loads(text, parse_float=Decimal)
    with pytest.raises(SchemaError):
        validate_instance(schema, value)


def test_exact_number_distinguishes_opposite_signs_at_huge_exponent():
    from mie import schema as schema_module

    positive_text = "1e+9999999999999999999"
    negative_text = "-1e+9999999999999999999"
    assert _classify(NUMBER_SCHEMA, positive_text) == "match"
    assert _classify(NUMBER_SCHEMA, negative_text) == "match"
    positive = schema_module._ExactNumber(positive_text)
    negative = schema_module._ExactNumber(negative_text)
    assert schema_module._number_key(positive) != schema_module._number_key(negative)
    assert not schema_module._enum_member(positive, negative)


@pytest.mark.parametrize("text", ["-0", "0", "0.0"])
def test_numeric_enum_zero_ignores_sign(text):
    schema = {"enum": [0.0]}
    assert _classify(schema, text) == "match"
    value = json.loads(text, parse_float=Decimal)
    validate_instance(schema, value)


@pytest.mark.parametrize("text", [
    '{"value":1e+9999999999999999999}',
    '{"value":821.1309567478575579e-172743404570833506250989316507904865927347}',
])
def test_json_valid_rate_accepts_huge_exponent_in_object_property(text):
    assert _classify(OBJECT_NUMBER_SCHEMA, text) == "match"


FUZZ_SCHEMAS = [
    {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "city": {"type": "string"},
        },
        "required": ["name", "age"],
    },
    {
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "string"},
            "c": {"type": "boolean"},
        },
    },
    {
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "string"},
            "c": {"type": "integer"},
        },
        "required": ["a", "c"],
    },
    {"enum": ["red", "green", "blue"]},
    {"enum": ["a", 1, True, 2.5, "x/y", 'q"r', "b\\s", "\b\f", ""]},
    NUMERIC_ENUM_SCHEMA,
    NUMBER_SCHEMA,
    INTEGER_SCHEMA,
    {"type": "boolean"},
    {"type": "string"},
]


def _random_number_text(rng):
    coefficient = rng.choice(["0", "-0", "1", "-2", "1.5", "-0.25", "123"])
    if rng.random() < 0.8:
        exponent = rng.randint(-5000, 5000)
        sign = "+" if exponent >= 0 else "-"
        return coefficient + rng.choice(["e", "E"]) + sign + str(abs(exponent))
    return coefficient


def _random_string_text(rng):
    alphabet = ["a", "Z", "0", " ", '"', "\\", "\n", "\t", "한", "😀", "\x01"]
    value = "".join(rng.choice(alphabet) for _ in range(rng.randrange(6)))
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _random_scalar_text(schema, rng):
    if "enum" in schema:
        value = rng.choice(schema["enum"])
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    kind = schema["type"]
    if kind == "string":
        return _random_string_text(rng)
    if kind == "integer":
        return str(rng.randint(-1000, 1000))
    if kind == "number":
        return _random_number_text(rng)
    if kind == "boolean":
        return rng.choice(["true", "false"])
    raise AssertionError(f"unexpected scalar schema: {schema}")


def _random_valid_text(schema, rng):
    if "enum" in schema or schema["type"] != "object":
        return _random_scalar_text(schema, rng)
    required = set(schema.get("required", []))
    pairs = []
    for key, subschema in schema["properties"].items():
        if key in required or rng.random() < 0.5:
            pairs.append((key, _random_scalar_text(subschema, rng)))
    return "{" + ",".join(
        json.dumps(key, ensure_ascii=False) + ":" + value
        for key, value in pairs
    ) + "}"


def _random_candidate_text(schema, rng):
    text = _random_valid_text(schema, rng)
    if rng.random() < 0.25:
        return rng.choice([" " + text, text + " ", text[:-1]])
    return text


def test_random_regex_accepted_texts_are_accepted_by_decimal_validator():
    rng = random.Random(199)
    candidates = [0] * len(FUZZ_SCHEMAS)
    accepted = [0] * len(FUZZ_SCHEMAS)
    checked = [0] * len(FUZZ_SCHEMAS)
    for index, schema in enumerate(FUZZ_SCHEMAS):
        pattern = schema_to_regex(schema)
        for _ in range(32):
            text = _random_candidate_text(schema, rng)
            candidates[index] += 1
            if re.fullmatch(pattern, text) is None:
                continue
            accepted[index] += 1
            value = json.loads(text, parse_float=Decimal)
            validate_instance(schema, value)
            checked[index] += 1
    assert all(count > 0 for count in accepted), accepted
    assert checked == accepted
    assert all(count == 32 for count in candidates)


class _OrderTokenizer:
    eos_id = 0
    texts = {0: "", 1: '{"a":1,"b":2}', 2: '{"b":1,"a":2}'}

    def decoded_token_texts(self):
        return dict(self.texts)

    def decode(self, ids):
        return "".join(self.texts.get(token_id, "") for token_id in ids)


class _OrderModel:
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self):
        self.config = SimpleNamespace(vocab_size=3)
        self.cfg = SimpleNamespace(
            num_hidden_layers=1, num_key_value_heads=1, head_dim=1,
        )

    def __call__(self, ids, *, cache=None, start_pos=0):
        if cache is not None:
            shape = (1, 1, ids.shape[1], 1)
            cache.append(0, torch.zeros(shape), torch.zeros(shape))
        logits = torch.full((1, ids.shape[1], 3), -100.0)
        logits[0, -1, 1] = 100.0
        if start_pos != 0:
            logits[0, -1, 0] = 100.0
        return logits


def _order_engine():
    generator = api.GenerationEngine.__new__(api.GenerationEngine)
    generator.tokenizer = _OrderTokenizer()
    generator.model = _OrderModel()
    generator.cfg = generator.model.cfg
    generator.device = "cpu"
    generator._torch_dtype = torch.float32
    generator.engine = SimpleNamespace(last_kv_usage=0.0)
    return generator


def _object_schema(properties, required=None):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
    }


def test_property_order_has_distinct_indexes_and_output_key_order():
    generator = _order_engine()
    ab = _object_schema({"a": {"type": "integer"}, "b": {"type": "integer"}})
    ba = _object_schema(
        {"b": {"type": "integer"}, "a": {"type": "integer"}},
        required=["a", "b"],
    )

    first_text, _ = generator.generate([9], 2, schema=ab)
    second_text, _ = generator.generate([9], 2, schema=ba)

    assert first_text == '{"a":1,"b":2}'
    assert second_text == '{"b":1,"a":2}'
    assert len(generator._schema_index_cache) == 2


def test_other_schema_key_order_reuses_same_index(monkeypatch):
    generator = _order_engine()
    properties = {"a": {"type": "integer"}, "b": {"type": "integer"}}
    first_schema = _object_schema(properties)
    reordered_schema = {
        "required": ["a", "b"],
        "properties": properties,
        "type": "object",
    }
    calls = []
    real_build = api.build_vocab_index

    def counting_build(*args, **kwargs):
        calls.append((args, kwargs))
        return real_build(*args, **kwargs)

    monkeypatch.setattr(api, "build_vocab_index", counting_build)
    first = generator.prepare_schema(first_schema)
    second = generator.prepare_schema(reordered_schema)

    assert second is first
    assert len(calls) == 1
