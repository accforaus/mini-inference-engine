"""F199 Task 4a: JSON schema valid-rate measurement contract."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from bench import run_ch14_structured as runner
from mie.schema import SchemaError, validate_instance as real_validate_instance


OBJECT_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
    },
    "required": ["name", "age"],
}
ENUM_SCHEMA = {"enum": ["red", "green", "blue"]}
NUMBER_SCHEMA = {"type": "number"}


class _FakeTokenizer:
    eos_id = 999

    def __init__(self):
        self._prompt_ids = {}

    def encode(self, text):
        if text not in self._prompt_ids:
            self._prompt_ids[text] = [500 + len(self._prompt_ids)]
        return list(self._prompt_ids[text])

    def decode(self, ids):
        return "".join(
            "" if token_id in (0, self.eos_id) else chr(token_id)
            for token_id in ids
        )


class _Seed:
    def __init__(self, seed):
        self.seed = seed


def _run_json_table(monkeypatch, schemas, texts, *, max_new_tokens=32):
    tokenizer = _FakeTokenizer()
    output_texts = iter(texts)
    calls = []

    def fake_generate(model, prompt_ids, *, max_new_tokens, sampling, rng,
                      fsm=None, index=None, tok_str=None, timed=False,
                      tokenizer=None, eos_id=None):
        item = next(output_texts)
        if isinstance(item, tuple):
            text, ended_eos = item
        else:
            text, ended_eos = item, True
        calls.append({
            "prompt_ids": tuple(prompt_ids),
            "seed": rng.seed,
            "temperature": sampling.temperature,
            "fsm": fsm,
            "index": index,
            "constrained": fsm is not None,
            "ended_eos": ended_eos,
        })
        ids = [ord(char) for char in text]
        assert len(ids) <= max_new_tokens
        if ended_eos:
            assert eos_id is not None
            ids.append(eos_id)
        else:
            # 길이 한도 샘플을 모의한다. 빈 패딩 토큰은 이 표 집계 시험의
            # 가짜 생성기에서만 사용하며 실제 제약 생성 경로는 사용하지 않는다.
            ids.extend([0] * (max_new_tokens - len(ids)))
        assert len(ids) <= max_new_tokens
        return ids, []

    monkeypatch.setattr(runner, "pinned_threads", lambda threads: nullcontext())
    monkeypatch.setattr(
        runner, "thread_metadata", lambda threads: {"threads": threads})
    monkeypatch.setattr(
        runner, "_load_model", lambda *args, **kwargs: (object(), tokenizer))
    monkeypatch.setattr(runner, "_vocab", lambda tokenizer: ([0], [""]))
    monkeypatch.setattr(
        runner, "_make_vocab_index",
        lambda *args, **kwargs: SimpleNamespace(index={}))
    monkeypatch.setattr(runner, "generate_stepwise", fake_generate)
    monkeypatch.setattr(runner, "Mulberry32", _Seed)

    table = runner.json_valid_rate_table(
        schemas=schemas, prompts=8, seeds=5,
        max_new_tokens=max_new_tokens, threads=4)
    return table, calls


def _compact(schema):
    return json.dumps(schema, ensure_ascii=False, separators=(",", ":"))


def test_json_valid_rate_defaults_include_object_enum_and_number():
    schemas = runner.DEFAULT_JSON_SCHEMAS
    assert len(schemas) >= 3
    assert any(schema.get("type") == "object" for schema in schemas)
    assert any("enum" in schema for schema in schemas)
    assert any(schema.get("type") == "number" for schema in schemas)


def test_json_valid_rate_table_covers_schemas_and_sampling_rules(monkeypatch):
    schemas = [OBJECT_SCHEMA, ENUM_SCHEMA, NUMBER_SCHEMA]
    groups = [
        ['{"name":"a","age":1}'] * 40,
        ['"red"'] * 40,
        ["1.5"] * 40,
    ]
    # 각 스키마는 unconstrained 40개와 constrained 40개를 연속으로 받는다.
    texts = tuple(item for group in groups for _ in range(2) for item in group)
    table, calls = _run_json_table(monkeypatch, schemas, texts)

    assert [column["name"] for column in table["columns"]] == [
        "schema", "constraint", "n_prompts", "n_seeds", "n_samples",
        "n_matched_eos", "n_matched_at_limit", "valid_rate", "n_length_limited",
    ]
    assert [row[0] for row in table["rows"]] == [
        _compact(schema) for schema in schemas for _ in range(2)
    ]
    assert [row[1] for row in table["rows"]] == [
        "unconstrained", "constrained"
    ] * len(schemas)
    for row in table["rows"]:
        assert row[2:6] == [8, 5, 40, 40]
        assert row[5:] == [40, 0, 1.0, 0]

    assert len(calls) == 240
    assert all(call["temperature"] == 1.0 for call in calls)
    assert all(call["ended_eos"] for call in calls)
    assert all((call["fsm"] is not None) == call["constrained"] for call in calls)
    assert all((call["index"] is not None) == call["constrained"] for call in calls)
    assert len({call["prompt_ids"] for call in calls}) == 3 * 8
    assert {call["seed"] for call in calls} == set(range(5))
    for start in range(0, len(calls), 80):
        first_pairs = [(call["prompt_ids"], call["seed"])
                       for call in calls[start:start + 40]]
        second_pairs = [(call["prompt_ids"], call["seed"])
                        for call in calls[start + 40:start + 80]]
        assert second_pairs == first_pairs


def test_json_valid_rate_separates_malformed_mismatch_and_length_limited(monkeypatch):
    def fsm_boom(*args, **kwargs):
        raise AssertionError("FSM accept/compile is not the JSON validity check")

    monkeypatch.setattr(runner, "compile_fsm", fsm_boom)
    monkeypatch.setattr(runner, "is_accept", fsm_boom)
    group = (
        ['{"name":"a","age":}'] * 10
        + ['{"name":"a","age":"x"}'] * 10
        + [('{"name":"a","age":', False)] * 10
        + ['{"name":"a","age":1}'] * 10
    )
    table, _calls = _run_json_table(monkeypatch, [OBJECT_SCHEMA], group + group)

    assert len(table["rows"]) == 2
    assert [row[1] for row in table["rows"]] == ["unconstrained", "constrained"]
    for row in table["rows"]:
        assert row[2:5] == [8, 5, 40]
        assert row[5:] == [10, 0, 0.25, 10]
    # Only a decoded prefix that the schema FSM can still complete is counted
    # as length-limited. Malformed JSON and schema mismatches are not.


def test_json_valid_rate_uses_independent_validator_not_fsm(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("the JSON validity check used the FSM path")

    monkeypatch.setattr(runner, "compile_fsm", boom)
    monkeypatch.setattr(runner, "is_accept", boom)
    monkeypatch.setattr(runner, "step_fsm", boom)
    seen = []

    def recording_validate(schema, value):
        seen.append(value)
        return real_validate_instance(schema, value)

    monkeypatch.setattr(
        runner, "validate_instance", recording_validate, raising=False)
    # This text is accepted by json.loads + validate_instance(number), although
    # the compact number regex does not accept an exponent without a sign.
    table, _calls = _run_json_table(
        monkeypatch, [NUMBER_SCHEMA], ["1e10"] * 80)

    assert len(seen) == 80
    assert len(table["rows"]) == 2
    for row in table["rows"]:
        assert row[4] == 40
        assert row[5:] == [40, 0, 1.0, 0]


def test_json_valid_rate_independent_validator_rejection_is_mismatch(monkeypatch):
    def reject(schema, value):
        raise SchemaError("independent validator rejected this value")

    monkeypatch.setattr(
        runner, "validate_instance", reject, raising=False)
    table, _calls = _run_json_table(
        monkeypatch, [NUMBER_SCHEMA], ["1"] * 80)

    # "1" is accepted by the number FSM, but the independent validator decides
    # the match; a FSM-only implementation would incorrectly count 40 here.
    assert len(table["rows"]) == 2
    for row in table["rows"]:
        assert row[5:] == [0, 0, 0.0, 0]


def test_json_valid_rate_value_uses_total_counts_not_rounded_row_average(
        monkeypatch, capsys):
    rows = [
        ["object", "unconstrained", 8, 5, 40, 1, 0, 0.0333, 0],
        ["object", "constrained", 8, 5, 40, 1, 0, 0.0333, 0],
        ["enum", "unconstrained", 4, 5, 20, 1, 0, 0.05, 0],
        ["enum", "constrained", 4, 5, 20, 1, 0, 0.05, 0],
        ["number", "unconstrained", 4, 5, 20, 1, 0, 0.05, 0],
        ["number", "constrained", 4, 5, 20, 1, 0, 0.05, 0],
    ]

    def fake_table(*args, **kwargs):
        return {
            "columns": runner.JSON_VALID_RATE_COLUMNS,
            "rows": rows,
            "meta": {},
        }

    monkeypatch.setattr(runner, "json_valid_rate_table", fake_table)
    assert runner.main(["--json-valid-rate", "--json"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["value"] == pytest.approx(3 / 80)
    assert output["value"] != pytest.approx((0.0333 + 0.05 + 0.05) / 3)


def test_json_valid_rate_cli_passes_sampling_arguments(monkeypatch, capsys):
    calls = []

    def fake_table(*args, **kwargs):
        calls.append(kwargs)
        return {
            "columns": runner.JSON_VALID_RATE_COLUMNS,
            "rows": [["schema", "constrained", 8, 5, 40, 40, 0, 1.0, 0]],
            "meta": {},
        }

    monkeypatch.setattr(runner, "json_valid_rate_table", fake_table)
    assert runner.main([
        "--json-valid-rate", "--prompts", "8", "--seeds", "5",
        "--max-new-tokens", "7", "--threads", "2", "--json",
    ]) == 0
    assert calls == [{
        "schemas": None,
        "prompts": 8,
        "seeds": 5,
        "max_new_tokens": 7,
        "threads": 2,
    }]
    output = json.loads(capsys.readouterr().out)
    assert output["value"] == 1.0
