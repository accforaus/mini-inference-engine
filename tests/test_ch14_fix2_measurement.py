"""F199 fix2 measurement-path regression contracts."""

from types import SimpleNamespace

import pytest
import torch

from mie import cli
from mie import constrained_decoding as cd


class _RegexTokenizer:
    eos_id = 3

    def decoded_token_texts(self):
        return {0: "1", 1: "2", 2: "x", 3: ""}

    def encode(self, _text):
        return [9]

    def decode(self, ids):
        # A fake EOS with visible text makes accidental inclusion observable.
        return "".join({0: "1", 1: "2", 2: "x", 3: "<eos>"}[i] for i in ids)


class _RegexModel:
    def __init__(self):
        self._param = torch.zeros(1)

    def parameters(self):
        return iter([self._param])


def test_cli_regex_generation_does_not_rescan_and_strips_eos(monkeypatch, capsys):
    state = {"generating": False}
    real_allowed = cd.allowed_tokens

    def allowed_tokens(*args, **kwargs):
        if state["generating"]:
            raise AssertionError("generation or result reporting scanned the vocabulary")
        return real_allowed(*args, **kwargs)

    monkeypatch.setattr(cd, "allowed_tokens", allowed_tokens)
    monkeypatch.setattr(
        cli, "_load_model_and_tokenizer",
        lambda *args, **kwargs: (_RegexModel(), _RegexTokenizer()),
    )

    def fake_generate(*args, **kwargs):
        state["generating"] = True
        return [0, 3]

    monkeypatch.setattr(cli, "_generate_sample", fake_generate)
    args = SimpleNamespace(
        model="unused", dtype="fp32", device="cpu", regex="[0-9]+",
        prompt=None, max_new_tokens=4, temperature=0.0, top_k=None,
        top_p=None, seed=0, samples=1,
    )

    assert cli._cmd_generate_regex(args) == 0
    output = capsys.readouterr().out
    assert "<eos>" not in output
    assert "allowed_tokens(start):" in output


def test_json_stdout_value_uses_eos_match_counts(monkeypatch, capsys):
    from bench import run_ch14_structured as runner

    rows = [
        ["object", "unconstrained", 8, 5, 40, 0, 0, 0.0, 0],
        ["object", "constrained", 8, 5, 40, 2, 1, 0.05, 3],
        ["number", "unconstrained", 4, 5, 20, 1, 0, 0.05, 0],
        ["number", "constrained", 4, 5, 20, 3, 0, 0.15, 2],
    ]

    def fake_table(*args, **kwargs):
        return {
            "columns": runner.JSON_VALID_RATE_COLUMNS,
            "rows": rows,
            "meta": {},
        }

    monkeypatch.setattr(runner, "json_valid_rate_table", fake_table)
    assert runner.main(["--json-valid-rate", "--json"]) == 0
    output = __import__("json").loads(capsys.readouterr().out)
    assert output["value"] == pytest.approx(6 / 120)
