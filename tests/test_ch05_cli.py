"""ch05 새 CLI의 잘못된 입력은 모델을 읽기 전에 실패해야 한다."""

import pytest

from mie import cli


@pytest.fixture(autouse=True)
def _reject_model_download(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("잘못된 인자를 확인하기 전에 모델을 받으면 안 된다")

    monkeypatch.setattr("mie.models.snapshot", fail)


def test_ch05_commands_are_registered():
    parser = cli.build_parser()
    bench = parser.parse_args([
        "bench", "phases", "--model", "smollm2-135m",
        "--prompt-lens", "32,128", "--max-new-tokens", "4", "--repeat", "1",
    ])
    assert bench.bench_command == "phases"
    cost = parser.parse_args(["cost", "phases", "--model", "smollm2-135m", "--prompt-len", "128"])
    assert cost.command == "cost"
    assert cost.cost_command == "phases"


@pytest.mark.parametrize(
    "argv",
    [
        ["bench", "phases", "--prompt-lens", ""],
        ["bench", "phases", "--prompt-lens", "32,-1"],
        ["bench", "phases", "--batch", "0"],
        ["bench", "phases", "--max-new-tokens", "0"],
        ["cost", "phases", "--prompt-len", "0"],
        ["cost", "phases", "--prompt-len", "128", "--batch", "0"],
    ],
)
def test_ch05_commands_reject_invalid_numeric_input(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code != 0
    assert "invalid choice" not in capsys.readouterr().err


def test_ch05_cost_rejects_config_and_model_together(tmp_path):
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cli.main(["cost", "phases", "--config", str(config), "--model", "smollm2-135m"])
    assert exc.value.code != 0
