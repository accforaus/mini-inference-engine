"""ch05 새 CLI의 잘못된 입력은 모델을 읽기 전에 실패해야 한다."""

import pytest

from mie import cli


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
def test_ch05_commands_reject_invalid_numeric_input(argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code != 0


def test_ch05_cost_rejects_config_and_model_together(tmp_path):
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cli.main(["cost", "phases", "--config", str(config), "--model", "smollm2-135m"])
    assert exc.value.code != 0
