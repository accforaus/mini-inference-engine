"""ch15 RoPE Scaling 계산과 eval passkey CLI 시험."""

import importlib
import math

import pytest

import mie.cli as cli


def _rope():
    try:
        return importlib.import_module("mie.rope_scaling")
    except ModuleNotFoundError as exc:
        pytest.fail(f"mie.rope_scaling을 찾을 수 없다: {exc}")


def test_rope_angles_match_formula():
    mod = _rope()
    angles = mod.rope_angles(4, theta=100.0)
    assert angles == pytest.approx([1.0, 0.1])
    assert mod.rope_angles(8, theta=100.0) == pytest.approx(
        [100.0 ** (-2.0 * i / 8) for i in range(4)]
    )


def test_rope_angles_reject_bad_shape():
    mod = _rope()
    with pytest.raises(ValueError):
        mod.rope_angles(3)
    with pytest.raises(ValueError):
        mod.rope_angles(4, theta=0.0)


def test_rope_wavelengths_are_rotation_periods():
    mod = _rope()
    angles = mod.rope_angles(4, theta=100.0)
    wavelengths = mod.rope_wavelengths(4, theta=100.0)
    assert wavelengths == pytest.approx([2 * math.pi / angle for angle in angles])
    assert wavelengths[0] == pytest.approx(2 * math.pi)
    assert wavelengths[1] > wavelengths[0]


def test_position_scale_none_and_linear():
    mod = _rope()
    assert mod.position_scale("none", 4, 16) == 1.0
    assert mod.position_scale("linear", 4, 16) == pytest.approx(0.25)
    assert mod.position_scale("linear", 4, 2) == 1.0
    with pytest.raises(ValueError):
        mod.position_scale("bogus", 4, 16)


def test_yarn_scale_is_explicit_overview_scale():
    mod = _rope()
    assert mod.position_scale("yarn", 4, 16) == pytest.approx(0.5)
    assert "개관" in mod.position_scale.__doc__
    assert "전체 YaRN" in mod.position_scale.__doc__


def test_scaled_frequencies_use_position_scale():
    mod = _rope()
    frequencies = [1.0, 0.1]
    assert mod.scaled_frequencies(
        frequencies, "none", original_context=4, current_length=16
    ) == frequencies
    assert mod.scaled_frequencies(
        frequencies, "linear", original_context=4, current_length=16
    ) == pytest.approx([0.25, 0.025])
    assert mod.scaled_frequencies(
        frequencies, "yarn", original_context=4, current_length=16
    ) == pytest.approx([0.5, 0.05])


def test_interpolate_positions_scales_each_position():
    mod = _rope()
    assert mod.interpolate_positions(
        [0, 4, 8], "linear", original_context=4, current_length=8
    ) == pytest.approx([0.0, 2.0, 4.0])
    assert mod.interpolate_positions(
        [0, 4, 8], "none", original_context=4, current_length=8
    ) == [0, 4, 8]


def test_sim_rope_position_scale():
    from sim import rope as mod

    assert mod.position_scale("none", 4, 16) == 1.0
    assert mod.position_scale("linear", 4, 16) == pytest.approx(0.25)
    assert mod.position_scale("yarn", 4, 16) == pytest.approx(0.5)


def test_sim_rope_interpolate_positions():
    from sim import rope as mod

    assert mod.interpolate_positions(
        [0, 4, 8], "linear", original_context=4, current_length=8
    ) == pytest.approx([0.0, 2.0, 4.0])
    assert mod.interpolate_positions(
        [0, 4, 8], "none", original_context=4, current_length=8
    ) == [0, 4, 8]
    assert mod.interpolate_positions(
        [0, 4, 8], "yarn", original_context=4, current_length=16
    ) == pytest.approx([0.0, 2.0, 4.0])


def test_eval_passkey_parser_accepts_length_and_scaling_sweep():
    args = cli.build_parser().parse_args([
        "eval", "passkey", "--lengths", "64,128",
        "--rope-scaling", "none,linear,yarn",
    ])
    assert args.lengths == [64, 128]
    assert args.rope_scaling == ["none", "linear", "yarn"]


def test_eval_passkey_rejects_empty_lengths(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["eval", "passkey", "--lengths", ""])
    assert exc.value.code != 0
    assert "lengths" in capsys.readouterr().err


def test_eval_passkey_rejects_unknown_scaling(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["eval", "passkey", "--lengths", "64", "--rope-scaling", "bogus"])
    assert exc.value.code != 0
    assert "rope-scaling" in capsys.readouterr().err


def test_rope_vectors_match_regeneration():
    mod = _rope()
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "vectors" / "rope.json"
    assert path.is_file()
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["cases"]
    for case in doc["cases"]:
        inp = case["input"]
        assert case["expected"]["angles"] == mod.rope_angles(
            inp["head_dim"], inp["theta"]
        )
        assert case["expected"]["wavelengths"] == mod.rope_wavelengths(
            inp["head_dim"], inp["theta"]
        )
        for method in ("none", "linear", "yarn"):
            assert case["expected"]["scaled_" + method] == mod.scaled_frequencies(
                mod.rope_angles(inp["head_dim"], inp["theta"]), method,
                original_context=inp["original_context"],
                current_length=inp["current_length"],
            )
