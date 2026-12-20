"""ch06 타일 어텐션과 online softmax의 RED 시험.

아직 존재하지 않는 커널·시뮬레이터·CLI를 원하는 API로 부른다. 따라서 현재는
기능이 없어서 실패하고, GREEN 구현이 같은 계약을 지키면 통과해야 한다.
"""

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from mie import cli

SEED = 20261219


def _full_matrix_reference(q, k, v, *, causal):
    """전체 점수 행렬을 float64로 만들어 타일 구현의 독립 기준을 만든다."""
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    n_heads, seq, dim = q.shape
    n_kv = k.shape[0]
    group = n_heads // n_kv
    k_rep = np.repeat(k, group, axis=0)
    v_rep = np.repeat(v, group, axis=0)
    scores = q @ k_rep.transpose(0, 2, 1) / np.sqrt(np.float64(dim))
    if causal:
        future = np.triu(np.ones((seq, seq), dtype=bool), k=1)
        scores[:, future] = -np.inf
    shifted = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=-1, keepdims=True)
    return probs @ v_rep


def _random_arrays(seq, *, batch, heads, kv_heads, dim, dtype):
    rng = np.random.default_rng(SEED + seq * 100 + heads * 10 + kv_heads)
    q = rng.standard_normal((batch, heads, seq, dim))
    k = rng.standard_normal((batch, kv_heads, seq, dim))
    v = rng.standard_normal((batch, kv_heads, seq, dim))
    return q.astype(dtype), k.astype(dtype), v.astype(dtype)


@pytest.mark.parametrize(
    "seq,block,causal,kv_heads",
    [
        (1, 1, True, 1),
        (5, 1, False, 2),
        (5, 2, True, 1),
        (5, 3, False, 2),
        (5, 8, True, 1),
        (7, 4, True, 2),
        (7, 3, False, 1),
    ],
)
def test_pytorch_online_softmax_matches_full_matrix_reference(seq, block, causal, kv_heads):
    from mie.kernels.attention_tiled import online_softmax_attention

    q_np, k_np, v_np = _random_arrays(
        seq, batch=1, heads=2, kv_heads=kv_heads, dim=4, dtype=np.float32
    )
    expected = _full_matrix_reference(q_np[0], k_np[0], v_np[0], causal=causal)
    actual = online_softmax_attention(
        torch.from_numpy(q_np),
        torch.from_numpy(k_np),
        torch.from_numpy(v_np),
        block,
        causal=causal,
    )
    actual_np = actual.detach().cpu().numpy()[0]
    np.testing.assert_allclose(actual_np, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize(
    "seq,block,causal,kv_heads",
    [
        (1, 1, True, 1),
        (5, 1, False, 2),
        (5, 2, True, 1),
        (5, 3, False, 2),
        (5, 8, True, 1),
        (7, 4, True, 2),
        (7, 3, False, 1),
    ],
)
def test_numpy_tiled_matches_full_matrix_reference(seq, block, causal, kv_heads):
    from mie.ref.numpy_attention import attention_tiled

    q_np, k_np, v_np = _random_arrays(
        seq, batch=1, heads=2, kv_heads=kv_heads, dim=4, dtype=np.float64
    )
    expected = _full_matrix_reference(q_np[0], k_np[0], v_np[0], causal=causal)
    actual = attention_tiled(q_np[0], k_np[0], v_np[0], block, causal=causal)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_online_softmax_step_matches_hand_calculation():
    from sim.online_softmax import online_softmax_step

    first_scores = [1.0, 2.0, -1.0]
    first_m, first_l = online_softmax_step(first_scores, 0.5, 2.0)
    expected_first_m = max(0.5, *first_scores)
    expected_first_l = 2.0 * math.exp(0.5 - expected_first_m) + math.fsum(
        math.exp(score - expected_first_m) for score in first_scores
    )
    assert first_m == pytest.approx(expected_first_m)
    assert first_l == pytest.approx(expected_first_l, rel=1e-12, abs=1e-12)

    second_scores = [0.5, -2.0]
    second_m, second_l = online_softmax_step(second_scores, first_m, first_l)
    expected_second_m = max(expected_first_m, *second_scores)
    expected_second_l = expected_first_l * math.exp(
        expected_first_m - expected_second_m
    ) + math.fsum(math.exp(score - expected_second_m) for score in second_scores)
    assert second_m == pytest.approx(expected_second_m)
    assert second_l == pytest.approx(expected_second_l, rel=1e-12, abs=1e-12)


def test_hbm_traffic_models_match_hand_calculation():
    from sim.online_softmax import hbm_traffic_naive, hbm_traffic_tiled

    # 접근 횟수이고 상수를 1로 둔 Theorem 2 모델: 표준 Nd+N^2, 타일 N^2d^2/M.
    assert hbm_traffic_naive(8, 4, 16) == pytest.approx(8 * 4 + 8**2)
    assert hbm_traffic_tiled(8, 4, 16) == pytest.approx(8**2 * 4**2 / 16)
    assert hbm_traffic_naive(4, 2, 8) == pytest.approx(4 * 2 + 4**2)
    assert hbm_traffic_tiled(4, 2, 8) == pytest.approx(4**2 * 2**2 / 8)


@pytest.mark.parametrize("m", [0, -1, 1.5, True])
def test_hbm_traffic_naive_rejects_invalid_m(m):
    from sim.online_softmax import hbm_traffic_naive

    with pytest.raises((TypeError, ValueError)):
        hbm_traffic_naive(8, 4, m)


@pytest.mark.parametrize("m", [0, -1, 1.5, True])
def test_hbm_traffic_tiled_rejects_invalid_m(m):
    from sim.online_softmax import hbm_traffic_tiled

    with pytest.raises((TypeError, ValueError)):
        hbm_traffic_tiled(8, 4, m)


def _run_cli(*args, env=None):
    return subprocess.run(
        [sys.executable, "-m", "mie.cli", *args],
        capture_output=True,
        text=True,
        env=env,
    )


def _run_direct_memory(*args, env=None):
    script = os.path.join(os.path.dirname(__file__), "..", "bench", "run_ch06_memory.py")
    return subprocess.run(
        [sys.executable, script, *args],
        capture_output=True,
        text=True,
        env=env,
    )


def _last_json(result):
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert lines, "JSON 출력이 없다"
    return json.loads(lines[-1])


def _table_env(tmp_path):
    env = dict(os.environ)
    env["EVIDENCE_TABLE_DIR"] = str(tmp_path)
    return env


def _run_table(tmp_path, name, *args):
    result = _run_cli(*args, "--table-out", name, env=_table_env(tmp_path))
    assert result.returncode == 0, result.stderr
    return json.loads((tmp_path / name).read_text(encoding="utf-8"))


def test_attn_check_json_output():
    doc = _last_json(
        _run_cli("attn-check", "--seq", "8", "--block", "2", "--causal", "--json")
    )
    assert {"value", "unit", "passed", "params"} <= set(doc)
    assert isinstance(doc["value"], (int, float)) and not isinstance(doc["value"], bool)
    assert doc["value"] >= 0
    assert isinstance(doc["unit"], str) and doc["unit"]
    assert doc["passed"] is True
    assert doc["params"]["seq"] == 8
    assert doc["params"]["block"] == 2
    assert doc["params"]["causal"] is True


def test_attn_check_rejects_invalid_seq():
    _last_json(
        _run_cli("attn-check", "--seq", "8", "--block", "2", "--causal", "--json")
    )
    result = _run_cli("attn-check", "--seq", "0", "--block", "2", "--causal", "--json")
    assert result.returncode != 0
    assert result.stdout == ""


def test_attn_trace_json_output(tmp_path):
    doc = _run_table(tmp_path, "trace.json", "attn-trace", "--seq", "8", "--block", "2")
    assert set(doc) == {"columns", "rows"}
    names = [column["name"] for column in doc["columns"]]
    assert "block" in names and "m" in names
    assert "ell" in names or "l" in names
    assert len(doc["rows"]) == 4
    block_index = names.index("block")
    assert [row[block_index] for row in doc["rows"]] == [0, 1, 2, 3]
    assert all(len(row) == len(names) for row in doc["rows"])


def test_attn_trace_rejects_invalid_block(tmp_path):
    _run_table(tmp_path, "trace.json", "attn-trace", "--seq", "8", "--block", "2")
    result = _run_cli(
        "attn-trace", "--seq", "8", "--block", "0", "--table-out", "bad.json",
        env=_table_env(tmp_path),
    )
    assert result.returncode != 0
    assert result.stdout == ""


def test_attn_memory_json_output(tmp_path):
    doc = _run_table(
        tmp_path,
        "memory.json",
        "bench",
        "attn-memory",
        "--seq",
        "8,16",
        "--impl",
        "naive,tiled",
        "--threads",
        "2",
    )
    assert set(doc) == {"columns", "rows"}
    # 메타는 표 옆 형제 파일에 쓴다(F172).
    meta = json.loads((tmp_path / "memory.json.meta.json").read_text(encoding="utf-8"))
    assert meta["requested_threads"] == 2
    assert meta["torch_threads"] == 2
    direct = _last_json(
        _run_direct_memory("--seq", "8", "--impl", "naive", "--threads", "2", "--json")
    )
    assert direct["meta"]["requested_threads"] == 2
    assert direct["meta"]["torch_threads"] == 2
    names = [column["name"] for column in doc["columns"]]
    assert "seq" in names and "impl" in names
    assert len(doc["rows"]) == 4
    seq_index = names.index("seq")
    impl_index = names.index("impl")
    assert {(row[seq_index], row[impl_index]) for row in doc["rows"]} == {
        (8, "naive"),
        (8, "tiled"),
        (16, "naive"),
        (16, "tiled"),
    }
    memory_index = next(
        (i for i, name in enumerate(names) if any(part in name for part in ("memory", "mem", "bytes"))),
        None,
    )
    time_index = next(
        (i for i, name in enumerate(names) if any(part in name for part in ("time", "ms", "latency"))),
        None,
    )
    assert memory_index is not None and time_index is not None
    for row in doc["rows"]:
        assert row[memory_index] > 0
        assert row[time_index] > 0


def test_attn_memory_rejects_invalid_impl(tmp_path):
    _run_table(
        tmp_path,
        "memory.json",
        "bench",
        "attn-memory",
        "--seq",
        "8,16",
        "--impl",
        "naive,tiled",
    )
    result = _run_cli(
        "bench",
        "attn-memory",
        "--seq",
        "8,16",
        "--impl",
        "naive,unknown",
        "--table-out",
        "bad.json",
        env=_table_env(tmp_path),
    )
    assert result.returncode != 0
    assert result.stdout == ""


def test_direct_memory_table_path_is_parser_error(tmp_path):
    result = _run_direct_memory(
        "--seq", "8", "--impl", "naive", "--table-out", "../bad.json",
        env=_table_env(tmp_path),
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert "usage:" in result.stderr
    assert "error:" in result.stderr
    assert "Traceback" not in result.stderr


def test_attn_io_json_output():
    doc = _last_json(_run_cli("cost", "attn-io", "--seq", "8"))
    assert set(doc) == {"columns", "rows"}
    names = [column["name"] for column in doc["columns"]]
    assert "impl" in names
    assert len(doc["rows"]) == 2
    impl_index = names.index("impl")
    assert {row[impl_index] for row in doc["rows"]} == {"naive", "tiled"}
    assert all(len(row) == len(names) for row in doc["rows"])


def test_attn_io_rejects_invalid_seq():
    _last_json(_run_cli("cost", "attn-io", "--seq", "8"))
    result = _run_cli("cost", "attn-io", "--seq", "0")
    assert result.returncode != 0
    assert result.stdout == ""
