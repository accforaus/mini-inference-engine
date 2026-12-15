"""ch04 KV 캐시 바이트 계산 시험.

계산식은 sim.kv_cache(기준 구현)를 쓰고, mie.cost.memory는 ModelConfig를 받아 sim 함수를 부른다.
이 파일에는 torch 없이 도는 시험만 둔다. 캐시 객체(ContiguousKVCache) 시험은 torch가 들어오는 단계에서 추가한다.
"""

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mie.config import ModelConfig
from mie.cost.memory import (
    KV_REPORT_SEQS,
    SEQ_QWEN3_8B,
    kv_bytes_for,
    kv_bytes_per_token,
    max_context_for_budget,
    weight_bytes,
)
from sim import kv_cache as sim_kv

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "configs"
SMOLLM2 = FIXTURES / "smollm2-135m" / "config.json"
QWEN3_8B = FIXTURES / "qwen3-8b" / "config.json"
QWEN3_8B_INDEX = FIXTURES / "qwen3-8b" / "model.safetensors.index.json"
QWEN3_06B = FIXTURES / "qwen3-0.6b" / "config.json"


def run_cli(*args, env=None):
    return subprocess.run(
        [sys.executable, "-m", "mie.cli", *args], capture_output=True, text=True, cwd=ROOT, env=env
    )


def smollm2_cfg():
    return ModelConfig.from_hf(SMOLLM2)


def qwen3_8b_cfg():
    return ModelConfig.from_hf(QWEN3_8B)


def qwen3_06b_cfg():
    return ModelConfig.from_hf(QWEN3_06B)


def test_kv_bytes_smollm2_by_hand():
    # SmolLM2-135M: L=30, KV 헤드 3, head_dim 64. 2*30*3*64*2048*1*2
    cfg = smollm2_cfg()
    assert kv_bytes_for(cfg, seq=2048, batch=1, dtype="bf16") == 47_185_920


def test_kv_bytes_qwen3_8b_by_hand():
    # Qwen3-8B: L=36, KV 헤드 8, head_dim 128. 2*36*8*128*4096*1*2
    cfg = qwen3_8b_cfg()
    assert kv_bytes_for(cfg, seq=4096, batch=1, dtype="bf16") == 603_979_776


def test_kv_bytes_qwen3_0_6b_uses_explicit_head_dim():
    # Qwen3-0.6B는 head_dim 128을 명시한다. hidden_size // heads(64)로 센 값과 달라야 한다.
    cfg = qwen3_06b_cfg()
    assert cfg.head_dim == 128
    explicit = kv_bytes_for(cfg, seq=2048, batch=1, dtype="bf16")
    derived_cfg = dataclasses.replace(cfg, head_dim=cfg.hidden_size // cfg.num_attention_heads)
    derived = kv_bytes_for(derived_cfg, seq=2048, batch=1, dtype="bf16")
    assert explicit == 2 * 28 * 8 * 128 * 2048 * 1 * 2 == 234_881_024
    assert derived == 2 * 28 * 8 * 64 * 2048 * 1 * 2
    assert explicit != derived


def test_kv_bytes_boundaries():
    cfg = smollm2_cfg()
    assert kv_bytes_for(cfg, seq=0, batch=1, dtype="bf16") == 0
    per_token = kv_bytes_per_token(cfg, dtype="bf16")
    for batch in (1, 3, 8):
        assert kv_bytes_for(cfg, seq=1, batch=batch, dtype="bf16") == per_token * batch


def test_per_token_excludes_batch():
    cfg = qwen3_8b_cfg()
    # per_token = 2*L*H_kv*d*bytes. 배치를 곱하지 않는다.
    assert kv_bytes_per_token(cfg, dtype="bf16") == 2 * 36 * 8 * 128 * 2 == 147_456
    for batch in (1, 2, 16):
        assert kv_bytes_for(cfg, seq=7, batch=batch, dtype="bf16") == 7 * kv_bytes_per_token(cfg, dtype="bf16") * batch


def test_gqa_vs_mha_ratio():
    # 같은 구성에서 KV 헤드를 Q 헤드 수로 바꾸면 값이 H/H_kv배가 된다.
    cfg = smollm2_cfg()
    gqa = kv_bytes_for(cfg, seq=1024, batch=1, dtype="bf16")
    mha_cfg = dataclasses.replace(cfg, num_key_value_heads=cfg.num_attention_heads)
    mha = kv_bytes_for(mha_cfg, seq=1024, batch=1, dtype="bf16")
    assert cfg.num_attention_heads == 9 and cfg.num_key_value_heads == 3
    assert mha / gqa == 3


def test_max_context_inverts_kv_bytes():
    # n = max_context_for_budget이면 weight + kv(n) <= budget < weight + kv(n+1).
    # 예산이 가중치보다 작은 경우는 0을 돌려주는 시험에서 따로 본다.
    for budget in (24 * 2**30, 32 * 2**30, 17 * 10**9):
        cfg = qwen3_8b_cfg()
        weight = weight_bytes(cfg, dtype="bf16")
        n = max_context_for_budget(cfg, budget_bytes=budget, batch=1, dtype="bf16")
        assert weight + kv_bytes_for(cfg, seq=n, batch=1, dtype="bf16") <= budget
        assert budget < weight + kv_bytes_for(cfg, seq=n + 1, batch=1, dtype="bf16")


def test_max_context_zero_when_weights_exceed_budget():
    cfg = qwen3_8b_cfg()
    weight = weight_bytes(cfg, dtype="bf16")
    assert max_context_for_budget(cfg, budget_bytes=weight - 1, batch=1, dtype="bf16") == 0
    assert max_context_for_budget(cfg, budget_bytes=weight, batch=1, dtype="bf16") == 0


def test_weight_bytes_counts_tied_embedding_once():
    # 묶인 임베딩(SmolLM2-135M)은 한 번만 센다. 묶이지 않은 판과 정확히 V*h*bytes만큼 차이다.
    cfg = smollm2_cfg()
    assert cfg.tie_word_embeddings is True
    tied = weight_bytes(cfg, dtype="bf16")
    untied = weight_bytes(dataclasses.replace(cfg, tie_word_embeddings=False), dtype="bf16")
    assert untied - tied == cfg.vocab_size * cfg.hidden_size * 2


def test_weight_bytes_matches_index_total():
    # Qwen3-8B의 bf16 가중치 바이트가 저장소 index의 metadata.total_size와 정수로 같다.
    cfg = qwen3_8b_cfg()
    total = json.loads(QWEN3_8B_INDEX.read_text())["metadata"]["total_size"]
    assert weight_bytes(cfg, dtype="bf16") == total == 16_381_470_720


def test_kv_cache_vectors_match():
    # vectors/kv_cache.json의 모든 case를 함수로 재계산한다.
    doc = json.loads((ROOT / "vectors" / "kv_cache.json").read_text())
    funcs = {
        "kv_breakdown": sim_kv.kv_breakdown,
        "kv_bytes_per_token": sim_kv.kv_bytes_per_token,
        "max_context_for_budget": sim_kv.max_context_for_budget,
    }
    seen = set()
    for case in doc["cases"]:
        func = case.get("func", "kv_breakdown")
        assert func in funcs
        seen.add(func)
        assert funcs[func](**case["input"]) == case["expected"], case["name"]
    # 새 함수의 case가 파일에 들어 있어야 한다.
    assert {"kv_bytes_per_token", "max_context_for_budget"} <= seen


def test_cli_kv_bytes_config_matches_ints():
    # --config 방식과 정수 인자 방식의 출력이 같아야 한다.
    by_config = run_cli("kv-bytes", "--config", str(SMOLLM2), "--seq", "2048",
                        "--batch", "1", "--dtype", "bf16")
    assert by_config.returncode == 0, by_config.stderr
    assert by_config.stdout == "47185920\n"
    by_ints = run_cli("kv-bytes", "--layers", "30", "--kv-heads", "3", "--head-dim", "64",
                      "--seq", "2048", "--batch", "1", "--dtype", "bf16")
    assert by_ints.returncode == 0, by_ints.stderr
    assert by_config.stdout == by_ints.stdout


def test_cli_kv_bytes_model_matches_ints():
    # --model, --config, 정수 인자 방식의 출력 바이트가 같아야 한다.
    # --model은 models.toml의 고정 revision에서 config만 받는다(가중치를 받지 않는다).
    by_model = run_cli("kv-bytes", "--model", "HuggingFaceTB/SmolLM2-135M", "--seq", "2048",
                       "--batch", "1", "--dtype", "bf16")
    assert by_model.returncode == 0, by_model.stderr
    by_config = run_cli("kv-bytes", "--config", str(SMOLLM2), "--seq", "2048",
                        "--batch", "1", "--dtype", "bf16")
    assert by_config.returncode == 0, by_config.stderr
    by_ints = run_cli("kv-bytes", "--layers", "30", "--kv-heads", "3", "--head-dim", "64",
                      "--seq", "2048", "--batch", "1", "--dtype", "bf16")
    assert by_ints.returncode == 0, by_ints.stderr
    assert by_model.stdout == by_config.stdout == by_ints.stdout == "47185920\n"


@pytest.mark.parametrize(
    "repo,fixture_dir,remote_names,expected_downloaded,expected_bytes",
    [
        # 쪼개진 모델(Qwen3-8B): 저장소에 config, index, 청크 가중치가 모두 있다. index까지 받아야 한다.
        ("Qwen/Qwen3-8B", "qwen3-8b",
         ["config.json", "model-00001-of-00002.safetensors",
          "model-00002-of-00002.safetensors", "model.safetensors.index.json"],
         ["config.json", "model.safetensors.index.json"], 301_989_888),
        # 단일 파일 모델(SmolLM2-135M): 저장소에 config와 model.safetensors 하나만 있고 index가 없다.
        ("HuggingFaceTB/SmolLM2-135M", "smollm2-135m",
         ["config.json", "model.safetensors"],
         ["config.json"], 47_185_920),
    ],
)
def test_cli_kv_bytes_model_requests_only_config_and_index(
        monkeypatch, tmp_path, capsys, repo, fixture_dir, remote_names,
        expected_downloaded, expected_bytes):
    # --model은 config.json과 model.safetensors.index.json(있을 때)만 요청하고
    # 가중치 파일 패턴은 요청하지 않는다. snapshot_download를 가짜로 바꿔 네트워크 없이 확인한다.
    # 독립 확인 r1의 뮤턴트 M8(cli의 with_index=False), M10(allow_patterns에서 index 제거)을 죽이는 고정이다.
    import fnmatch

    import mie.cli as cli
    import mie.models as models

    calls = []
    downloaded = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        patterns = kwargs.get("allow_patterns")
        names = [n for n in remote_names
                 if patterns is None or any(fnmatch.fnmatch(n, p) for p in patterns)]
        dest = tmp_path / "snap"
        dest.mkdir(parents=True, exist_ok=True)
        for name in names:
            fixture = FIXTURES / fixture_dir / name
            if fixture.exists():
                (dest / name).write_bytes(fixture.read_bytes())
            else:
                (dest / name).write_bytes(b"DUMMY")  # 가중치는 읽지 않으므로 내용 없는 더미로 충분하다
        downloaded.append(sorted(p.name for p in dest.iterdir()))
        return str(dest)

    monkeypatch.setattr(models, "snapshot_download", fake_snapshot_download)
    rc = cli.main(["kv-bytes", "--model", repo, "--seq", "2048",
                   "--batch", "1", "--dtype", "bf16"])
    out = capsys.readouterr().out
    assert rc == 0
    assert out == f"{expected_bytes}\n"

    assert len(calls) == 1
    assert calls[0]["repo_id"] == repo
    assert calls[0]["revision"] == models.resolve(repo).revision
    patterns = calls[0]["allow_patterns"]
    assert patterns is not None
    assert set(patterns) == {"config.json", "model.safetensors.index.json"}
    # 가중치 파일과 매칭될 수 있는 패턴이 하나도 없다.
    weights = [n for n in remote_names if n.endswith(".safetensors")]
    for pattern in patterns:
        assert not any(fnmatch.fnmatch(n, pattern) for n in weights)
    # 실제로 받은 것도 config와 index(있을 때)뿐이다.
    assert downloaded == [sorted(expected_downloaded)]


def test_cli_kv_bytes_seq_list_table(tmp_path):
    # --table-out이 있으면 열 seq·bytes의 표를 seq 오름차순으로 $EVIDENCE_TABLE_DIR에 쓴다.
    env = {**os.environ, "EVIDENCE_TABLE_DIR": str(tmp_path)}
    r = run_cli("kv-bytes", "--config", str(SMOLLM2), "--seq-list", "64,16,32",
                "--batch", "1", "--dtype", "bf16", "--table-out", "kv_bytes.json", env=env)
    assert r.returncode == 0, r.stderr
    doc = json.loads((tmp_path / "kv_bytes.json").read_text())
    assert [column["name"] for column in doc["columns"]] == ["seq", "bytes"]
    assert [row[0] for row in doc["rows"]] == [16, 32, 64]  # 입력 순서가 달라도 표는 오름차순
    per_token = 2 * 30 * 3 * 64 * 2
    assert [row[1] for row in doc["rows"]] == [s * per_token for s in (16, 32, 64)]


def test_cli_head_dim_table_two_rows(tmp_path):
    # Qwen3-0.6B config으로 explicit·derived 두 행을 쓴다. 두 bytes_per_token이 달라야 한다.
    env = {**os.environ, "EVIDENCE_TABLE_DIR": str(tmp_path)}
    r = run_cli("kv-bytes", "--config", str(QWEN3_06B), "--head-dim-check",
                "--dtype", "bf16", "--table-out", "head_dim.json", env=env)
    assert r.returncode == 0, r.stderr
    doc = json.loads((tmp_path / "head_dim.json").read_text())
    assert [column["name"] for column in doc["columns"]] == [
        "head_dim_source", "head_dim", "bytes_per_token"]
    rows = doc["rows"]
    assert [row[0] for row in rows] == ["explicit", "derived"]
    assert int(rows[0][2]) == 2 * 28 * 8 * 128 * 2
    assert int(rows[1][2]) == 2 * 28 * 8 * 64 * 2
    assert rows[0][2] != rows[1][2]


def test_cli_kv_bytes_seq_list_stdout():
    r = run_cli("kv-bytes", "--config", str(SMOLLM2), "--seq-list", "16,32,64",
                "--batch", "1", "--dtype", "bf16")
    assert r.returncode == 0, r.stderr
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    assert lines[0].split("\t") == ["seq", "bytes"]
    per_token = 2 * 30 * 3 * 64 * 2
    assert lines[1:] == [f"16\t{16 * per_token}", f"32\t{32 * per_token}", f"64\t{64 * per_token}"]


def test_cli_head_dim_check_two_rows():
    r = run_cli("kv-bytes", "--config", str(QWEN3_06B), "--head-dim-check", "--dtype", "bf16")
    assert r.returncode == 0, r.stderr
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    assert lines[0].split("\t") == ["head_dim_source", "head_dim", "bytes_per_token"]
    explicit, derived = lines[1].split("\t"), lines[2].split("\t")
    assert explicit[0] == "explicit" and explicit[1] == "128"
    assert derived[0] == "derived" and derived[1] == "64"
    assert explicit[2] != derived[2]
    assert int(explicit[2]) == 2 * 28 * 8 * 128 * 2
    assert int(derived[2]) == 2 * 28 * 8 * 64 * 2


def test_cli_mha_ratio_json():
    r = run_cli("kv-bytes", "--config", str(SMOLLM2), "--mha-ratio", "--dtype", "bf16", "--json")
    assert r.returncode == 0, r.stderr
    doc = json.loads([ln for ln in r.stdout.splitlines() if ln.strip()][-1])
    assert doc["value"] == 3
    assert type(doc["value"]) is int


def test_cli_mha_ratio_json_without_dtype():
    # 메모 6.6절의 --mha-ratio 명령은 --dtype을 붙이지 않는다(비는 dtype에 의존하지 않는다).
    r = run_cli("kv-bytes", "--config", str(SMOLLM2), "--mha-ratio", "--json")
    assert r.returncode == 0, r.stderr
    doc = json.loads([ln for ln in r.stdout.splitlines() if ln.strip()][-1])
    assert doc["value"] == 3


def test_cli_budget_gib_json():
    cfg = qwen3_8b_cfg()
    want = max_context_for_budget(cfg, budget_bytes=24 * 2**30, batch=1, dtype="bf16")
    wrong = max_context_for_budget(cfg, budget_bytes=24 * 10**9, batch=1, dtype="bf16")
    r = run_cli("kv-bytes", "--config", str(QWEN3_8B), "--budget-gib", "24",
                "--batch", "1", "--dtype", "bf16", "--json")
    assert r.returncode == 0, r.stderr
    doc = json.loads([ln for ln in r.stdout.splitlines() if ln.strip()][-1])
    assert doc["value"] == want
    assert type(doc["value"]) is int
    assert want != wrong


def test_sim_kv_cache_matches_mie_memory():
    # 같은 구성 묶음에서 sim(정수 인자)과 mie(ModelConfig)의 짝이 같다.
    boundary = smollm2_cfg()
    for cfg in (smollm2_cfg(), qwen3_8b_cfg(), qwen3_06b_cfg(),
                dataclasses.replace(boundary, head_dim=boundary.head_dim)):
        for dtype in ("bf16", "fp32"):
            for seq in (0, 1, 2048):
                args = dict(layers=cfg.num_hidden_layers, kv_heads=cfg.num_key_value_heads,
                            head_dim=cfg.head_dim, seq=seq, batch=2, dtype=dtype)
                assert sim_kv.kv_bytes(**args) == kv_bytes_for(cfg, seq=seq, batch=2, dtype=dtype)
            p_args = dict(layers=cfg.num_hidden_layers, kv_heads=cfg.num_key_value_heads,
                          head_dim=cfg.head_dim, dtype=dtype)
            assert sim_kv.kv_bytes_per_token(**p_args) == kv_bytes_per_token(cfg, dtype=dtype)
            weight = weight_bytes(cfg, dtype=dtype)
            budget = weight + 5 * kv_bytes_per_token(cfg, dtype=dtype) * 2
            n_args = dict(layers=cfg.num_hidden_layers, kv_heads=cfg.num_key_value_heads,
                          head_dim=cfg.head_dim, batch=2, dtype=dtype,
                          budget_bytes=budget, weight_bytes=weight)
            assert sim_kv.max_context_for_budget(**n_args) == max_context_for_budget(
                cfg, budget_bytes=budget, batch=2, dtype=dtype)


def test_report_seq_constants():
    assert KV_REPORT_SEQS == (16, 32, 48, 64)
    assert SEQ_QWEN3_8B == (1024, 2048, 4096, 8192, 16384, 32768, 40960)
    # 마지막 값은 Qwen3-8B config의 max_position_embeddings와 같다.
    assert SEQ_QWEN3_8B[-1] == qwen3_8b_cfg().max_position_embeddings