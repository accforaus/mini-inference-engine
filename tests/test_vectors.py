import json
import shutil
import subprocess
import sys
from pathlib import Path

from sim import make_vectors

ROOT = Path(__file__).resolve().parent.parent


def test_committed_vectors_match_regeneration():
    assert make_vectors.main(["--check"]) == 0


def test_check_fails_after_one_byte_change(tmp_path):
    for f in ("prng.json", "kv_cache.json"):
        shutil.copy(ROOT / "vectors" / f, tmp_path / f)
    assert make_vectors.main(["--check", "--dir", str(tmp_path)]) == 0
    p = tmp_path / "kv_cache.json"
    data = bytearray(p.read_bytes())
    i = data.index(b"version")
    data[i] = ord("V")
    p.write_bytes(bytes(data))
    assert make_vectors.main(["--check", "--dir", str(tmp_path)]) == 1


def test_check_fails_when_file_missing(tmp_path):
    shutil.copy(ROOT / "vectors" / "prng.json", tmp_path / "prng.json")
    assert make_vectors.main(["--check", "--dir", str(tmp_path)]) == 1


def test_script_exit_code_via_subprocess(tmp_path):
    script = ROOT / "sim" / "make_vectors.py"
    ok = subprocess.run([sys.executable, str(script), "--check"], cwd=ROOT)
    assert ok.returncode == 0
    (tmp_path / "prng.json").write_text("{}\n")
    bad = subprocess.run([sys.executable, str(script), "--check", "--dir", str(tmp_path)], cwd=ROOT)
    assert bad.returncode == 1


def test_vector_file_format():
    for name, min_cases in (("prng.json", 3), ("kv_cache.json", 8)):
        doc = json.loads((ROOT / "vectors" / name).read_text())
        assert doc["version"] == 1
        assert doc["generator"] == "sim/make_vectors.py"
        assert len(doc["cases"]) >= min_cases
        for case in doc["cases"]:
            assert set(case) == {"name", "input", "expected"}


def test_prng_vector_seeds():
    doc = json.loads((ROOT / "vectors" / "prng.json").read_text())
    seeds = [c["input"]["seed"] for c in doc["cases"]]
    assert seeds == [1, 42, 2**32 - 1]
    assert all(len(c["expected"]["u32"]) == 10 for c in doc["cases"])


def test_kv_vectors_cover_boundaries_and_dtypes():
    doc = json.loads((ROOT / "vectors" / "kv_cache.json").read_text())
    inputs = [c["input"] for c in doc["cases"]]
    assert {i["dtype"] for i in inputs} == {"fp32", "bf16", "fp16", "fp8", "int4"}
    assert any(i["seq"] == 0 for i in inputs)
    values = [c["expected"]["bytes"] for c in doc["cases"]]
    # 사이트(TS number)에서 정확히 표현되는 범위로 제한한다.
    assert max(values) <= 2**53 - 1
    assert any(v > 2**32 for v in values)
