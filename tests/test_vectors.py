import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from sim import make_vectors

ROOT = Path(__file__).resolve().parent.parent


def test_committed_vectors_match_regeneration():
    assert make_vectors.main(["--check"]) == 0


def test_check_fails_after_one_byte_change(tmp_path):
    for f in ("prng.json", "kv_cache.json", "roofline.json", "sampling.json", "attention_matrix.json"):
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


def test_check_survives_blas_kernel_env():
    # 벡터 기대값은 BLAS 커널(러너 CPU)에 의존하면 안 된다. OpenBLAS의 Prescott 커널은
    # FMA 없이 계산해 어텐션 내적의 합산 순서가 바뀌고 마지막 비트가 달라진다(로컬 컨테이너에서
    # 실측: attention_matrix.json 158개 성분, 최대 차이 2.2e-16). GitHub Actions 러너가
    # 커널을 다르게 골라 --check가 깨지던 실패를 고정한다.
    for coretype, threads in (("Prescott", "1"), ("Prescott", "4")):
        env = dict(os.environ, OPENBLAS_CORETYPE=coretype, OPENBLAS_NUM_THREADS=threads)
        ok = subprocess.run(
            [sys.executable, str(ROOT / "sim" / "make_vectors.py"), "--check"],
            cwd=ROOT, env=env,
        )
        assert ok.returncode == 0, f"OPENBLAS_CORETYPE={coretype}, OPENBLAS_NUM_THREADS={threads}에서 --check 실패"


def check_tolerance(tol):
    assert set(tol) == {"abs", "rel"}
    for v in tol.values():
        assert isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0


def test_vector_file_format():
    # 최상위 tolerance는 필수, case별 tolerance는 선택이다. 생성 커밋은 넣지 않는다(넣으면 --check가 커밋마다 실패한다).
    for name, min_cases in (("prng.json", 5), ("kv_cache.json", 8)):
        doc = json.loads((ROOT / "vectors" / name).read_text())
        assert set(doc) == {"version", "generator", "tolerance", "cases"}
        assert doc["version"] == 1
        assert doc["generator"] == "sim/make_vectors.py"
        check_tolerance(doc["tolerance"])
        assert len(doc["cases"]) >= min_cases
        names = [c["name"] for c in doc["cases"]]
        assert len(names) == len(set(names))
        for case in doc["cases"]:
            assert {"name", "input", "expected"} <= set(case) <= {"name", "input", "expected", "tolerance", "func"}
            if "tolerance" in case:
                check_tolerance(case["tolerance"])
            if "func" in case:
                assert case["func"] in {"kv_breakdown", "kv_bytes_per_token", "max_context_for_budget"}


def test_integer_vectors_have_exact_tolerance():
    for name in ("prng.json", "kv_cache.json"):
        doc = json.loads((ROOT / "vectors" / name).read_text())
        assert doc["tolerance"] == {"abs": 0, "rel": 0}


def test_prng_vector_seeds():
    doc = json.loads((ROOT / "vectors" / "prng.json").read_text())
    seeds = {c["input"]["seed"] for c in doc["cases"]}
    # TS의 `| 0`, `>>> 0` 처리 차이가 드러나기 쉬운 경계 seed.
    # 0x6D2B79F5는 첫 상태 갱신에서 상태가 2배가 되는 seed다.
    assert {0, 1, 2**31, 0x6D2B79F5, 2**32 - 1} <= seeds
    for c in doc["cases"]:
        assert c["input"]["count"] >= 100
        assert set(c["expected"]) == {"u32", "float"}
        assert len(c["expected"]["u32"]) == c["input"]["count"]
        assert len(c["expected"]["float"]) == c["input"]["count"]


def test_prng_float_vectors_are_exact_u32_over_2_32():
    doc = json.loads((ROOT / "vectors" / "prng.json").read_text())
    for c in doc["cases"]:
        for u, f in zip(c["expected"]["u32"], c["expected"]["float"]):
            # u32 / 2^32는 float64로 정확히 표현되므로 같음으로 비교한다.
            assert f == u / 2**32
            assert 0.0 <= f < 1.0


def test_prng_vectors_match_reference():
    from sim.prng import Mulberry32

    doc = json.loads((ROOT / "vectors" / "prng.json").read_text())
    for c in doc["cases"]:
        rng = Mulberry32(c["input"]["seed"])
        assert c["expected"]["u32"] == [rng.next_u32() for _ in range(c["input"]["count"])]


def test_check_fails_on_extra_file(tmp_path):
    for f in ("prng.json", "kv_cache.json", "roofline.json", "sampling.json", "attention_matrix.json"):
        shutil.copy(ROOT / "vectors" / f, tmp_path / f)
    assert make_vectors.main(["--check", "--dir", str(tmp_path)]) == 0
    (tmp_path / "stale.json").write_text("{}\n")
    assert make_vectors.main(["--check", "--dir", str(tmp_path)]) == 1


def test_kv_vectors_cover_boundaries_and_dtypes():
    doc = json.loads((ROOT / "vectors" / "kv_cache.json").read_text())
    # 전체 바이트 case(kv_breakdown)만 본다. 토큰당·최대 문맥 case에는 bytes가 없다.
    inputs = [c["input"] for c in doc["cases"] if c.get("func", "kv_breakdown") == "kv_breakdown"]
    assert {i["dtype"] for i in inputs} == {"fp32", "bf16", "fp16", "fp8", "int4"}
    assert any(i["seq"] == 0 for i in inputs)
    values = [c["expected"]["bytes"] for c in doc["cases"] if c.get("func", "kv_breakdown") == "kv_breakdown"]
    # 브라우저 계산기(JavaScript number)에서 정확히 표현되는 범위로 제한한다.
    assert max(values) == 2**53 - 1
    assert any(v > 2**32 for v in values)


KV_KEYS = {"bytes", "k_bytes", "v_bytes", "per_token_bytes", "per_layer_bytes"}


def test_kv_vectors_expected_breakdown():
    from sim.kv_cache import kv_breakdown

    doc = json.loads((ROOT / "vectors" / "kv_cache.json").read_text())
    for c in doc["cases"]:
        if c.get("func", "kv_breakdown") != "kv_breakdown":
            continue
        assert set(c["expected"]) == KV_KEYS
        assert c["expected"] == kv_breakdown(**c["input"])


def test_kv_vectors_expected_new_funcs():
    # func이 있는 case는 지정된 함수로 재계산하면 같다.
    from sim.kv_cache import kv_bytes_per_token, max_context_for_budget

    funcs = {"kv_bytes_per_token": kv_bytes_per_token, "max_context_for_budget": max_context_for_budget}
    doc = json.loads((ROOT / "vectors" / "kv_cache.json").read_text())
    seen = set()
    for c in doc["cases"]:
        func = c.get("func")
        if func not in funcs:
            continue
        seen.add(func)
        assert c["expected"] == funcs[func](**c["input"]), c["name"]
    assert seen == set(funcs)
