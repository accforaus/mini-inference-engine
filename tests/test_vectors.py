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


# test_check_survives_blas_kernel_env가 --check를 돌려 볼 커널 환경. 목록에 결과를 바꾸는
# 커널이 반드시 들어가야 한다(아래 시험의 판별 단언 참고).
BLAS_KERNEL_ENVS = (("Prescott", "1"), ("Prescott", "4"))


def _recomputed_attention_under_kernel(env):
    """수정 전(bc21e32) BLAS 행렬곱 공식 사본으로 어텐션 기대값을 다시 계산해 돌려 준다.

    이 공식의 결과(np.repeat + @)는 OpenBLAS 커널에 따라 마지막 비트가 달라진다.
    그래서 커널별로 계산한 값이 기본 커널의 값과 다른지가 목록 판별의 기준이 된다.
    지금 트리 구현(math.fsum)은 커널과 무관해서 항상 기본값과 같다. 그 상태로는
    "목록에 결과를 바꾸는 커널이 있는가"를 확인할 수 없으므로 공식 사본을 쓴다.
    OPENBLAS_CORETYPE은 numpy를 가져올 때 반영되므로 자식 프로세스에서 돈다.
    """
    script = (
        "import json\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "doc = json.loads(Path('vectors/attention_matrix.json').read_text())\n"
        "out = []\n"
        "for case in doc['cases']:\n"
        "    q = np.asarray(case['input']['q'], dtype=np.float64)\n"
        "    k = np.asarray(case['input']['k'], dtype=np.float64)\n"
        "    v = np.asarray(case['input']['v'], dtype=np.float64)\n"
        "    group = q.shape[0] // k.shape[0]\n"
        "    scores = q @ np.repeat(k, group, axis=0).transpose(0, 2, 1) / np.sqrt(np.float64(q.shape[2]))\n"
        "    seq = scores.shape[-1]\n"
        "    scores[..., np.triu(np.ones((seq, seq), dtype=bool), k=1)] = -np.inf\n"
        "    shifted = scores - scores.max(axis=-1, keepdims=True)\n"
        "    exp = np.exp(shifted)\n"
        "    probs = exp / exp.sum(axis=-1, keepdims=True)\n"
        "    out.append({'probs': probs.tolist(), 'output': (probs @ np.repeat(v, group, axis=0)).tolist()})\n"
        "print(json.dumps(out))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT, env=env, capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


def test_check_survives_blas_kernel_env():
    # 벡터 기대값은 BLAS 커널(러너 CPU)에 의존하면 안 된다. OpenBLAS의 Prescott 커널은
    # FMA 없이 계산해 어텐션 내적의 합산 순서가 바뀌고 마지막 비트가 달라진다(로컬 컨테이너에서
    # 실측: attention_matrix.json 158개 성분, 최대 차이 2.2e-16). GitHub Actions 러너가
    # 커널을 다르게 골라 --check가 깨지던 실패를 고정한다.
    # 목록에는 BLAS 행렬곱 결과를 실제로 바꾸는 커널이 있어야 한다. 커밋값과 우연히 같은
    # 결과를 내는 커널(Haswell·SkylakeX·Zen)로 채우면 목록에 무엇을 넣어도 이 시험이 통과해
    # 버린다. 그래서 커널별로 어텐션 기대값을 다시 계산해 기본 커널과 다른 결과가 하나라도
    # 나오는지를 단언한다. 수정 전 코드는 Prescott에서 실제로 불일치를 냈다(158개 성분).
    baseline = _recomputed_attention_under_kernel(dict(os.environ))
    saw_diff = False
    for coretype, threads in BLAS_KERNEL_ENVS:
        env = dict(os.environ, OPENBLAS_CORETYPE=coretype, OPENBLAS_NUM_THREADS=threads)
        if _recomputed_attention_under_kernel(env) != baseline:
            saw_diff = True
        ok = subprocess.run(
            [sys.executable, str(ROOT / "sim" / "make_vectors.py"), "--check"],
            cwd=ROOT, env=env,
        )
        assert ok.returncode == 0, f"OPENBLAS_CORETYPE={coretype}, OPENBLAS_NUM_THREADS={threads}에서 --check 실패"
    assert saw_diff, (
        "목록의 어떤 커널도 커밋값과 다른 결과를 내지 않았다. 예전 버그를 잡을 수 있는 "
        "커널(Prescott) 없이 목록을 채우면 이 시험은 헛돌므로 BLAS_KERNEL_ENVS를 고쳐라."
    )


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
