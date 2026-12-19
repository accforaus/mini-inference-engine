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
    for f in ("prng.json", "kv_cache.json", "roofline.json", "sampling.json", "attention_matrix.json", "spec_decode.json", "memory_budget.json", "constrained_decoding.json", "rope.json", "kv_eviction.json", "batching.json", "amdahl.json"):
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

# NumPy의 SIMD 분기 이름(설치본 numpy 2.5.5에서 __cpu_dispatch__로 확인). 분기는 이
# 네 개로 갈리고 AVX512F 자체는 분기 대상이 아니라 NPY_DISABLE_CPU_FEATURES=AVX512F로
# 껐다고 결과가 안 바뀐다(F80 실측). 네 개를 다 꺼야 기저 경로로 돌아간다.
NPY_SIMD_DISPATCH = "X86_V3,X86_V4,AVX512_ICL,AVX512_SPR"


def _numpy_dispatch_probe(env=None):
    """분기 이름과 현재 상태를 자식 프로세스로 물어 본다. OPENBLAS_CORETYPE·
    NPY_DISABLE_CPU_FEATURES는 numpy를 가져올 때 반영되므로 자식에서 돈다."""
    script = (
        "from numpy._core._multiarray_umath import __cpu_features__, __cpu_dispatch__\n"
        f"names = {NPY_SIMD_DISPATCH!r}.split(',')\n"
        "missing = [n for n in names if n not in __cpu_dispatch__]\n"
        "assert not missing, f'분기에 없는 이름: {missing}'\n"
        "print(','.join(f'{n}={bool(__cpu_features__[n])}' for n in names))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT, env=env, capture_output=True, text=True, check=True,
    )
    return {name: value == "True" for name, value in (item.split("=") for item in result.stdout.strip().split(","))}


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
    # 벡터 기대값은 OpenBLAS 커널 환경변수에 의존하면 안 된다. 이 환경변수는 BLAS 행렬곱
    # 커널만 바꾼다. F79 이전에는 그 행렬곱이 생성 경로에 있어서 Prescott 커널(FMA 없는
    # 구형 커널, 합산 순서 다름)이 --check를 깼다(로컬 실측: 158개 성분, 최대 2.2e-16).
    # F80에서 러너 실패의 남은 원인은 BLAS가 아니라 softmax_rows의 NumPy SIMD exp·sum으로
    # 확인됐다(test_check_survives_numpy_simd_disable 참고). 지금도 생성 경로는 BLAS를 쓰지
    # 않으므로 이 시험은 회귀 방지 가드로 남긴다.
    # 목록에는 옛 BLAS 행렬곱 결과를 실제로 바꾸는 커널이 있어야 한다. 커밋값과 우연히 같은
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


def test_check_survives_numpy_simd_disable():
    # 벡터 기대값은 CPU의 SIMD 분기에 의존하면 안 된다. NumPy의 벡터 exp는 AVX512 경로에서
    # 다항식 근사를 써서 기저(libm) 경로와 마지막 비트가 다르다(F80 실측: attention 벡터에서
    # 4개 성분, 최대 1.11e-16). 생성 경로가 고정 순서 파이썬 계산이므로 분기를 꺼도
    # --check는 통과해야 한다. 분기가 실제로 껐는지 probe로 증명한 뒤에 본다.
    off = dict(os.environ, NPY_DISABLE_CPU_FEATURES=NPY_SIMD_DISPATCH)
    features = _numpy_dispatch_probe(env=off)
    assert features == {name: False for name in NPY_SIMD_DISPATCH.split(",")}, (
        f"NPY_DISABLE_CPU_FEATURES가 적용되지 않았다: {features}"
    )
    ok = subprocess.run(
        [sys.executable, str(ROOT / "sim" / "make_vectors.py"), "--check"],
        cwd=ROOT, env=off,
    )
    assert ok.returncode == 0, "NPY_DISABLE_CPU_FEATURES(전부 끔)에서 --check 실패"


def test_softmax_rows_matches_python_fsum_exp_bitwise():
    # softmax_rows의 결과가 원소별 math.exp·math.fsum 계산과 비트 단위로 같다.
    # NumPy 유니버설 함수(np.exp의 SIMD 근사, np.sum의 묶음 합산)가 끼지 않음을 고정한다.
    import math

    import numpy as np

    from sim.attention_matrix import apply_causal_mask, scaled_dot_scores, softmax_rows

    doc = json.loads((ROOT / "vectors" / "attention_matrix.json").read_text())
    checked = 0
    for case in doc["cases"]:
        q = np.asarray(case["input"]["q"], dtype=np.float64)
        k = np.asarray(case["input"]["k"], dtype=np.float64)
        masked = apply_causal_mask(scaled_dot_scores(q, k))
        probs = softmax_rows(masked)
        expected = []
        seq = masked.shape[-1]
        for row in masked.reshape(-1, seq).tolist():
            m = max(row)
            exps = [math.exp(t - m) for t in row]
            total = math.fsum(exps)
            expected.append([e / total for e in exps])
        for got_row, want_row in zip(probs.reshape(-1, seq).tolist(), expected):
            for got, want in zip(got_row, want_row):
                assert got == want, f"{case['name']}: {got!r} != {want!r}"
                checked += 1
    assert checked > 0


def test_attention_generation_source_has_no_numpy_float_ufuncs():
    # 생성 경로의 네 함수에 NumPy float 유니버설 함수 호출이 남지 않았음을 소스로 고정한다.
    # 이 호출들은 CPU 분기(SIMD)에 따라 마지막 비트가 바뀌어 바이트 대조를 깬다(F79, F80).
    # np.asarray·np.triu·np.empty처럼 float 연산을 하지 않는 것은 허용한다.
    import ast
    import inspect

    import sim.attention_matrix as mod

    float_ufuncs = {
        "exp", "exp2", "log", "log2", "sqrt", "sum", "prod", "max", "min",
        "add", "subtract", "multiply", "divide", "true_divide", "mean",
        "tanh", "sin", "cos", "power", "maximum", "minimum", "dot", "matmul",
    }
    for name in ("scaled_dot_scores", "apply_causal_mask", "softmax_rows", "attention_output"):
        tree = ast.parse(inspect.getsource(getattr(mod, name)))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "np"
            ):
                assert node.func.attr not in float_ufuncs, f"{name}에서 np.{node.func.attr} 호출"


def test_attention_sums_call_math_fsum_in_source():
    # 세 합(내적·softmax 분모·가중합)이 math.fsum임을 소스로 고정한다(F81 M2).
    # 내장 sum으로 바꾸면 Python 3.12의 보정 합산(Neumaier)이 대부분 fsum과 같은 값을
    # 내서 벡터 데이터로는 차이가 안 보인다(3.12.16 실측). 그래서 행위가 아니라 소스를
    # 직접 읽는다: math.fsum 호출이 없고 내장 sum 호출이 있으면 실패한다.
    import ast
    import inspect

    import sim.attention_matrix as mod

    for name in ("scaled_dot_scores", "softmax_rows", "attention_output"):
        tree = ast.parse(inspect.getsource(getattr(mod, name)))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        fsum_calls = [
            c for c in calls
            if isinstance(c.func, ast.Attribute)
            and c.func.attr == "fsum"
            and isinstance(c.func.value, ast.Name)
            and c.func.value.id == "math"
        ]
        builtin_sum_calls = [
            c for c in calls
            if isinstance(c.func, ast.Name) and c.func.id == "sum"
        ]
        assert fsum_calls, f"{name}에 math.fsum 호출이 없다"
        assert not builtin_sum_calls, f"{name}에 내장 sum 호출이 있다(M2 뮤턴트)"


def test_scaled_dot_scores_total_is_fsum_not_builtin_sum():
    # scaled_dot_scores의 내적 합은 math.fsum이다. 이 입력에서 내장 sum과 fsum은 다르
    # (Python 3.12.16 실측): 곱 [2^53, 0.1×10]의 내장 합(보정 합산)은 2^53, fsum은 2^53+2.
    # 내장 sum으로 바꾸면 기대값과 비트가 다르므로 이 시험이 실패한다(F81 M2).
    import math

    import numpy as np

    from sim.attention_matrix import scaled_dot_scores

    q = np.array([[[2.0**53, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]]])
    k = np.array([[[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]]])
    products = [2.0**53] + [0.1] * 10
    assert sum(products) != math.fsum(products), "이 입력은 내장 sum과 fsum을 가르지 않는다"
    expected = math.fsum(products) / math.sqrt(11)
    assert scaled_dot_scores(q, k)[0, 0, 0] == expected


def test_simd_dispatch_list_covers_installed_numpy():
    # 끄기 목록(NPY_SIMD_DISPATCH)이 설치본 NumPy의 __cpu_dispatch__ 전체를 덮는지
    # 단언한다(F81 M5). 목록을 손으로 적지 말고 설치본에서 읽어 비교한다: 목록에서
    # X86_V4 하나를 빼도 설치본 분기가 덮이지 않으므로 이 시험이 실패한다.
    script = (
        "from numpy._core._multiarray_umath import __cpu_dispatch__\n"
        "print(','.join(sorted(__cpu_dispatch__)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True,
    )
    installed = {name for name in result.stdout.strip().split(",") if name}
    disabled = set(NPY_SIMD_DISPATCH.split(","))
    assert installed <= disabled, (
        f"NPY_SIMD_DISPATCH가 설치본 분기를 덮지 않는다: "
        f"설치 {sorted(installed)} > 목록 {sorted(disabled)}"
    )


def check_tolerance(tol):
    assert set(tol) == {"abs", "rel"}
    for v in tol.values():
        assert isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0


def test_vector_file_format():
    # 최상위 tolerance는 필수, case별 tolerance는 선택이다. 생성 커밋은 넣지 않는다(넣으면 --check가 커밋마다 실패한다).
    for name, min_cases in (("prng.json", 5), ("kv_cache.json", 8), ("rope.json", 2), ("kv_eviction.json", 2), ("amdahl.json", 4)):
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
                assert case["func"] in {
                    "kv_breakdown", "kv_bytes_per_token", "max_context_for_budget",
                    "amdahl_speedup", "amdahl_limit", "combine_stage_speedups",
                }


def test_integer_vectors_have_exact_tolerance():
    for name in ("prng.json", "kv_cache.json", "memory_budget.json"):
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
    for f in ("prng.json", "kv_cache.json", "roofline.json", "sampling.json", "attention_matrix.json", "spec_decode.json", "memory_budget.json", "constrained_decoding.json", "rope.json", "kv_eviction.json", "batching.json", "amdahl.json"):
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
