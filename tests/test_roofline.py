"""Roofline 모델과 LLC 기준 GEMM 모양 고르는 시험(ch03)."""

import json
import math
from pathlib import Path

import pytest

from bench.run_ch03_gemm import gemm_shape_for_llc
from mie.cost import roofline as mie_roofline
from mie.cost.flops import matmul_bytes, matmul_flops
from sim import roofline as sim_roofline

ROOT = Path(__file__).resolve().parent.parent
VECTORS_PATH = ROOT / "vectors" / "roofline.json"

# 시험에서 쓰는 π(최대 성능), β(대역폭), 능선점 I* = π/β.
PEAK_FLOPS = 1024.0
BANDWIDTH = 64.0
RIDGE = PEAK_FLOPS / BANDWIDTH  # 16.0


def test_operational_intensity_definition():
    # 작업 강도: 수행한 부동소수점 연산 수와 주 메모리로 왕복한 바이트 수의 비.
    assert sim_roofline.operational_intensity(1024, 4096) == 0.25
    assert sim_roofline.operational_intensity(0, 4096) == 0.0
    assert type(sim_roofline.operational_intensity(1, 3)) is float


def test_attainable_is_min():
    # 능선점 아래는 βI, 위는 π, 능선점에서 둘은 같다.
    assert sim_roofline.attainable_flops(RIDGE / 2, PEAK_FLOPS, BANDWIDTH) == BANDWIDTH * (RIDGE / 2)
    assert sim_roofline.attainable_flops(RIDGE * 2, PEAK_FLOPS, BANDWIDTH) == PEAK_FLOPS
    assert sim_roofline.attainable_flops(RIDGE, PEAK_FLOPS, BANDWIDTH) == PEAK_FLOPS


def test_ridge_point():
    assert sim_roofline.ridge_point(PEAK_FLOPS, BANDWIDTH) == RIDGE
    assert sim_roofline.ridge_point(2.0**40, 2.0**27) == 2.0**13


def test_roofline_vectors_match():
    doc = json.loads(VECTORS_PATH.read_text())
    tol = doc["tolerance"]
    names = []
    kinds = set()
    for case in doc["cases"]:
        inp, exp = case["input"], case["expected"]
        assert set(exp) == {"intensity", "attainable_flops", "ridge_point"}
        intensity = sim_roofline.operational_intensity(inp["flops"], inp["bytes"])
        got = {
            "intensity": intensity,
            "attainable_flops": sim_roofline.attainable_flops(
                intensity, inp["peak_flops"], inp["bandwidth"]
            ),
            "ridge_point": sim_roofline.ridge_point(inp["peak_flops"], inp["bandwidth"]),
        }
        for key, value in got.items():
            assert math.isclose(
                value, exp[key], rel_tol=tol["rel"], abs_tol=tol["abs"]
            ), (case["name"], key, value, exp[key])
        names.append(case["name"])
        if inp["flops"] == 0:
            kinds.add("zero")
        elif intensity < exp["ridge_point"]:
            kinds.add("below")
        elif intensity == exp["ridge_point"]:
            kinds.add("at")
        else:
            kinds.add("above")
    # 경계 I=0, 능선점 아래, I=I*, 능선점 위가 case에 섞여 있어야 한다.
    assert kinds == {"zero", "below", "at", "above"}
    assert len(names) == len(set(names))


@pytest.mark.parametrize(
    "llc_bytes,factor,elem_bytes",
    [
        (8 * 1024 * 1024, 2, 4),       # 8MiB LLC, 2배, fp32
        (32 * 1024 * 1024, 4, 2),      # 32MiB LLC, 4배, bf16
        (1024 * 1024, 1, 1),           # 가장 작게: 1MiB, 1배, 1바이트
        (13 * 1024 * 1024 + 7, 3, 2),  # 2의 거듭제곱이 아닌 LLC
    ],
)
def test_llc_mode_working_set_exceeds_llc(llc_bytes, factor, elem_bytes):
    k, n = gemm_shape_for_llc(llc_bytes, factor=factor, elem_bytes=elem_bytes)
    # 가중치 바이트(K*N*elem_bytes)가 factor*LLC 이상이다.
    assert k * n * elem_bytes >= factor * llc_bytes
    # 정사각 모양에서 한 변을 1 줄이면 조건을 못 채운다(가장 작은 정사각 K=N).
    assert (k - 1) * (k - 1) * elem_bytes < factor * llc_bytes


def test_sim_roofline_matches_mie_cost():
    # 같은 입력 묶음에서 sim과 mie.cost.roofline이 같은 값을 낸다.
    # 경계는 I=0, I=I*, M=1(GEMV)을 포함한다. mie/cost/flops.py 대조는 아래에 더한다.
    m, k, n, elem_bytes = 1, 4096, 4096, 2
    pairs = [
        (0, 8192),                                          # I = 0
        (512, 4096),                                        # 능선점 아래
        (int(RIDGE * 4096), 4096),                          # I = I*
        (2**24, 4096),                                      # 능선점 위
        (2 * m * k * n, (m * k + k * n + n) * elem_bytes),  # M = 1(GEMV)
    ]
    for flops, bytes_ in pairs:
        intensity = sim_roofline.operational_intensity(flops, bytes_)
        assert intensity == mie_roofline.operational_intensity(flops, bytes_)
        for peak, bandwidth in ((PEAK_FLOPS, BANDWIDTH), (2.0**40, 2.0**27)):
            assert sim_roofline.attainable_flops(intensity, peak, bandwidth) == (
                mie_roofline.attainable_flops(intensity, peak, bandwidth)
            )
    for peak, bandwidth in ((PEAK_FLOPS, BANDWIDTH), (2.0**40, 2.0**27)):
        assert sim_roofline.ridge_point(peak, bandwidth) == mie_roofline.ridge_point(peak, bandwidth)
    # mie/cost/flops.py 대조: matmul_flops·matmul_bytes로 만든 입력에서도
    # sim과 mie.cost.roofline이 같은 값을 낸다.
    for m_, k_, n_, elem in ((1, 4096, 4096, 2), (64, 128, 256, 4), (256, 256, 256, 4)):
        flops = matmul_flops(m_, n_, k_)
        bytes_ = matmul_bytes(m_, n_, k_, elem)
        intensity = sim_roofline.operational_intensity(flops, bytes_)
        assert intensity == mie_roofline.operational_intensity(flops, bytes_)
        for peak, bandwidth in ((PEAK_FLOPS, BANDWIDTH), (2.0**40, 2.0**27)):
            assert sim_roofline.attainable_flops(intensity, peak, bandwidth) == (
                mie_roofline.attainable_flops(intensity, peak, bandwidth)
            )


@pytest.mark.parametrize(
    "fn,args",
    [
        (sim_roofline.operational_intensity, (-1, 1024)),
        (sim_roofline.operational_intensity, (1024, 0)),
        (sim_roofline.operational_intensity, (1024.0, 1024)),
        (sim_roofline.operational_intensity, (True, 1024)),
        (sim_roofline.attainable_flops, (-1.0, 100.0, 10.0)),
        (sim_roofline.attainable_flops, (1.0, 100.0, 0.0)),
        (sim_roofline.attainable_flops, (float("nan"), 100.0, 10.0)),
        (sim_roofline.attainable_flops, (1.0, 100.0, float("inf"))),
        (sim_roofline.ridge_point, (100.0, 0.0)),
        (sim_roofline.ridge_point, (True, 10.0)),
    ],
)
def test_rejects_bad_input(fn, args):
    with pytest.raises((ValueError, TypeError)):
        fn(*args)


@pytest.mark.parametrize(
    "llc_bytes,kwargs",
    [
        (1024 * 1024, {"factor": 0, "elem_bytes": 4}),
        (1024 * 1024, {"factor": 1.5, "elem_bytes": 4}),
        (1024 * 1024, {"factor": 2, "elem_bytes": 0}),
        (0, {"factor": 2, "elem_bytes": 4}),
        (1024 * 1024, {"factor": 2, "elem_bytes": True}),
    ],
)
def test_gemm_shape_rejects_bad_input(llc_bytes, kwargs):
    with pytest.raises((ValueError, TypeError)):
        gemm_shape_for_llc(llc_bytes, **kwargs)