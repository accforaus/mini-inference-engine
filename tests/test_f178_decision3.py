"""F178 결정 3의 ch13 스레드 고정과 레코드 반복 수 계약."""

import shlex
import tomllib
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def test_ch13_decode_record_uses_ten_repeats_and_five_trials():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        records = {row["id"]: row for row in tomllib.load(stream)["record"]}

    argv = shlex.split(records["ch13-decode-step-smollm2-135m-cpu"]["command"])
    assert argv[argv.index("--repeat") + 1] == "10"
    assert argv[argv.index("--trials") + 1] == "5"


def test_ch13_main_limits_real_native_thread_pools(monkeypatch):
    import numpy  # noqa: F401
    from threadpoolctl import threadpool_info

    from bench import run_ch13_quant as runner

    observed = {}

    def probe_mode(_args, _weights):
        observed["torch"] = torch.get_num_threads()
        observed["pools"] = [
            (entry.get("user_api"), entry.get("num_threads"))
            for entry in threadpool_info()
            if entry.get("user_api") in {"blas", "openmp"}
        ]
        return 0

    # 모델 로딩은 제외하고, ch13 main과 실제 threadpoolctl 제한만 검사한다.
    monkeypatch.setattr(runner, "_mode_ppl", probe_mode)
    assert runner.main(["--mode", "ppl", "--weights", "fp32"]) == 0

    assert observed["torch"] == 4
    assert {api for api, _count in observed["pools"]} >= {"blas", "openmp"}
    assert all(count == 4 for _api, count in observed["pools"]), observed["pools"]
