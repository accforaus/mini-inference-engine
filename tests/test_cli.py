import json
import subprocess
import sys

import pytest

from bench import sysinfo
from mie import cli


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "mie.cli", *args], capture_output=True, text=True
    )


def test_kv_bytes_prints_integer_line():
    r = run_cli("kv-bytes", "--layers", "30", "--kv-heads", "3", "--head-dim", "64",
                "--seq", "2048", "--batch", "1", "--dtype", "bf16")
    assert r.returncode == 0, r.stderr
    assert r.stdout == "47185920\n"


def test_kv_bytes_main_returns_zero(capsys):
    assert cli.main(["kv-bytes", "--layers", "1", "--kv-heads", "1", "--head-dim", "1",
                     "--seq", "1", "--batch", "1", "--dtype", "int4"]) == 0
    assert capsys.readouterr().out == "1\n"


@pytest.mark.parametrize(
    "args",
    [
        ["--layers", "0"],
        ["--seq", "-1"],
        ["--seq", "abc"],
    ],
)
def test_kv_bytes_rejects_bad_input(args):
    base = {"--layers": "1", "--kv-heads": "1", "--head-dim": "1", "--seq": "1",
            "--batch": "1", "--dtype": "bf16"}
    base.update(dict(zip(args[::2], args[1::2])))
    flat = [x for kv in base.items() for x in kv]
    r = run_cli("kv-bytes", *flat)
    assert r.returncode == 2
    assert r.stdout == ""
    assert r.stderr.strip()


def check_env_schema(doc):
    assert set(doc) == {"cpu", "python", "packages", "os", "arch", "apt_manifest_sha256", "notes"}
    m = doc["apt_manifest_sha256"]
    assert m is None or (isinstance(m, str) and len(m) == 64)
    if m is None:
        assert "apt_manifest_sha256" in doc["notes"]
    cpu = doc["cpu"]
    assert set(cpu) == {
        "model", "logical_cores", "usable_cores", "llc", "llcs", "affinity", "threads",
    }
    assert cpu["model"] is None or isinstance(cpu["model"], str)
    assert isinstance(cpu["logical_cores"], int) and cpu["logical_cores"] >= 1
    assert isinstance(cpu["usable_cores"], int)
    assert 1 <= cpu["usable_cores"] <= cpu["logical_cores"]
    if cpu["llc"] is not None:
        assert set(cpu["llc"]) == {"level", "size_bytes", "type", "shared_cpu_list"}
        assert isinstance(cpu["llc"]["level"], int)
        assert isinstance(cpu["llc"]["size_bytes"], int) and cpu["llc"]["size_bytes"] > 0
    assert isinstance(cpu["llcs"], list)
    for entry in cpu["llcs"]:
        assert set(entry) == {"level", "type", "id", "size", "shared_cpu_list"}
        assert isinstance(entry["level"], int)
        assert isinstance(entry["id"], int)
        assert isinstance(entry["size"], int) and entry["size"] > 0
    assert isinstance(cpu["affinity"], list)
    assert all(isinstance(cpu_number, int) for cpu_number in cpu["affinity"])
    assert isinstance(cpu["threads"], dict)
    assert set(cpu["threads"]) >= {"torch_threads", "OMP_NUM_THREADS", "env"}
    assert isinstance(doc["python"], str)
    assert set(doc["packages"]) >= {"numpy", "mini-inference-engine"}
    assert set(doc["os"]) == {"system", "release"}
    assert isinstance(doc["arch"], str)
    assert isinstance(doc["notes"], dict)
    # null 항목마다 이유가 있어야 한다.
    if cpu["model"] is None:
        assert "cpu.model" in doc["notes"]
    if cpu["llc"] is None:
        assert "cpu.llc" in doc["notes"]


def test_env_outputs_json_with_schema():
    r = run_cli("env")
    assert r.returncode == 0, r.stderr
    check_env_schema(json.loads(r.stdout))


def write(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_llc_picks_highest_level_and_skips_instruction(tmp_path):
    base = tmp_path / "devices/system/cpu/cpu0/cache"
    for idx, level, typ, size in [
        (0, 1, "Data", "48K"),
        (1, 1, "Instruction", "32K"),
        (2, 2, "Unified", "2048K"),
        (3, 3, "Unified", "36864K"),
    ]:
        d = base / f"index{idx}"
        write(d / "level", f"{level}\n")
        write(d / "type", f"{typ}\n")
        write(d / "size", f"{size}\n")
        write(d / "shared_cpu_list", "0-15\n")
    llc, reason = sysinfo.read_llc(tmp_path)
    assert reason is None
    assert llc == {"level": 3, "size_bytes": 36864 * 1024, "type": "Unified",
                   "shared_cpu_list": "0-15"}


def test_llc_missing_sysfs_gives_null_with_reason(tmp_path):
    llc, reason = sysinfo.read_llc(tmp_path / "nope")
    assert llc is None
    assert reason


def test_collect_with_missing_sources(tmp_path):
    doc = sysinfo.collect(sysfs_root=tmp_path / "sys", cpuinfo_path=tmp_path / "cpuinfo")
    check_env_schema(doc)
    assert doc["cpu"]["llc"] is None
    assert doc["cpu"]["model"] is None


def test_cpu_model_from_cpuinfo(tmp_path):
    p = tmp_path / "cpuinfo"
    p.write_text("processor\t: 0\nmodel name\t: Example CPU @ 3.0GHz\n")
    model, reason = sysinfo.read_cpu_model(p)
    assert model == "Example CPU @ 3.0GHz"
    assert reason is None


KV_ARGS = ["--layers", "30", "--kv-heads", "3", "--head-dim", "64",
           "--seq", "2048", "--batch", "1", "--dtype", "bf16"]


def test_kv_bytes_json_last_line():
    r = run_cli("kv-bytes", *KV_ARGS, "--json")
    assert r.returncode == 0, r.stderr
    last = [ln for ln in r.stdout.splitlines() if ln.strip()][-1]
    doc = json.loads(last)
    assert doc == {
        "value": 47185920,
        "unit": "B",
        "params": {"layers": 30, "kv_heads": 3, "head_dim": 64, "seq": 2048,
                   "batch": 1, "dtype": "bf16"},
    }
    assert type(doc["value"]) is int


def test_kv_bytes_json_matches_evidence_contract():
    # 마지막 줄 JSON을 읽는 증거 수집 도구의 출력 계약: 마지막 비어 있지 않은 줄이
    # JSON 객체이고 value가 bool이 아닌 유한한 숫자다.
    r = run_cli("kv-bytes", *KV_ARGS, "--json")
    obj = json.loads([ln for ln in r.stdout.splitlines() if ln.strip()][-1])
    assert isinstance(obj, dict)
    assert isinstance(obj["value"], int) and not isinstance(obj["value"], bool)


def test_kv_bytes_json_bad_input_no_stdout():
    r = run_cli("kv-bytes", *KV_ARGS[:-1], "int9", "--json")
    assert r.returncode == 2
    assert r.stdout == ""


def make_cgroup(root, rel, cpu_max):
    d = root / "fs/cgroup" / rel
    d.mkdir(parents=True, exist_ok=True)
    if cpu_max is not None:
        (d / "cpu.max").write_text(cpu_max + "\n")


def test_usable_cores_quota_two(tmp_path):
    make_cgroup(tmp_path, "", "200000 100000")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/\n")
    n, reason = sysinfo.usable_cores(tmp_path, proc, affinity=64)
    assert (n, reason) == (2, None)


def test_usable_cores_fractional_quota_rounds_up(tmp_path):
    make_cgroup(tmp_path, "", "150000 100000")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/\n")
    assert sysinfo.usable_cores(tmp_path, proc, affinity=64)[0] == 2


def test_usable_cores_tiny_quota_is_at_least_one(tmp_path):
    make_cgroup(tmp_path, "", "1000 100000")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/\n")
    assert sysinfo.usable_cores(tmp_path, proc, affinity=64)[0] == 1


def test_usable_cores_max_means_affinity(tmp_path):
    make_cgroup(tmp_path, "", "max 100000")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/\n")
    assert sysinfo.usable_cores(tmp_path, proc, affinity=6) == (6, None)


def test_usable_cores_affinity_smaller_than_quota(tmp_path):
    make_cgroup(tmp_path, "", "800000 100000")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/\n")
    assert sysinfo.usable_cores(tmp_path, proc, affinity=3)[0] == 3


def test_usable_cores_tightest_ancestor_wins(tmp_path):
    # 호스트처럼 하위 cgroup에 있으면 조상까지 올라가며 가장 작은 한도를 쓴다.
    make_cgroup(tmp_path, "", None)
    make_cgroup(tmp_path, "a", "300000 100000")
    make_cgroup(tmp_path, "a/b", "max 100000")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/a/b\n")
    assert sysinfo.usable_cores(tmp_path, proc, affinity=64)[0] == 3


def test_usable_cores_no_cgroup_v2_falls_back_with_reason(tmp_path):
    proc = tmp_path / "cgroup"
    proc.write_text("12:cpu,cpuacct:/docker/abc\n")
    n, reason = sysinfo.usable_cores(tmp_path, proc, affinity=5)
    assert n == 5
    assert reason


def test_kv_bytes_cli_rejects_above_max_safe_integer():
    r = run_cli("kv-bytes", "--layers", "200", "--kv-heads", "128", "--head-dim", "256",
                "--seq", "10000000", "--batch", "1024", "--dtype", "fp32")
    assert r.returncode == 2
    assert r.stdout == ""


def make_cache(base, idx, level, typ, size):
    d = base / "devices/system/cpu/cpu0/cache" / f"index{idx}"
    write(d / "level", f"{level}\n")
    write(d / "type", f"{typ}\n")
    write(d / "size", f"{size}\n")
    write(d / "shared_cpu_list", "0-3\n")


def test_llc_skips_instruction_cache_at_top_level(tmp_path):
    # 최상위 레벨에 Instruction 전용 항목이 있어도 데이터 캐시를 골라야 한다.
    make_cache(tmp_path, 0, 1, "Data", "48K")
    make_cache(tmp_path, 1, 2, "Unified", "2048K")
    make_cache(tmp_path, 2, 3, "Instruction", "64K")
    llc, _ = sysinfo.read_llc(tmp_path)
    assert (llc["level"], llc["type"], llc["size_bytes"]) == (2, "Unified", 2048 * 1024)


def test_llc_same_level_keeps_lowest_index(tmp_path):
    # 같은 레벨이 여럿이면 index 번호가 가장 작은 항목을 쓴다(문자열 정렬이 아니라 숫자 순서).
    make_cache(tmp_path, 2, 3, "Unified", "32768K")
    make_cache(tmp_path, 10, 3, "Unified", "1024K")
    make_cache(tmp_path, 11, 3, "Data", "512K")
    llc, _ = sysinfo.read_llc(tmp_path)
    assert llc["size_bytes"] == 32768 * 1024


@pytest.mark.parametrize("outer,inner,expected", [("300000", "200000", 2), ("200000", "300000", 2)])
def test_usable_cores_two_numeric_ancestors_pick_tightest(tmp_path, outer, inner, expected):
    # 숫자 한도가 둘 이상이면 가장 엄한 값을 쓴다(느슨한 값을 고르는 뮤턴트 N05를 잡는다).
    make_cgroup(tmp_path, "", None)
    make_cgroup(tmp_path, "a", f"{outer} 100000")
    make_cgroup(tmp_path, "a/b", f"{inner} 100000")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/a/b\n")
    assert sysinfo.usable_cores(tmp_path, proc, affinity=64) == (expected, None)


def test_collect_wires_usable_cores_from_cgroup(tmp_path):
    # collect()가 usable_cores 결과를 그대로 연결하는지 확인한다(뮤턴트 N11).
    make_cgroup(tmp_path / "sys", "", "100000 100000")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/\n")
    doc = sysinfo.collect(sysfs_root=tmp_path / "sys", cpuinfo_path=tmp_path / "cpuinfo",
                          proc_cgroup=proc)
    assert doc["cpu"]["usable_cores"] == 1
    assert "cpu.usable_cores" not in doc["notes"]


def test_usable_cores_hybrid_cgroup_notes_reason(tmp_path):
    # hybrid: 0:: 줄은 있지만 cpu 컨트롤러는 v1에 있어 v2 쪽에 cpu.max가 없다.
    (tmp_path / "fs/cgroup/cpu,cpuacct/user.slice").mkdir(parents=True)
    (tmp_path / "fs/cgroup/unified/user.slice").mkdir(parents=True)
    proc = tmp_path / "cgroup"
    proc.write_text("4:cpu,cpuacct:/user.slice\n0::/user.slice\n")
    n, reason = sysinfo.usable_cores(tmp_path, proc, affinity=7)
    assert n == 7
    assert reason and "cpu.max" in reason


def test_apt_manifest_sha256_from_file(tmp_path):
    import hashlib

    f = tmp_path / "apt-manifest.txt"
    f.write_bytes(b"git\t1:2.47.3-0+deb13u1\n")
    doc = sysinfo.collect(sysfs_root=tmp_path / "sys", cpuinfo_path=tmp_path / "cpuinfo",
                          proc_cgroup=tmp_path / "cg", apt_manifest=f)
    assert doc["apt_manifest_sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    assert "apt_manifest_sha256" not in doc["notes"]


def test_apt_manifest_missing_gives_null_with_reason(tmp_path):
    doc = sysinfo.collect(sysfs_root=tmp_path / "sys", cpuinfo_path=tmp_path / "cpuinfo",
                          proc_cgroup=tmp_path / "cg", apt_manifest=tmp_path / "none.txt")
    assert doc["apt_manifest_sha256"] is None
    assert doc["notes"]["apt_manifest_sha256"]


def test_apt_manifest_default_path_is_fixed():
    # 경로가 틀려도 스키마는 null을 받아 주므로 경로를 시험에서 고정한다.
    from pathlib import Path

    assert sysinfo.APT_MANIFEST == Path("/etc/mie/apt-manifest.txt")


def test_env_reports_apt_manifest_when_present():
    import hashlib
    from pathlib import Path

    manifest = Path("/etc/mie/apt-manifest.txt")
    doc = json.loads(run_cli("env").stdout)
    if manifest.is_file():
        assert doc["apt_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    else:
        assert doc["apt_manifest_sha256"] is None
