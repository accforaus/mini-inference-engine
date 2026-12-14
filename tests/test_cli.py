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
        ["--dtype", "int8"],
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
    assert set(doc) == {"cpu", "python", "packages", "os", "arch", "notes"}
    cpu = doc["cpu"]
    assert set(cpu) == {"model", "logical_cores", "llc"}
    assert cpu["model"] is None or isinstance(cpu["model"], str)
    assert isinstance(cpu["logical_cores"], int) and cpu["logical_cores"] >= 1
    if cpu["llc"] is not None:
        assert set(cpu["llc"]) == {"level", "size_bytes", "type", "shared_cpu_list"}
        assert isinstance(cpu["llc"]["level"], int)
        assert isinstance(cpu["llc"]["size_bytes"], int) and cpu["llc"]["size_bytes"] > 0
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
