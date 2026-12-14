"""실험 환경 정보 수집. 읽지 못한 항목은 null로 두고 notes에 이유를 적는다."""

import os
import platform
from importlib import metadata
from pathlib import Path

PACKAGES = ["mini-inference-engine", "numpy", "pytest"]


def read_cpu_model(cpuinfo_path: Path) -> tuple[str | None, str | None]:
    try:
        text = Path(cpuinfo_path).read_text()
    except OSError as e:
        return None, f"{cpuinfo_path}을 읽지 못했다: {e.strerror or e}"
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() == "model name":
            return value.strip(), None
    return None, f"{cpuinfo_path}에 'model name' 항목이 없다"


def _parse_size(text: str) -> int:
    units = {"K": 1024, "M": 1024**2, "G": 1024**3}
    text = text.strip()
    if text and text[-1] in units:
        return int(text[:-1]) * units[text[-1]]
    return int(text)


def read_llc(sysfs_root: Path) -> tuple[dict | None, str | None]:
    cache_dir = Path(sysfs_root) / "devices/system/cpu/cpu0/cache"
    if not cache_dir.is_dir():
        return None, f"{cache_dir}가 없다"
    best = None
    for d in sorted(cache_dir.glob("index*")):
        try:
            typ = (d / "type").read_text().strip()
            if typ == "Instruction":
                continue
            entry = {
                "level": int((d / "level").read_text()),
                "size_bytes": _parse_size((d / "size").read_text()),
                "type": typ,
                "shared_cpu_list": (d / "shared_cpu_list").read_text().strip(),
            }
        except (OSError, ValueError):
            continue
        if best is None or entry["level"] > best["level"]:
            best = entry
    if best is None:
        return None, f"{cache_dir}에서 읽을 수 있는 데이터 캐시 항목이 없다"
    return best, None


def _packages() -> dict[str, str | None]:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def collect(sysfs_root: Path = Path("/sys"), cpuinfo_path: Path = Path("/proc/cpuinfo")) -> dict:
    notes: dict[str, str] = {}
    model, reason = read_cpu_model(cpuinfo_path)
    if reason:
        notes["cpu.model"] = reason
    llc, reason = read_llc(sysfs_root)
    if reason:
        notes["cpu.llc"] = reason
    return {
        "cpu": {"model": model, "logical_cores": os.cpu_count() or 1, "llc": llc},
        "python": platform.python_version(),
        "packages": _packages(),
        "os": {"system": platform.system(), "release": platform.release()},
        "arch": platform.machine(),
        "notes": notes,
    }
