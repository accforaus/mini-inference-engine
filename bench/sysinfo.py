"""실험 환경 정보 수집. 읽지 못한 항목은 null로 두고 notes에 이유를 적는다."""

import hashlib
import math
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
    # index10이 index2보다 앞서지 않게 숫자로 정렬한다. 같은 레벨이면 앞 index가 남는다.
    indices = [d for d in cache_dir.glob("index*") if d.name[5:].isdigit()]
    for d in sorted(indices, key=lambda d: int(d.name[5:])):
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


def _read_cpu_max(path: Path) -> float | None:
    # 형식: "<quota> <period>" 또는 "max <period>" (cgroup v2).
    quota, period = path.read_text().split()[:2]
    if quota == "max":
        return None
    return int(quota) / int(period)


def usable_cores(sysfs_root: Path, proc_cgroup: Path, affinity: int) -> tuple[int, str | None]:
    """affinity와 cgroup v2 cpu.max 중 작은 값. 소수 할당량은 올림한다(스레드 수로 쓰려고)."""
    try:
        lines = Path(proc_cgroup).read_text().splitlines()
    except OSError as e:
        return affinity, f"{proc_cgroup}을 읽지 못했다: {e.strerror or e}. affinity만 반영"
    rel = next((ln[3:] for ln in lines if ln.startswith("0::")), None)
    base = Path(sysfs_root) / "fs/cgroup"
    if rel is None or not base.is_dir():
        return affinity, "cgroup v2를 찾지 못했다. affinity만 반영"
    limit = None
    found = False
    d = base / rel.strip("/")
    while True:
        f = d / "cpu.max"
        try:
            q = _read_cpu_max(f) if f.is_file() else None
            found = found or f.is_file()
        except (OSError, ValueError):
            q = None
        if q is not None and (limit is None or q < limit):
            limit = q
        if d == base:
            break
        d = d.parent
    if not found:
        # hybrid(cpu 컨트롤러가 v1) 등. v1 할당량은 읽지 않으므로 조용히 넘기지 않는다.
        return affinity, f"{base}/{rel.strip('/')}부터 위로 cpu.max를 찾지 못했다(cgroup v1/hybrid일 수 있음). affinity만 반영"
    if limit is None:
        return affinity, None
    return max(1, min(affinity, math.ceil(limit))), None


def _affinity() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _packages() -> dict[str, str | None]:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


APT_MANIFEST = Path("/etc/mie/apt-manifest.txt")


def read_apt_manifest_sha256(path: Path) -> tuple[str | None, str | None]:
    # apt 버전은 고정하지 않으므로 빌드 때 남긴 설치 목록의 sha256으로 환경을 식별한다.
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest(), None
    except OSError as e:
        return None, f"{path}을 읽지 못했다: {e.strerror or e} (이미지 밖에서 실행했을 수 있음)"


def collect(
    sysfs_root: Path = Path("/sys"),
    cpuinfo_path: Path = Path("/proc/cpuinfo"),
    proc_cgroup: Path = Path("/proc/self/cgroup"),
    apt_manifest: Path = APT_MANIFEST,
) -> dict:
    notes: dict[str, str] = {}
    model, reason = read_cpu_model(cpuinfo_path)
    if reason:
        notes["cpu.model"] = reason
    llc, reason = read_llc(sysfs_root)
    if reason:
        notes["cpu.llc"] = reason
    usable, reason = usable_cores(sysfs_root, proc_cgroup, _affinity())
    if reason:
        notes["cpu.usable_cores"] = reason
    apt_sha, reason = read_apt_manifest_sha256(apt_manifest)
    if reason:
        notes["apt_manifest_sha256"] = reason
    return {
        "cpu": {
            "model": model,
            "logical_cores": os.cpu_count() or 1,
            "usable_cores": usable,
            "llc": llc,
        },
        "python": platform.python_version(),
        "packages": _packages(),
        "os": {"system": platform.system(), "release": platform.release()},
        "arch": platform.machine(),
        "apt_manifest_sha256": apt_sha,
        "notes": notes,
    }
