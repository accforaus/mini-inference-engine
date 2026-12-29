"""실험 환경 정보 수집. 읽지 못한 항목은 null로 두고 notes에 이유를 적는다."""

import hashlib
import math
import os
import platform
from importlib import metadata
from pathlib import Path

PACKAGES = ["mini-inference-engine", "numpy", "pytest"]


def server_load_snapshot(loadavg=None, logical_cores=None) -> dict:
    """서버 부하 meta에 필요한 loadavg와 논리 CPU 수만 읽는다."""
    if loadavg is None:
        loadavg = os.getloadavg()
    if logical_cores is None:
        logical_cores = os.cpu_count() or 1
    return {
        "loadavg_1m": float(loadavg[0]),
        "loadavg_5m": float(loadavg[1]),
        "loadavg_15m": float(loadavg[2]),
        "logical_cores": logical_cores,
    }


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


THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_DYNAMIC",
)


def _torch_threads() -> int | None:
    try:
        import torch
    except ImportError:
        return None
    try:
        return int(torch.get_num_threads())
    except Exception:
        return None


def thread_settings() -> dict:
    """프로세스의 실제 스레드 설정(torch 스레드 수와 스레드 환경 변수)."""
    return {
        "torch_threads": _torch_threads(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "env": {
            name: os.environ[name] for name in THREAD_ENV_KEYS if name in os.environ
        },
    }


def affinity_cpus() -> list[int]:
    """프로세스에 허용된 CPU 번호 목록."""
    try:
        return sorted(os.sched_getaffinity(0))
    except AttributeError:
        return list(range(os.cpu_count() or 1))


def _llc_entry(cache_dir: Path) -> tuple[dict | None, str | None]:
    try:
        typ = (cache_dir / "type").read_text().strip()
        if typ == "Instruction":
            return None, None
        id_file = cache_dir / "id"
        id_text = id_file.read_text().strip() if id_file.is_file() else cache_dir.name[5:]
        return {
            "level": int((cache_dir / "level").read_text()),
            "type": typ,
            "id": int(id_text),
            "size": _parse_size((cache_dir / "size").read_text()),
            "shared_cpu_list": (cache_dir / "shared_cpu_list").read_text().strip(),
        }, None
    except (OSError, ValueError) as e:
        return None, f"{cache_dir}를 읽지 못했다: {e}"


def read_llcs(sysfs_root: Path) -> tuple[list[dict], str | None]:
    """서로 다른 마지막 단계 캐시(LLC) 인스턴스를 모두 돌려준다.

    CPU마다 읽은 데이터 캐시 중 level이 가장 높은 항목을 그 CPU의 마지막 단계
    캐시로 고른 뒤, 같은 (level, type, id, size, shared_cpu_list) 항목은
    CPU마다 반복되므로 한 번만 남긴다. 항목 키는 level, type, id, size,
    shared_cpu_list다. 일부 항목을 읽지 못하면 읽은 목록과 함께 사유를 돌려준다.
    """
    cpu_root = Path(sysfs_root) / "devices/system/cpu"
    if not cpu_root.is_dir():
        return [], f"{cpu_root}가 없다"
    selected: list[dict] = []
    failures: list[str] = []
    for cpu_dir in sorted(cpu_root.glob("cpu*")):
        suffix = cpu_dir.name[3:]
        if not suffix.isdigit():
            continue
        cache_dir = cpu_dir / "cache"
        if not cache_dir.is_dir():
            continue
        per_cpu: list[dict] = []
        indices = [d for d in cache_dir.glob("index*") if d.name[5:].isdigit()]
        for d in sorted(indices, key=lambda path: int(path.name[5:])):
            entry, reason = _llc_entry(d)
            if reason is not None:
                failures.append(reason)
                continue
            if entry is not None:
                per_cpu.append(entry)
        if per_cpu:
            top_level = max(entry["level"] for entry in per_cpu)
            selected.extend(entry for entry in per_cpu if entry["level"] == top_level)
    if not selected:
        reason = "; ".join(failures) if failures else (
            f"{cpu_root}의 cache/index*에서 읽을 수 있는 데이터 캐시 항목이 없다"
        )
        return [], reason
    unique: dict[tuple, dict] = {}
    for entry in selected:
        key = (entry["level"], entry["type"], entry["id"], entry["size"],
               entry["shared_cpu_list"])
        unique.setdefault(key, entry)
    ordered = sorted(
        unique.values(), key=lambda entry: (entry["id"], entry["shared_cpu_list"], entry["size"])
    )
    reason = "; ".join(failures) if failures else None
    return ordered, reason


def parse_cpu_list(text: str) -> set[int]:
    """sysfs shared_cpu_list 형식("0-15,32-47")의 CPU 번호 집합."""
    cpus: set[int] = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            cpus.update(range(int(start), int(end) + 1))
        else:
            cpus.add(int(part))
    return cpus


def llcs_for_affinity(llcs: list[dict], affinity: list[int]) -> list[dict]:
    """프로세스에 허용된 CPU가 닿는 LLC 항목만 돌려준다."""
    wanted = set(affinity)
    selected = []
    for entry in llcs:
        try:
            cpus = parse_cpu_list(entry["shared_cpu_list"])
        except (KeyError, TypeError, ValueError):
            continue
        if cpus & wanted:
            selected.append(entry)
    return selected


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
    llcs, reason = read_llcs(sysfs_root)
    if reason:
        notes["cpu.llcs"] = reason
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
            "llcs": llcs,
            "affinity": affinity_cpus(),
            "threads": thread_settings(),
        },
        "python": platform.python_version(),
        "packages": _packages(),
        "os": {"system": platform.system(), "release": platform.release()},
        "arch": platform.machine(),
        "apt_manifest_sha256": apt_sha,
        "notes": notes,
    }
