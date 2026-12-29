"""F184 ch03 측정 보완 회귀 시험.

- 하네스 시계 읽기 순서(sync → start → fn → sync → stop)
- 복사 대역폭 traffic GB/s(STREAM copy: 읽기+쓰기)
- 능선점 레코드의 대역폭 기준
- M 스윕(K·N 고정, M=1 포함)
- GEMV resident·rotate 대조와 호출 부담 행
- 여러 LLC 인스턴스(중복 제거)와 env 키, LLC 표 레코드
"""

import contextlib
import json
import os
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _records():
    with (ROOT / "bench" / "records.toml").open("rb") as stream:
        return {row["id"]: row for row in tomllib.load(stream)["record"]}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_measure_reads_clock_after_both_syncs(monkeypatch):
    from bench import harness
    from mie.stats import summarize

    events = []
    ticks = iter(range(100, 100000, 10))

    def fake_clock():
        value = next(ticks)
        events.append(("clock", value))
        return value

    def fn():
        events.append(("call", None))

    def sync():
        events.append(("sync", None))

    monkeypatch.setattr(harness.time, "perf_counter_ns", fake_clock)
    stats = harness.measure(fn, warmup=1, repeat=10, sync=sync)
    expected_names = ["call"] + ["sync", "clock", "call", "sync", "clock"] * 10
    assert [name for name, _ in events] == expected_names
    assert stats.samples == [10] * 10, stats.samples
    # 첫 표본의 clock 값은 두 번째 clock보다 작고, 각 표본이 정확히 10ns다.
    sample_starts = [value for name, value in events if name == "clock"][::2]
    assert stats == summarize([10] * 10)
    assert sample_starts[0] == 100 and sample_starts[1] == 120


def test_bandwidth_traffic_column_counts_read_and_write(monkeypatch):
    from bench import run_ch03_bandwidth as module
    from mie.stats import summarize

    stats = summarize([1000] * 10)
    monkeypatch.setattr(module.harness, "measure", lambda *a, **k: stats)
    monkeypatch.setattr(module, "pinned_threads", lambda threads: contextlib.nullcontext())
    monkeypatch.setattr(module, "thread_metadata", lambda threads: {"threads": threads})

    table = module.bandwidth_table(4096, warmup=0, repeat=10, threads=1)
    names = [column["name"] for column in table["columns"]]
    assert names == ["bytes", "n", "median", "GB/s", "traffic GB/s"]
    row = table["rows"][0]
    assert row[names.index("GB/s")] == round(4096 / 1000, 3)
    # STREAM copy 기준: 읽기 4096 + 쓰기 4096. 쓰기 할당은 세지 않는다.
    assert row[names.index("traffic GB/s")] == round(2 * 4096 / 1000, 3)


def test_ridge_point_and_copy_record_use_traffic_bandwidth():
    records = _records()
    copy = records["ch03-copy-bw-cpu"]
    ridge = records["ch03-ridge-point-cpu"]
    assert "GB/s" in copy["columns"]
    assert "traffic GB/s" in copy["columns"]
    note = ridge["note"]
    assert "traffic GB/s" in note
    assert "ch03-copy-bw-cpu" in note
    assert "STREAM" in note
    # 명령 입력 자리 표시자도 traffic GB/s 열을 가리켜야 한다(예전 <GB/s>는 복사 크기 기준).
    command = ridge["command"]
    assert "--bandwidth-gbps <traffic GB/s>" in command
    assert "--bandwidth-gbps <GB/s>" not in command
    assert "<traffic GB/s>" in note
    # 능선점 명령 도움말도 traffic GB/s 열을 기준으로 안내한다.
    result = subprocess.run(
        [sys.executable, "-m", "mie.cli", "bench", "roofline", "--help"],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "traffic GB/s" in result.stdout


def test_m_sweep_keeps_k_and_n_fixed_and_includes_m1(monkeypatch):
    from bench import run_ch03_gemm as module
    from mie.stats import summarize

    calls = []

    def fake_callable(m, k, n, *, n_sets=1):
        calls.append((m, k, n, n_sets))
        return lambda: None

    stats = summarize([1000] * 10)
    monkeypatch.setattr(module, "gemm_callable", fake_callable)
    monkeypatch.setattr(
        module.harness, "measure", lambda fn, **kwargs: (fn(), stats)[1]
    )
    monkeypatch.setattr(module, "pinned_threads", lambda threads: contextlib.nullcontext())
    monkeypatch.setattr(module, "thread_metadata", lambda threads: {"threads": threads})

    llc_bytes = 8 * 1024 * 1024
    for mode, fits in (("resident", True), ("llc", False)):
        calls.clear()
        table = module.gemm_m_sweep_table(
            llc_bytes, mode=mode, warmup=0, repeat=10, threads=1
        )
        assert [c["name"] for c in table["columns"]] == [
            "M", "연산 강도(모델)", "GFLOP/s", "GB/s", "workset/llc", "weight/llc",
        ]
        ms = [row[0] for row in table["rows"]]
        assert 1 in ms and len(ms) >= 3
        assert ms == sorted(set(ms))
        assert [call[0] for call in calls] == ms
        ks = {call[1] for call in calls}
        ns = {call[2] for call in calls}
        assert len(ks) == 1 and len(ns) == 1, calls
        k = ks.pop()
        n = ns.pop()
        weight = k * n * 4
        if fits:
            assert weight < llc_bytes
        else:
            assert weight > llc_bytes
        for row in table["rows"]:
            m = row[0]
            flops = 2 * m * k * n
            workset = (m * k + k * n + m * n) * 4
            assert row[1] == round(flops / workset, 3)
            assert row[5] == round(weight / llc_bytes, 3)
            assert row[4] == round(workset / llc_bytes, 3)


def test_gemv_compare_has_same_shape_rotate_and_call_overhead_row(monkeypatch):
    from bench import run_ch03_gemm as module
    from mie.stats import summarize

    calls = []

    def fake_callable(m, k, n, *, n_sets=1):
        calls.append((m, k, n, n_sets))
        return lambda: None

    stats = summarize([1000] * 10)
    monkeypatch.setattr(module, "gemm_callable", fake_callable)
    monkeypatch.setattr(
        module.harness, "measure", lambda fn, **kwargs: (fn(), stats)[1]
    )
    monkeypatch.setattr(module, "pinned_threads", lambda threads: contextlib.nullcontext())
    monkeypatch.setattr(module, "thread_metadata", lambda threads: {"threads": threads})

    table = module.gemv_compare_table(
        8 * 1024 * 1024, warmup=0, repeat=10, threads=1
    )
    assert [c["name"] for c in table["columns"]] == [
        "case", "M", "K", "N", "median_ns", "GFLOP/s", "GB/s", "workset/llc",
        "sets", "buffers/llc",
    ]
    names = [c["name"] for c in table["columns"]]
    rows = {row[0]: row for row in table["rows"]}
    assert set(rows) == {"resident", "rotate", "call-only"}
    resident = rows["resident"]
    rotate = rows["rotate"]
    assert resident[1:4] == rotate[1:4], (resident, rotate)
    assert rotate[1:4] == [1, rotate[2], rotate[3]]
    assert rows["call-only"][1:4] == [1, 1, 1]
    # 호출 순서는 resident, rotate, call-only다. 같은 모양의 두 조건을 따로 본다.
    assert calls[0] == (1, resident[2], resident[3], 1)
    assert calls[1] == (1, rotate[2], rotate[3], calls[1][3])
    assert calls[1][3] > 1
    assert calls[2] == (1, 1, 1, 1)
    assert rotate[names.index("sets")] == calls[1][3]
    assert resident[names.index("sets")] == 1
    assert rows["call-only"][names.index("sets")] == 1
    # 세트 하나는 실제 GEMV 모양 (M·K + K·N + M·N)·b 바이트다.
    side = rotate[names.index("K")]
    set_bytes = (side + side * side + side) * module.ELEM_BYTES
    llc = 8 * 1024 * 1024
    assert rotate[names.index("buffers/llc")] == round(
        rotate[names.index("sets")] * set_bytes / llc, 3
    )


def test_gemv_rotate_sets_use_actual_shape_and_total_llc(monkeypatch):
    from bench import run_ch03_gemm as module
    from mie.stats import summarize

    calls = []

    def fake_callable(m, k, n, *, n_sets=1):
        calls.append((m, k, n, n_sets))
        return lambda: None

    stats = summarize([1000] * 10)
    monkeypatch.setattr(module, "gemm_callable", fake_callable)
    monkeypatch.setattr(
        module.harness, "measure", lambda fn, **kwargs: (fn(), stats)[1]
    )
    monkeypatch.setattr(module, "pinned_threads", lambda threads: contextlib.nullcontext())
    monkeypatch.setattr(module, "thread_metadata", lambda threads: {"threads": threads})

    llc = 8 * 1024 * 1024
    total_llc = 16 * 1024 * 1024
    table = module.gemv_compare_table(
        llc, llc_total_bytes=total_llc, llc_count=2,
        warmup=0, repeat=10, threads=1,
    )
    names = [c["name"] for c in table["columns"]]
    rows = {row[0]: row for row in table["rows"]}
    rotate = rows["rotate"]
    m, k, n = rotate[names.index("M")], rotate[names.index("K")], rotate[names.index("N")]
    set_bytes = (m * k + k * n + m * n) * module.ELEM_BYTES
    expected_sets = -(-(module.ROTATE_FACTOR * total_llc) // set_bytes)
    assert rotate[names.index("sets")] == expected_sets, (rotate, expected_sets)
    assert rotate[names.index("buffers/llc")] == round(
        expected_sets * set_bytes / llc, 3
    )
    # rotate의 모든 세트 버퍼 합계는 LLC 합계의 2배 이상이어야 한다.
    assert expected_sets * set_bytes >= module.ROTATE_FACTOR * total_llc
    assert calls[1] == (1, k, n, expected_sets)
    meta = table["meta"]
    assert meta["llc_bytes"] == llc
    assert meta["llc_total_bytes"] == total_llc
    assert meta["llc_count"] == 2
    assert "LLC 하나" in meta["note"]


def test_m_sweep_llc_uses_total_llc_and_keeps_one_llc_denominator(monkeypatch):
    from bench import run_ch03_gemm as module
    from mie.stats import summarize

    calls = []

    def fake_callable(m, k, n, *, n_sets=1):
        calls.append((m, k, n, n_sets))
        return lambda: None

    stats = summarize([1000] * 10)
    monkeypatch.setattr(module, "gemm_callable", fake_callable)
    monkeypatch.setattr(
        module.harness, "measure", lambda fn, **kwargs: (fn(), stats)[1]
    )
    monkeypatch.setattr(module, "pinned_threads", lambda threads: contextlib.nullcontext())
    monkeypatch.setattr(module, "thread_metadata", lambda threads: {"threads": threads})

    llc = 8 * 1024 * 1024
    total_llc = 24 * 1024 * 1024
    for mode, fits in (("resident", True), ("llc", False)):
        calls.clear()
        table = module.gemm_m_sweep_table(
            llc, mode=mode, llc_total_bytes=total_llc, llc_count=3,
            warmup=0, repeat=10, threads=1,
        )
        names = [c["name"] for c in table["columns"]]
        k, n = calls[0][1], calls[0][2]
        weight = k * n * module.ELEM_BYTES
        if fits:
            assert weight < llc
        else:
            assert weight >= module.ROTATE_FACTOR * total_llc
        for row in table["rows"]:
            m = row[0]
            workset = (m * k + k * n + m * n) * module.ELEM_BYTES
            assert row[names.index("workset/llc")] == round(workset / llc, 3)
            assert row[names.index("weight/llc")] == round(weight / llc, 3)
        meta = table["meta"]
        assert meta["llc_bytes"] == llc
        assert meta["llc_total_bytes"] == total_llc
        assert meta["llc_count"] == 3
        assert "LLC 하나" in meta["note"]


def _install_recording_gemm(monkeypatch):
    """실제 harness.measure를 쓰고 gemm_callable만 세트 방문을 기록하는 가짜로 바꾼다."""
    from bench import run_ch03_gemm as module

    calls = []

    def fake_callable(m, k, n, *, n_sets=1):
        log = []
        calls.append({"shape": (m, k, n), "n_sets": n_sets, "log": log})
        state = [0]

        def run():
            log.append(state[0] % n_sets)
            state[0] += 1

        return run

    ticks = iter(range(1000, 10_000_000, 10))
    monkeypatch.setattr(module, "gemm_callable", fake_callable)
    monkeypatch.setattr(module.harness.time, "perf_counter_ns", lambda: next(ticks))
    monkeypatch.setattr(module, "pinned_threads", lambda threads: contextlib.nullcontext())
    monkeypatch.setattr(module, "thread_metadata", lambda threads: {"threads": threads})
    return module, calls


def _assert_rotation_sequence(log, n_sets, warmup, repeat):
    """워밍업에서 모든 세트를 한 번 돌고, 측정 호출마다 재사용 간격이 세트 수와 같다."""
    expected_warmup = max(warmup, n_sets) if n_sets > 1 else warmup
    assert len(log) == expected_warmup + repeat
    assert sorted(log[:n_sets]) == list(range(n_sets)), log[:n_sets]
    assert set(log[:expected_warmup]) == set(range(n_sets))
    last_seen = {}
    for position, set_index in enumerate(log):
        if position >= expected_warmup:
            assert position - last_seen[set_index] == n_sets, (position, set_index, last_seen)
        last_seen[set_index] = position
    return expected_warmup


def test_rotate_warmup_touches_every_set_before_measurement(monkeypatch):
    module, calls = _install_recording_gemm(monkeypatch)
    llc = 8 * 1024 * 1024
    total_llc = 16 * 1024 * 1024
    repeat = 12
    table = module.gemv_compare_table(
        llc, llc_total_bytes=total_llc, llc_count=2,
        warmup=3, repeat=repeat, threads=1,
    )
    rows = {row[0]: row for row in table["rows"]}
    names = [c["name"] for c in table["columns"]]
    rotate_sets = rows["rotate"][names.index("sets")]
    assert rotate_sets == 32, rotate_sets
    assert [entry["n_sets"] for entry in calls] == [1, rotate_sets, 1]
    assert _assert_rotation_sequence(calls[0]["log"], 1, 3, repeat) == 3
    warmup = _assert_rotation_sequence(calls[1]["log"], rotate_sets, 3, repeat)
    assert warmup == 32
    assert _assert_rotation_sequence(calls[2]["log"], 1, 3, repeat) == 3
    assert table["meta"]["warmup_calls"] == {
        "resident": 3, "rotate": 32, "call-only": 3,
    }


def test_rotate_warmup_keeps_lower_warmup_when_sets_are_fewer(monkeypatch):
    module, calls = _install_recording_gemm(monkeypatch)
    llc = 8 * 1024 * 1024
    total_llc = 1024 * 1024
    repeat = 12
    table = module.gemv_compare_table(
        llc, llc_total_bytes=total_llc, llc_count=1,
        warmup=3, repeat=repeat, threads=1,
    )
    rows = {row[0]: row for row in table["rows"]}
    names = [c["name"] for c in table["columns"]]
    rotate_sets = rows["rotate"][names.index("sets")]
    assert rotate_sets == 2, rotate_sets
    warmup = _assert_rotation_sequence(calls[1]["log"], rotate_sets, 3, repeat)
    assert warmup == 3
    assert table["meta"]["warmup_calls"] == {
        "resident": 3, "rotate": 3, "call-only": 3,
    }


def test_gemm_sweep_rotate_warmup_scales_with_sets_including_quick(monkeypatch):
    module, calls = _install_recording_gemm(monkeypatch)
    llc = 8 * 1024 * 1024
    repeat = 12
    for quick in (False, True):
        calls.clear()
        table = module.gemm_sweep_table(
            llc, mode="rotate", quick=quick, warmup=3, repeat=repeat, threads=1
        )
        sides = [row[0] for row in table["rows"]]
        expected_warmups = {}
        for side, entry in zip(sides, calls):
            n_sets = entry["n_sets"]
            assert n_sets == module.rotate_sets_for_llc(
                llc, factor=module.ROTATE_FACTOR, elem_bytes=module.ELEM_BYTES, side=side
            )
            expected = _assert_rotation_sequence(entry["log"], n_sets, 3, repeat)
            assert expected == (max(3, n_sets) if n_sets > 1 else 3)
            expected_warmups[str(side)] = expected
        assert table["meta"]["warmup_calls"] == expected_warmups
        if quick:
            assert sides == [256, 512], sides
            assert expected_warmups == {"256": 22, "512": 6}, expected_warmups
        else:
            # 세트 수가 워밍업보다 큰 경우(22, 6)와 작은 경우(2), 세트 하나(2048)를 함께 본다.
            assert sides == [256, 512, 1024, 2048], sides
            assert expected_warmups == {"256": 22, "512": 6, "1024": 3, "2048": 3}, expected_warmups


def test_single_set_warmup_is_unchanged_even_with_zero_warmup(monkeypatch):
    module, calls = _install_recording_gemm(monkeypatch)
    llc = 8 * 1024 * 1024
    total_llc = 16 * 1024 * 1024
    repeat = 12
    table = module.gemv_compare_table(
        llc, llc_total_bytes=total_llc, llc_count=2,
        warmup=0, repeat=repeat, threads=1,
    )
    rotate_sets = next(row for row in table["rows"] if row[0] == "rotate")[8]
    assert len(calls[0]["log"]) == repeat
    assert len(calls[2]["log"]) == repeat
    assert len(calls[1]["log"]) == rotate_sets + repeat
    assert table["meta"]["warmup_calls"] == {
        "resident": 0, "rotate": rotate_sets, "call-only": 0,
    }
    calls.clear()
    sweep = module.gemm_sweep_table(
        llc, mode="llc", quick=False, warmup=0, repeat=repeat, threads=1
    )
    assert [call["n_sets"] for call in calls] == [1] * len(sweep["rows"])
    assert all(len(call["log"]) == repeat for call in calls)
    assert set(sweep["meta"]["warmup_calls"].values()) == {0}


def test_legacy_llc_notes_state_cap_and_denominator():
    records = _records()
    sweep_note = records["ch03-gemm-sweep-llc-cpu"]["note"]
    assert "4096" in sweep_note and "LLC 하나" in sweep_note and "2×LLC" in sweep_note
    gemv_note = records["ch03-gemv-llc-cpu"]["note"]
    assert "4096" in gemv_note and "LLC 하나" in gemv_note and "2×LLC" in gemv_note
    assert "ch03-gemm-m-sweep-llc-cpu" in gemv_note and "M=1" in gemv_note
    peak_note = records["ch03-gemm-peak-cpu"]["note"]
    assert "4096" in peak_note and "LLC 하나" in peak_note and "2×LLC" in peak_note
    rotate_note = records["ch03-gemv-rotate-cpu"]["note"]
    assert "측정 전에 모든 세트를 한 번 돈다" in rotate_note


def _make_cache(root: Path, cpu: int, index: int, *, level: int, typ: str,
                size: str, shared: str, cache_id: int) -> None:
    d = root / "devices" / "system" / "cpu" / f"cpu{cpu}" / "cache" / f"index{index}"
    _write(d / "level", f"{level}\n")
    _write(d / "type", f"{typ}\n")
    _write(d / "size", f"{size}\n")
    _write(d / "shared_cpu_list", f"{shared}\n")
    _write(d / "id", f"{cache_id}\n")


def _two_llc_sysfs(root: Path) -> None:
    for cpu, ident, shared, size in [
        (0, 0, "0-3", "16M"),
        (1, 0, "0-3", "16M"),
        (2, 1, "4-7", "32M"),
        (3, 1, "4-7", "32M"),
    ]:
        _make_cache(root, cpu, 2, level=2, typ="Unified", size="2048K",
                    shared=shared, cache_id=ident)
        _make_cache(root, cpu, 10, level=3, typ="Unified", size=size,
                    shared=shared, cache_id=ident)
        _make_cache(root, cpu, 11, level=3, typ="Instruction", size="64K",
                    shared=shared, cache_id=ident)


def test_read_llcs_keeps_distinct_and_dedupes_per_cpu(tmp_path):
    from bench import sysinfo

    _two_llc_sysfs(tmp_path)
    llcs, reason = sysinfo.read_llcs(tmp_path)
    assert reason is None
    assert len(llcs) == 2, llcs
    assert {entry["id"] for entry in llcs} == {0, 1}
    assert {entry["shared_cpu_list"] for entry in llcs} == {"0-3", "4-7"}
    assert all(
        set(entry) == {"level", "type", "id", "size", "shared_cpu_list"}
        for entry in llcs
    )
    assert [(entry["id"], entry["size"]) for entry in llcs] == [
        (0, 16 * 1024 * 1024), (1, 32 * 1024 * 1024),
    ]


def test_read_llcs_uses_per_cpu_last_level(tmp_path):
    from bench import sysinfo

    # cpu0은 L2·L3, cpu1은 L2만 있다. cpu1의 마지막 단계 캐시는 L2다.
    _make_cache(tmp_path, 0, 2, level=2, typ="Unified", size="2M",
                shared="0-3", cache_id=0)
    _make_cache(tmp_path, 0, 10, level=3, typ="Unified", size="8M",
                shared="0-3", cache_id=0)
    _make_cache(tmp_path, 1, 2, level=2, typ="Unified", size="4M",
                shared="4-7", cache_id=1)
    llcs, reason = sysinfo.read_llcs(tmp_path)
    assert reason is None
    assert [(entry["level"], entry["id"], entry["size"]) for entry in llcs] == [
        (3, 0, 8 * 1024 * 1024), (2, 1, 4 * 1024 * 1024),
    ], llcs


def test_read_llcs_reports_partial_read_failure_with_entries(tmp_path):
    from bench import sysinfo

    _make_cache(tmp_path, 0, 10, level=3, typ="Unified", size="8M",
                shared="0-3", cache_id=0)
    # cpu1의 L3 size 파일이 없다. 읽은 cpu0 항목과 함께 사유를 돌려준다.
    broken = tmp_path / "devices/system/cpu/cpu1/cache/index10"
    _write(broken / "level", "3\n")
    _write(broken / "type", "Unified\n")
    _write(broken / "shared_cpu_list", "4-7\n")
    _write(broken / "id", "1\n")
    llcs, reason = sysinfo.read_llcs(tmp_path)
    assert len(llcs) == 1 and llcs[0]["id"] == 0, llcs
    assert reason and "cpu1" in reason, reason


def test_collect_adds_llcs_affinity_and_thread_settings(tmp_path, monkeypatch):
    from bench import sysinfo

    _two_llc_sysfs(tmp_path)
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nmodel name\t: Example CPU\n", encoding="utf-8")
    doc = sysinfo.collect(
        sysfs_root=tmp_path,
        cpuinfo_path=cpuinfo,
        proc_cgroup=tmp_path / "missing-cgroup",
    )
    cpu = doc["cpu"]
    assert len(cpu["llcs"]) == 2
    assert cpu["affinity"] == sorted(os.sched_getaffinity(0))
    threads = cpu["threads"]
    assert set(threads) >= {"torch_threads", "OMP_NUM_THREADS", "env"}
    assert threads["OMP_NUM_THREADS"] == os.environ.get("OMP_NUM_THREADS")


def test_llc_record_is_table_with_new_columns():
    record = _records()["ch03-llc-size-cpu"]
    assert record["columns"] == ["level", "type", "id", "size", "shared_cpu_list"]
    argv = shlex.split(record["command"])
    assert argv[0] == "mie" and "--table-out" in argv
    # 기존 안내 문구 조건: 스레드와 기록 안내.
    note = record.get("note", "")
    assert "스레드" in note and ("고정" in note or "기록" in note)


def test_llc_size_table_out_writes_all_llcs_and_sidecar(monkeypatch, tmp_path):
    from bench import sysinfo
    from mie import cli

    entries = [
        {"level": 3, "type": "Unified", "id": 0, "size": 16 * 1024 * 1024,
         "shared_cpu_list": "0-3"},
        {"level": 3, "type": "Unified", "id": 1, "size": 32 * 1024 * 1024,
         "shared_cpu_list": "4-7"},
    ]
    monkeypatch.setattr(sysinfo, "read_llcs", lambda root: (entries, None))
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert cli.main(["llc-size", "--table-out", "llc_size.json"]) == 0
    doc = json.loads((tmp_path / "llc_size.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in doc["columns"]] == [
        "level", "type", "id", "size", "shared_cpu_list",
    ]
    assert doc["rows"] == [
        [3, "Unified", 0, 16 * 1024 * 1024, "0-3"],
        [3, "Unified", 1, 32 * 1024 * 1024, "4-7"],
    ]
    assert (tmp_path / "llc_size.json.meta.json").is_file()


def test_f184_records_declared():
    records = _records()
    expected = {
        "ch03-gemm-m-sweep-resident-cpu": [
            "M", "연산 강도(모델)", "GFLOP/s", "GB/s", "workset/llc", "weight/llc",
        ],
        "ch03-gemm-m-sweep-llc-cpu": [
            "M", "연산 강도(모델)", "GFLOP/s", "GB/s", "workset/llc", "weight/llc",
        ],
        "ch03-gemv-rotate-cpu": [
            "case", "M", "K", "N", "median_ns", "GFLOP/s", "GB/s", "workset/llc",
            "sets", "buffers/llc",
        ],
    }
    for record_id, columns in expected.items():
        record = records[record_id]
        assert record["columns"] == columns, record_id
        argv = shlex.split(record["command"])
        assert argv[0] == "mie" and "--table-out" in argv, record_id


def test_cli_quick_m_sweep_and_gemv_compare_columns(monkeypatch, tmp_path):
    from bench import sysinfo
    from mie import cli

    fake = {"level": 3, "type": "Unified", "size_bytes": 8 * 1024 * 1024,
            "shared_cpu_list": "0-3"}
    llcs = [
        {"level": 3, "type": "Unified", "id": 0, "size": 4 * 1024 * 1024,
         "shared_cpu_list": "0-3"},
        {"level": 3, "type": "Unified", "id": 1, "size": 12 * 1024 * 1024,
         "shared_cpu_list": "4-7"},
    ]
    monkeypatch.setattr(sysinfo, "read_llc", lambda root: (dict(fake), None))
    monkeypatch.setattr(sysinfo, "read_llcs", lambda root: (llcs, None))
    monkeypatch.setattr(sysinfo, "affinity_cpus", lambda: [0])
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    assert cli.main([
        "bench", "gemm", "--m-sweep", "--size-mode", "resident",
        "--quick", "--table-out", "m.json",
    ]) == 0
    doc = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in doc["columns"]] == [
        "M", "연산 강도(모델)", "GFLOP/s", "GB/s", "workset/llc", "weight/llc",
    ]
    assert 1 in [row[0] for row in doc["rows"]]
    meta = json.loads((tmp_path / "m.json.meta.json").read_text(encoding="utf-8"))
    # affinity [0]이 닿는 LLC는 cpu0의 4 MiB 하나다. cpu1의 12 MiB는 제외한다.
    assert meta["llc_bytes"] == 8 * 1024 * 1024
    assert meta["llc_total_bytes"] == 4 * 1024 * 1024
    assert meta["llc_count"] == 1
    assert "LLC 하나" in meta["note"]
    assert cli.main([
        "bench", "gemm", "--gemv-compare", "--quick", "--table-out", "g.json",
    ]) == 0
    doc = json.loads((tmp_path / "g.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in doc["columns"]] == [
        "case", "M", "K", "N", "median_ns", "GFLOP/s", "GB/s", "workset/llc",
        "sets", "buffers/llc",
    ]
    assert {row[0] for row in doc["rows"]} == {"resident", "rotate", "call-only"}
    meta = json.loads((tmp_path / "g.json.meta.json").read_text(encoding="utf-8"))
    assert meta["llc_total_bytes"] == 4 * 1024 * 1024
    assert meta["llc_count"] == 1


def test_m_sweep_applies_time_warmup_to_every_row(monkeypatch):
    from bench import run_ch03_gemm as module
    from mie.stats import summarize

    calls = []
    stats = summarize([1000] * 10)

    def fake_measure(fn, **kwargs):
        calls.append(kwargs)
        callback = kwargs.get("on_warmup_complete")
        if callback is not None:
            callback(kwargs["warmup"] + len(calls))
        return stats

    monkeypatch.setattr(module, "gemm_callable", lambda *args, **kwargs: lambda: None)
    monkeypatch.setattr(module.harness, "measure", fake_measure)
    monkeypatch.setattr(module, "pinned_threads", lambda threads: contextlib.nullcontext())
    monkeypatch.setattr(module, "thread_metadata", lambda threads: {"threads": threads})

    table = module.gemm_m_sweep_table(
        8 * 1024 * 1024, mode="resident", warmup=2, repeat=10,
        min_warmup_s=0.2, threads=1,
    )
    assert len(calls) == len(table["rows"])
    assert all(call["warmup"] == 2 for call in calls)
    assert all(call["min_warmup_s"] == 0.2 for call in calls)
    assert list(table["meta"]["warmup_calls"].values()) == list(
        range(3, 3 + len(table["rows"]))
    )
    assert table["meta"]["min_warmup_s"] == 0.2


def test_gemv_rotate_time_warmup_keeps_set_coverage(monkeypatch):
    from bench import run_ch03_gemm as module

    now = [0]
    calls = []

    def fake_callable(m, k, n, *, n_sets=1):
        log = []
        calls.append({"shape": (m, k, n), "n_sets": n_sets, "log": log})
        state = [0]

        def run():
            log.append(state[0] % n_sets)
            state[0] += 1
            now[0] += 40_000_000

        return run

    monkeypatch.setattr(module, "gemm_callable", fake_callable)
    monkeypatch.setattr(module.harness.time, "perf_counter_ns", lambda: now[0])
    monkeypatch.setattr(module, "pinned_threads", lambda threads: contextlib.nullcontext())
    monkeypatch.setattr(module, "thread_metadata", lambda threads: {"threads": threads})

    table = module.gemv_compare_table(
        8 * 1024 * 1024, llc_total_bytes=1024 * 1024,
        warmup=1, repeat=10, min_warmup_s=0.1, threads=1,
    )
    rows = {row[0]: row for row in table["rows"]}
    names = [column["name"] for column in table["columns"]]
    rotate_sets = rows["rotate"][names.index("sets")]
    assert rotate_sets == 2
    rotate_log = calls[1]["log"]
    assert rotate_log[:rotate_sets] == [0, 1]
    assert len(rotate_log) == 3 + 10
    last_seen = {}
    for position, set_index in enumerate(rotate_log):
        if position >= 3:
            assert position - last_seen[set_index] == rotate_sets
        last_seen[set_index] = position
    assert table["meta"]["warmup_calls"] == {
        "resident": 3, "rotate": 3, "call-only": 3,
    }
    assert table["meta"]["min_warmup_s"] == 0.1


def test_warmup_time_table_fixed_rows_sleep_and_repeat(monkeypatch):
    from bench import run_ch03_gemm as module
    from mie.stats import summarize

    events = []

    def fake_callable(m, k, n, *, n_sets=1):
        events.append(("create", m, k, n))
        return lambda: None

    def fake_sleep(seconds):
        events.append(("sleep", seconds))

    def fake_measure(fn, **kwargs):
        events.append(("measure", kwargs))
        callback = kwargs.get("on_warmup_complete")
        if callback is not None:
            callback(kwargs["warmup"] + 1)
        return summarize([1000] * kwargs["repeat"])

    monkeypatch.setattr(module, "gemm_callable", fake_callable)
    monkeypatch.setattr(module, "m_sweep_shape", lambda *args, **kwargs: (8, 8))
    monkeypatch.setattr(module.harness, "measure", fake_measure)
    monkeypatch.setattr("time.sleep", fake_sleep)
    monkeypatch.setattr(module, "pinned_threads", lambda threads: contextlib.nullcontext())
    monkeypatch.setattr(module, "thread_metadata", lambda threads: {"threads": threads})

    table = module.warmup_time_table(8 * 1024 * 1024, repeat=30, threads=1)
    assert [column["name"] for column in table["columns"]] == [
        "warmup_s", "warmup_calls", "median_us", "GFLOP/s",
    ]
    assert [row[0] for row in table["rows"]] == [0, 0.01, 0.03, 0.1, 0.3, 1, 2]
    assert [row[1] for row in table["rows"]] == [0, 1, 1, 1, 1, 1, 1]
    assert all(row[2] == 1.0 for row in table["rows"])
    assert all(row[3] == 0.128 for row in table["rows"])
    assert [event[0] for event in events] == ["create", "sleep", "measure"] * 7
    assert [event[1] for event in events if event[0] == "sleep"] == [1.0] * 7
    measure_events = [event[1] for event in events if event[0] == "measure"]
    assert all(kwargs["repeat"] == 30 for kwargs in measure_events)
    assert [kwargs.get("min_warmup_s", 0.0) for kwargs in measure_events] == [
        0, 0.01, 0.03, 0.1, 0.3, 1, 2,
    ]
    assert table["meta"]["llc_bytes"] == 8 * 1024 * 1024
    assert table["meta"]["K"] == 8 and table["meta"]["N"] == 8
    assert table["meta"]["row_sleep_s"] == 1.0
