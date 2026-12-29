"""ch08 스케줄러·부하 생성·시뮬레이터 시험."""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from bench.workload import load_trace, make_trace, trace_to_text, write_trace
from mie.config import ModelConfig
from mie.engine.offline import replay_offline
from mie.engine.request import FINISHED, RUNNING, WAITING, Request
from mie.engine.scheduler import ContinuousScheduler, StaticScheduler
from mie.model.transformer import Transformer
from sim.batching import (
    generate_workload,
    simulate_continuous,
    simulate_static,
    static_waste_rate,
    summarize_latency,
)


def tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=True,
        max_position_embeddings=64, qk_norm=False, attention_bias=False,
    )


def tiny_model(seed: int = 0) -> Transformer:
    cfg = tiny_cfg()
    g = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32) * 0.2

    embed = rand(cfg.vocab_size, cfg.hidden_size)
    weights = {
        "model.embed_tokens.weight": embed,
        "model.norm.weight": torch.ones(cfg.hidden_size),
        "lm_head.weight": embed,
    }
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        weights[p + "input_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[p + "post_attention_layernorm.weight"] = torch.ones(cfg.hidden_size)
        weights[p + "self_attn.q_proj.weight"] = rand(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "self_attn.k_proj.weight"] = rand(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "self_attn.v_proj.weight"] = rand(cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size)
        weights[p + "self_attn.o_proj.weight"] = rand(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim)
        weights[p + "mlp.gate_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        weights[p + "mlp.up_proj.weight"] = rand(cfg.intermediate_size, cfg.hidden_size)
        weights[p + "mlp.down_proj.weight"] = rand(cfg.hidden_size, cfg.intermediate_size)
    return Transformer(cfg, weights).eval()


class FakeTokenizer:
    bos_id = 0
    eos_id = 2

    def __init__(self, prompt_ids=(1, 2, 3)):
        self._ids = list(prompt_ids)

    def encode(self, text):
        return list(self._ids)

    def decode(self, ids):
        return " ".join(f"t{t}" for t in ids)

    def token_strings(self, ids):
        return [f"t{t}" for t in ids]


def _advance(scheduler, steps=100):
    """스케줄러를 돌리며 매 iteration 실행 요청마다 토큰 하나를 만든다."""
    events = []
    for _ in range(steps):
        batch = scheduler.schedule()
        if not batch:
            break
        events.append([r.id for r in batch])
        for r in batch:
            r.generated.append(0)
    return events


def test_no_request_missing_and_finished_once():
    reqs = [Request(i, arrival=i * 0.1, prompt_ids=[1, 2], output_len=(i % 3) + 1)
            for i in range(7)]
    sched = ContinuousScheduler(max_batch=3)
    for r in reqs:
        sched.submit(r)
    events = _advance(sched, 100)
    finished_ids = [r.id for r in reqs if r.status == FINISHED]
    assert sorted(finished_ids) == list(range(7))
    admitted_once = {}
    for batch in events:
        for rid in batch:
            admitted_once[rid] = admitted_once.get(rid, 0) + 1
            assert admitted_once[rid] <= 5
    assert not sched.waiting and not sched.running


def test_continuous_removes_finished_and_admits_in_same_iteration():
    a = Request(0, 0.0, [1, 2], output_len=1)
    b = Request(1, 0.0, [1, 2, 3], output_len=4)
    c = Request(2, 0.0, [1, 2, 3, 4], output_len=2)
    sched = ContinuousScheduler(max_batch=2)
    for r in (a, b, c):
        sched.submit(r)
    first = sched.schedule()
    assert [r.id for r in first] == [0, 1]
    for r in first:
        r.generated.append(0)
    second = sched.schedule()
    assert a.status == FINISHED
    assert [r.id for r in second] == [1, 2]
    assert c.status == RUNNING
    assert a not in sched.running


def test_static_does_not_refill_until_batch_done():
    a = Request(0, 0.0, [1, 2], output_len=1)
    b = Request(1, 0.0, [1, 2], output_len=3)
    c = Request(2, 0.0, [1, 2], output_len=2)
    sched = StaticScheduler(max_batch=2)
    for r in (a, b, c):
        sched.submit(r)
    first = sched.schedule()
    assert [r.id for r in first] == [0, 1]
    for r in first:
        r.generated.append(0)
    second = sched.schedule()
    assert [r.id for r in second] == [1]
    assert c.status == WAITING
    second[0].generated.extend([1, 2])
    third = sched.schedule()
    assert [r.id for r in third] == [2]


def test_same_seed_same_schedule():
    def run():
        trace = make_trace(3, 2.0, "lognormal", n=12)
        sched = ContinuousScheduler(max_batch=4)
        order = []
        rng_order = iter(trace["requests"])
        reqs = [Request(r["id"], r["arrival"], r["prompt_ids"], r["output_len"])
                for r in trace["requests"]]
        for r in reqs:
            sched.submit(r)
        events = _advance(sched, 200)
        return [(r.id, r.arrival, r.output_len) for r in reqs], events, [len(b) for b in events]

    assert run() == run()


def test_batch_never_exceeds_max_batch():
    for cls in (StaticScheduler, ContinuousScheduler):
        reqs = [Request(i, i * 0.05, [1, 2], output_len=1 + (i % 4)) for i in range(20)]
        sched = cls(max_batch=4)
        for r in reqs:
            sched.submit(r)
        for batch in _advance(sched, 200):
            assert len(batch) <= 4


def test_continuous_admits_arrival_order_and_stops_on_reservation_failure():
    # r0이 실행 중이고, r1은 남은 예산에 들어가고, r2는 넘고, r3는 작아서 들어갈 수 있다.
    # r2에서 멈추므로 r3도 넣지 않아야 한다(뒤 요청 건너뛰기 금지).
    sched = ContinuousScheduler(max_batch=4, max_total_tokens=18)
    r0 = Request(0, 0.0, [1, 2, 3], output_len=2)       # 2 + 3 = 5
    r1 = Request(1, 0.1, [1, 2], output_len=3)          # 3 + 2 = 5
    r2 = Request(2, 0.2, [1, 2, 3, 4], output_len=8)    # 4 + 8 = 12
    r3 = Request(3, 0.3, [1], output_len=1)             # 1 + 1 = 2
    sched.submit(r0)
    assert [r.id for r in sched.schedule()] == [0]
    sched.submit(r2)
    sched.submit(r1)  # 일부러 도착 순서와 다르게 넣는다
    sched.submit(r3)
    batch = sched.schedule()
    assert [r.id for r in batch] == [0, 1]
    assert r2.status == WAITING and r3.status == WAITING
    # r0/r1을 끝내도 r2는 혼자서도 14토큰이라 18 안에 r0/r1이 없으면 들어갈 수 있다.
    sched.running[0].generated.extend([0, 0])
    sched.running[1].generated.extend([0, 0, 0])
    # 다음 schedule에서 r0, r1 제거 후 r2(크기 12)까지 넣는다. r3(크기 2)는 12+2=14 <= 18이라
    # max_batch 4 안에서 함께 들어간다.
    batch2 = sched.schedule()
    assert [r.id for r in batch2] == [2, 3]


def test_request_rejects_empty_prompt():
    with pytest.raises(ValueError):
        Request(0, 0.0, [], 1)
    with pytest.raises(ValueError):
        Request(0, 0.0, [1], 0)


def test_workload_trace_deterministic_and_dists():
    t1 = make_trace(0, 2.0, "lognormal", n=16)
    t2 = make_trace(0, 2.0, "lognormal", n=16)
    assert trace_to_text(t1) == trace_to_text(t2)
    assert trace_to_text(t1) != trace_to_text(make_trace(1, 2.0, "lognormal", n=16))
    arrivals = [r["arrival"] for r in t1["requests"]]
    assert arrivals == sorted(arrivals)
    assert all(r["output_len"] >= 1 for r in t1["requests"])
    assert all(r["prompt_ids"] for r in t1["requests"])
    fixed = make_trace(0, 2.0, "fixed", n=8)
    assert {r["output_len"] for r in fixed["requests"]} == {32}
    narrow = [r["output_len"] for r in make_trace(0, 2.0, "narrow", n=64)["requests"]]
    wide = [r["output_len"] for r in make_trace(0, 2.0, "wide", n=64)["requests"]]
    assert len(set(narrow)) <= len(set(wide))
    assert (max(wide) - min(wide)) > (max(narrow) - min(narrow))


def test_trace_write_load_roundtrip(tmp_path):
    doc = make_trace(0, 2.0, "lognormal", n=4)
    path = tmp_path / "t.jsonl"
    write_trace(path, doc)
    assert trace_to_text(load_trace(path)) == path.read_text(encoding="utf-8")


def test_sim_static_and_continuous_makespan():
    reqs = [
        {"id": 0, "arrival": 0.0, "output_len": 1},
        {"id": 1, "arrival": 0.0, "output_len": 4},
        {"id": 2, "arrival": 0.0, "output_len": 2},
    ]
    static = simulate_static(reqs, max_batch=2, step_cost=1.0)
    cont = simulate_continuous(reqs, max_batch=2, step_cost=1.0)
    assert static["makespan"] == 6.0  # 배치(1,4): 4, 다음 배치(2): 2
    assert cont["makespan"] == 4.0    # t=0 0,1 실행, t=1에 0 완료 → 2 입장; 최장 4
    st = {r["id"]: r for r in static["requests"]}
    assert st[0]["finish"] == 1.0 and st[1]["finish"] == 4.0
    co = {r["id"]: r for r in cont["requests"]}
    assert co[0]["finish"] == 1.0 and co[1]["finish"] == 4.0 and co[2]["finish"] == 3.0


def test_sim_continuous_drains_waiting_requests_at_max_batch_one():
    reqs = [
        {"id": 0, "arrival": 0.0, "output_len": 2},
        {"id": 1, "arrival": 0.0, "output_len": 1},
    ]
    cont = simulate_continuous(reqs, max_batch=1, step_cost=1.0)
    assert cont == {
        "makespan": 3.0,
        "requests": [
            {"id": 0, "arrival": 0.0, "start": 0.0, "finish": 2.0},
            {"id": 1, "arrival": 0.0, "start": 2.0, "finish": 3.0},
        ],
    }


def test_sim_static_admits_only_arrived_requests_and_matches_replay_times():
    # 도착 0 요청 뒤 도착 10 요청: 실제 StaticScheduler는 먼저 요청을 뒤 요청 없이 바로 넣는다.
    rows = [
        {"id": 0, "arrival": 0.0, "output_len": 4, "prompt_ids": [1, 2]},
        {"id": 1, "arrival": 10.0, "output_len": 1, "prompt_ids": [1, 2]},
    ]
    sim = simulate_static(rows, max_batch=2, step_cost=1.0)
    by = {r["id"]: r for r in sim["requests"]}
    assert sim["makespan"] == 11.0
    assert by[0]["start"] == 0.0 and by[0]["finish"] == 4.0
    assert by[1]["start"] == 10.0 and by[1]["finish"] == 11.0

    cont = simulate_continuous(rows, max_batch=2, step_cost=1.0)
    cont_by = {r["id"]: r for r in cont["requests"]}
    assert cont["makespan"] == 11.0
    assert cont_by[0]["start"] == 0.0 and cont_by[0]["finish"] == 4.0
    assert cont_by[1]["start"] == 10.0 and cont_by[1]["finish"] == 11.0

    model = tiny_model()
    for name, expected in (("static", sim), ("continuous", cont)):
        cls = StaticScheduler if name == "static" else ContinuousScheduler
        requests = [Request(r["id"], r["arrival"], r["prompt_ids"], r["output_len"])
                    for r in rows]
        replay = replay_offline(model, requests, cls(max_batch=2), step_cost_ns=1_000_000_000)
        assert replay["summary"]["time_s"] == expected["makespan"], name
        replay_by = {r["id"]: r for r in replay["requests"]}
        for rid, row in sorted({r["id"]: r for r in expected["requests"]}.items()):
            assert replay_by[rid]["start"] == pytest.approx(row["start"]), (name, rid)
            assert replay_by[rid]["finish"] == pytest.approx(row["finish"]), (name, rid)


def test_sim_static_arrival_during_batch_waits_for_batch_end():
    # 도착 1 요청은 도착 0 요청의 배치(4단계)가 끝난 뒤 t=4에 입장한다.
    rows = [
        {"id": 0, "arrival": 0.0, "output_len": 4, "prompt_ids": [1, 2]},
        {"id": 1, "arrival": 1.0, "output_len": 10, "prompt_ids": [1, 2]},
    ]
    sim = simulate_static(rows, max_batch=2, step_cost=1.0)
    by = {r["id"]: r for r in sim["requests"]}
    assert sim["makespan"] == 14.0
    assert by[0]["start"] == 0.0 and by[0]["finish"] == 4.0
    assert by[1]["start"] == 4.0 and by[1]["finish"] == 14.0

    model = tiny_model()
    requests = [Request(r["id"], r["arrival"], r["prompt_ids"], r["output_len"]) for r in rows]
    replay = replay_offline(model, requests, StaticScheduler(max_batch=2),
                            step_cost_ns=1_000_000_000)
    assert replay["summary"]["time_s"] == sim["makespan"]
    replay_by = {r["id"]: r for r in replay["requests"]}
    for rid in (0, 1):
        assert replay_by[rid]["start"] == pytest.approx(by[rid]["start"])
        assert replay_by[rid]["finish"] == pytest.approx(by[rid]["finish"])


def test_sim_workload_and_static_waste_rate_and_latency_summary():
    w = generate_workload(0, 2.0, "lognormal", n=10, prompt_len=4)
    assert len(w) == 10 and w[0]["prompt_ids"] and len(w[0]["prompt_ids"]) == 4
    assert static_waste_rate([8, 24, 40]) == pytest.approx(1 - 72 / (3 * 40))
    assert static_waste_rate([32, 32, 32]) == 0.0
    with pytest.raises(ValueError):
        static_waste_rate([])
    summary = summarize_latency([10.0, 20.0, 30.0, 40.0])
    assert summary["n"] == 4
    assert summary["p50"] == 25.0
    assert summary["p95"] == 40.0
    with pytest.raises(ValueError):
        summarize_latency([])


def test_offline_replay_summary_formula():
    model = tiny_model()
    reqs = [
        Request(0, 0.0, [1, 2], output_len=1),
        Request(1, 0.0, [1, 2, 3], output_len=1),
    ]
    result = replay_offline(model, reqs, ContinuousScheduler(max_batch=2),
                            step_cost_ns=1_000_000_000)
    s = result["summary"]
    assert s["n"] == 2
    assert s["iterations"] == 1
    assert s["time_s"] == pytest.approx(1.0)
    assert s["throughput_req_s"] == pytest.approx(2.0)
    assert s["p50_e2e_s"] == pytest.approx(1.0)
    assert s["p95_e2e_s"] == pytest.approx(1.0)
    assert s["p95_ttft_s"] == pytest.approx(1.0)
    assert s["utilization"] == pytest.approx(1.0)
    logs = {row["id"]: row for row in result["requests"]}
    assert logs[0]["e2e"] == pytest.approx(1.0)
    assert logs[1]["e2e"] == pytest.approx(1.0)


def test_offline_replay_staggered_arrival_advances_virtual_clock():
    model = tiny_model()
    reqs = [
        Request(0, 0.0, [1, 2], output_len=2),
        Request(1, 0.5, [1, 2, 3], output_len=1),
    ]
    result = replay_offline(model, reqs, ContinuousScheduler(max_batch=2),
                            step_cost_ns=1_000_000_000)
    s = result["summary"]
    assert s["iterations"] == 2
    assert s["time_s"] == pytest.approx(2.0)
    assert s["throughput_req_s"] == pytest.approx(1.0)
    assert s["utilization"] == pytest.approx(0.75)
    assert s["p50_e2e_s"] == pytest.approx(1.75)
    assert s["p95_e2e_s"] == pytest.approx(2.0)
    logs = {row["id"]: row for row in result["requests"]}
    assert logs[0]["start"] == pytest.approx(0.0)
    assert logs[0]["first_token"] == pytest.approx(1.0)
    assert logs[0]["finish"] == pytest.approx(2.0)
    assert logs[0]["ttft"] == pytest.approx(1.0)
    assert logs[1]["start"] == pytest.approx(1.0)
    assert logs[1]["first_token"] == pytest.approx(2.0)
    assert logs[1]["finish"] == pytest.approx(2.0)
    assert logs[1]["e2e"] == pytest.approx(1.5)
    assert logs[1]["ttft"] == pytest.approx(1.5)


def test_cli_trace_make_failure_paths(tmp_path):
    from mie import cli

    with pytest.raises(SystemExit) as exc:
        cli.main(["trace", "make", "--seed", "0", "--rate", "0", "--n", "4",
                  "--len-dist", "fixed", "--out", str(tmp_path / "t.jsonl")])
    assert exc.value.code != 0
    with pytest.raises(SystemExit) as exc:
        cli.main(["trace", "make", "--seed", "0", "--rate", "2", "--n", "4",
                  "--len-dist", "bogus", "--out", str(tmp_path / "t.jsonl")])
    assert exc.value.code != 0
    with pytest.raises(SystemExit) as exc:
        cli.main(["trace", "make", "--seed", "0", "--rate", "2", "--n", "0",
                  "--len-dist", "fixed", "--out", str(tmp_path / "t.jsonl")])
    assert exc.value.code != 0


def test_cli_serve_failure_paths(tmp_path, monkeypatch):
    from mie import cli

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--offline", "--trace", str(empty),
                  "--scheduler", "static", "--max-batch", "2"])
    assert exc.value.code != 0
    good = tmp_path / "good.jsonl"
    write_trace(good, make_trace(0, 2.0, "fixed", n=2))
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--offline", "--trace", str(good),
                  "--scheduler", "static", "--max-batch", "0"])
    assert exc.value.code != 0
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--offline", "--trace", str(good),
                  "--scheduler", "bogus", "--max-batch", "2"])
    assert exc.value.code != 0
    # 없는 파일
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--offline", "--trace", str(tmp_path / "nope.jsonl"),
                  "--scheduler", "static", "--max-batch", "2"])
    assert exc.value.code != 0


def test_cli_serve_offline_prints_logs_and_summary(monkeypatch, capsys, tmp_path):
    from mie import cli

    model = tiny_model()
    monkeypatch.setattr(cli, "_load_engine_and_tokenizer",
                        lambda name, dtype, device="cpu": (model, model.cfg, FakeTokenizer()))
    trace = tmp_path / "t.jsonl"
    doc = make_trace(0, 2.0, "fixed", n=2)
    for row in doc["requests"]:
        row["prompt_ids"] = [1, 2, 3]
    write_trace(trace, doc)
    cmd = ["serve", "--offline", "--trace", str(trace),
           "--scheduler", "continuous", "--max-batch", "2", "--table-out", "serve.json"]
    # EVIDENCE_TABLE_DIR가 없으면 table-out은 실패한다. 외부 환경 변수에 기대지 않게 고정한다.
    monkeypatch.delenv("EVIDENCE_TABLE_DIR", raising=False)
    rc = cli.main(cmd)
    assert rc != 0
    assert not (tmp_path / "serve.json").exists()
    capsys.readouterr()
    # 성공 경로는 이 시험이 만든 임시 디렉터리를 표 출력 곳으로 명시한다.
    monkeypatch.setenv("EVIDENCE_TABLE_DIR", str(tmp_path))
    rc = cli.main(cmd)
    assert rc == 0
    table = json.loads((tmp_path / "serve.json").read_text(encoding="utf-8"))
    assert table["columns"][0]["name"] == "scheduler"
    assert table["rows"][0][0] == "continuous"
    assert len(table["rows"]) == 1
    assert len(table["columns"]) == 7
    out = capsys.readouterr().out
    assert "req=" in out
    assert "throughput_req_s" in out
    assert "p50_e2e_s" in out
    assert "p95_ttft_s" in out
    assert "utilization" in out
    # 마지막 줄은 요약 JSON이다.
    last = json.loads([ln for ln in out.splitlines() if ln.strip()][-1])
    assert last["n"] == 2


def test_little_law_table_uses_scalar_cells():
    from bench import run_ch08_serving as module

    def make_table(rows):
        results = {
            scheduler: {"requests": [dict(row) for row in rows]}
            for scheduler in ("static", "continuous")
        }
        args = SimpleNamespace(observation_start=0.0, observation_end=4.0)
        return module._little_law_table(results, args)

    holding = make_table([
        {"id": 10, "arrival": 0.0, "finish": 2.0},
        {"id": 11, "arrival": 1.0, "finish": 3.0},
    ])
    clipped = make_table([
        {"id": 20, "arrival": 0.0, "finish": 2.0},
        {"id": 21, "arrival": 1.0, "finish": None},
    ])
    names = [column["name"] for column in holding["columns"]]

    for table, expected_holds, expected_ids in (
        (holding, [1, 1], ["[]", "[]"]),
        (clipped, [0, 0], ["[21]", "[21]"]),
    ):
        assert [row[names.index("law_holds")] for row in table["rows"]] == expected_holds
        assert all(type(row[names.index("law_holds")]) is int for row in table["rows"])
        assert [row[names.index("trailing_request_ids")] for row in table["rows"]] == expected_ids
