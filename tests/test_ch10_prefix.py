"""ch10 prefix cache 시험: 블록 할당기, 해시 체인, LRU 축출, 적중률 모델, 트레이스.

계산과 자료 구조만 다루므로 실모델이 필요 없다(모델 없는 시험은 빨라야 CI에 안전하다).
설계 메모 ch10의 ``test_ch10_prefix.py`` 요건(같은 앞부분 → 같은 블록, 다른 한 토큰 →
다른 해시, 축출 후 정확성)을 그대로 시험한다.
"""

import subprocess
import sys

import pytest

from bench.workload import load_trace, make_trace, trace_from_header, trace_to_text, write_trace
from mie.kv.block_allocator import BlockAllocator, NoFreeBlocksError
from mie.kv.prefix_cache import PrefixCache, block_hashes, expected_hit_rate


# --- BlockAllocator --------------------------------------------------------


def test_block_allocator_alloc_grows_until_full():
    alloc = BlockAllocator(num_blocks=2, block_size=4)
    assert alloc.allocate() == 0
    assert alloc.allocate() == 1
    with pytest.raises(NoFreeBlocksError):
        alloc.allocate()


def test_block_allocator_release_returns_block_to_free_list():
    alloc = BlockAllocator(num_blocks=1, block_size=4)
    bid = alloc.allocate()
    alloc.release(bid)
    assert alloc.allocate() == bid


def test_block_allocator_refcount_guards_release():
    alloc = BlockAllocator(num_blocks=1, block_size=4)
    bid = alloc.allocate()
    alloc.use(bid)  # 참조 1개 추가
    alloc.release(bid)  # 아직 참조가 1개 → free 목록에 못 간다
    with pytest.raises(NoFreeBlocksError):
        alloc.allocate()
    alloc.release(bid)  # 참조 0 → free
    assert alloc.allocate() == bid


def test_block_allocator_usage_counts_references():
    alloc = BlockAllocator(num_blocks=2, block_size=4)
    a = alloc.allocate()
    b = alloc.allocate()
    alloc.use(b)
    alloc.release(a)
    alloc.release(b)
    assert alloc.allocate() == a  # a가 free 목록 앞(LRU)
    assert alloc.usage() == {a: 1, b: 1}


# --- block hash chain -------------------------------------------------------


def test_block_hashes_chain_depends_on_parent_and_tokens():
    toks = list(range(10, 26))  # block_size 8 → 꽉 찬 블록 2개
    h_none = block_hashes(None, toks)
    h_parent = block_hashes("abc123", toks)  # 부모 해시가 다르면 첫 블록 해시도 다르다
    assert h_none[0] != h_parent[0]
    toks_shift = list(range(11, 27))  # 토큰이 하나라도 다르면 다르다
    assert block_hashes(None, toks)[0] != block_hashes(None, toks_shift)[0]
    # 같은 입력이면 결정적
    assert block_hashes(None, toks) == h_none
    assert block_hashes("abc123", toks) == h_parent


def test_block_hashes_only_full_blocks():
    # 8 토큰 블록에 12 토큰 → 꽉 찬 블록 1개만 해시를 낸다(나머지는 버림).
    toks = list(range(100, 112))
    hashes = block_hashes(None, toks)
    assert len(hashes) == 1


# --- PrefixCache ------------------------------------------------------------


def _prefill(cache: PrefixCache, tokens):
    """prefill forward를 흉내낸다: 조회·할당·등록까지. (KV 생성은 없는 자료 구조 시험)"""
    plan = cache.lookup_and_allocate(tokens)
    cache.register(plan)
    return plan


def test_prefix_cache_same_tokens_same_hash():
    c1 = PrefixCache(num_blocks=16, block_size=4)
    c2 = PrefixCache(num_blocks=16, block_size=4)
    toks = list(range(100, 116))
    _prefill(c1, toks)
    _prefill(c2, toks)
    assert c1.block_hashes == c2.block_hashes


def test_prefix_cache_one_changed_token_changes_that_block():
    c1 = PrefixCache(num_blocks=16, block_size=4)
    c2 = PrefixCache(num_blocks=16, block_size=4)
    base = list(range(100, 116))  # 블록 4개
    changed = list(range(100, 115)) + [999]  # 마지막 토큰만 바꿈 → 네 번째 블록만 differ
    _prefill(c1, base)
    _prefill(c2, changed)
    assert c1.block_hashes[:3] == c2.block_hashes[:3]  # 앞 세 블록은 같다
    assert len(c1.block_hashes) == 4 and len(c2.block_hashes) == 4
    # 해시 체인이므로 바뀌지 않은 앞 블록의 해시는 같고, 바뀐 블록부터 다르다.
    changed_set1 = set(c1.block_hashes)
    changed_set2 = set(c2.block_hashes)
    assert len(changed_set1 & changed_set2) == 3


def test_prefix_cache_only_full_blocks_cached():
    cache = PrefixCache(num_blocks=16, block_size=4)
    plan = _prefill(cache, list(range(100, 106)))  # 1.5블록
    assert len(plan.hashes) == 1
    assert plan.last_hash is not None
    assert len(cache.block_hashes) == 1


def test_prefix_cache_hit_returns_matching_blocks():
    cache = PrefixCache(num_blocks=16, block_size=4)
    shared = list(range(100, 116))  # 꽉 찬 블록 4개
    _prefill(cache, shared + list(range(200, 205)))
    hit = cache.lookup_and_allocate(shared + list(range(300, 305)))
    # 공유 구간 16 토큰(4블록)이 통째로 적중
    assert hit.hit_block_ids == [0, 1, 2, 3]
    assert hit.start_pos == 16


def test_prefix_cache_miss_beyond_divergence():
    cache = PrefixCache(num_blocks=16, block_size=4)
    _prefill(cache, list(range(100, 116)))  # 블록 4개 등록
    # 앞 8 토큰(2블록)은 같고 그 다음부터 갈린다 → 연속 적중은 2블록
    hit = cache.lookup_and_allocate(list(range(100, 108)) + [999] * 8)
    assert len(hit.hit_block_ids) == 2


def test_prefix_cache_lru_evicts_oldest_entry():
    # a,b,c를 각각 2블록씩 등록(총 6블록, num_blocks 6). a를 다시 쓰면 a가 recent.
    # 새 요청 d가 들어오면 free 목록 앞(LRU)인 b의 블록이 먼저 재사용된다.
    cache = PrefixCache(num_blocks=6, block_size=4)
    a = list(range(100, 108))
    b = list(range(200, 208))
    c = list(range(300, 308))
    pa = _prefill(cache, a)
    cache.release(pa)
    pb = _prefill(cache, b)
    cache.release(pb)
    pc = _prefill(cache, c)
    cache.release(pc)
    before = set(cache.block_hashes)
    _prefill(cache, a)  # a 재접근 → 적재(MRU), a 블록은 참조 중
    d = cache.lookup_and_allocate(list(range(400, 408)))  # b의 블록을 재사용해야 한다
    after = set(cache.block_hashes)
    # b의 해시는 사라지고(a 재사용으로 블록 반환), a·c는 남는다.
    # 단언의 해시도 cache의 block_size로 다시 계산해야 한다(기본값 8과 다름).
    bs = cache.block_size
    assert set(block_hashes(None, b, bs)) & after == set()
    assert set(block_hashes(None, a, bs)) <= after
    assert set(block_hashes(None, c, bs)) <= after
    assert d.new_block_ids == list(reversed(pb.block_ids))  # 역순 반환 후 LRU 순서


def test_prefix_cache_evicts_only_unrefcounted():
    # a 블록을 참조로 붙잡아 둔 채 capacity를 넘기면 b(참조 0)만 밀려야 한다.
    # 4블록짜리 cache에 a·b·c가 각 2블록씩 필요하면(합 6 > 4) 참조로 붙잡은 a를
    # 제외한 free(2블록)와 b의 블록(2블록) 중 c가 집어야 하는 건 b의 블록이다.
    cache = PrefixCache(num_blocks=4, block_size=4)
    a = list(range(100, 108))
    b = list(range(200, 208))
    pa = _prefill(cache, a)
    cache.release(pa)
    pb = _prefill(cache, b)
    cache.release(pb)
    for bid in pa.block_ids:
        cache.allocator.use(bid)  # a 블록 참조 1로 고정
    cache.lookup_and_allocate(list(range(300, 308)))  # b의 블록을 재사용해야 한다
    hashes = set(cache.block_hashes)  # 등록 순서 목록이라 집합 연산은 set으로 감싼다
    bs = cache.block_size
    assert set(block_hashes(None, a, bs)) <= hashes  # a는 살아 있다
    assert set(block_hashes(None, b, bs)) & hashes == set()  # b는 밀려렸다


def test_prefix_cache_eviction_keeps_correctness():
    # 축출 이후에도 같은 앞부분을 다시 물으면(재계산) 정상 등록되고 적중 경로는 깨지지 않는다.
    cache = PrefixCache(num_blocks=8, block_size=4)
    shared = list(range(100, 116))
    p1 = _prefill(cache, shared + list(range(500, 504)))
    cache.release(p1)
    # 다른 프리픽스로 블록을 전부 써 버려 shared를 밀어낸다
    filler = _prefill(cache, list(range(600, 632)))  # 8블록
    cache.release(filler)
    again = cache.lookup_and_allocate(shared + list(range(500, 504)))
    # shared의 앞 블록 해시는 밀려났으므로 적중 0(전부 재계산)이어야 한다
    assert again.hit_block_ids == []
    cache.register(again)
    # 재등록 후 다시 물으면 적중
    third = cache.lookup_and_allocate(shared + list(range(700, 704)))
    assert len(third.hit_block_ids) == 4


def test_expected_hit_rate_matches_formula():
    # 설계 검토 L-7: expected = floor(shared/k)*k / prompt. 내림을 빼면 블록 경계에서 어긋난다.
    assert expected_hit_rate(0, 128, 16) == 0.0
    assert expected_hit_rate(15, 128, 16) == 0.0  # 0.9블록 → 내림 0
    assert expected_hit_rate(16, 128, 16) == pytest.approx(16 / 128)
    assert expected_hit_rate(31, 128, 16) == pytest.approx(16 / 128)  # 1.9블록 → 1블록
    assert expected_hit_rate(64, 128, 16) == pytest.approx(0.5)
    assert expected_hit_rate(127, 128, 16) == pytest.approx(112 / 128)
    assert expected_hit_rate(128, 128, 16) == pytest.approx(1.0)


def test_expected_hit_rate_clamps_at_prompt():
    # 공유 길이가 프롬프트를 넘으면 1.0을 넘지 않는다
    assert expected_hit_rate(256, 128, 16) == pytest.approx(1.0)


def test_prefix_cache_no_eviction_below_pressure():
    cache = PrefixCache(num_blocks=32, block_size=4)
    toks = list(range(100, 148))  # 꽉 찬 블록 12개
    _prefill(cache, toks)
    assert len(cache.block_hashes) == 12


# --- 트레이스 생성 (bench/workload.py) ---------------------------------------


def test_trace_roundtrip():
    trace = make_trace(seed=1, n=6, prompt_tokens=16, output_len=4,
                       shared_prefix_ratio=0.5, long_prompt_ratio=0.0, vocab_limit=200)
    text = trace_to_text(trace)
    loaded = load_trace(text)
    assert loaded["header"]["n"] == 6
    assert [r["prompt_ids"] for r in loaded["rows"]] == [r["prompt_ids"] for r in trace["rows"]]


def test_trace_write_and_load(tmp_path):
    trace = make_trace(seed=2, n=4, prompt_tokens=8, output_len=2, vocab_limit=100)
    path = tmp_path / "trace.jsonl"
    write_trace(trace, path)
    assert path.is_file()
    loaded = load_trace(path.read_text())
    assert loaded["header"]["seed"] == 2
    assert len(loaded["rows"]) == 4


def test_trace_from_header_reproduces():
    trace = make_trace(seed=7, n=8, prompt_tokens=24, output_len=3,
                       shared_prefix_ratio=0.5, long_prompt_ratio=0.25,
                       long_prompt_len=64, vocab_limit=200)
    rebuilt = trace_from_header(trace["header"])
    assert [r["prompt_ids"] for r in rebuilt["rows"]] == [r["prompt_ids"] for r in trace["rows"]]
    assert [r["arrival"] for r in rebuilt["rows"]] == [r["arrival"] for r in trace["rows"]]
    assert [r["long"] for r in rebuilt["rows"]] == [r["long"] for r in trace["rows"]]


def test_trace_long_shared_prefix_tokens_zero_preserves_legacy_bytes():
    kwargs = dict(
        seed=11, n=8, prompt_tokens=16, output_len=3,
        long_prompt_ratio=0.5, long_prompt_len=64, vocab_limit=200,
        arrival_mean_interval=1.0,
    )
    baseline = make_trace(**kwargs)
    explicit_zero = make_trace(**kwargs, long_shared_prefix_tokens=0)

    assert trace_to_text(explicit_zero) == trace_to_text(baseline)
    old_header = dict(baseline["header"])
    old_header.pop("long_shared_prefix_tokens", None)
    assert trace_to_text(trace_from_header(old_header)) == trace_to_text(baseline)


def test_trace_long_shared_prefix_tokens_shares_long_prompts_and_roundtrips():
    kwargs = dict(
        seed=12, n=8, prompt_tokens=16, output_len=3,
        long_prompt_ratio=0.5, long_prompt_len=64, vocab_limit=200,
    )
    baseline = make_trace(**kwargs)
    trace = make_trace(**kwargs, long_shared_prefix_tokens=32)
    long_rows = [row for row in trace["rows"] if row["long"]]
    baseline_long_rows = [row for row in baseline["rows"] if row["long"]]

    assert len(long_rows) == 4
    assert all(
        row["prompt_ids"][:32] == long_rows[0]["prompt_ids"][:32]
        for row in long_rows
    )
    assert [row["prompt_ids"][32:] for row in long_rows] == [
        row["prompt_ids"][32:] for row in baseline_long_rows
    ]
    assert [row["prompt_ids"] for row in trace["rows"] if not row["long"]] == [
        row["prompt_ids"] for row in baseline["rows"] if not row["long"]
    ]
    assert trace_to_text(trace_from_header(trace["header"])) == trace_to_text(trace)


def test_trace_shared_prefix_lines_up():
    # shared_prefix_ratio=1.0 → 모든 요청의 프롬프트가 통째로 같다
    trace = make_trace(seed=3, n=8, prompt_tokens=32, shared_prefix_ratio=1.0, vocab_limit=50)
    first = trace["rows"][0]["prompt_ids"]
    for row in trace["rows"]:
        assert row["prompt_ids"] == first


def test_trace_long_requests_marked():
    trace = make_trace(seed=4, n=8, prompt_tokens=16, long_prompt_ratio=0.5,
                       long_prompt_len=48, vocab_limit=50)
    longs = [r for r in trace["rows"] if r["long"]]
    assert len(longs) == 4
    assert all(len(r["prompt_ids"]) == 48 for r in longs)
    assert all(len(r["prompt_ids"]) == 16 for r in trace["rows"] if not r["long"])


def test_trace_arrival_sorted():
    trace = make_trace(seed=5, n=12, prompt_tokens=16, vocab_limit=50)
    arrivals = [r["arrival"] for r in trace["rows"]]
    assert arrivals == sorted(arrivals)


def _run_cli(args):
    return subprocess.run([sys.executable, "-m", "mie.cli", *args],
                          capture_output=True, text=True, timeout=120)


def test_trace_make_cli_success(tmp_path):
    out = tmp_path / "trace.jsonl"
    p = _run_cli(["trace", "make", "--seed", "0", "--n", "5",
                  "--prompt-tokens", "16", "--out", str(out)])
    assert p.returncode == 0, p.stderr
    trace = load_trace(out.read_text())
    assert trace["header"]["n"] == 5
    assert len(trace["rows"]) == 5


def test_trace_make_cli_writes_long_shared_prefix_tokens(tmp_path):
    out = tmp_path / "shared.jsonl"
    p = _run_cli([
        "trace", "make", "--seed", "0", "--n", "8",
        "--prompt-tokens", "16", "--long-prompt-ratio", "0.5",
        "--long-prompt-len", "64", "--long-shared-prefix-tokens", "32",
        "--out", str(out),
    ])
    assert p.returncode == 0, p.stderr
    trace = load_trace(out.read_text())
    assert trace["header"]["long_shared_prefix_tokens"] == 32
    long_rows = [row for row in trace["rows"] if row["long"]]
    assert all(
        row["prompt_ids"][:32] == long_rows[0]["prompt_ids"][:32]
        for row in long_rows
    )


def test_trace_make_cli_rejects_bad_shared_prefix_ratio(tmp_path):
    p = _run_cli(["trace", "make", "--shared-prefix-ratio", "1.5",
                  "--out", str(tmp_path / "t.jsonl")])
    assert p.returncode == 2
    assert "shared-prefix-ratio" in (p.stderr + p.stdout)


def test_trace_make_cli_rejects_negative_shared_prefix_ratio(tmp_path):
    p = _run_cli(["trace", "make", "--shared-prefix-ratio", "-0.1",
                  "--out", str(tmp_path / "t.jsonl")])
    assert p.returncode == 2


def test_trace_make_cli_rejects_bad_ratio_pair(tmp_path):
    # 두 비율의 합이 1을 넘으면 모순
    p = _run_cli(["trace", "make", "--shared-prefix-ratio", "0.8",
                  "--long-prompt-ratio", "0.5",
                  "--out", str(tmp_path / "t.jsonl")])
    assert p.returncode == 2


def test_trace_make_cli_rejects_bad_vocab_limit(tmp_path):
    p = _run_cli(["trace", "make", "--vocab-limit", "0",
                  "--out", str(tmp_path / "t.jsonl")])
    assert p.returncode == 2


def test_trace_make_cli_rejects_missing_out(tmp_path):
    # out 경로가 없으면(쓰기 실패) 오류 종료
    p = _run_cli(["trace", "make", "--n", "2", "--out", str(tmp_path / "no" / "dir" / "t.jsonl")])
    assert p.returncode == 2