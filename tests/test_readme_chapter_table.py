"""README 「챕터 태그」 표 고정(티켓 F76).

표는 ch00~ch07, ch09~ch11, ch13~ch16 행으로 준비 상태를 담는다. 각 행은 태그 칸(「태그 전」), 장 이름,
실습 명령, 녹화 대본 경로를 가진다. 실습 명령은 실제 CLI와 같은지 이 파일이 고정한다:

- 「mie …」 명령은 mie.cli.build_parser()의 하위 명령과 --옵션으로 오류 없이 해석된다.
- 「pytest …」 명령의 tests/…py 경로는 저장소에 있다.
- 녹화 대본 경로는 저장소에 있고 장 번호(chNN)가 행의 장과 같다.

표와 「태그 규칙」 절은 모순이 없게 둔다: 태그 칸은 태그를 거는 시점이 아니라
준비 상태이므로 모두 「태그 전」이다. 태그를 거는 때 이 표의 태그 칸과 함께 고친다.
"""

import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CHAPTERS = ("ch00", "ch01", "ch02", "ch03", "ch04", "ch05", "ch06", "ch07", "ch08", "ch09", "ch10", "ch11", "ch12", "ch13", "ch14", "ch15", "ch16")
NO_TAG = "태그 전"


def _chapter_rows():
    """README 「챕터 태그」 표에서 {장: [칸, …]}을 뽑는다. 칸은 태그, 장, 실습 명령, 녹화 대본 순.

    한 장이 여러 행으로 나뉘어 있으면(표 행마다 300자 문단 한도) 실습 명령·녹화 대본 칸을
    행 순서대로 이어 붙여 한 칸으로 만든다. 명령 고정은 이어 붙은 전체를 본다.
    """
    readme = (ROOT / "README.md").read_text()
    assert "## 챕터 태그" in readme, "README에 「챕터 태그」 절이 없다"
    section = readme.split("## 챕터 태그", 1)[1].split("\n## ", 1)[0]
    rows = {}
    for line in section.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", stripped.strip("|"))]
        if len(cells) < 4:
            continue
        if set(cells[0]) <= {"-", ":"} or cells[0] == "태그":
            continue  # 헤더와 구분 줄
        m = re.match(r"(ch\d\d)\b", cells[1])
        if m:
            ch = m.group(1)
            if ch in rows:
                rows[ch][2] += "<br>" + cells[2]
                rows[ch][3] += "<br>" + cells[3]
            else:
                rows[ch] = cells
    return rows


def _chapter_table_bounds():
    """README 챕터 표의 원본 줄과 헤더·마지막 챕터 행 위치를 반환한다."""
    readme = (ROOT / "README.md").read_text()
    section = readme.split("## 챕터 태그", 1)[1].split("\n## ", 1)[0]
    lines = section.splitlines()
    header = next((i for i, line in enumerate(lines) if line.startswith("| 태그 |")), None)
    assert header is not None, "챕터 표 헤더가 없다"
    rows = [
        i for i, line in enumerate(lines)
        if re.match(r"^\|[^|]*\| ch\d\d\b", line)
    ]
    assert rows, "챕터 표 행을 찾지 못했다"
    return lines, header, max(rows)


def test_chapter_table_has_no_blank_lines_inside():
    lines, header, last = _chapter_table_bounds()
    bad = [
        (header + offset + 1, line)
        for offset, line in enumerate(lines[header:last + 1])
        if not line.startswith("|")
    ]
    assert not bad, f"표 구간에 빈 줄이나 다른 블록이 있다: {bad}"


def test_chapter_table_separates_the_following_block():
    lines, _, last = _chapter_table_bounds()
    assert last + 1 < len(lines), "표 뒤 블록이 없다"
    assert not lines[last + 1].strip(), "표와 다음 블록 사이에 빈 줄이 없다"


def test_table_has_a_row_for_each_chapter():
    rows = _chapter_rows()
    assert sorted(rows) == list(CHAPTERS), f"표에 없는 장: {set(CHAPTERS) - set(rows)}"


def test_tag_column_is_before_tag_for_every_row():
    # 태그는 대표가 거는 것이다. 표는 준비 상태만 적고 태그 이름을 지어 내세우지 않는다.
    for ch, cells in _chapter_rows().items():
        assert cells[0] == NO_TAG, (ch, cells[0])


def test_recording_scripts_exist_and_match_their_chapter():
    for ch, cells in _chapter_rows().items():
        if ch == "ch12":
            # The chapter has no recording asset in this change.
            assert cells[3] == "없음(GPU 후속 작업)"
            continue
        tapes = re.findall(r"recordings/ch\d\d-[\w.-]+\.tape", cells[3])
        assert tapes, (ch, "녹화 대본 경로가 없다:", cells[3])
        for tape in tapes:
            assert tape.startswith(f"recordings/{ch}-"), (ch, tape)
            assert (ROOT / tape).is_file(), tape


def test_ch11_recording_uses_current_measurement_and_distribution_commands():
    tape = (ROOT / "recordings" / "ch11-spec-decode.tape").read_text()
    assert (
        "python bench/run_ch11_spec.py --gammas 2,4,8 --temps 1 --trials 2 "
        "--max-new-tokens 16 --json --main acceptance --table-out ch11_acceptance.json"
    ) in tape
    assert (
        "uv run pytest tests/test_ch11_distribution.py "
        "tests/test_ch11_engine_distribution.py tests/test_ch11_greedy.py -q"
    ) in tape


def _commands(cell):
    return re.findall(r"`([^`]+)`", cell)


README_DEFERRED_COMMANDS = {"pytest tests/test_ch14_api.py"}


DESIGN_STEP_COUNTS = {
    "ch01": 3,
    "ch02": 3,
    "ch03": 4,
    "ch04": 4,
    "ch05": 4,
    "ch06": 4,
    "ch07": 4,
    "ch08": 4,
    "ch09": 5,
    "ch10": 6,
    "ch11": 4,
    "ch12": 4,
    "ch13": 7,
    "ch14": 5,
    "ch15": 4,
    "ch16": 11,
}


@pytest.mark.parametrize("ch,count", sorted(DESIGN_STEP_COUNTS.items()))
def test_readme_command_cell_preserves_design_step_count(ch, count):
    cells = _chapter_rows()[ch]
    assert len(cells[2].split("<br>")) == count


def test_readme_preserves_escaped_table_pipes():
    cells = _chapter_rows()
    assert "fp32\\|bf16\\|int8" in cells["ch13"][2]
    assert "full\\|window\\|sink-window" in cells["ch15"][2]


def test_ch12_step_one_preserves_the_wrapper_text():
    commands = README_ROW_COMMANDS["ch12"]
    cells = _chapter_rows()["ch12"]
    assert cells[2].split("<br>") == [
        f"2.5절 사전 단계(`{commands[0]}`) 뒤 `{commands[1]}`",
        f"`{commands[2]}`",
        f"`{commands[3]}`",
        f"`{commands[4]}`",
    ]


def test_exercise_commands_match_the_cli():
    from mie import cli

    parser = cli.build_parser()
    for ch, cells in _chapter_rows().items():
        if ch == "ch12":
            # Docker, curl, and uv wrappers are pinned literally below, not invoked here.
            continue
        cmds = _commands(cells[2])
        if ch == "ch00":
            # ch00은 책 장이 아닌 골격 확인 장면이라 mie 명령을 쓰지 않는다.
            assert not cmds, ("ch00에는 실습 명령이 없다", cmds)
            continue
        assert cmds, (ch, "실습 명령이 없다:", cells[2])
        for cmd in cmds:
            # 연재 원문에 남긴 대체 표현·말줄임표·HTTP 필드 이름은 실행 명령이 아니다.
            if cmd in README_DEFERRED_COMMANDS or cmd == '"schema"' or "..." in cmd or "\\|" in cmd:
                continue
            tokens = shlex.split(cmd)
            # 명령 앞의 환경 변수 할당(EVIDENCE_TABLE_DIR=… 처럼)은 빼고 명령만 검사한다.
            while tokens and re.match(r"^\w+=\S+$", tokens[0]):
                tokens = tokens[1:]
            if tokens and tokens[0] in ("curl", "docker"):
                continue
            if tokens and tokens[0] == "python":
                assert len(tokens) > 1 and tokens[1].startswith("bench/"), (ch, cmd)
                assert (ROOT / tokens[1]).is_file(), (ch, tokens[1])
                continue
            assert tokens and tokens[0] in ("mie", "pytest"), (ch, cmd)
            if tokens[0] == "mie":
                try:
                    parser.parse_args(tokens[1:])
                except SystemExit as exc:
                    pytest.fail(f"{ch}: `{cmd}`이(가) 실제 CLI와 맞지 않는다(SystemExit {exc.code})")
            else:
                paths = re.findall(r"tests/[\w/.-]*", cmd)
                assert paths, (ch, "pytest 명령에 시험 경로가 없다:", cmd)
                for p in paths:
                    target = ROOT / p
                    if p.endswith(".py"):
                        assert target.is_file(), (ch, p)
                    else:
                        assert target.is_dir(), (ch, p)


# ── 티켓 F81 R7: 행별 명령 목록(개수와 순서) 고정 ────────────────────────────────
# README 표 행에서 명령 한 줄을 지우거나 더하거나, ci.yml 4단계에서 한 줄만 지우면
# 아래 세 시험이 실패해야 한다. 기준은 CI 4단계의 장별 명령과 README 표가 서로
# 같다는 단언(test_readme_and_ci_share_the_same_exercise_sequence)이고, 둘이 정당한
# 이유로 다른 곳(README_ONLY·CI_ONLY)을 명시한다. 표나 CI를 바꾸려면 이 두 목록과
# 기준 목록을 함께 고친다.

README_ROW_COMMANDS = {
    "ch00": [],
    "ch01": [
        'mie generate --model HuggingFaceTB/SmolLM2-135M --prompt "<예문>" --temperature 0 --seed 0 --show-ids',
        'mie generate --model HuggingFaceTB/SmolLM2-135M --prompt "<예문>" --temperature 1 --seed 0 --show-ids',
        'mie generate --model HuggingFaceTB/SmolLM2-135M --prompt "<예문>" --temperature 0 --seed 1 --show-ids',
        "pytest tests/test_ch01_sampling.py tests/test_ch01_generate.py",
    ],
    "ch02": [
        "pytest tests/test_ch02_model_vs_hf.py -v",
        'mie generate --engine mie --model HuggingFaceTB/SmolLM2-135M --prompt "<예문>" --temperature 0',
        'mie attn-dump --model HuggingFaceTB/SmolLM2-135M --prompt "<짧은 예문>" --layer 0 --head 0',
    ],
    "ch03": [
        "mie env",
        "mie bench bandwidth",
        "mie bench gemm --sweep --size-mode llc",
        "pytest tests/test_ch03_cost.py tests/test_ch03_harness.py",
    ],
    "ch04": [
        "mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --seq 1024 --batch 1 --dtype bf16",
        "mie generate --model HuggingFaceTB/SmolLM2-135M --cache --max-new-tokens 64 --report-kv",
        "mie generate --no-cache --timing",
        "mie generate --cache --timing",
        "pytest tests/test_ch04_kv_equivalence.py tests/test_ch04_kv_bytes.py",
    ],
    "ch05": [
        "mie bench phases --model HuggingFaceTB/SmolLM2-135M --prompt-lens 32,128,512 --max-new-tokens 32",
        "mie bench phases --batch 1,2,4,8 --prompt-lens 128",
        "mie cost phases --model HuggingFaceTB/SmolLM2-135M --prompt-len 128",
        "pytest tests/test_ch05_metrics.py",
    ],
    "ch06": [
        "mie attn-check --seq 256 --block 32 --causal",
        "mie bench attn-memory --seq 256,512,1024,2048 --impl naive,tiled",
        "mie attn-trace --seq 8 --block 2",
        "pytest tests/test_ch06_tiled.py",
    ],
    "ch07": [
        "mie plan --model Qwen/Qwen3-8B --budget 24GiB --util 0.9 --dtype bf16 --config-only",
        "mie plan --model HuggingFaceTB/SmolLM2-135M --budget 2GiB",
        "mie bench memory --model HuggingFaceTB/SmolLM2-135M --seq 1024",
        "pytest tests/test_ch07_memory.py",
    ],
    "ch10": [
        "mie trace make --seed 0 --shared-prefix-ratio 0.8 --n 64 --out bench/traces/ch10-prefix.jsonl",
        "mie serve --offline --trace bench/traces/ch10-prefix.jsonl --kv paged --replay-max-batch 1 --prefix-cache",
        "python bench/run_ch10_chunked.py --mode budget-combined --table-kind itl --budgets 512,256,64 --trials 5 --trace bench/traces/ch10-long-mixed.jsonl --utilization 0.6 --table-out ch10_itl_budget.json",
        "python bench/run_ch10_chunked.py --mode budget-combined --table-kind ttft --budgets 512,256,64 --trials 5 --trace bench/traces/ch10-long-mixed.jsonl --utilization 0.6 --table-out ch10_ttft_long.json",
        "python bench/run_ch10_chunked.py --mode prefix-chunked --trials 5 --trace bench/traces/ch10-long-shared.jsonl --utilization 0.6 --table-out ch10_prefix_chunked.json",
        "pytest tests/test_ch10_prefix.py tests/test_ch10_chunked.py tests/test_ch10_scheduling_metrics.py tests/test_ch08_traces.py",
    ],
    "ch11": [
        "mie generate --model HuggingFaceTB/SmolLM2-360M --draft-model HuggingFaceTB/SmolLM2-135M --gamma 4 --temperature 0 --stats",
        "mie generate ... --temperature 1 --seed 0 --gamma 2,4,8 --stats",
        "python bench/run_ch11_spec.py --gammas 1,2,4,8 --temps 0,1 --json --main speedup --trials 5 --table-out ch11_speedup.json",
        "pytest tests/test_ch11_distribution.py tests/test_ch11_engine_distribution.py tests/test_ch11_greedy.py",
    ],
    "ch12": [
        'mkdir -p "$HOME/.cache/huggingface" bench/traces',
        "docker run --rm --init -p 8000:8000 <2.5절의 사용자·환경·마운트 옵션> mie:ch12 uv run mie serve --http --host 0.0.0.0 --port 8000 --kv paged --prefix-cache --chunked-prefill",
        "curl -N http://localhost:8000/v1/generate -d '{\"prompt\": \"...\", \"max_tokens\": 32, \"stream\": true}'",
        "uv run mie bench ablation --trace bench/traces/ch08.jsonl --steps nocache,kv,static,continuous,paged,prefix,chunked",
        "uv run pytest tests/test_ch12_flags.py tests/test_ch12_http_smoke.py",
    ],
    "ch13": [
        "mie quantize --scheme int8-rtn --group-size 128",
        "mie generate --weights int8 --timing",
        "mie eval ppl --weights fp32\\|bf16\\|int8",
        "mie generate --kv-dtype int8 --report-kv",
        "mie eval ppl --kv-dtype int8",
        "mie plan --kv-dtype int8 --config-only",
        "pytest tests/test_ch13_quantization.py tests/test_ch13_memory_budget.py",
    ],
    "ch14": [
        "mie generate --regex '<패턴>'",
        "pytest tests/test_ch14_fsm.py",
        "mie serve --http",
        '"schema"',
        'curl -d \'{"prompt": "...", "max_tokens": 32, "schema": {"type": "object"}}\' http://localhost:8000/v1/generate',
        "mie bench structured --trace bench/traces/ch08.jsonl",
        "pytest tests/test_ch14_api.py",
    ],
    "ch16": [
        "mie serve --http --metrics --host 0.0.0.0 --port 8000",
        "curl http://localhost:8000/metrics",
        "pytest tests/test_ch16_metrics.py",
        "mie loadgen --trace bench/traces/ch08.jsonl --url http://localhost:8000",
        "docker compose -f observe/compose.yml up --detach",
        "docker compose -f observe/compose.yml down",
        "pytest tests/test_ch16_loadgen.py",
        "python bench/run_ch16_overhead.py --trace bench/traces/ch08.jsonl --trials 5 --table-out ch16_overhead.json",
        "python bench/run_ch16_saturation.py --table-out ch16_metrics_vs_log.json",
        "python bench/run_ch16_saturation.py --trials 5 --table-out ch16_saturation.json",
        "python bench/run_ch16_kv_pressure.py --trace bench/traces/ch08.jsonl --rates 1,2,4 --kv-budget 16MiB --trials 5 --table-out ch16_kv_pressure.json",
    ],
    "ch15": [
        "mie eval passkey --lengths ... --rope-scaling none\\|linear\\|yarn",
        "mie generate --kv-policy full\\|window\\|sink-window --window 512 --sinks 4",
        "mie eval ppl --kv-policy ...",
        "pytest tests/test_ch15_rope.py tests/test_ch15_kv_policy.py",
    ],
    "ch09": [
        "mie serve --offline --trace bench/traces/ch08.jsonl --kv contiguous --kv-budget 256MiB",
        "mie serve --offline --trace bench/traces/ch08.jsonl --kv paged --block-size 16 --kv-budget 256MiB",
        "mie serve --offline --trace bench/traces/ch08.jsonl --kv contiguous --kv paged --block-size 4 --block-size 8 --block-size 16 --kv-budget 256MiB --step-latency --warmup 1 --repeat 3 --trials 5 --table-out ch09_step_latency.json",
        "mie kv-sim --scenario fork --samples 4",
        "pytest tests/test_ch09_allocator.py tests/test_ch09_paged_equivalence.py",
    ],
    "ch08": [
        "mie trace make --seed 0 --rate 2 --n 64 --len-dist lognormal --out bench/traces/ch08.jsonl",
        "mie serve --offline --trace bench/traces/ch08.jsonl --scheduler static --max-batch 8",
        "mie serve --offline --trace bench/traces/ch08.jsonl --scheduler continuous --max-batch 8",
        "pytest tests/test_ch08_scheduler.py tests/test_ch08_equivalence.py tests/test_ch08_traces.py",
    ],
}

CI_STEP4_COMMANDS = [
    # ch01: 1단계 생성, 2단계 온도 0 두 실행의 stdout 비교,
    # 3단계 책 확장안 tokenize(메모 3.6절, F82)와 pytest 두 파일.
    "mie generate --temperature 0 --seed 0 --show-ids",
    "mie generate --temperature 0 --seed 0 --show-ids > /tmp/gen-a.txt",
    "mie generate --temperature 0 --seed 0 --show-ids > /tmp/gen-b.txt",
    "diff /tmp/gen-a.txt /tmp/gen-b.txt",
    'mie tokenize --text "<예문>"',
    "pytest tests/test_ch01_sampling.py tests/test_ch01_generate.py",
    # ch02: 2단계 mie 생성, 3단계 어텐션 표.
    "mie generate --engine mie --temperature 0",
    "mie attn-dump --layer 0 --head 0",
    # ch03: env, 복사 대역폭, GEMM 스윕(CI는 --quick).
    "mie env",
    "mie bench bandwidth --quick",
    "mie bench gemm --sweep --size-mode llc --quick",
    # ch04: 정수 인자 kv-bytes, 모델 키 kv-bytes, 캐시 생성, 위치별 지연 표, pytest.
    "mie kv-bytes --layers 30 --kv-heads 3 --head-dim 64 --seq 2048 --batch 1 --dtype bf16",
    "mie kv-bytes --model smollm2-135m --seq 2048 --dtype bf16",
    "mie generate --cache --report-kv",
    "mie generate --no-cache --timing --table-out step_latency.json",
    "pytest tests/ -k ch04",
    # ch06: 정확성, 길이별 메모리·시간 표, online softmax 갱신 표, 시험.
    "mie attn-check --seq 256 --block 32 --causal",
    "mie bench attn-memory --seq 256,512,1024,2048 --impl naive,tiled",
    "mie attn-trace --seq 8 --block 2",
    "pytest tests/test_ch06_tiled.py",
    # ch07: 가상 예산 계획 두 개, CPU 단계별 메모리 표, pytest.
    "mie plan --model Qwen/Qwen3-8B --budget 24GiB --config-only",
    "mie plan --model HuggingFaceTB/SmolLM2-135M --budget 2GiB",
    "mie bench memory --model HuggingFaceTB/SmolLM2-135M --seq 1024",
    "pytest tests/test_ch07_memory.py",
    # ch08: CI가 커밋된 트레이스를 임시 폴더에 복사하고 해당 폴더를
    # /app/bench/traces에 마운트한 뒤 트레이스 생성·재생과 pytest를 실행한다.
    "mie trace make --seed 0 --rate 2 --n 64 --len-dist lognormal --out bench/traces/ch08.jsonl",
    "mie serve --offline --trace bench/traces/ch08.jsonl --scheduler static --max-batch 8",
    "mie serve --offline --trace bench/traces/ch08.jsonl --scheduler continuous --max-batch 8",
    "pytest tests/test_ch08_scheduler.py tests/test_ch08_equivalence.py tests/test_ch08_traces.py",
    # ch09: 연속·paged 서빙 비교와 fork 시뮬레이터. pytest는 README_ONLY에 둔다.
    "mie serve --offline --trace bench/traces/ch08.jsonl --kv contiguous --kv-budget 256MiB",
    "mie serve --offline --trace bench/traces/ch08.jsonl --kv paged --block-size 16 --kv-budget 256MiB",
    "mie kv-sim --scenario fork --samples 4",
    # ch11: 투기적 디코딩 greedy 생성, γ별 수용률 표, pytest.
    # README 행은 300자 제한이라 모델 키와 pytest tests/ -k ch11(ch04 관례)로 줄인다.
    "mie generate --model smollm2-360m --draft-model smollm2-135m --gamma 4 --temperature 0 --stats",
    "mie generate --model smollm2-360m --draft-model smollm2-135m --temperature 1 --gamma 2,4,8 --stats",
    "pytest tests/ -k ch11",
    # ch12 HTTP 스모크. 서버 기동과 종료는 시험이 자기 PID로 처리한다.
    "pytest tests/test_ch12_http_smoke.py",
    # ch14: 정규식 제약 생성(형식 일치율·허용 토큰 표)과 FSM 시험.
    # README 행의 `mie bench structured --trace …`는 CI에 없다(README_ONLY 참조).
    'mie generate --regex "[0-9]+"',
    "pytest tests/test_ch14_fsm.py",
    # ch15: 합성 passkey, KV 정책 생성, 정책별 퍼플렉서티, ch15 시험.
    "mie eval passkey --threads 4 --lengths 64,128",
    "mie generate --threads 4 --kv-policy full,window,sink-window --window 16 --sinks 2 --max-new-tokens 63 --json",
    "mie eval ppl --threads 4 --lengths 32,64",
    "pytest tests/ -k ch15",
]

# 표와 CI가 정당한 이유로 다른 곳. 한쪽에만 있는 명령은 여기 적힌 것만이다.
README_ONLY = [
    # CI 4단계에 없다: 두 pytest 행은 CI 2단계 pytest -m "not gpu"가 이미 돌린다.
    # (tokenize는 연재 원문 실습 표에 없으므로 CI_ONLY로 옮겼다.)
    'mie generate --model HuggingFaceTB/SmolLM2-135M --prompt "<예문>" --temperature 0 --seed 0 --show-ids',
    'mie generate --model HuggingFaceTB/SmolLM2-135M --prompt "<예문>" --temperature 1 --seed 0 --show-ids',
    'mie generate --model HuggingFaceTB/SmolLM2-135M --prompt "<예문>" --temperature 0 --seed 1 --show-ids',
    'mie generate --engine mie --model HuggingFaceTB/SmolLM2-135M --prompt "<예문>" --temperature 0',
    'mie attn-dump --model HuggingFaceTB/SmolLM2-135M --prompt "<짧은 예문>" --layer 0 --head 0',
    "mie bench bandwidth",
    "mie bench gemm --sweep --size-mode llc",
    "pytest tests/test_ch02_model_vs_hf.py -v",
    "pytest tests/test_ch03_cost.py tests/test_ch03_harness.py",
    # ch04·ch05는 연재 원문 명령이 CI 4단계와 달라 README에만 둔다.
    "mie kv-bytes --model HuggingFaceTB/SmolLM2-135M --seq 1024 --batch 1 --dtype bf16",
    "mie generate --model HuggingFaceTB/SmolLM2-135M --cache --max-new-tokens 64 --report-kv",
    "mie generate --no-cache --timing",
    "mie generate --cache --timing",
    "pytest tests/test_ch04_kv_equivalence.py tests/test_ch04_kv_bytes.py",
    "mie bench phases --model HuggingFaceTB/SmolLM2-135M --prompt-lens 32,128,512 --max-new-tokens 32",
    "mie bench phases --batch 1,2,4,8 --prompt-lens 128",
    "mie cost phases --model HuggingFaceTB/SmolLM2-135M --prompt-len 128",
    "pytest tests/test_ch05_metrics.py",
    "mie plan --model Qwen/Qwen3-8B --budget 24GiB --util 0.9 --dtype bf16 --config-only",
    # ch12 wrapper and server commands are documentation-only and are not CI step 4.
    'mkdir -p "$HOME/.cache/huggingface" bench/traces',
    "docker run --rm --init -p 8000:8000 <2.5절의 사용자·환경·마운트 옵션> mie:ch12 uv run mie serve --http --host 0.0.0.0 --port 8000 --kv paged --prefix-cache --chunked-prefill",
    "curl -N http://localhost:8000/v1/generate -d '{\"prompt\": \"...\", \"max_tokens\": 32, \"stream\": true}'",
    "uv run mie bench ablation --trace bench/traces/ch08.jsonl --steps nocache,kv,static,continuous,paged,prefix,chunked",
    "uv run pytest tests/test_ch12_flags.py tests/test_ch12_http_smoke.py",
    # ch10 표 행은 CI 4단계에 아직 넣지 않는다. 트레이스 파일을 쓰려면 bench/traces 마운트가
    # 필요하고 모델 재생은 태그 단계에서 따로 돌린다(CI 2단계 pytest가 두 시험 파일을 이미 돌린다).
    "mie trace make --seed 0 --shared-prefix-ratio 0.8 --n 64 --out bench/traces/ch10-prefix.jsonl",
    "mie serve --offline --trace bench/traces/ch10-prefix.jsonl --kv paged --replay-max-batch 1 --prefix-cache",
    "python bench/run_ch10_chunked.py --mode budget-combined --table-kind itl --budgets 512,256,64 --trials 5 --trace bench/traces/ch10-long-mixed.jsonl --utilization 0.6 --table-out ch10_itl_budget.json",
    "python bench/run_ch10_chunked.py --mode budget-combined --table-kind ttft --budgets 512,256,64 --trials 5 --trace bench/traces/ch10-long-mixed.jsonl --utilization 0.6 --table-out ch10_ttft_long.json",
    "python bench/run_ch10_chunked.py --mode prefix-chunked --trials 5 --trace bench/traces/ch10-long-shared.jsonl --utilization 0.6 --table-out ch10_prefix_chunked.json",
    "pytest tests/test_ch10_prefix.py tests/test_ch10_chunked.py tests/test_ch10_scheduling_metrics.py tests/test_ch08_traces.py",
    # ch11은 CI와 다른 README 전용 측정·시험 명령을 둔다.
    "mie generate --model HuggingFaceTB/SmolLM2-360M --draft-model HuggingFaceTB/SmolLM2-135M --gamma 4 --temperature 0 --stats",
    "mie generate ... --temperature 1 --seed 0 --gamma 2,4,8 --stats",
    "python bench/run_ch11_spec.py --gammas 1,2,4,8 --temps 0,1 --json --main speedup --trials 5 --table-out ch11_speedup.json",
    "pytest tests/test_ch11_distribution.py tests/test_ch11_engine_distribution.py tests/test_ch11_greedy.py",
    # ch13은 CI 4단계에 아직 들어가지 않았다(실측 명령이 길고 CPU 시간이 크다).
    "mie quantize --scheme int8-rtn --group-size 128",
    "mie generate --weights int8 --timing",
    "mie eval ppl --weights fp32\\|bf16\\|int8",
    "mie generate --kv-dtype int8 --report-kv",
    "mie eval ppl --kv-dtype int8",
    "mie plan --kv-dtype int8 --config-only",
    "pytest tests/test_ch13_quantization.py tests/test_ch13_memory_budget.py",
    # ch14: 연재 원문의 HTTP 필드 설명과 Wrapper 명령은 CI 4단계에 넣지 않는다.
    "mie generate --regex '<패턴>'",
    "mie serve --http",
    '"schema"',
    'curl -d \'{"prompt": "...", "max_tokens": 32, "schema": {"type": "object"}}\' http://localhost:8000/v1/generate',
    "mie bench structured --trace bench/traces/ch08.jsonl",
    "pytest tests/test_ch14_api.py",
    # ch15는 연재 원문의 대체 표현·말줄임표 명령을 README에 둔다.
    "mie eval passkey --lengths ... --rope-scaling none\\|linear\\|yarn",
    "mie generate --kv-policy full\\|window\\|sink-window --window 512 --sinks 4",
    "mie eval ppl --kv-policy ...",
    "pytest tests/test_ch15_rope.py tests/test_ch15_kv_policy.py",
    # ch16: serve는 끝내지 않는 서버 프로세스라 CI 4단계에 넣을 수 없고,
    # loadgen은 띄워진 서버가 있어야 돌려진다(로컬 실습 전용). pytest 행은
    # ch01·ch03과 같은 이유(CI 2단계가 이미 돌린다)로 README에만 둔다.
    "mie serve --http --metrics --host 0.0.0.0 --port 8000",
    "curl http://localhost:8000/metrics",
    "pytest tests/test_ch16_metrics.py",
    "mie loadgen --trace bench/traces/ch08.jsonl --url http://localhost:8000",
    "docker compose -f observe/compose.yml up --detach",
    "docker compose -f observe/compose.yml down",
    "pytest tests/test_ch16_loadgen.py",
    "python bench/run_ch16_overhead.py --trace bench/traces/ch08.jsonl --trials 5 --table-out ch16_overhead.json",
    "python bench/run_ch16_saturation.py --table-out ch16_metrics_vs_log.json",
    "python bench/run_ch16_saturation.py --trials 5 --table-out ch16_saturation.json",
    "python bench/run_ch16_kv_pressure.py --trace bench/traces/ch08.jsonl --rates 1,2,4 --kv-budget 16MiB --trials 5 --table-out ch16_kv_pressure.json",
    # ch09 pytest는 CI 2단계 전체 pytest가 이미 돌린다.
    "pytest tests/test_ch09_allocator.py tests/test_ch09_paged_equivalence.py",
    # ch09 단계 지연은 전체 CPU 재생이 길어 CI 4단계의 짧은 실습과 분리한다.
    "mie serve --offline --trace bench/traces/ch08.jsonl --kv contiguous --kv paged --block-size 4 --block-size 8 --block-size 16 --kv-budget 256MiB --step-latency --warmup 1 --repeat 3 --trials 5 --table-out ch09_step_latency.json",
]
CI_ONLY = [
    # README가 연재 원문 명령으로 바뀐 뒤에도 실제 ci.yml에 남은 기존 변형이다.
    "mie generate --temperature 0 --seed 0 --show-ids",
    "mie generate --temperature 0 --seed 0 --show-ids > /tmp/gen-a.txt",
    "mie generate --temperature 0 --seed 0 --show-ids > /tmp/gen-b.txt",
    "diff /tmp/gen-a.txt /tmp/gen-b.txt",
    'mie tokenize --text "<예문>"',
    "mie generate --engine mie --temperature 0",
    "mie attn-dump --layer 0 --head 0",
    "mie bench bandwidth --quick",
    "mie bench gemm --sweep --size-mode llc --quick",
    "mie kv-bytes --layers 30 --kv-heads 3 --head-dim 64 --seq 2048 --batch 1 --dtype bf16",
    "mie kv-bytes --model smollm2-135m --seq 2048 --dtype bf16",
    "mie generate --cache --report-kv",
    "mie generate --no-cache --timing --table-out step_latency.json",
    "pytest tests/ -k ch04",
    "mie plan --model Qwen/Qwen3-8B --budget 24GiB --config-only",
    "mie generate --model smollm2-360m --draft-model smollm2-135m --gamma 4 --temperature 0 --stats",
    "mie generate --model smollm2-360m --draft-model smollm2-135m --temperature 1 --gamma 2,4,8 --stats",
    "pytest tests/ -k ch11",
    # README ch12는 flags와 HTTP smoke를 `uv run pytest tests/test_ch12_flags.py tests/test_ch12_http_smoke.py`
    # 한 명령으로 묶고, CI는 HTTP smoke만 단독 실행한다.
    "pytest tests/test_ch12_http_smoke.py",
    'mie generate --regex "[0-9]+"',
    "mie eval passkey --threads 4 --lengths 64,128",
    "mie generate --threads 4 --kv-policy full,window,sink-window --window 16 --sinks 2 --max-new-tokens 63 --json",
    "mie eval ppl --threads 4 --lengths 32,64",
    "pytest tests/ -k ch15",
]


def _strip_env_prefix(cmd):
    """명령 앞의 환경 변수 할당(EVIDENCE_TABLE_DIR=/tmp 등)을 빼낸다."""
    m = re.match(r"^\w+=\S+\s+", cmd)
    return cmd[m.end():] if m else cmd


def _normalize_ci_command(cmd):
    """ci.yml run 줄의 명령을 기준 목록 서식으로 맞춘다: env·uv run 접두와 환경 변수 할당을 뺀다."""
    changed = True
    while changed:
        changed = False
        for prefix in ("env ", "uv run "):
            if cmd.startswith(prefix):
                cmd = cmd[len(prefix):]
                changed = True
        m = re.match(r"^\w+=\S+\s+", cmd)
        if m:
            cmd = cmd[m.end():]
            changed = True
    return cmd.strip()


def _ci_step4_commands():
    """ci.yml '4. 실습 명령' 단계의 run 줄이 실행하는 명령 목록(정규화, 순서대로).

    - 줄 끝 역슬래시 연속선은 먼저 이어 붙인다.
    - `run() {` 함수 정의와 run이 아닌 줄(mkdir·주석 등)은 명령이 아니다.
    - bash -c 복합 줄은 안쪽 명령(&&로 끊은 것)으로 편다.
    """
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    lines = ci.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if "- name:" in ln and "4. 실습 명령" in ln:
            start = i
            break
    assert start is not None, "ci.yml에 '4. 실습 명령' 단계가 없다"
    step_lines = []
    for ln in lines[start + 1:]:
        if ln.lstrip().startswith("- name:"):
            break
        step_lines.append(ln)
    joined = []
    buf = ""
    for ln in step_lines:
        s = ln.strip()
        if s.endswith("\\"):
            buf += s[:-1] + " "
            continue
        joined.append(buf + s)
        buf = ""
    out = []
    for raw in joined:
        if not raw.startswith("run "):
            continue
        cmd = raw[len("run "):]
        if cmd.startswith("bash -c"):
            inner = cmd.split("'", 2)[1]
            for part in inner.split("&&"):
                out.append(_normalize_ci_command(part.strip()))
            continue
        out.append(_normalize_ci_command(cmd))
    return out


def test_readme_row_commands_are_pinned():
    """README 표 행별 실습 명령 목록(개수와 순서)이 기준과 같다. 한 줄의 삭제·추가도 잡는다(F81 R7)."""
    got = {ch: _commands(cells[2]) for ch, cells in _chapter_rows().items()}
    assert got == README_ROW_COMMANDS


def test_ch10_recording_uses_combined_record_commands():
    tape = (ROOT / "recordings" / "ch10-chunked-prefill.tape").read_text()

    assert "--mode budget-combined --table-kind itl" in tape
    assert "--mode budget-combined --table-kind ttft" in tape
    assert "--mode prefix-chunked" in tape
    assert "ch10-long-mixed.jsonl" in tape
    assert "ch10-long-shared.jsonl" in tape
    assert "ch10-long.jsonl" not in tape
    assert "EVIDENCE_TABLE_DIR=recordings/out" in tape


def test_ci_step4_commands_are_pinned():
    """ci.yml 4단계가 실행하는 명령 목록(개수와 순서)이 기준과 같다(F81 R7)."""
    assert _ci_step4_commands() == CI_STEP4_COMMANDS


def test_readme_and_ci_share_the_same_exercise_sequence():
    """README_ONLY·CI_ONLY를 빼면 README 표와 CI 4단계가 같은 순서로 같은 명령을 실행한다(F81 R7).

    한쪽만 바꾸면 이 단언이 깨진다. 정당한 차이는 README_ONLY·CI_ONLY에 적힌 것뿐이며,
    새 차이를 넣을 때는 ci.yml 주석이나 보고서에 이유를 남긴다.
    """
    readme = [
        _strip_env_prefix(c)
        for ch in CHAPTERS
        for c in _commands(_chapter_rows()[ch][2])
        if c not in README_ONLY
    ]
    ci = [c for c in _ci_step4_commands() if c not in CI_ONLY]
    assert readme == ci, (readme, ci)