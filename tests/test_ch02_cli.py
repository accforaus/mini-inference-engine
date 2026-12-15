"""ch02 CLI 시험: mie generate --engine, mie attn-dump.

- mie/cli.py: generate의 --engine mie|hf 선택, attn-dump 하위 명령.
- 메모 4.3절 시험 중 이 범위의 것: test_generate_engine_mie_matches_ch01,
  test_cli_attn_dump_rows_sum_to_one.

모델을 받는 시험은 SmolLM2-135M(models.toml 고정 revision, 토큰 없이 내려받는다)을 쓴다.
CPU 조건: 스레드 4(CPU_THREADS), fp32.
"""

import pytest

import mie.cli as cli


def _generate_ids(capsys, engine):
    """generate --engine <엔진>을 greedy로 돌려받고 뽑힌 토큰 id 목록을 반환한다."""
    rc = cli.main(["generate", "--engine", engine, "--max-new-tokens", "16", "--show-ids"])
    assert rc == 0
    lines = capsys.readouterr().out.strip().splitlines()
    ids = []
    for line in lines:
        if line.startswith("new_tokens:"):
            assert int(line.split(": ", 1)[1]) == 16
            continue
        token_id, token_str = line.split("\t")
        assert token_str
        ids.append(int(token_id))
    assert len(ids) == 16
    return ids


def test_generate_engine_mie_matches_ch01(capsys):
    # --engine mie(우리 엔진)와 --engine hf(기존 경로)의 greedy 토큰열이 같다(fp32).
    mie_ids = _generate_ids(capsys, "mie")
    hf_ids = _generate_ids(capsys, "hf")
    assert mie_ids == hf_ids


def test_cli_attn_dump_rows_sum_to_one(capsys):
    # attn-dump 표의 행 합이 1. 표는 프롬프트 토큰 수 × 프롬프트 토큰 수(full matrix,
    # vectors/attention_matrix.json의 expected.probs와 같은 형식)이고, causal이라
    # 위치 pos의 행에서 pos+1 이후 키는 정확히 0이다.
    rc = cli.main(["attn-dump", "--layer", "0", "--head", "0",
                   "--prompt", "KV caching speeds up decoding"])
    assert rc == 0
    lines = capsys.readouterr().out.strip().splitlines()
    header = lines[0].split("\t")
    assert header == ["layer", "0", "head", "0"]
    rows = [line.split("\t") for line in lines[1:]]
    assert rows  # 행이 하나도 없으면 시험할 것이 없다
    seq = len(rows)
    for pos, row in enumerate(rows):
        assert int(row[0]) == pos
        values = [float(v) for v in row[1].split()]
        assert len(values) == seq
        assert all(v == 0.0 for v in values[pos + 1:])
        assert abs(sum(values) - 1.0) <= 1e-9


def test_generate_engine_rejects_unknown_choice(capsys):
    # --engine은 mie, hf 외 값을 받으면 종료 코드 0이 아니다.
    with pytest.raises(SystemExit) as exc:
        cli.main(["generate", "--engine", "other", "--max-new-tokens", "1"])
    assert exc.value.code != 0
    assert "invalid choice" in capsys.readouterr().err


def test_engine_hf_with_cache_is_error(capsys):
    # --engine hf는 캐시 없는 생성만 받는다. 캐시 판·--timing·--report-kv는 우리 엔진이다.
    with pytest.raises(SystemExit) as exc:
        cli.main(["generate", "--engine", "hf", "--cache", "--max-new-tokens", "1"])
    assert exc.value.code != 0
    assert "캐시 없는 생성" in capsys.readouterr().err