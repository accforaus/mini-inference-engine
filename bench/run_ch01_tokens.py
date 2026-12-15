"""ch01 토큰 수 표: 한국어·영어 문장 묶음의 토큰 수.

레코드 ch01-tokens-per-sample-ko-en-cpu의 진입점이다.
Tokenizer.encode(mie/tokenizer.py)에 기대고, 문장 묶음은 여기에 고정한다.

사용:
    uv run python bench/run_ch01_tokens.py                      # stdout에 JSON 표
    uv run python bench/run_ch01_tokens.py --table-out t.json   # $EVIDENCE_TABLE_DIR/t.json
"""

import argparse
import json
import sys
from pathlib import Path

# 한국어·영어 문장 묶음. 이름은 표의 첫 열에 쓴다.
SENTENCES = [
    ("ko-1", "인공 지능은 텍스트를 토큰으로 나누어 처리한다."),
    ("ko-2", "KV 캐시는 자기 회귀 디코딩을 빠르게 만든다."),
    ("ko-3", "서울에서 부산까지의 거리는 약 네백 킬로미터이다."),
    ("en-1", "The quick brown fox jumps over the lazy dog."),
    ("en-2", "Autoregressive decoding generates one token at a time."),
    ("en-3", "KV caching speeds up autoregressive decoding because"),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_ch01_tokens.py")
    parser.add_argument("--model", default="smollm2-135m", help="models.toml 키 또는 repo 이름")
    parser.add_argument("--table-out", default=None, help="$EVIDENCE_TABLE_DIR/<이름>에 표를 쓴다")
    args = parser.parse_args(argv)

    import torch

    from mie.generate import CPU_THREADS
    from mie.models import snapshot
    from mie.report import write_table
    from mie.tokenizer import Tokenizer

    torch.set_num_threads(CPU_THREADS)
    tokenizer = Tokenizer.from_pretrained(snapshot(args.model))
    columns = [
        {"name": "sample"},
        {"name": "text"},
        {"name": "n_tokens", "unit": "token"},
    ]
    rows = []
    for name, text in SENTENCES:
        rows.append([name, text, len(tokenizer.encode(text))])
    if args.table_out:
        write_table(args.table_out, columns, rows)
    else:
        print(json.dumps({"columns": columns, "rows": rows}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())